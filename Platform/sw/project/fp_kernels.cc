// Final Project: TFLM FullyConnected / BatchMatMul (int8) on the GEMM NPU.
#include "fp_npu.h"

#include "tensorflow/lite/kernels/internal/types.h"
#include "fp_check.h"
#include "fp_ops.h"
#include "tensorflow/lite/kernels/internal/reference/softmax.h"
#ifdef FP_PAD_PROBE
#include "tensorflow/lite/kernels/internal/common.h"
#endif
#include "fp_plan.h"
bool g_fp_cpu_dirty = true;
int g_fp_gi = 0;
const int32_t* g_fp_gb[kFpBiasSeq];
uint16_t g_fp_gn[kFpBiasSeq];
// Post table block of a masked QK^T: 4 class tables (the score -> softmax input table rows of the
// distinct mask values) followed by the class of every column. It only changes with the mask, so a
// block is kept per table (layer) and rebuilt (CPU writes, flushed before the next NPU run) only
// when the mask differs from the one it was built for. nullptr: more than 4 distinct mask values.
const void* fp_qk_post_block(const int8_t* table, const int8_t* mask, int n) {
  constexpr int kEntries = 8;
  struct Entry { const int8_t* table; int n; bool ok; int8_t mask[2048]; uint8_t blk[1024 + 2048] __attribute__((aligned(16))); };
  static Entry e[kEntries];
  static int used = 0;
  int k = 0;
  while (k < used && e[k].table != table) ++k;
  if (k == used) {
    if (used == kEntries) k = (int)(((uintptr_t)table >> 8) % kEntries);   // (never with BERT: 2 layers)
    else ++used;
    e[k].table = table; e[k].n = -1;
  }
  Entry& c = e[k];
  if (c.n == n && memcmp(c.mask, mask, (size_t)n) == 0) return c.ok ? c.blk : nullptr;
  int8_t vals[4];
  int nv = 0;
  uint8_t* cls = c.blk + 1024;
  for (int j = 0; j < n && nv <= 4; ++j) {
    const int8_t m = mask[j];
    int v = 0;
    while (v < nv && vals[v] != m) ++v;
    if (v == nv) { if (nv == 4) { nv = 5; break; } vals[nv++] = m; }
    cls[j] = (uint8_t)v;
  }
  c.ok = nv <= 4;
  if (c.ok) {
    for (int v = 0; v < nv; ++v) memcpy(c.blk + 256 * v, table + 256 * (uint8_t)vals[v], 256);
    g_fp_cpu_dirty = true;   // written by the CPU, read by the NPU: the next run flushes
  }
  memcpy(c.mask, mask, (size_t)n); c.n = n;
  return c.ok ? c.blk : nullptr;
}
bool g_fp_op_npu = false;
// interpreter hooks around every invoked op (tflm_patches micro_graph.cc)
void fp_op_begin(int i) {
  static int last = 1 << 30;
  g_fp_op_npu = false;
  if (i <= last) { fp_plan_inference_start(); g_fp_gi = 0; }   // the first invoked op of an inference
  last = i;
}
void fp_op_end(int i) {
#ifdef FP_CHECK
  g_fp_op_npu = false;   // the checks read NPU results through the D-cache
#endif
  if (!g_fp_op_npu) g_fp_cpu_dirty = true;
  if (i == fp_plan_dqk_decide_op()) fp_plan_dqk_decide();
}
#ifdef FP_CHECK
#include "tensorflow/lite/kernels/internal/common.h"
int g_fp_check_fail = 0, g_fp_check_ops = 0;
static uint32_t g_canary_ref = 0, g_canary_runs = 0;
static int g_canary_state = 0;   // 0 = no baseline, 1 = armed, 2 = reported
void fp_check_canary(const char* tag, uint32_t a, uint32_t b) {
  ++g_canary_runs;
  const uint32_t c = fp_plan_checksum();
  if (g_canary_state == 0) { g_canary_ref = c; g_canary_state = 1; return; }
  if (g_canary_state == 1 && c != g_canary_ref) {
    g_canary_state = 2;
    printf("CANARY changed after NPU run #%u %s a=%08lx b=%08lx\n", (unsigned)g_canary_runs, tag, (unsigned long)a, (unsigned long)b);
  }
}
namespace {
// out(t, n) = rq( sum_k (A(t, k) + a_off) * (W(n, k) + w_off) + bias[n] ), element accessors as strides
void check_gemm(const char* tag, const int8_t* A, int ats, int aks, const int8_t* W, int wns, int wks,
                const int32_t* bias, const int8_t* out, int ots, int ons, int T, int N, int K, int32_t a_off,
                int32_t w_off, int32_t mult, int shift, int32_t ooff, int32_t amin, int32_t amax,
                const uint8_t* post = nullptr) {
  ++g_fp_check_ops;
  for (int s = 0; s < FP_CHECK_SAMPLES; ++s) {
    const long e = fp_check_sample(s, (long)T * N);
    const int t = (int)(e / N), n = (int)(e % N);
    int32_t acc = bias ? bias[n] : 0;
    for (int k = 0; k < K; ++k) acc += ((int32_t)A[t * ats + k * aks] + a_off) * ((int32_t)W[n * wns + k * wks] + w_off);
    int32_t y = tflite::MultiplyByQuantizedMultiplier(acc, mult, shift) + ooff;
    y = y < amin ? amin : (y > amax ? amax : y);
    if (post != nullptr) y = (int8_t)post[256 * (post[1024 + n] & 3) + (uint8_t)(int8_t)y];
    const int got = out[t * ots + n * ons];
    if (got != y) fp_check_report(tag, e, got, y);
  }
}
}  // namespace
#endif

#ifdef FP_OP_PROFILE
uint64_t g_fp_acct[8];
#endif

FpLanesA g_fp_lanes_a = {nullptr, 0, 0, 0, 0, nullptr, 0, 0, 0};
FpLanesP g_fp_lanes_p = {false, nullptr, 0, 0, 0};
FpLanesK g_fp_lanes_k = {false, nullptr, 0, 0, 0, 0};
bool g_fp_fc_keep = false;
#ifndef FP_FC_FLUSH
#define FP_FC_FLUSH true
#endif
const FpLaneFwd* g_fp_fc_lf = nullptr;
int g_fp_fc_rows = 1 << 30;           // rows of the next FC that are needed (graph plan)
const uint8_t* g_fp_fc_post = nullptr;

bool fp_fc_int8(const tflite::FullyConnectedParams& p, int batches, int output_depth,
                int accum_depth, const int8_t* input, const int8_t* filter, const int32_t* bias,
                int8_t* output) {
  // out[b][c] = sum_d (filter[c][d] + weights_offset) * (input[b][d] + input_offset) + bias[c]
  FP_ACCT_BEGIN();
  if (batches > g_fp_fc_rows) batches = g_fp_fc_rows;
  g_fp_fc_rows = 1 << 30;
  const uint8_t* post = g_fp_fc_post;
  g_fp_fc_post = nullptr;
  const uint32_t mode = g_fp_fc_keep ? FP_GEMM_KEEPA : 0u;
  const FpLaneFwd* lf = g_fp_fc_lf;
  g_fp_fc_keep = false;
  g_fp_fc_lf = nullptr;
  const bool ok = fp_npu_gemm(input, batches, accum_depth, filter, output_depth, bias, output, output_depth,
                              p.input_offset, p.weights_offset, p.output_multiplier, p.output_shift,
                              p.output_offset, p.quantized_activation_min, p.quantized_activation_max,
                              false, mode, 0, 0, post, FP_FC_FLUSH, lf);
  FP_ACCT_END(FP_ACCT_FC);
  g_fp_op_npu = ok;
#ifdef FP_CHECK
  if (ok && post == nullptr) check_gemm("FC", input, accum_depth, 1, filter, accum_depth, 1, bias, output, output_depth, 1, batches,
                     output_depth, accum_depth, p.input_offset, p.weights_offset, p.output_multiplier,
                     p.output_shift, p.output_offset, p.quantized_activation_min, p.quantized_activation_max);
#endif
  return ok;
}

bool fp_bmm_smg(const tflite::FullyConnectedParams& p, int batches, int M, int K, int N, const FpView& lhs,
                const FpView& rhs, const void* post, const FpSmgJob& j) {
  // validate every head first (all or nothing)
  for (int b = 0; b < batches; ++b) {
    const int8_t* A = rhs.base + b * rhs.bstride;
    const int8_t* W = lhs.base + b * lhs.bstride;
    if (N > 128 || ((uintptr_t)(j.out + b * j.hstride) & 3) != 0 ||
        (rhs.rstride != K && (((uintptr_t)A & 3) != 0 || (rhs.rstride & 3) != 0 || (K & 3) != 0)) ||
        (lhs.rstride != K && (((uintptr_t)W & 3) != 0 || (lhs.rstride & 3) != 0 || (K & 3) != 0)))
      return false;
  }
  // the keys may already be in the lanes (forwarded by the projection that produced them)
  const FpLanesK lk = g_fp_lanes_k;
#ifndef FP_SMG_KEEP
#define FP_SMG_KEEP 1   // bitstream v27+: the attention stream may keep its A (keys) in the lanes
#endif
  const bool kin = FP_SMG_KEEP && lk.valid && lk.T == N && rhs.rstride == (int32_t)lk.rowlen &&
                   rhs.base >= lk.out && rhs.base + (batches - 1) * rhs.bstride + K <= lk.out + lk.lim &&
                   (rhs.base - lk.out) % 4 == 0 && rhs.bstride % 4 == 0;
#ifndef FP_SMG_NOWRITE
#define FP_SMG_NOWRITE 1   // bitstream v30+: the softmax rows only go to the lanes (PV reads them there)
#endif
#ifdef FP_CHECK
  const bool smg_nowrite = false;      // write them too: they are checked
#else
  const bool smg_nowrite = FP_SMG_NOWRITE && j.lanes;
#endif
  FP_ACCT_BEGIN();
  for (int b = 0; b < batches; ++b) {
    const int krot = kin ? (int)(lk.base + (uint32_t)(rhs.base - lk.out) + (uint32_t)(b * rhs.bstride)) : -1;
    // lanes = rhs rows (keys n, weights_offset), streamed lhs rows (queries m, input_offset)
    if (!fp_npu_smg(rhs.base + b * rhs.bstride, N, K, (uint32_t)rhs.rstride, lhs.base + b * lhs.bstride, M,
                    (uint32_t)lhs.rstride, p.weights_offset, p.input_offset, p.output_multiplier, p.output_shift,
                    p.output_offset, p.quantized_activation_min, p.quantized_activation_max, post, j.tab,
                    j.out + b * j.hstride, b == 0, b > 0, j.lanes ? (int)((j.lb0 + b * j.kp) >> 2) : -1, j.pad,
                    krot, smg_nowrite)) {
      FP_ACCT_END(FP_ACCT_BMM);
      return false;
    }
  }
  FP_ACCT_END(FP_ACCT_BMM);
  g_fp_op_npu = true;
#ifdef FP_PAD_PROBE
  // do the masked key columns contribute exactly nothing (exp entry "unused") for every valid query?
  {
    const uint8_t* pb = (const uint8_t*)post;
    int mcls = -1;
    for (int c = 0; c < 4 && mcls < 0; ++c) {
      bool used = false, cst = true;
      for (int n = 0; n < N; ++n) used = used || (pb[1024 + n] & 3) == c;
      for (int v = 1; v < 256 && used; ++v) cst = cst && pb[256 * c + v] == pb[256 * c];
      if (used && cst) mcls = c;
    }
    int L = 0;
    for (int n = 0; n < N; ++n) L += (pb[1024 + n] & 3) != mcls;
    int viol = 0, minmarg = 999;
    const int mconst = mcls >= 0 ? (int)(int8_t)pb[256 * mcls] : 0;
    int dlim = 0;
    while (dlim < 256 && j.tab[dlim] != -1) ++dlim;   // first d with no contribution
    if (mcls >= 0 && L < N) {
      for (int b = 0; b < batches; ++b)
        for (int m = 0; m < M; ++m) {
          if ((pb[1024 + m] & 3) == mcls) continue;          // padded query
          const int8_t* Lr = lhs.base + b * lhs.bstride + m * lhs.rstride;
          int vmax = -999;
          for (int n = 0; n < N; ++n) {
            if ((pb[1024 + n] & 3) == mcls) continue;
            const int8_t* Rr = rhs.base + b * rhs.bstride + n * rhs.rstride;
            int32_t acc = 0;
            for (int k = 0; k < K; ++k) acc += ((int32_t)Lr[k] + p.input_offset) * ((int32_t)Rr[k] + p.weights_offset);
            int32_t y = tflite::MultiplyByQuantizedMultiplier(acc, p.output_multiplier, p.output_shift) + p.output_offset;
            y = y < p.quantized_activation_min ? p.quantized_activation_min : (y > p.quantized_activation_max ? p.quantized_activation_max : y);
            const int sv = (int)(int8_t)pb[256 * (pb[1024 + n] & 3) + (uint8_t)(int8_t)y];
            if (sv > vmax) vmax = sv;
          }
          const int d = vmax - mconst;
          if (d < dlim) ++viol;
          if (d - dlim < minmarg) minmarg = d - dlim;
        }
    }
    printf("PADPROBE M=%d N=%d L=%d mcls=%d mconst=%d dlim=%d viol=%d minmargin=%d |", M, N, L, mcls, mconst, dlim, viol, minmarg);
    for (int c = 0; c < 4; ++c) {
      int cnt = 0, lo = 127, hi = -128;
      for (int n = 0; n < N; ++n) cnt += (pb[1024 + n] & 3) == c;
      for (int v = 0; v < 256; ++v) { const int t = (int8_t)pb[256 * c + v]; lo = t < lo ? t : lo; hi = t > hi ? t : hi; }
      if (cnt) printf(" c%d cols=%d tab %d..%d", c, cnt, lo, hi);
    }
    printf("\n");
  }
#endif
  g_fp_lanes_k.valid = false;           // the probabilities overwrite part of the keys
  if (j.lanes) { g_fp_lanes_p.valid = true; g_fp_lanes_p.P = j.out; g_fp_lanes_p.heads = batches;
                 g_fp_lanes_p.lb0 = j.lb0; g_fp_lanes_p.kp = j.kp; }
#ifdef FP_CHECK
  {
    const tflite::SoftmaxParams& sp = *(const tflite::SoftmaxParams*)j.sm_state;
    const uint8_t* pb = (const uint8_t*)post;
    for (int b = 0; b < batches; b += batches > 1 ? batches - 1 : 1)
      for (int m = 0; m < M; m += M > 1 ? M - 1 : 1) {
        int8_t srow[1024], prow[1024];
        const int8_t* L = lhs.base + b * lhs.bstride + m * lhs.rstride;
        for (int n = 0; n < N; ++n) {
          const int8_t* R = rhs.base + b * rhs.bstride + n * rhs.rstride;
          int32_t acc = 0;
          for (int k = 0; k < K; ++k) acc += ((int32_t)L[k] + p.input_offset) * ((int32_t)R[k] + p.weights_offset);
          int32_t y = tflite::MultiplyByQuantizedMultiplier(acc, p.output_multiplier, p.output_shift) + p.output_offset;
          y = y < p.quantized_activation_min ? p.quantized_activation_min : (y > p.quantized_activation_max ? p.quantized_activation_max : y);
          srow[n] = (int8_t)pb[256 * (pb[1024 + n] & 3) + (uint8_t)(int8_t)y];
        }
        const int32_t d1[2] = {1, N};
        tflite::RuntimeShape sh(2, d1);
        tflite::reference_ops::Softmax(sp, sh, srow, sh, prow);
        ++g_fp_check_ops;
        const int8_t* got = j.out + b * j.hstride + m * N;
        for (int n = 0; n < N; ++n)
          if (got[n] != prow[n]) { fp_check_report("SMG", (long)b * M * N + (long)m * N + n, got[n], prow[n]); break; }
      }
  }
#endif
  return true;
}

// constant bias block of a dead-QK column sum PV (value v for n columns), kept per layer (P)
static const int32_t* fp_dqk_colsum_bias(const int8_t* key, int32_t v, int n) {
  constexpr int kEntries = 8;
  struct Entry { const int8_t* key; int32_t v; int n; int32_t b[512] __attribute__((aligned(16))); };
  static Entry e[kEntries];
  static int used = 0;
  int k = 0;
  while (k < used && e[k].key != key) ++k;
  if (k == used) { if (used == kEntries) k = 0; else ++used; e[k].key = key; e[k].n = -1; }
  Entry& c = e[k];
  if (c.v != v || c.n != n) {
    for (int i = 0; i < n; ++i) c.b[i] = v;
    c.v = v; c.n = n;
    g_fp_cpu_dirty = true;   // written by the CPU, read by the NPU
  }
  return c.b;
}
bool fp_bmm_pv(const tflite::FullyConnectedParams& p, int batches, int M, int K, int N, const FpView& out,
               const FpPvJob& j) {
  // out(m, n) = sum_k (P[m][k] + input_offset) * (V^T[n][k] + weights_offset), k < K; the lanes hold
  // P rows padded to kp with P's zero point (those terms vanish)
  const bool lanes = g_fp_lanes_p.valid && g_fp_lanes_p.P == j.P && g_fp_lanes_p.heads == batches &&
                     g_fp_lanes_p.lb0 == j.lb0 && g_fp_lanes_p.kp == j.kp && M <= 128;
  bool fwd = lanes && j.fwd_out != nullptr && j.fwd_base0 + (uint32_t)(batches * N) <= 2048u;
  // every head must map before the outputs may stay in the lanes only
  for (int b = 0; b < batches && fwd; ++b) {
    uint32_t lda = 0, ldw = j.kp;
    if (!fp_npu_gemm_check(j.P + b * j.hstride, M, (int)j.kp, j.vt + b * j.vt_b, N, out.base + b * out.bstride,
                           out.rstride, p.input_offset, p.weights_offset, 0u, lda, ldw))
      fwd = false;
  }
#ifdef FP_CHECK
  const uint32_t pv_mode = 0u;                            // write the output too (it is checked)
#else
  const uint32_t pv_mode = (fwd && N <= 64) ? FP_GEMM_NOWRITE : 0u;   // only the next FC reads it
#endif
  bool all_npu = true;
#ifndef FP_DQK_COLSUM
#define FP_DQK_COLSUM FP_GEMM_V47
#endif
  // dead QK with uniform P (P[k] = q for the K keys, the padding P = -input_offset adds nothing):
  //   PV[c] = rq((q + input_offset) * sum_t (V[t][c] + weights_offset)) for every query row
  // The V projection keeps its column sums (CSUM), a CSRC run then computes row 0 from them.
  if (FP_DQK_COLSUM && j.dqk_on && j.dqk_row1 && j.dqk_flat && batches * N <= 512 && j.dqk_vjob->T == K &&
      out.bstride == N && out.rstride >= batches * N) {
    FP_ACCT_BEGIN();
    FpFcJob vj = *j.dqk_vjob;
    vj.mode |= FP_GEMM_CSUM;
    bool ok = fp_fc_job_run(vj);
    const int32_t a = (int32_t)j.dqk_P[0] + p.input_offset;
    const int32_t bv = a * K * p.weights_offset;
    const int32_t* bias = (j.dqk_cbias != nullptr && j.dqk_cbv == bv && batches * N <= j.dqk_vjob->N)
                              ? j.dqk_cbias : fp_dqk_colsum_bias(j.dqk_P, bv, batches * N);
    ok = ok && fp_npu_gemm(j.dqk_P, 1, 1, j.vt, batches * N, bias, out.base, out.rstride, a, 0, p.output_multiplier,
                           p.output_shift, p.output_offset, p.quantized_activation_min, p.quantized_activation_max,
                           false, FP_GEMM_CSRC, 0, 0, nullptr, true, nullptr);
#ifdef FP_CHECK
    if (ok)   // against the real PV (V^T was written by the V projection)
      check_gemm("PVCS", j.dqk_P, (int)j.kp, 1, j.vt, (int)j.kp, 1, nullptr, out.base, out.rstride, 1, 1, batches * N,
                 K, p.input_offset, p.weights_offset, p.output_multiplier, p.output_shift, p.output_offset,
                 p.quantized_activation_min, p.quantized_activation_max);
#endif
    FP_ACCT_END(FP_ACCT_BMM);
    g_fp_op_npu = ok;
    g_fp_lanes_p.valid = false;
    if (ok) return true;
  }
  if (j.dqk_on) {
    // dead QK: the V projection first (its A, the LayerNorm output, is still in the lanes), then
    // every head with the same constant P (loaded once, kept)
    FP_ACCT_BEGIN();
    bool ok = fp_fc_job_run(*j.dqk_vjob);
    // row1: only row 0 (the O projection and the LayerNorm use one row), a fold run without forwarding
    if (j.dqk_row1) M = 1;
    const bool dfwd = !j.dqk_row1 && j.fwd_out != nullptr && j.fwd_base0 + (uint32_t)(batches * N) <= 2048u;
#ifdef FP_CHECK
    const uint32_t dmode = 0u;
#else
    const uint32_t dmode = (dfwd && N <= 64) ? FP_GEMM_NOWRITE : 0u;
#endif
#ifndef FP_DQK_ONE_PV
#define FP_DQK_ONE_PV 1
#endif
    // the same P for every head: one GEMM over all heads when the per-head layouts are contiguous
    // (V^T rows of kp, heads one after another; output columns h * N + n)
    const bool one = FP_DQK_ONE_PV && j.vt_b == (int32_t)((uint32_t)N * j.kp) && out.bstride == N &&
                     out.rstride >= batches * N;
    if (ok && one) {
      const FpLaneFwd lf = {true, (uint32_t)(batches * N), j.fwd_base0};
      ok = fp_npu_gemm(j.dqk_P, M, (int)j.kp, j.vt, batches * N, nullptr, out.base, out.rstride, p.input_offset,
                       p.weights_offset, p.output_multiplier, p.output_shift, p.output_offset,
                       p.quantized_activation_min, p.quantized_activation_max, false, 0u, 0, j.kp, nullptr, true,
                       dfwd ? &lf : nullptr);
#ifdef FP_CHECK
      if (ok)
        check_gemm("PVQ1", j.dqk_P, (int)j.kp, 1, j.vt, (int)j.kp, 1, nullptr, out.base, out.rstride, 1, M, batches * N,
                   K, p.input_offset, p.weights_offset, p.output_multiplier, p.output_shift, p.output_offset,
                   p.quantized_activation_min, p.quantized_activation_max);
#endif
    }
    for (int b = 0; b < batches && ok && !one; ++b) {
      const FpLaneFwd lf = {true, (uint32_t)N, j.fwd_base0 + (uint32_t)(b * N)};
      ok = fp_npu_gemm(j.dqk_P, M, (int)j.kp, j.vt + b * j.vt_b, N, nullptr, out.base + b * out.bstride, out.rstride,
                       p.input_offset, p.weights_offset, p.output_multiplier, p.output_shift, p.output_offset,
                       p.quantized_activation_min, p.quantized_activation_max, false,
                       (dfwd ? dmode : 0u) | (b > 0 ? FP_GEMM_KEEPA : 0u), 0, j.kp, nullptr, b == 0,
                       dfwd ? &lf : nullptr);
#ifdef FP_CHECK
      if (ok && (b == 0 || b == batches - 1))
        check_gemm("PVQ", j.dqk_P, (int)j.kp, 1, j.vt + b * j.vt_b, (int)j.kp, 1, nullptr, out.base + b * out.bstride,
                   out.rstride, 1, M, N, K, p.input_offset, p.weights_offset, p.output_multiplier, p.output_shift,
                   p.output_offset, p.quantized_activation_min, p.quantized_activation_max);
#endif
    }
    FP_ACCT_END(FP_ACCT_BMM);
    g_fp_op_npu = ok;
    // (the driver does not forward a fold run: then the next FC loads its A)
    if (ok && dfwd && g_fp_lanes_a.fwd_lim != 0) {
      g_fp_lanes_a.A = nullptr; g_fp_lanes_a.T = M;
      g_fp_lanes_a.fwd_out = j.fwd_out; g_fp_lanes_a.fwd_n = j.fwd_n;
      g_fp_lanes_a.fwd_lim = (uint32_t)j.fwd_n; g_fp_lanes_a.fwd_base = j.fwd_base0;
    }
    g_fp_lanes_p.valid = false;
    return ok;
  }
  FP_ACCT_BEGIN();
  for (int b = 0; b < batches; ++b) {
    const int8_t* P = j.P + b * j.hstride;
    const int8_t* VT = j.vt + b * j.vt_b;
    int8_t* O = out.base + b * out.bstride;
    const FpLaneFwd lf = {true, (uint32_t)N, j.fwd_base0 + (uint32_t)(b * N)};
    if (lanes && fp_npu_gemm(P, M, (int)j.kp, VT, N, nullptr, O, out.rstride, p.input_offset, p.weights_offset,
                             p.output_multiplier, p.output_shift, p.output_offset, p.quantized_activation_min,
                             p.quantized_activation_max, false, fwd ? pv_mode : 0u, 0, j.kp, nullptr, b == 0,
                             fwd ? &lf : nullptr, j.lb0 + b * j.kp))
      continue;
    all_npu = false;
    // fallback (CPU)
    for (int m = 0; m < M; ++m)
      for (int n = 0; n < N; ++n) {
        int32_t acc = 0;
        for (int k = 0; k < K; ++k) acc += ((int32_t)P[m * K + k] + p.input_offset) * ((int32_t)VT[n * j.kp + k] + p.weights_offset);
        int32_t y = tflite::MultiplyByQuantizedMultiplier(acc, p.output_multiplier, p.output_shift) + p.output_offset;
        y = y < p.quantized_activation_min ? p.quantized_activation_min : (y > p.quantized_activation_max ? p.quantized_activation_max : y);
        O[m * out.rstride + n] = (int8_t)y;
      }
  }
  FP_ACCT_END(FP_ACCT_BMM);
  g_fp_op_npu = all_npu;
  // the lanes now hold the whole output (rows of fwd_n) at fwd_base0: the next FC keeps them
  if (fwd && all_npu && g_fp_lanes_a.fwd_lim != 0) {
    g_fp_lanes_a.A = nullptr; g_fp_lanes_a.T = M;
    g_fp_lanes_a.fwd_out = j.fwd_out; g_fp_lanes_a.fwd_n = j.fwd_n;
    g_fp_lanes_a.fwd_lim = (uint32_t)j.fwd_n; g_fp_lanes_a.fwd_base = j.fwd_base0;
  }
#ifdef FP_CHECK
  for (int b = 0; b < batches; b += batches > 1 ? batches - 1 : 1)
    check_gemm("PV", j.P + b * j.hstride, K, 1, j.vt + b * j.vt_b, (int)j.kp, 1, nullptr, out.base + b * out.bstride,
               out.rstride, 1, M, N, K, p.input_offset, p.weights_offset, p.output_multiplier, p.output_shift,
               p.output_offset, p.quantized_activation_min, p.quantized_activation_max);
#endif
  return true;
}

void fp_bmm_smg_softmax(int batches, int M, int N, const FpView& s, const FpSmgJob& j) {
  const tflite::SoftmaxParams& sp = *(const tflite::SoftmaxParams*)j.sm_state;
  const int32_t d[2] = {M, N};
  tflite::RuntimeShape sh(2, d);
  for (int b = 0; b < batches; ++b) {
    // the scores of a head are rows of N at s.base + b * bstride (rstride N)
    if (!fp_softmax_int8(sp, sh, s.base + b * s.bstride, sh, j.out + b * j.hstride, j.sm_state))
      tflite::reference_ops::Softmax(sp, sh, s.base + b * s.bstride, sh, j.out + b * j.hstride);
  }
}

bool fp_fc_job_run(const FpFcJob& j) {
  FP_ACCT_BEGIN();
  const bool ok = fp_npu_gemm(j.A, j.T, j.K, j.W, j.N, j.bias, j.out, j.ostride, j.a_off, j.w_off, j.mult, j.shift,
                              j.ooff, j.amin, j.amax, false, FP_GEMM_KEEPA | j.mode);
  FP_ACCT_END(FP_ACCT_FC);
#ifdef FP_CHECK
  const bool tm = (j.mode & FP_GEMM_TMODE) != 0;
  if (ok) check_gemm("FCX", j.A, j.K, 1, j.W, j.K, 1, j.bias, j.out, tm ? 1 : j.ostride, tm ? j.ostride : 1, j.T, j.N, j.K,
                     j.a_off, j.w_off, j.mult, j.shift, j.ooff, j.amin, j.amax);
#endif
  return ok;
}

bool fp_bmm_int8_kn(const tflite::FullyConnectedParams& p, int batches, int M, int K, int N,
                    const int8_t* lhs, const int8_t* rhs, int8_t* output) {
  // out[b][m][n] = sum_k (lhs[b][m][k] + input_offset) * (rhs[b][k][n] + weights_offset):
  // lanes hold rhs columns (rhs is read row-major, column mode), lhs rows are streamed, and the
  // result is written transposed so that out[m][n] lands row-major.
#ifndef FP_GEMM_KN
#define FP_GEMM_KN 1   // GEMM column-mode A / transposed output (bitstream v10+)
#endif
  if (!FP_GEMM_KN) return false;
  if (N > FP_GEMM_MODE_MAX_T || (N & 3) != 0 || ((uintptr_t)rhs & 3) != 0 || ((uintptr_t)output & 3) != 0) return false;
  if (((K * N) & 3) != 0 || ((M * N) & 3) != 0 || M > FP_NPU_MAX_N || K > FP_NPU_MAX_K) return false;
  FP_ACCT_BEGIN();
  for (int b = 0; b < batches; ++b) {
    if (!fp_npu_gemm(rhs + b * K * N, N, K, lhs + b * M * K, M, nullptr, output + b * M * N, N,
                     p.weights_offset, p.input_offset, p.output_multiplier, p.output_shift,
                     p.output_offset, p.quantized_activation_min, p.quantized_activation_max, true,
                     FP_GEMM_CMODE | FP_GEMM_TMODE)) {
      FP_ACCT_END(FP_ACCT_BMM);
      return false;   // only possible on the first batch (all batches share the shape checks)
    }
  }
  FP_ACCT_END(FP_ACCT_BMM);
#ifdef FP_CHECK
  for (int b = 0; b < batches; b += batches > 1 ? batches - 1 : 1)   // first and last batch
    check_gemm("BMM_KN", lhs + b * M * K, K, 1, rhs + b * K * N, 1, N, nullptr, output + b * M * N, N, 1, M, N, K,
               p.input_offset, p.weights_offset, p.output_multiplier, p.output_shift, p.output_offset,
               p.quantized_activation_min, p.quantized_activation_max);
#endif
  return true;
}

bool fp_bmm_int8(const tflite::FullyConnectedParams& p, int lhs_rows, int rhs_cols,
                 int accum_depth, const int8_t* lhs, const int8_t* rhs, int8_t* output) {
  // reference: out[j * lhs_rows + i] = sum_k (lhs[i][k] + weights_offset) * (rhs[j][k] + input_offset)
  // -> lanes hold rhs rows (j), lhs rows (i) are streamed, output row stride = lhs_rows
  FP_ACCT_BEGIN();
  const bool ok = fp_npu_gemm(rhs, rhs_cols, accum_depth, lhs, lhs_rows, nullptr, output, lhs_rows,
                              p.input_offset, p.weights_offset, p.output_multiplier, p.output_shift,
                              p.output_offset, p.quantized_activation_min, p.quantized_activation_max,
                              true);
  FP_ACCT_END(FP_ACCT_BMM);
#ifdef FP_CHECK
  // out[j * lhs_rows + i] = rq( sum_k (lhs[i][k] + weights_offset) * (rhs[j][k] + input_offset) )
  if (ok) check_gemm("BMM", rhs, accum_depth, 1, lhs, accum_depth, 1, nullptr, output, lhs_rows, 1, rhs_cols,
                     lhs_rows, accum_depth, p.input_offset, p.weights_offset, p.output_multiplier,
                     p.output_shift, p.output_offset, p.quantized_activation_min, p.quantized_activation_max);
#endif
  return ok;
}

// One batch of a view BMM as a GEMM call: adj_y -> lanes = lhs rows (m), stream rhs rows (n);
// otherwise lanes = rhs columns (n, column mode), stream lhs rows (m), transposed output.
namespace {
struct BmmCall {
  const int8_t* A; int T; const int8_t* W; int NW; int8_t* out; uint32_t mode, lda, ldw;
};
BmmCall bmm_call(int b, int M, int N, bool adj_y, const FpView& lhs, const FpView& rhs, const FpView& out) {
  BmmCall c;
  c.out = out.base + b * out.bstride;
  if (adj_y) {
    c.A = lhs.base + b * lhs.bstride; c.T = M; c.lda = (uint32_t)lhs.rstride;
    c.W = rhs.base + b * rhs.bstride; c.NW = N; c.ldw = (uint32_t)rhs.rstride;
    c.mode = 0;
  } else {
    c.A = rhs.base + b * rhs.bstride; c.T = N; c.lda = (uint32_t)rhs.rstride;
    c.W = lhs.base + b * lhs.bstride; c.NW = M; c.ldw = (uint32_t)lhs.rstride;
    c.mode = FP_GEMM_CMODE | FP_GEMM_TMODE;
  }
  return c;
}
}  // namespace

bool fp_bmm_view_ok(int batches, int M, int K, int N, bool adj_y, const FpView& lhs, const FpView& rhs,
                    const FpView& out) {
  if (!FP_GEMM_V13) return false;
  // every batch must map (alignment only matters for strided / column-mode operands)
  for (int b = 0; b < batches; ++b) {
    BmmCall c = bmm_call(b, M, N, adj_y, lhs, rhs, out);
    if (!fp_npu_gemm_check(c.A, c.T, K, c.W, c.NW, c.out, out.rstride, 0, 0, c.mode, c.lda, c.ldw)) return false;
  }
  return true;
}

bool fp_bmm_view(const tflite::FullyConnectedParams& p, int batches, int M, int K, int N, bool adj_y,
                 const FpView& lhs, const FpView& rhs, const FpView& out, const void* post) {
  if (!fp_bmm_view_ok(batches, M, K, N, adj_y, lhs, rhs, out)) return false;
  // adj_y: A = lhs (input_offset), W = rhs (weights_offset); else A = rhs, W = lhs
  const int32_t a_off = adj_y ? p.input_offset : p.weights_offset;
  const int32_t w_off = adj_y ? p.weights_offset : p.input_offset;
  FP_ACCT_BEGIN();
  for (int b = 0; b < batches; ++b) {
    BmmCall c = bmm_call(b, M, N, adj_y, lhs, rhs, out);
    if (!fp_npu_gemm(c.A, c.T, K, c.W, c.NW, nullptr, c.out, out.rstride, a_off, w_off,
                     p.output_multiplier, p.output_shift, p.output_offset,
                     p.quantized_activation_min, p.quantized_activation_max, true, c.mode, c.lda, c.ldw,
                     post, b == 0)) {
      FP_ACCT_END(FP_ACCT_BMM);
      return false;
    }
  }
  FP_ACCT_END(FP_ACCT_BMM);
#ifdef FP_CHECK
  for (int b = 0; b < batches; b += batches > 1 ? batches - 1 : 1) {
      const int8_t* L = lhs.base + b * lhs.bstride;
      const int8_t* Rr = rhs.base + b * rhs.bstride;
      // out(m, n) = sum_k (lhs(m,k) + in_off) * (rhs + w_off), rhs(n,k) = adj_y ? R[n][k] : R[k][n]
      check_gemm("BMM_VIEW", L, lhs.rstride, 1, Rr, adj_y ? rhs.rstride : 1, adj_y ? 1 : rhs.rstride, nullptr,
                 out.base + b * out.bstride, out.rstride, 1, M, N, K, p.input_offset, p.weights_offset,
                 p.output_multiplier, p.output_shift, p.output_offset, p.quantized_activation_min,
                 p.quantized_activation_max, (const uint8_t*)post);
    }
#endif
  return true;
}

#ifdef FP_BUS_PROBE
// Development-only: DDR read rate seen by the NPU (A loads of 128 rows; rows as separate bursts
// when stride != K). Prints the cycles of a run that loads A minus a run that keeps it.
#include "perf.h"
#include <cstdio>
void fp_bus_probe() {
  static int8_t pa[128 * 2048 + 4096] __attribute__((aligned(4096)));
  static int8_t pw[4 * 1024 + 64] __attribute__((aligned(64)));
  static int8_t po[128 * 8 + 64] __attribute__((aligned(64)));
  for (unsigned i = 0; i < sizeof(pa); ++i) pa[i] = (int8_t)(i * 7u + 3u);
  for (unsigned i = 0; i < sizeof(pw); ++i) pw[i] = (int8_t)(i * 5u + 1u);
  static const int ks[] = {64, 128, 256, 512, 1024};
  for (int rep = 0; rep < 2; ++rep)
    for (int K : ks)
      for (int twod = 0; twod < 2; ++twod) {
        const uint32_t lda = twod ? (uint32_t)(2 * K) : 0u;
        g_fp_lanes_a.A = nullptr;
        const uint64_t t0 = perf_get_mcycle64();
        const bool ok1 = fp_npu_gemm(pa, 128, K, pw, 4, nullptr, po, 4, 0, 0, 1 << 30, -8, 0, -128, 127, true, 0, lda);
        const uint64_t t1 = perf_get_mcycle64();
        const bool ok2 = fp_npu_gemm(pa, 128, K, pw, 4, nullptr, po, 4, 0, 0, 1 << 30, -8, 0, -128, 127, true, FP_GEMM_KEEPA, lda);
        const uint64_t t2 = perf_get_mcycle64();
        printf("BUSPROBE K=%4d twod=%d words=%5d bursts=%4d load=%6u keep=%6u diff=%6d ok=%d%d\n", K, twod, 128 * K / 4,
               twod ? 128 * ((K / 4 + 63) / 64) : 128 * K / 256, (unsigned)(t1 - t0), (unsigned)(t2 - t1),
               (int)(t1 - t0) - (int)(t2 - t1), ok1, ok2);
      }
}
#endif
