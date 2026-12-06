// Final Project: driver for the BERT GEMM NPU (funct3 = 3, see hw/srcs/NPU.v).
//   out[t * ostride + n] = requant( sum_k (A[t][k] + a_off) * (W[n][k] + w_off) + bias[n] )
// with TFLM's MultiplyByQuantizedMultiplier(mult, shift), output offset and clamp.
#ifndef FP_NPU_H_
#define FP_NPU_H_

#include <stdint.h>

#include "cbo.h"
#include "fp_check.h"
#include "cfu.h"

// 1: the NPU flushes the whole D-cache (write back + invalidate) before each run, so no
//    software cache maintenance is needed. 0: software CBO per line (older bitstreams).
#ifndef FP_HW_COHERENCE
#define FP_HW_COHERENCE 1
#endif
#define FP_NPU_FLUSH ((uint32_t)FP_HW_COHERENCE)
// Lazy coherence: the NPU run flush (D-cache clean + invalidate of every line) is only needed when
// CPU code touched tensor data since the last one. g_fp_cpu_dirty is set after every interpreter
// op not run entirely on the NPU (and by CPU code writing data the NPU reads); an NPU command asked
// to flush only flushes while it is set. Within the encoder layers no CPU kernel runs.
#ifndef FP_LAZY_FLUSH
#define FP_LAZY_FLUSH 1
#endif
extern bool g_fp_cpu_dirty;
extern bool g_fp_op_npu;               // the current op ran entirely on the NPU
static inline bool fp_flush_now(bool want) {
  if (!FP_LAZY_FLUSH) return want;
  const bool f = want && g_fp_cpu_dirty;
  if (f) g_fp_cpu_dirty = false;
  return f;
}

// development-only time accounting (APP_DEFINES += -DFP_OP_PROFILE)
#ifdef FP_OP_PROFILE
#include "perf.h"
extern uint64_t g_fp_acct[8];
#define FP_ACCT_BEGIN() uint64_t fp_acct_t0 = perf_get_mcycle64()
#define FP_ACCT_END(i) (g_fp_acct[i] += perf_get_mcycle64() - fp_acct_t0)
#else
#define FP_ACCT_BEGIN() do {} while (0)
#define FP_ACCT_END(i) do {} while (0)
#endif
enum { FP_ACCT_FC = 0, FP_ACCT_BMM = 1, FP_ACCT_BMM_T = 2, FP_ACCT_EW = 3, FP_ACCT_MEAN_HW = 4, FP_ACCT_SM = 5, FP_ACCT_DMA = 6 };

#define FP_NPU_MAX_T 128
#define FP_NPU_MAX_K 2048
#define FP_NPU_MAX_N 2048

static inline void fp_cache_clean(const void* p, uint32_t bytes) {
  if (FP_HW_COHERENCE) return;
  uintptr_t a = (uintptr_t)p & ~(uintptr_t)31, end = (uintptr_t)p + bytes;
  for (; a < end; a += 32) cbo_clean((const void*)a);
}
static inline void fp_cache_invalidate(const void* p, uint32_t bytes) {
  if (FP_HW_COHERENCE) return;
  uintptr_t a = (uintptr_t)p & ~(uintptr_t)31, end = (uintptr_t)p + bytes;
  for (; a < end; a += 32) cbo_invalidate((const void*)a);
}

// Returns false (and does nothing) when the shape is outside what the NPU supports.
// w_written: W was produced by the CPU (activation) and may be dirty in the D-cache.
// mode bits (run command rs1): FP_GEMM_CMODE = A stored transposed as [K][T] (lane t gets
// A[k][t]; T % 4 == 0, word aligned), FP_GEMM_TMODE = out[n][t] at out + n*ostride + t.
// lda / ldw: byte distance between A rows (T rows of K, or K rows of T in column mode) and
// W rows; 0 = contiguous. Strided operands need word alignment and row lengths % 4 == 0.
#define FP_GEMM_CMODE 2u
#define FP_GEMM_TMODE 4u
#ifndef FP_GEMM_V13
#define FP_GEMM_V13 1   // bitstream v13+: 128 lanes, row strides (funct7 = 8)
#endif
#ifndef FP_GEMM_V14
#define FP_GEMM_V14 1   // bitstream v14+: output post table (funct7 = 9)
#endif
#if FP_GEMM_V13
#define FP_GEMM_MODE_MAX_T 128
#else
#define FP_GEMM_MODE_MAX_T 64
#endif
static inline bool fp_npu_gemm_check(const int8_t* A, int T, int K, const int8_t* W, int N,
                                     const int8_t* out, int ostride, int32_t a_off, int32_t w_off,
                                     uint32_t mode, uint32_t& lda, uint32_t& ldw) {
  if (T < 1 || T > FP_NPU_MAX_T || K < 1 || K > FP_NPU_MAX_K || N < 1 || N > FP_NPU_MAX_N) return false;
  if (a_off < -256 || a_off > 255 || w_off < -256 || w_off > 255) return false;
  if (mode & FP_GEMM_CMODE) {
    if (T > FP_GEMM_MODE_MAX_T || (T & 3) != 0 || ((uintptr_t)A & 3) != 0) return false;
  }
  const uint32_t arow = (mode & FP_GEMM_CMODE) ? (uint32_t)T : (uint32_t)K;
  if (lda == arow) lda = 0;
  if (ldw == (uint32_t)K) ldw = 0;
  if (lda != 0 && (!FP_GEMM_V13 || lda < arow || (lda & 3) != 0 || (arow & 3) != 0 || ((uintptr_t)A & 3) != 0))
    return false;
  if (ldw != 0 && (!FP_GEMM_V13 || ldw < (uint32_t)K || (ldw & 3) != 0 || (K & 3) != 0 || ((uintptr_t)W & 3) != 0))
    return false;
  if (mode & FP_GEMM_TMODE) {
    if (T > FP_GEMM_MODE_MAX_T || ostride < T || (ostride & 3) != 0 || ((uintptr_t)out & 3) != 0) return false;
  } else if (ostride < N) {
    return false;
  }
  return true;
}

#ifndef FP_GEMM_V23
#define FP_GEMM_V23 1   // bitstream v23+: run command rs1 bit 3 keeps the lanes' A
#endif
#define FP_GEMM_KEEPA 8u
#define FP_GEMM_NOWRITE 16u   // bitstream v25+: no output writes (results only forwarded into the lanes; N <= 64)
#ifndef FP_GEMM_V24
#define FP_GEMM_V24 1   // bitstream v24+: forwarding into the lanes (funct7 = 10 / 11)
#endif
// bitstream v43+: fold (run rs1 bit 5): T <= 64, K <= 1024, plain row-mode A loaded from memory.
// Lanes 64 + t hold a copy of A row t and compute three more output columns per W pass, so the
// run is bound by the W stream (4 bytes / cycle) instead of the 3 MACs per lane and cycle.
#define FP_GEMM_FOLD 32u
#ifndef FP_GEMM_V43
#define FP_GEMM_V43 1
#endif
// bitstream v47+: column sums. CSUM keeps the sum over the rows t < T of every output column
// (N <= 512); CSRC is a run without A / W: out[n] = requant(bias[n] + a_off * kept sum[n])
// (T = 1, K = 1, w_off = 0). The PV of a dead-QK layer with uniform P is such a column sum.
#define FP_GEMM_CSUM 64u
#define FP_GEMM_CSRC 128u
#ifndef FP_GEMM_V47
#define FP_GEMM_V47 1
#endif
// bitstream v49+: bias prefetch (funct7 = 16: bias of the next GEMM, read once the running GEMM has
// read its W) and LayerNorm descriptor prefetch (funct3 = 7, funct7 = 4). The order of the GEMMs
// with a bias is the one of the previous inference (a different order only means a miss).
// bitstream v50+: split runs (run command rs1 bit 8; T <= 64, K = 2048, w_off = 0, the A loaded
// from memory): lane t holds the first half of row t and lane 64 + t the second half, so a pass
// over a triple of W rows takes 1024 cycles instead of 2048 (older bitstreams ignore the bit and
// do a normal run)
#define FP_GEMM_SPLIT 256u
#ifndef FP_GEMM_V50
#define FP_GEMM_V50 1
#endif
#ifndef FP_GEMM_V49
#define FP_GEMM_V49 1
#endif
// bitstream v58+: funct7 = 10 rs1[12] skips the memory writes of output blocks that went entirely
// into the lanes (older bitstreams ignore the bit and write everything). Off in FP_CHECK builds:
// the checker reads every output from memory.
#ifndef FP_GEMM_V58
#ifdef FP_CHECK
#define FP_GEMM_V58 0
#else
#define FP_GEMM_V58 1
#endif
#endif
constexpr int kFpBiasSeq = 256;
extern int g_fp_gi;                               // GEMMs with a bias run in this inference
extern const int32_t* g_fp_gb[kFpBiasSeq];        // their biases (previous inference beyond g_fp_gi)
extern uint16_t g_fp_gn[kFpBiasSeq];
// the A the lanes hold (updated by every NPU GEMM); KEEPA is only honoured when it matches.
// fwd_*: the previous GEMM also wrote its output columns n < fwd_lim into the lanes at byte
// fwd_base + n (output rows of fwd_lim columns at fwd_out, row length fwd_n).
struct FpLanesA {
  const int8_t* A; int T, K; uint32_t lda, mode;
  const int8_t* fwd_out; int fwd_n; uint32_t fwd_lim, fwd_base;
};
extern FpLanesA g_fp_lanes_a;
// attention probabilities kept in the lanes by the streamed softmax (head h at lane byte
// lb0 + h * kp, rows padded with the zero point): valid until a GEMM loads an A
struct FpLanesP { bool valid; const int8_t* P; int heads; uint32_t lb0, kp; };
extern FpLanesP g_fp_lanes_p;
// the output of the last forwarding GEMM (rows of rowlen at out, columns < lim at lane byte base):
// valid until a GEMM loads an A or a LayerNorm writes the lanes
struct FpLanesK { bool valid; const int8_t* out; int T; uint32_t base, lim, rowlen; };
extern FpLanesK g_fp_lanes_k;
// Lane forwarding between two GEMMs: produce = write output columns n < lim into the lanes at
// byte base + n; consume = the lanes hold columns k < lim of this A (rows of K, contiguous) at
// byte base + k: only the columns >= lim are loaded, reading lane byte (k + base) mod 2048.
// nowr (producer): only the consumer reads the forwarded columns, which it takes from the lanes
struct FpLaneFwd { bool produce; uint32_t lim, base; bool nowr; };

static inline bool fp_npu_gemm(const int8_t* A, int T, int K, const int8_t* W, int N,
                               const int32_t* bias, int8_t* out, int ostride,
                               int32_t a_off, int32_t w_off, int32_t mult, int shift,
                               int32_t out_off, int32_t act_min, int32_t act_max,
                               bool w_written, uint32_t mode = 0, uint32_t lda = 0, uint32_t ldw = 0,
                               const void* post = nullptr, bool flush = true, const FpLaneFwd* lf = nullptr,
                               uint32_t rot_keep = 0) {
  if (!fp_npu_gemm_check(A, T, K, W, N, out, ostride, a_off, w_off, mode, lda, ldw)) return false;
  // lane forwarding (only for plain row-mode GEMMs; falls back to a normal run when the lanes do
  // not hold what the consumer expects)
  uint32_t f_lim = 0, f_base = 0, f_rot = 0, f_kl = 0, f_nowr = 0;
  const int8_t* A_load = A;
  uint32_t lda_load = lda;
  if (FP_GEMM_V24 && lf != nullptr && (mode & (FP_GEMM_CMODE | FP_GEMM_TMODE)) == 0 && lda == 0) {
    if (lf->produce) {
      // the forwarded columns must not overwrite this GEMM's own A (bytes 0 .. K - 1)
      if (lf->base >= (uint32_t)K && lf->base + lf->lim <= 2048u && (lf->base & 3) == 0 && lf->lim <= (uint32_t)N) {
        f_lim = lf->lim; f_base = lf->base; f_nowr = (FP_GEMM_V58 && lf->nowr) ? 4096u : 0u;
      }
    } else if (g_fp_lanes_a.fwd_out == A && g_fp_lanes_a.fwd_n == K && g_fp_lanes_a.T == T &&
               g_fp_lanes_a.fwd_lim == lf->lim && g_fp_lanes_a.fwd_base == lf->base &&
               (lf->base & 3) == 0 && lf->lim <= (uint32_t)K) {
      f_rot = lf->base;
      if (lf->lim == (uint32_t)K) {
        mode |= FP_GEMM_KEEPA;               // everything is in the lanes already
      } else {
        A_load = A + lf->lim; lda_load = (uint32_t)K; f_kl = (uint32_t)K - lf->lim;
        if ((lf->lim & 3) != 0 || (K & 3) != 0 || ((uintptr_t)A & 3) != 0) { f_rot = 0; f_kl = 0; A_load = A; lda_load = 0; }
      }
    }
  }
  // rot_keep: the caller guarantees the lanes hold A at lane byte rot_keep + k (no load)
  if (rot_keep != 0) { mode |= FP_GEMM_KEEPA; f_rot = rot_keep; }
  // fold the few-row runs whose A is in memory: no keep / forwarding (the A is reloaded, small);
  // not when the lanes hold the only copy of A (rotated keep, consumed forward)
  if (FP_GEMM_V43 && T <= 64 && K <= 1024 && (mode & (FP_GEMM_CMODE | FP_GEMM_TMODE | FP_GEMM_CSUM | FP_GEMM_CSRC)) == 0 &&
      f_rot == 0 && f_kl == 0) {
    mode = (mode & ~(FP_GEMM_KEEPA | FP_GEMM_NOWRITE)) | FP_GEMM_FOLD;
    f_lim = 0; f_base = 0; f_nowr = 0; A_load = A; lda_load = lda;
  }
  // split the few-row K = 2048 runs whose A is in memory (as above: no keep / forwarding)
  if (FP_GEMM_V50 && T <= 64 && K == 2048 && w_off == 0 && lda == 0 && ldw == 0 &&
      (mode & (FP_GEMM_CMODE | FP_GEMM_TMODE | FP_GEMM_CSUM | FP_GEMM_CSRC | FP_GEMM_FOLD)) == 0 &&
      f_rot == 0 && f_kl == 0) {
    mode = (mode & ~(FP_GEMM_KEEPA | FP_GEMM_NOWRITE)) | FP_GEMM_SPLIT;
    f_lim = 0; f_base = 0; f_nowr = 0; A_load = A; lda_load = lda;
  }
  // post: 4 x 256-byte class tables followed by one class byte per output column (word aligned)
  if (post != nullptr && (!FP_GEMM_V14 || ((uintptr_t)post & 3) != 0)) return false;
  if (!(mode & FP_GEMM_KEEPA)) { g_fp_lanes_p.valid = false; g_fp_lanes_k.valid = false; }   // an A load overwrites the lanes
  {
    const uint32_t am = mode & FP_GEMM_CMODE;
    if ((mode & FP_GEMM_KEEPA) && f_rot == 0 &&
        (!FP_GEMM_V23 || g_fp_lanes_a.A != A || g_fp_lanes_a.T != T ||
         g_fp_lanes_a.K != K || g_fp_lanes_a.lda != lda || g_fp_lanes_a.mode != am))
      // (a forwarding run writes only lane bytes >= its K: its A stays usable)
      mode &= ~FP_GEMM_KEEPA;
    // after a rotated (consumer) run the lanes hold A rotated: no plain keep of it later
    // (a CSRC run loads nothing: the lanes keep what they hold)
    if (!(mode & FP_GEMM_CSRC)) {
      // (after a split run the lanes hold the halves of A: no plain keep either)
      g_fp_lanes_a.A = (f_rot || (mode & FP_GEMM_SPLIT)) ? nullptr : A; g_fp_lanes_a.T = T; g_fp_lanes_a.K = K; g_fp_lanes_a.lda = lda;
      g_fp_lanes_a.mode = am;
      g_fp_lanes_a.fwd_out = f_lim ? out : nullptr; g_fp_lanes_a.fwd_n = ostride;
      g_fp_lanes_a.fwd_lim = f_lim; g_fp_lanes_a.fwd_base = f_base;
    }
    if (f_lim && ostride != N) { g_fp_lanes_a.fwd_out = nullptr; }
    if (f_lim) { g_fp_lanes_k.valid = true; g_fp_lanes_k.out = out; g_fp_lanes_k.T = T; g_fp_lanes_k.base = f_base;
                 g_fp_lanes_k.lim = f_lim; g_fp_lanes_k.rowlen = (uint32_t)ostride; }
  }
  const uint32_t arow = (mode & FP_GEMM_CMODE) ? (uint32_t)T : (uint32_t)K;
  const uint32_t arows = (mode & FP_GEMM_CMODE) ? (uint32_t)K : (uint32_t)T;
  const uint32_t out_span = (mode & FP_GEMM_TMODE) ? (uint32_t)(N - 1) * (uint32_t)ostride + (uint32_t)T
                                                   : (uint32_t)(T - 1) * (uint32_t)ostride + (uint32_t)N;
  // the NPU reads DDR directly: write back what the CPU produced, and make sure no dirty
  // line of the output area can later overwrite the NPU results
  if (!(mode & FP_GEMM_KEEPA)) fp_cache_clean(A, lda ? (arows - 1) * lda + arow : (uint32_t)T * (uint32_t)K);
  if (w_written) fp_cache_clean(W, ldw ? (uint32_t)(N - 1) * ldw + (uint32_t)K : (uint32_t)N * (uint32_t)K);
  fp_cache_clean(out, out_span);
  cfu_op3_hw(0, (uintptr_t)A_load, (uintptr_t)W);
  cfu_op3_hw(1, (uintptr_t)bias, (uintptr_t)out);
  // (bitstream v50+: the engine has no multipliers for its byte counts: N * K and T * (kload ? kload : K)
  // go in the upper bits; older bitstreams ignore them)
  cfu_op3_hw(2, (uint32_t)T | (((uint32_t)N * (uint32_t)K) << 8),
             (uint32_t)K | (((uint32_t)T * (uint32_t)(f_kl ? f_kl : (uint32_t)K)) << 12));
  cfu_op3_hw(3, N, ostride);
  cfu_op3_hw(4, (uint32_t)a_off, (uint32_t)w_off);
  cfu_op3_hw(5, (uint32_t)mult, (uint32_t)shift);
  cfu_op3_hw(6, (uint32_t)out_off, ((uint32_t)(act_max & 0xFFFF) << 16) | (uint32_t)(act_min & 0xFFFF));
#if FP_GEMM_V13
  cfu_op3_hw(8, lda_load, ldw);
#endif
#if FP_GEMM_V24
  cfu_op3_hw(10, f_lim | (f_lim ? f_nowr : 0u), f_base);
  cfu_op3_hw(11, f_rot, f_kl);
#endif
#if FP_GEMM_V14
  if (post != nullptr) fp_cache_clean(post, 1024u + (uint32_t)N);
  cfu_op3_hw(9, (uintptr_t)post, post != nullptr ? 1u : 0u);
#endif
#if FP_GEMM_V49
  {   // the bias of the next GEMM with a bias (prefetched by this run once its W is read)
    const int gi = g_fp_gi;
    const int nx = bias != nullptr ? gi + 1 : gi;
    if (nx < kFpBiasSeq && g_fp_gb[nx] != nullptr) cfu_op3_hw(16, (uintptr_t)g_fp_gb[nx], (uint32_t)g_fp_gn[nx]);
    else cfu_op3_hw(16, 0u, 0u);
    if (bias != nullptr) { if (gi < kFpBiasSeq) { g_fp_gb[gi] = bias; g_fp_gn[gi] = (uint16_t)N; } g_fp_gi = gi + 1; }
  }
#endif
  // flush = false only when nothing the NPU reads was written by the CPU since the last flush
#ifdef FP_RUN_ACCT
  { uint64_t t0 = perf_get_mcycle64();
    cfu_op3_hw(7, 1u | mode, fp_flush_now(flush) ? FP_NPU_FLUSH : 0u);
    g_fp_acct[FP_ACCT_BMM_T] += perf_get_mcycle64() - t0; g_fp_acct[FP_ACCT_MEAN_HW] += 1; }
#else
  cfu_op3_hw(7, 1u | mode, fp_flush_now(flush) ? FP_NPU_FLUSH : 0u);
#endif
  FP_CANARY("GEMM", (uintptr_t)out, (uintptr_t)A);
  // the CPU must read the results from DDR
  fp_cache_invalidate(out, out_span);
  return true;
}

#ifndef FP_SMG_KEEP_POST
#define FP_SMG_KEEP_POST 1   // bitstream v28+: funct7 = 9 rs2[2] keeps the loaded post table
#endif
#ifndef FP_SMG
#define FP_SMG 1   // bitstream v24+: GEMM output streamed into the softmax engine
#endif
// out rows m (M of them, depth T) = softmax over n of post[cls[n]][rq(sum_k (A[n][k] + a_off)(W[m][k] + w_off))]:
// lanes = A rows (T <= 128, row stride lda), streamed W rows (M, stride ldw), post block = 4 x 256
// tables + one class byte per lane (128), tab = softmax tables (E, R; 2 KB), out word aligned.
static inline bool fp_npu_smg(const int8_t* A, int T, int K, uint32_t lda, const int8_t* W, int M, uint32_t ldw,
                              int32_t a_off, int32_t w_off, int32_t mult, int shift, int32_t out_off,
                              int32_t act_min, int32_t act_max, const void* post, const int32_t* tab,
                              int8_t* out, bool flush, bool keep_tab = false, int lane_word = -1, int pad = 0,
                              int keep_rot = -1, bool nowrite = false) {
  if (!FP_SMG || T < 1 || T > 128 || K < 1 || K > FP_NPU_MAX_K || M < 1 || M > 4095 || post == nullptr ||
      ((uintptr_t)post & 3) != 0 || ((uintptr_t)out & 3) != 0 || ((uintptr_t)tab & 3) != 0)
    return false;
  if (lda == (uint32_t)K) lda = 0;
  if (ldw == (uint32_t)K) ldw = 0;
  if (lda != 0 && (lda < (uint32_t)K || (lda & 3) != 0 || (K & 3) != 0 || ((uintptr_t)A & 3) != 0)) return false;
  if (ldw != 0 && (ldw < (uint32_t)K || (ldw & 3) != 0 || (K & 3) != 0 || ((uintptr_t)W & 3) != 0)) return false;
  if (a_off < -256 || a_off > 255 || w_off < -256 || w_off > 255) return false;
  g_fp_lanes_a.A = nullptr; g_fp_lanes_a.fwd_out = nullptr;   // the lanes get this A
  cfu_op3_hw(0, (uintptr_t)A, (uintptr_t)W);
  cfu_op3_hw(1, 0u, 0u);
  cfu_op3_hw(2, (uint32_t)T | (((uint32_t)M * (uint32_t)K) << 8), (uint32_t)K | (((uint32_t)T * (uint32_t)K) << 12));
  cfu_op3_hw(3, M, M);
  cfu_op3_hw(4, (uint32_t)a_off, (uint32_t)w_off);
  cfu_op3_hw(5, (uint32_t)mult, (uint32_t)shift);
  cfu_op3_hw(6, (uint32_t)out_off, ((uint32_t)(act_max & 0xFFFF) << 16) | (uint32_t)(act_min & 0xFFFF));
  cfu_op3_hw(8, lda, ldw);
  // post table on, class per lane; keep_tab (later heads): the same post block is still loaded
  cfu_op3_hw(9, (uintptr_t)post, (keep_tab && FP_SMG_KEEP_POST) ? 7u : 3u);
  cfu_op3_hw(10, 0u, 0u);
  cfu_op3_hw(11, keep_rot >= 0 ? (uint32_t)keep_rot : 0u, 0u);   // keep_rot: A already in the lanes there
  cfu_raw_op_hw(6, 0, 0u, (uintptr_t)out);
  cfu_raw_op_hw(6, 1, (uintptr_t)tab, 0u);
  cfu_raw_op_hw(6, 2, (uint32_t)M, (uint32_t)T);
  // lane_word >= 0: the output rows also go to lanes 0 .. M - 1 from that lane word on
  if (lane_word >= 0) cfu_raw_op_hw(6, 3, (uint32_t)lane_word, (uint32_t)(pad & 0xFF));
  // nowrite (with lane_word): the probabilities only go to the lanes (bitstream v30+)
  cfu_raw_op_hw(6, 7, (keep_tab ? 3u : 1u) | (lane_word >= 0 ? 4u : 0u) | (keep_rot >= 0 ? 8u : 0u) |
                          ((nowrite && lane_word >= 0) ? 16u : 0u),
                fp_flush_now(flush) ? FP_NPU_FLUSH : 0u);
  cfu_op3_hw(9, 0u, 0u);                       // post table off again (plain GEMMs)
  return true;
}

#ifdef __cplusplus
namespace tflite { struct FullyConnectedParams; }
// Kernel entry points (project/fp_kernels.cc). They return false when the NPU cannot run the
// shape; the caller then uses the reference loop.
bool fp_fc_int8(const tflite::FullyConnectedParams& params, int batches, int output_depth,
                int accum_depth, const int8_t* input, const int8_t* filter, const int32_t* bias,
                int8_t* output);
// set by the graph plan before an FC whose input the lanes already hold (consumed by fp_fc_int8)
extern bool g_fp_fc_keep;
extern int g_fp_fc_rows;
extern const uint8_t* g_fp_fc_post;   // post table block of the next FC (graph plan) or nullptr
// set by the graph plan before an FC that forwards its output into the lanes / reads it from there
extern const FpLaneFwd* g_fp_fc_lf;
// an FC prepared by the graph plan, run with the lanes' A kept
struct FpFcJob {
  const int8_t* A; int T, K; const int8_t* W; int N; const int32_t* bias; int8_t* out;
  int32_t a_off, w_off, mult; int shift; int32_t ooff, amin, amax;
  uint32_t mode; int ostride;          // FP_GEMM_TMODE: out[n][t] at out + n * ostride + t
};
bool fp_fc_job_run(const FpFcJob& j);
bool fp_bmm_int8(const tflite::FullyConnectedParams& params, int lhs_rows, int rhs_cols,
                 int accum_depth, const int8_t* lhs, const int8_t* rhs, int8_t* output);
// lhs [batches][M][K] x rhs [batches][K][N] (rhs NOT transposed), same batch dims; returns false
// when the shape is not supported (the caller then transposes rhs and uses the generic path).
bool fp_bmm_int8_kn(const tflite::FullyConnectedParams& params, int batches, int M, int K, int N,
                    const int8_t* lhs, const int8_t* rhs, int8_t* output);
// Strided view of a [batches][rows][cols] int8 operand: element (b, r, c) at
// base + b * bstride + r * rstride + c.
struct FpView {
  int8_t* base;
  int32_t bstride;
  int32_t rstride;
};
// attention scores streamed into the softmax (graph plan): softmax state (SoftmaxParams + tables)
// and the output, one head every hstride bytes (rows of N)
struct FpSmgJob {
  const int32_t* tab; int8_t* out; int32_t hstride; const void* sm_state;
  bool lanes; uint32_t lb0, kp; int pad;    // also keep the rows in the lanes (head h at lb0 + h * kp)
};
// PV with the probabilities in the lanes: out = P (lanes, K padded to kp) x V^T rows (vt, head
// stride vt_b, row stride kp); P / hstride: the probabilities in memory (fallback, checks)
struct FpPvJob {
  const int8_t* P; int32_t hstride; const int8_t* vt; int32_t vt_b; uint32_t lb0, kp;
  // the output columns of head h also go to lane byte fwd_base0 + h * N (the A of the next FC,
  // rows of fwd_n at fwd_out); fwd_out == nullptr: no forwarding
  const int8_t* fwd_out; int fwd_n; uint32_t fwd_base0;
  // dead QK (decided per inference): the probabilities are one constant row for every query and
  // head (the score -> softmax input table is constant), so P comes from dqk_P (M rows of kp, the
  // same for all heads) and the V projection (dqk_vjob, normally run after the skipped Q FC) runs here
  bool dqk_on; const int8_t* dqk_P; const struct FpFcJob* dqk_vjob;
  // dead QK, bitstream v43+: every output row is the same, so only row 0 is computed (fold); the
  // O projection runs on that row and its LayerNorm adds it to every row (b broadcast)
  bool dqk_row1;
  bool dqk_flat;   // P is uniform (a constant softmax input row): the PV is a column sum of V
  // its constant bias block (value dqk_cbv, made when the plan is built) or nullptr
  const int32_t* dqk_cbias; int32_t dqk_cbv;
};
bool fp_bmm_pv(const tflite::FullyConnectedParams& p, int batches, int M, int K, int N, const FpView& out,
               const FpPvJob& j);
// QK^T (adj_y) per head as GEMM (lanes = rhs rows) streamed into the softmax; false = not done
bool fp_bmm_smg(const tflite::FullyConnectedParams& p, int batches, int M, int K, int N, const FpView& lhs,
                const FpView& rhs, const void* post, const FpSmgJob& j);
// fallback: softmax per head of scores already in view s
void fp_bmm_smg_softmax(int batches, int M, int N, const FpView& s, const FpSmgJob& j);

// out[b][m][n] = sum_k lhs[b][m][k] * (adj_y ? rhs[b][n][k] : rhs[b][k][n]) with the operands and
// the output given as views (head-split activations without transposes). false = unsupported.
bool fp_bmm_view_ok(int batches, int M, int K, int N, bool adj_y, const FpView& lhs, const FpView& rhs,
                    const FpView& out);
bool fp_bmm_view(const tflite::FullyConnectedParams& params, int batches, int M, int K, int N,
                 bool adj_y, const FpView& lhs, const FpView& rhs, const FpView& out,
                 const void* post = nullptr);
#endif

#endif  // FP_NPU_H_
