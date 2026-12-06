// Final Project: fast, bit-exact int8 kernels for the CPU-side BERT ops (see fp_ops.h).
// The math reproduces the TFLM reference code exactly (gemmlowp double rounding); speed
// comes from table lookups (per-input rescaling, scalar / small broadcast operands, softmax
// exponentials) and simple loops instead of the generic N-d broadcast helpers.
#include "fp_ops.h"

#include <string.h>

#include "tensorflow/lite/kernels/internal/common.h"
#include "tensorflow/lite/kernels/internal/cppmath.h"
#include "tensorflow/lite/kernels/internal/max.h"
#include "tensorflow/lite/kernels/internal/min.h"
#include "tensorflow/lite/kernels/internal/types.h"
#include "fp_npu.h"
#include "fp_check.h"
#include "tensorflow/lite/kernels/internal/reference/softmax.h"

#ifndef FP_DMA_NPU
#define FP_DMA_NPU 0  // block copies on the NPU DMA engine (funct3 = 5; removed in bitstream v34)
#endif
#ifndef FP_EW_GEN
#define FP_EW_GEN 1   // the elementwise engine generates its input tables (bitstream v9+)
#endif
#ifndef FP_MEAN_NPU
#define FP_MEAN_NPU 0  // MEAN row sums on the elementwise engine (removed in bitstream v20; MEANs are fused)
#endif
#ifndef FP_SM_NPU
#define FP_SM_NPU 1   // softmax on the NPU softmax engine (funct3 = 6)
#endif
#ifndef FP_EW_NPU
#define FP_EW_NPU 0   // elementwise engine (funct3 = 4): removed in bitstream v20 (ops fused or tiny)
#endif

namespace {

// ---------------------------------------------------------------- fixed-point helpers
// gemmlowp::SaturatingRoundingDoublingHighMul; b >= 0 here, so the saturating case
// (a == b == INT32_MIN) cannot occur.
// The nudge + truncating division by 2^31 of gemmlowp is, for both signs, exactly
// floor((a * b + 2^30) / 2^31).
inline int32_t srdhm(int32_t a, int32_t b) {
  const int64_t ab = (int64_t)a * (int64_t)b;
  return (int32_t)((ab + (1ll << 30)) >> 31);
}

// gemmlowp::RoundingDivideByPOT, 0 <= e <= 31: round half away from zero.
// x = q * 2^e + rem (floor); result = q + ((rem + 2^(e-1) - (x < 0)) >> e), done unsigned
// so that e = 31 cannot overflow (checked against gemmlowp on 20M random values).
struct Pot {
  int e;
  int32_t mask, half;
};
inline Pot make_pot(int e) {
  Pot p;
  p.e = e;
  p.mask = (int32_t)((1ll << e) - 1);
  p.half = e > 0 ? (int32_t)(1u << (e - 1)) : 0;
  return p;
}
inline int32_t rdbpot(int32_t x, const Pot& p) {
  if (p.e == 0) return x;
  const int32_t neg = (int32_t)((uint32_t)x >> 31);
  return (x >> p.e) + (int32_t)(((uint32_t)(x & p.mask) + (uint32_t)p.half - (uint32_t)neg) >> p.e);
}
inline int32_t rdbpot(int32_t x, int e) { return rdbpot(x, make_pot(e)); }

// MultiplyByQuantizedMultiplierSmallerThanOneExp (shift <= 0)
inline int32_t mbqm_small(int32_t x, int32_t m, int shift) { return rdbpot(srdhm(x, m), -shift); }

// ---------------------------------------------------------------- binary ops
struct BinCtx {
  int kind;
  int32_t lut1[256], lut2[256];  // per-input rescaled values (ADD/SUB/SQDIFF), index = byte
  int32_t off1, off2;            // MUL input offsets
  int32_t om, ooff, amin, amax;
  int ols, ors;                  // output left / right shift
  // table parameters: L_X[x] = RDBPOT(SRDHM((x + toff_X) << tls, tm_X), trs_X)
  int tls, trs1, trs2;
  int32_t toff1, toff2, tm1, tm2;
  bool luts_ready;
};
void build_luts(BinCtx& c) {
  if (c.luts_ready) return;
  for (int v = -128; v < 128; ++v) {
    c.lut1[(uint8_t)v] = rdbpot(srdhm((int32_t)((uint32_t)(c.toff1 + v) << c.tls), c.tm1), c.trs1);
    c.lut2[(uint8_t)v] = rdbpot(srdhm((int32_t)((uint32_t)(c.toff2 + v) << c.tls), c.tm2), c.trs2);
  }
  c.luts_ready = true;
}

inline int32_t clamp8(int32_t v, int32_t lo, int32_t hi) { return v < lo ? lo : (v > hi ? hi : v); }

template <int K>
inline int8_t bin_elem(const BinCtx& c, int8_t x, int8_t y) {
  const Pot pot = make_pot(c.ors);
  int32_t raw;
  if (K == FP_BIN_ADD) {
    raw = c.lut1[(uint8_t)x] + c.lut2[(uint8_t)y];
  } else if (K == FP_BIN_SUB) {
    raw = c.lut1[(uint8_t)x] - c.lut2[(uint8_t)y];
  } else if (K == FP_BIN_SQDIFF) {
    const int32_t d = c.lut1[(uint8_t)x] - c.lut2[(uint8_t)y];
    raw = d * d;
  } else {
    raw = (c.off1 + x) * (c.off2 + y);
  }
  const int32_t v = rdbpot(srdhm((int32_t)((uint32_t)raw << c.ols), c.om), pot) + c.ooff;
  return (int8_t)clamp8(v, c.amin, c.amax);
}

// inner loop with all parameters in registers
template <int K>
void bin_loop(const BinCtx& cc, const int8_t* a, int sa, const int8_t* b, int sb, int8_t* o, int n) {
  const int32_t* __restrict l1 = cc.lut1;
  const int32_t* __restrict l2 = cc.lut2;
  const int32_t off1 = cc.off1, off2 = cc.off2, om = cc.om, ooff = cc.ooff, amin = cc.amin, amax = cc.amax;
  const int ols = cc.ols;
  const Pot pot = make_pot(cc.ors);
  for (int i = 0; i < n; ++i) {
    const int8_t x = a[i * sa], y = b[i * sb];
    int32_t raw;
    if (K == FP_BIN_ADD) raw = l1[(uint8_t)x] + l2[(uint8_t)y];
    else if (K == FP_BIN_SUB) raw = l1[(uint8_t)x] - l2[(uint8_t)y];
    else if (K == FP_BIN_SQDIFF) { const int32_t d = l1[(uint8_t)x] - l2[(uint8_t)y]; raw = d * d; }
    else raw = (off1 + x) * (off2 + y);
    int32_t v = rdbpot(srdhm((int32_t)((uint32_t)raw << ols), om), pot) + ooff;
    v = v < amin ? amin : (v > amax ? amax : v);
    o[i] = (int8_t)v;
  }
}

inline int8_t bin_elem_any(const BinCtx& c, int8_t x, int8_t y) {
  switch (c.kind) {
    case FP_BIN_ADD: return bin_elem<FP_BIN_ADD>(c, x, y);
    case FP_BIN_SUB: return bin_elem<FP_BIN_SUB>(c, x, y);
    case FP_BIN_SQDIFF: return bin_elem<FP_BIN_SQDIFF>(c, x, y);
    default: return bin_elem<FP_BIN_MUL>(c, x, y);
  }
}

// one element without the input tables (tiny tensors: cheaper than building 512 table entries)
inline int8_t bin_elem_direct(const BinCtx& c, int8_t x, int8_t y) {
  int32_t raw;
  if (c.kind == FP_BIN_MUL) {
    raw = (c.off1 + x) * (c.off2 + y);
  } else {
    const int32_t a = rdbpot(srdhm((int32_t)((uint32_t)(c.toff1 + x) << c.tls), c.tm1), c.trs1);
    const int32_t b = rdbpot(srdhm((int32_t)((uint32_t)(c.toff2 + y) << c.tls), c.tm2), c.trs2);
    if (c.kind == FP_BIN_ADD) raw = a + b;
    else if (c.kind == FP_BIN_SUB) raw = a - b;
    else { const int32_t d = a - b; raw = d * d; }
  }
  const int32_t v = rdbpot(srdhm((int32_t)((uint32_t)raw << c.ols), c.om), c.ors) + c.ooff;
  return (int8_t)clamp8(v, c.amin, c.amax);
}

// out[i] = f(a[i * sa], b[i * sb]) for n elements
template <int K>
void bin_run(const BinCtx& c, const int8_t* a, int sa, const int8_t* b, int sb, int8_t* o, int n) {
  if (sa == 1 && sb == 1) bin_loop<K>(c, a, 1, b, 1, o, n);
  else bin_loop<K>(c, a, sa, b, sb, o, n);
}

void bin_run_any(const BinCtx& c, const int8_t* a, int sa, const int8_t* b, int sb, int8_t* o, int n) {
  switch (c.kind) {
    case FP_BIN_ADD: bin_run<FP_BIN_ADD>(c, a, sa, b, sb, o, n); break;
    case FP_BIN_SUB: bin_run<FP_BIN_SUB>(c, a, sa, b, sb, o, n); break;
    case FP_BIN_SQDIFF: bin_run<FP_BIN_SQDIFF>(c, a, sa, b, sb, o, n); break;
    default: bin_run<FP_BIN_MUL>(c, a, sa, b, sb, o, n); break;
  }
}

// result tables for the distinct values of a small operand: tab[slot][big_value]
const int kMaxSlots = 128;
int8_t g_tab[kMaxSlots][256];
int16_t g_slot_of[256];

BinCtx g_ctx;  // large (2 KB tables): static storage, filled per call (POD, no constructor)

bool extend4(const tflite::RuntimeShape& s, int e[4]) {
  const int n = s.DimensionsCount();
  if (n > 4) return false;
  for (int i = 0; i < 4; ++i) e[i] = 1;
  for (int i = 0; i < n; ++i) e[4 - n + i] = s.Dims(i);
  return true;
}

void strides4(const int e[4], const int o[4], int st[4]) {
  int s = 1;
  for (int i = 3; i >= 0; --i) {
    st[i] = (e[i] == 1 && o[i] != 1) ? 0 : s;
    s *= e[i];
  }
}

// NPU elementwise engine: operand modes
enum { EW_FULL = 0, EW_ROW = 1, EW_COL = 2, EW_SCALAR = 3 };
uint32_t g_ew_lut[512] __attribute__((aligned(32)));   // LA[256], LB[256] for the engine
int32_t g_mean_sum[2048] __attribute__((aligned(32)));  // MEAN row sums from the engine

// mode of one operand for an output viewed as [R][C] (C = last output dim), or -1
int ew_mode(const int e[4], const int o[4], int n, int no) {
  if (n == no) return EW_FULL;
  if (n == 1) return EW_SCALAR;
  if (e[0] == 1 && e[1] == 1 && e[2] == 1 && e[3] == o[3]) return EW_COL;
  if (e[3] == 1 && e[0] == o[0] && e[1] == o[1] && e[2] == o[2]) return EW_ROW;
  return -1;
}

bool ew_try(const BinCtx& c, const int e1[4], const int e2[4], const int eo[4], int n1, int n2, int no,
            const int8_t* in1, const int8_t* in2, int8_t* out) {
#if FP_EW_NPU
  const int C = eo[3], R = eo[0] * eo[1] * eo[2];
  const int m1 = ew_mode(e1, eo, n1, no), m2 = ew_mode(e2, eo, n2, no);
  if (m1 < 0 || m2 < 0) return false;
  if ((R * C) % 4 != 0 || C < 4 || C > 2048 || R > 2048 || no < 1024) return false;
  if (((uintptr_t)out & 3) != 0) return false;
  if (m1 != EW_SCALAR && ((uintptr_t)in1 & 3) != 0) return false;
  if (m2 != EW_SCALAR && ((uintptr_t)in2 & 3) != 0) return false;
#if FP_EW_GEN
  // the engine evaluates the two input tables itself
  cfu_op4_hw(6, (uint32_t)((1u << 31) | ((uint32_t)c.tls << 16) | ((uint32_t)c.trs1 << 8) | (uint32_t)c.trs2),
             (uint32_t)(((uint32_t)(c.toff1 & 0x1FF) << 16) | (uint32_t)(c.toff2 & 0x1FF)));
  cfu_op4_hw(8, (uint32_t)c.tm1, (uint32_t)c.tm2);
#else
  build_luts(const_cast<BinCtx&>(c));
  for (int i = 0; i < 256; ++i) { g_ew_lut[i] = (uint32_t)c.lut1[i]; g_ew_lut[256 + i] = (uint32_t)c.lut2[i]; }
#endif
  const int len1 = m1 == EW_FULL ? no : m1 == EW_ROW ? R : m1 == EW_COL ? C : 1;
  const int len2 = m2 == EW_FULL ? no : m2 == EW_ROW ? R : m2 == EW_COL ? C : 1;
#if !FP_EW_GEN
  fp_cache_clean(g_ew_lut, sizeof(g_ew_lut));
#endif
  fp_cache_clean(in1, len1);
  fp_cache_clean(in2, len2);
  fp_cache_clean(out, no);
  cfu_op4_hw(0, (uintptr_t)in1, (uintptr_t)in2);
  cfu_op4_hw(1, (uintptr_t)out, (uintptr_t)g_ew_lut);
  cfu_op4_hw(2, R, C);
  cfu_op4_hw(3, (uint32_t)(m1 | (m2 << 2) | (c.kind << 8)), (uint32_t)c.om);
  cfu_op4_hw(4, (uint32_t)((c.ols << 8) | c.ors), (uint32_t)c.ooff);
  cfu_op4_hw(5, (uint32_t)c.amin, (uint32_t)c.amax);
  cfu_op4_hw(7, 0, FP_NPU_FLUSH);
  FP_CANARY("EW", (uintptr_t)out, (uintptr_t)in1);
  fp_cache_invalidate(out, no);
  return true;
#else
  (void)c; (void)e1; (void)e2; (void)eo; (void)n1; (void)n2; (void)no; (void)in1; (void)in2; (void)out;
  return false;
#endif
}

}  // namespace

namespace {
// parameter setup shared by the CPU path and the NPU descriptors
bool bin_setup(int kind, const tflite::ArithmeticParams& p, BinCtx& c) {
  c.kind = kind;
  c.ooff = p.output_offset;
  c.amin = p.quantized_activation_min;
  c.amax = p.quantized_activation_max;
  c.om = p.output_multiplier;
  if (kind == FP_BIN_MUL) {
    c.off1 = p.input1_offset;
    c.off2 = p.input2_offset;
    c.ols = p.output_shift > 0 ? p.output_shift : 0;
    c.ors = p.output_shift > 0 ? 0 : -p.output_shift;
    if (c.ors > 31 || c.ols > 31) return false;
  } else {
    if (p.output_shift > 0 || p.input1_shift > 0 || p.input2_shift > 0) return false;
    if (p.output_shift < -31 || p.input1_shift < -31 || p.input2_shift < -31) return false;
    c.ols = 0;
    c.ors = -p.output_shift;
    if (p.left_shift < 0 || p.left_shift > 31) return false;
  }
  if (kind == FP_BIN_MUL) {
    c.tls = 1; c.tm1 = c.tm2 = 1 << 30; c.trs1 = c.trs2 = 0;
    c.toff1 = p.input1_offset; c.toff2 = p.input2_offset;
  } else {
    c.tls = p.left_shift;
    c.tm1 = p.input1_multiplier; c.tm2 = p.input2_multiplier;
    c.trs1 = -p.input1_shift; c.trs2 = -p.input2_shift;
    c.toff1 = p.input1_offset; c.toff2 = p.input2_offset;
  }
  c.luts_ready = false;
  return true;
}
BinCtx g_desc_ctx;
}  // namespace

bool fp_bin_desc(int kind, const tflite::ArithmeticParams& p, FpBinDesc* d) {
  BinCtx& c = g_desc_ctx;
  if (!bin_setup(kind, p, c)) return false;
  build_luts(c);
  for (int i = 0; i < 256; ++i) { d->lut1[i] = c.lut1[i]; d->lut2[i] = c.lut2[i]; }
  d->off1 = c.off1; d->off2 = c.off2; d->om = c.om; d->ooff = c.ooff; d->amin = c.amin; d->amax = c.amax;
  d->ols = c.ols; d->ors = c.ors;
  return true;
}

void fp_ln_run(const int8_t* a, const int8_t* b, int8_t* y, const uint32_t* desc, int R, int C, bool addm,
               bool lanes, int gsh, bool bbc, int pw) {
  bbc = bbc && addm && FP_GEMM_V43;
  lanes = lanes && FP_GEMM_V24 && R <= 128 && (C & 3) == 0 && C <= 2048 && ((uintptr_t)y & 3) == 0;
#ifdef FP_CHECK
  // y may overwrite a source in place: keep copies for the reference
  static int8_t ca[2048 * 128], cb[2048 * 128];
  const bool can_check = R * C <= 2048 * 128;
  if (can_check) {
    if (gsh >= 0)   // gather mode: the rows the engine reads
      for (int r = 0; r < R; ++r) memcpy(ca + r * C, a + ((size_t)desc[FP_LN_DESC_WORDS(C) + r] << gsh), C);
    else memcpy(ca, a, R * C);
    if (addm && bbc) for (int r = 0; r < R; ++r) memcpy(cb + r * C, b, C);
    else if (addm) memcpy(cb, b, R * C);
  }
#endif
  cfu_raw_op_hw(7, 0, (uintptr_t)a, (uintptr_t)y);
  cfu_raw_op_hw(7, 1, (uintptr_t)desc, (uintptr_t)b);
  cfu_raw_op_hw(7, 2, (uint32_t)R, (uint32_t)C);
  cfu_raw_op_hw(7, 3, (addm ? 1u : 0u) | (lanes ? 2u : 0u) | (bbc ? 8u : 0u) | (gsh >= 0 ? 4u | ((uint32_t)gsh << 4) : 0u) |
                         ((uint32_t)(pw & 0xFF) << 8), 0);
  cfu_raw_op_hw(7, 7, 0, fp_flush_now(true) ? FP_NPU_FLUSH : 0u);
  g_fp_op_npu = true;
  if (lanes) g_fp_lanes_k.valid = false;
  if (lanes) {   // the lanes now hold y as the A of a GEMM with T = R, K = C
    g_fp_lanes_a.A = y; g_fp_lanes_a.T = R; g_fp_lanes_a.K = C; g_fp_lanes_a.lda = 0; g_fp_lanes_a.mode = 0;
    g_fp_lanes_a.fwd_out = nullptr; g_fp_lanes_a.fwd_lim = 0; g_fp_lanes_a.fwd_base = 0;
  }
  FP_CANARY("LN", (uintptr_t)y, (uintptr_t)a);
#ifdef FP_CHECK
  // CPU evaluation of the descriptor (same arithmetic as the engine), every element
  ++g_fp_check_ops;
  if (can_check) {
    a = ca; b = addm ? cb : ca;
    const int32_t* D = (const int32_t*)desc;
    auto rq = [&](int i, int32_t raw) -> int8_t {
      const int32_t m = D[0xA40 + 4 * i], lr = D[0xA41 + 4 * i], oo = D[0xA42 + 4 * i], mm = D[0xA43 + 4 * i];
      const int ls = lr & 31, rs = (lr >> 8) & 63;
      const int32_t amin = (int16_t)(mm & 0xFFFF), amax = (int16_t)((uint32_t)mm >> 16);
      int32_t v = rdbpot(srdhm((int32_t)((uint32_t)raw << ls), m), rs) + oo;
      return (int8_t)(v < amin ? amin : v > amax ? amax : v);
    };
    auto th = [&](int base, int32_t sum) -> int8_t {
      int n = 0;
      for (int i = 1; i < 256; ++i) n += D[base + i] <= sum;
      return (int8_t)(n - 128);
    };
    auto off = [&](int i, int hi) -> int32_t {
      const uint32_t w = (uint32_t)D[0xA5C + i];
      const int32_t v = hi ? (int32_t)((w >> 16) & 0x1FF) : (int32_t)(w & 0x1FF);
      return v >= 256 ? v - 512 : v;
    };
    const int8_t* rsq = (const int8_t*)&D[0xA00];
    // gamma from its list index (descriptor: index ^ 0x80, list after beta)
    static int8_t gam[2048], betp[2048];
    const uint32_t gls = FP_LN_GB + (uint32_t)C / 2 + (pw ? 2u * (uint32_t)pw + (uint32_t)C / 4u : 0u);
    for (int c = 0; c < C; ++c)
      gam[c] = (int8_t)((const uint8_t*)&D[gls])[((const uint8_t*)&D[FP_LN_GB])[c] ^ 0x80];
    const int8_t* bet = (const int8_t*)&D[FP_LN_GB + C / 4];
    if (pw) {   // pair mode: beta of the column's pair
      const uint16_t* pc = (const uint16_t*)&D[FP_LN_GB + C / 4 + 2 * pw];
      for (int c = 0; c < C; ++c) betp[c] = bet[pc[c]];
      bet = betp;
    }
    static int8_t xr[2048];
    int bad = 0;
    for (int r = 0; r < R && bad < 4; ++r) {
      for (int c = 0; c < C; ++c)
        xr[c] = addm ? rq(6, D[0x300 + (uint8_t)a[r * C + c]] + D[0x700 + (uint8_t)b[r * C + c]]) : a[r * C + c];
#ifdef FP_LN_PROBE
      { static long tot = 0, rows = 0, words = 0; int lo = 127, hi = -128;
        for (int c = 0; c < C; ++c) { lo = xr[c] < lo ? xr[c] : lo; hi = xr[c] > hi ? xr[c] : hi; }
        tot += hi - lo + 1; ++rows; words += (((hi ^ 0x80) & 255) >> 2) - (((lo ^ 0x80) & 255) >> 2) + 1;
        if (r == R - 1) printf("XRANGE R=%d avg x range %ld, avg TSQ words %ld (of 64)\n", R, tot / rows, words / rows); }
#endif
      int32_t sx = 0;
      for (int c = 0; c < C; ++c) sx += xr[c];
      const int8_t mu = th(0x800, sx);
      const int32_t lb = D[0x400 + (uint8_t)mu];
      int32_t sd = 0;
      for (int c = 0; c < C; ++c) { const int32_t dd = D[0x000 + (uint8_t)xr[c]] - lb; sd += rq(0, dd * dd); }
      const int8_t var = th(0x900, sd);
      const int8_t rs = rsq[(uint8_t)var];
      for (int c = 0; c < C; ++c) {
        const int8_t g = rq(1, (rs + off(0, 0)) * (gam[c] + off(0, 1)));
        const int8_t aa = rq(2, (xr[c] + off(1, 0)) * (g + off(1, 1)));
        const int8_t bb = rq(3, (mu + off(2, 0)) * (g + off(2, 1)));
        const int8_t cc = rq(4, D[0x100 + (uint8_t)bet[c]] - D[0x500 + (uint8_t)bb]);
        const int8_t want = rq(5, D[0x200 + (uint8_t)aa] + D[0x600 + (uint8_t)cc]);
        if (y[r * C + c] != want) { fp_check_report("LN", (long)r * C + c, y[r * C + c], want); ++bad; break; }
      }
    }
  }
#endif
}

bool fp_binary_int8(int kind, const tflite::ArithmeticParams& p,
                    const tflite::RuntimeShape& shape1, const int8_t* in1,
                    const tflite::RuntimeShape& shape2, const int8_t* in2,
                    const tflite::RuntimeShape& out_shape, int8_t* out) {
  int e1[4], e2[4], eo[4];
  if (!extend4(shape1, e1) || !extend4(shape2, e2) || !extend4(out_shape, eo)) return false;
  for (int i = 0; i < 4; ++i) {
    if (!((e1[i] == eo[i] || e1[i] == 1) && (e2[i] == eo[i] || e2[i] == 1))) return false;
  }
  BinCtx& c = g_ctx;
  c.kind = kind;
  c.ooff = p.output_offset;
  c.amin = p.quantized_activation_min;
  c.amax = p.quantized_activation_max;
  c.om = p.output_multiplier;
  if (kind == FP_BIN_MUL) {
    c.off1 = p.input1_offset;
    c.off2 = p.input2_offset;
    c.ols = p.output_shift > 0 ? p.output_shift : 0;
    c.ors = p.output_shift > 0 ? 0 : -p.output_shift;
    if (c.ors > 31 || c.ols > 31) return false;
  } else {
    if (p.output_shift > 0 || p.input1_shift > 0 || p.input2_shift > 0) return false;
    if (p.output_shift < -31 || p.input1_shift < -31 || p.input2_shift < -31) return false;
    c.ols = 0;
    c.ors = -p.output_shift;
    if (p.left_shift < 0 || p.left_shift > 31) return false;
  }
  if (kind == FP_BIN_MUL) {
    // MUL tables are the offset inputs: SRDHM((x + off) << 1, 2^30) == x + off
    c.tls = 1; c.tm1 = c.tm2 = 1 << 30; c.trs1 = c.trs2 = 0;
    c.toff1 = p.input1_offset; c.toff2 = p.input2_offset;
  } else {
    c.tls = p.left_shift;
    c.tm1 = p.input1_multiplier; c.tm2 = p.input2_multiplier;
    c.trs1 = -p.input1_shift; c.trs2 = -p.input2_shift;
    c.toff1 = p.input1_offset; c.toff2 = p.input2_offset;
  }
  c.luts_ready = false;

  const int n1 = e1[0] * e1[1] * e1[2] * e1[3];
  const int n2 = e2[0] * e2[1] * e2[2] * e2[3];
  const int no = eo[0] * eo[1] * eo[2] * eo[3];
  if (ew_try(c, e1, e2, eo, n1, n2, no, in1, in2, out)) {
#ifdef FP_CHECK
    ++g_fp_check_ops;
    if (kind != FP_BIN_MUL) build_luts(c);
    int s1[4], s2[4];
    strides4(e1, eo, s1);
    strides4(e2, eo, s2);
    for (int k = 0; k < FP_CHECK_SAMPLES; ++k) {
      const long i = fp_check_sample(k, no);
      long r = i, o1 = 0, o2 = 0;
      for (int d = 3; d >= 0; --d) {
        const long id = r % eo[d];
        r /= eo[d];
        o1 += id * s1[d]; o2 += id * s2[d];
      }
      const int want = bin_elem_any(c, in1[o1], in2[o2]);
      if (out[i] != want) fp_check_report(kind == FP_BIN_ADD ? "ADD" : kind == FP_BIN_SUB ? "SUB" : kind == FP_BIN_SQDIFF ? "SQDIFF" : "MUL", i, out[i], want);
    }
#endif
    return true;
  }
  if (no <= 256) {
    // tiny output (e.g. LayerNorm's [tokens, 1] + epsilon): direct evaluation
    int s1[4], s2[4];
    strides4(e1, eo, s1);
    strides4(e2, eo, s2);
    int8_t* o = out;
    for (int i0 = 0; i0 < eo[0]; ++i0)
      for (int i1 = 0; i1 < eo[1]; ++i1)
        for (int i2 = 0; i2 < eo[2]; ++i2) {
          const int8_t* a = in1 + i0 * s1[0] + i1 * s1[1] + i2 * s1[2];
          const int8_t* b = in2 + i0 * s2[0] + i1 * s2[1] + i2 * s2[2];
          for (int i3 = 0; i3 < eo[3]; ++i3) *o++ = bin_elem_direct(c, a[i3 * s1[3]], b[i3 * s2[3]]);
        }
    return true;
  }
  if (kind != FP_BIN_MUL) build_luts(c);
  if (n1 == no && n2 == no) {  // same shape: flat loop
    bin_run_any(c, in1, 1, in2, 1, out, no);
    return true;
  }
  int s1[4], s2[4];
  strides4(e1, eo, s1);
  strides4(e2, eo, s2);

  // small operand (few elements): precompute one result table per distinct value
  const bool small1 = n1 <= kMaxSlots && n1 <= n2;
  const bool small2 = !small1 && n2 <= kMaxSlots;
  if (small1 || small2) {
    for (int i = 0; i < 256; ++i) g_slot_of[i] = -1;
    int slots = 0;
    const int8_t* sd = small1 ? in1 : in2;
    const int8_t* bd = small1 ? in2 : in1;
    const int* ss = small1 ? s1 : s2;
    const int* bs = small1 ? s2 : s1;
    int8_t* o = out;
    for (int i0 = 0; i0 < eo[0]; ++i0)
      for (int i1 = 0; i1 < eo[1]; ++i1)
        for (int i2 = 0; i2 < eo[2]; ++i2) {
          const int8_t* sp = sd + i0 * ss[0] + i1 * ss[1] + i2 * ss[2];
          const int8_t* bp = bd + i0 * bs[0] + i1 * bs[1] + i2 * bs[2];
          const int sstep = ss[3], bstep = bs[3];
          for (int i3 = 0; i3 < eo[3]; ++i3) {
            const int8_t sv = sp[i3 * sstep];
            int slot = g_slot_of[(uint8_t)sv];
            if (slot < 0) {
              slot = slots++;
              g_slot_of[(uint8_t)sv] = (int16_t)slot;
              int8_t* t = g_tab[slot];
              for (int v = -128; v < 128; ++v)
                t[(uint8_t)v] = small1 ? bin_elem_any(c, sv, (int8_t)v) : bin_elem_any(c, (int8_t)v, sv);
            }
            *o++ = g_tab[slot][(uint8_t)bp[i3 * bstep]];
          }
        }
    return true;
  }

  // general broadcast: innermost dimension as a strided run
  int8_t* o = out;
  for (int i0 = 0; i0 < eo[0]; ++i0)
    for (int i1 = 0; i1 < eo[1]; ++i1)
      for (int i2 = 0; i2 < eo[2]; ++i2) {
        const int8_t* a = in1 + i0 * s1[0] + i1 * s1[1] + i2 * s1[2];
        const int8_t* b = in2 + i0 * s2[0] + i1 * s2[1] + i2 * s2[2];
        bin_run_any(c, a, s1[3], b, s2[3], o, eo[3]);
        o += eo[3];
      }
  return true;
}

// ---------------------------------------------------------------- softmax
namespace {
// [0..255]: exp_on_negative_values(rescaled diff), index = max - x (-1: unused)
// [256..511]: the same, rescaled to the Q12 accumulator (0: unused)
int32_t g_sm_tab[512] __attribute__((aligned(32)));
int32_t* const g_sm_exp = g_sm_tab;
int32_t* const g_sm_acc = g_sm_tab + 256;
}  // namespace

namespace {
void sm_build_tables(const tflite::SoftmaxParams& params, int32_t* exp_t, int32_t* acc_t) {
  using FixedPointScaledDiff = gemmlowp::FixedPoint<int32_t, 5>;
  using FixedPoint0 = gemmlowp::FixedPoint<int32_t, 0>;
  for (int d = 0; d < 256; ++d) {
    if (-d >= params.diff_min) {
      const int32_t rescaled = tflite::MultiplyByQuantizedMultiplierGreaterThanOne(
          -d, params.input_multiplier, params.input_left_shift);
      const FixedPoint0 e = gemmlowp::exp_on_negative_values(FixedPointScaledDiff::FromRaw(rescaled));
      exp_t[d] = e.raw();
      acc_t[d] = gemmlowp::Rescale<12>(e).raw();
    } else {
      exp_t[d] = -1;
      acc_t[d] = 0;
    }
  }
}
const uint32_t kSmReady = 0x534D5442;   // "SMTB"
int32_t* sm_state_tables(const void* state) {
  return (int32_t*)((char*)state + 256 + 32);
}
}  // namespace

const int32_t* fp_softmax_tables(const void* state) {
  if (state == nullptr || *(const uint32_t*)((const char*)state + 256) != kSmReady) return nullptr;
  return sm_state_tables(state);
}

void fp_softmax_prepare(const tflite::SoftmaxParams& params, bool int8_io, void* state) {
  uint32_t* flag = (uint32_t*)((char*)state + 256);
  *flag = 0;
  if (!int8_io || sizeof(tflite::SoftmaxParams) > 256) return;
  int32_t* t = sm_state_tables(state);
  sm_build_tables(params, t, t + 256);
  *flag = kSmReady;
}

bool fp_softmax_int8(const tflite::SoftmaxParams& params, const tflite::RuntimeShape& in_shape,
                     const int8_t* in, const tflite::RuntimeShape& out_shape, int8_t* out,
                     const void* state) {
  static const int kScaledDiffIntegerBits = 5;
  static const int kAccumulationIntegerBits = 12;
  using FixedPointScaledDiff = gemmlowp::FixedPoint<int32_t, kScaledDiffIntegerBits>;
  using FixedPointAccum = gemmlowp::FixedPoint<int32_t, kAccumulationIntegerBits>;
  using FixedPoint0 = gemmlowp::FixedPoint<int32_t, 0>;

  const int trailing_dim = in_shape.DimensionsCount() - 1;
  const int outer = tflite::MatchingFlatSizeSkipDim(in_shape, trailing_dim, out_shape);
  const int depth = tflite::MatchingDim(in_shape, trailing_dim, out_shape, trailing_dim);
  const int diff_min = params.diff_min;
  // tables over d = max - x in [0, 255]: prepared ones when available
  const int32_t* tab = g_sm_tab;
  if (state != nullptr && *(const uint32_t*)((const char*)state + 256) == kSmReady) {
    tab = sm_state_tables(state);
  } else {
    sm_build_tables(params, g_sm_tab, g_sm_tab + 256);
  }
  const int32_t* sm_exp = tab;
  const int32_t* sm_acc = tab + 256;
  (void)diff_min;
#if FP_SM_NPU
  if (((uintptr_t)in & 3) == 0 && ((uintptr_t)out & 3) == 0 && (outer * depth) % 4 == 0 &&
      depth <= 1020 && outer < 4096 && outer * depth >= 1024) {   // bitstream v23+: 4 row buffers of 256 words
    fp_cache_clean(tab, 2048);
    fp_cache_clean(in, outer * depth);
    fp_cache_clean(out, outer * depth);
#ifdef FP_CHECK
    memset(out, 0x5A, outer * depth);
#endif
    cfu_raw_op_hw(6, 0, (uintptr_t)in, (uintptr_t)out);
    cfu_raw_op_hw(6, 1, (uintptr_t)tab, 0);
    cfu_raw_op_hw(6, 2, outer, depth);
    cfu_raw_op_hw(6, 7, 0, FP_NPU_FLUSH);
    FP_CANARY("SOFTMAX", (uintptr_t)out, (uintptr_t)in);
    fp_cache_invalidate(out, outer * depth);
#ifdef FP_CHECK
    ++g_fp_check_ops;
    {
      static int8_t want[2048];
      const int32_t dd[2] = {1, depth};
      const tflite::RuntimeShape rs(2, dd);
      int bad_rows = 0, pat = 0;
      for (int i = 0; i < outer * depth; ++i) pat += out[i] == 0x5A;
      for (int r = 0; r < outer; ++r) {
        tflite::reference_ops::Softmax(params, rs, in + r * depth, rs, want);
        for (int c = 0; c < depth; ++c) if (out[r * depth + c] != want[c]) { ++bad_rows; break; }
      }
      printf("SMCHK rows=%d depth=%d bad_rows=%d pattern_left=%d\n", outer, depth, bad_rows, pat);
      for (int k = 0; k < 6; ++k) {
        const int r = (int)fp_check_sample(k, outer);
        tflite::reference_ops::Softmax(params, rs, in + r * depth, rs, want);
        for (int c = 0; c < depth; ++c)
          if (out[r * depth + c] != want[c]) {
            fp_check_report("SOFTMAX", (long)r * depth + c, out[r * depth + c], want[c]);
            static int dumped = 0;
            if (!dumped) {
              dumped = 1;
              printf("SMDUMP params mult=%ld ls=%d dmin=%ld rows=%d depth=%d tab=%p state=%p\n",
                     (long)params.input_multiplier, (int)params.input_left_shift, (long)params.diff_min, outer, depth,
                     (const void*)tab, state);
              printf("SMDUMP E:");
              for (int d = 0; d < 6; ++d) printf(" %ld", (long)tab[d]);
              printf(" E255=%ld\nSMDUMP R:", (long)tab[255]);
              for (int d = 0; d < 6; ++d) printf(" %ld", (long)tab[256 + d]);
              printf(" R255=%ld\n", (long)tab[511]);
              for (int rr = 0; rr < 2; ++rr) {
                printf("SMDUMP in%d:", rr);
                for (int c2 = 0; c2 < depth; ++c2) printf(" %d", in[rr * depth + c2]);
                printf("\nSMDUMP out%d:", rr);
                for (int c2 = 0; c2 < depth; ++c2) printf(" %d", out[rr * depth + c2]);
                printf("\n");
              }
              printf("SMDUMP want0:");
              tflite::reference_ops::Softmax(params, rs, in, rs, want);
              for (int c2 = 0; c2 < depth; ++c2) printf(" %d", want[c2]);
              printf("\n");
            }
            break;
          }
      }
    }
#endif
    return true;
  }
#endif
  for (int i = 0; i < outer; ++i) {
    const int8_t* x = in + i * depth;
    int8_t* y = out + i * depth;
    int mx = -128;
    for (int c = 0; c < depth; ++c) mx = x[c] > mx ? x[c] : mx;
    int32_t sum = 0;  // FixedPointAccum raw: plain addition
    for (int c = 0; c < depth; ++c) sum += sm_acc[mx - x[c]];
    int num_bits_over_unit;
    const int32_t shifted_scale =
        tflite::GetReciprocal(sum, kAccumulationIntegerBits, &num_bits_over_unit);
    const Pot pot = make_pot(num_bits_over_unit + 31 - 8);
    const int32_t* __restrict etab = sm_exp;
    for (int c = 0; c < depth; ++c) {
      const int32_t ex = etab[mx - x[c]];
      if (ex >= 0) {
        int32_t v = rdbpot(srdhm(shifted_scale, ex), pot) - 128;
        y[c] = (int8_t)(v > 127 ? 127 : (v < -128 ? -128 : v));
      } else {
        y[c] = -128;
      }
    }
  }
  (void)FixedPointAccum::Zero;
  return true;
}

// ---------------------------------------------------------------- mean
#ifdef FP_MEAN_STATS
long g_mean_fast_rows = 0, g_mean_slow_rows = 0;
#define FP_MEAN_STAT(x) (++(x))
#else
#define FP_MEAN_STAT(x) ((void)0)
#endif
namespace {
// Exact value of a finite float as m * 2^e (m signed, |m| < 2^24); false for inf / nan.
bool float_parts(float f, int64_t* m, int* e) {
  uint32_t b;
  memcpy(&b, &f, 4);
  const int ex = (int)((b >> 23) & 0xFF);
  if (ex == 0xFF) return false;
  int64_t mant = b & 0x7FFFFF;
  if (ex != 0) mant |= 0x800000;
  *e = (ex == 0 ? 1 : ex) - 127 - 23;
  *m = (b >> 31) ? -mant : mant;
  return true;
}
// v * 2^sh for sh in [-63, 62] (floor for right shifts); false on overflow risk
bool shift_q(int64_t v, int sh, int64_t* out) {
  if (sh >= 0) {
    if (sh > 62) return false;
    const int64_t lim = (int64_t)1 << (62 - sh);
    if (v >= lim || v <= -lim) return false;
    *out = v * ((int64_t)1 << sh);
  } else {
    *out = sh < -63 ? (v < 0 ? -1 : 0) : (v >> (-sh));
  }
  return true;
}
}  // namespace

// ---------------------------------------------------------------- MEAN thresholds
#ifndef FP_MEAN_TH_BUILD
#define FP_MEAN_TH_BUILD 0   // tables are also needed by a LayerNorm engine (future)
#endif
// The float formula out(S) = clamp(round(S / count * scale + bias) + out_zp) is monotone in the
// row sum S (scale > 0, every float step rounds monotonically), so it is a step function: th[v]
// = smallest S with out(S) >= v. Built once per parameter set in Prepare.
namespace {
struct MeanTab {
  int32_t in_zp, out_zp, count;
  float in_scale, out_scale;
  int32_t th[256];          // th[v + 128] for v = -127 .. 127 (th[0] unused)
};
const int kMeanTabs = 48;
MeanTab g_mean_tab[kMeanTabs];
int g_mean_ntab = 0;
int8_t mean_float(int32_t sum, int count, float scale, float bias, int32_t out_zp) {
  const float float_mean = static_cast<float>(sum) / static_cast<float>(count);
  float result = tflite::TfLiteMin(tflite::TfLiteRound(float_mean * scale + bias) + out_zp, static_cast<float>(127));
  result = tflite::TfLiteMax(result, static_cast<float>(-128));
  return static_cast<int8_t>(result);
}
const MeanTab* mean_find(int32_t in_zp, float in_scale, int32_t out_zp, float out_scale, int count) {
  for (int i = 0; i < g_mean_ntab; ++i) {
    const MeanTab& t = g_mean_tab[i];
    if (t.in_zp == in_zp && t.out_zp == out_zp && t.count == count && t.in_scale == in_scale &&
        t.out_scale == out_scale)
      return &t;
  }
  return nullptr;
}
}  // namespace

void fp_mean_thresholds(int32_t in_zp, float in_scale, int32_t out_zp, float out_scale, int count,
                        int32_t* th) {
  const bool same = in_zp == out_zp && in_scale == out_scale;
  const float scale = in_scale / out_scale;
  const float bias = -in_zp * scale;
  const int32_t lo = -128 * count, hi = 127 * count;
  th[0] = 0;
  for (int v = -127; v <= 127; ++v) {
    int32_t a = lo, b = hi + 1;
    while (a < b) {
      const int32_t m = a + (b - a) / 2;
      const int f = same ? (int)(int8_t)(m / count) : mean_float(m, count, scale, bias, out_zp);
      if (f >= v) b = m; else a = m + 1;
    }
    th[v + 128] = a;
  }
}

void fp_mean_prepare(int32_t in_zp, float in_scale, int32_t out_zp, float out_scale, int count) {
  if (!FP_MEAN_TH_BUILD) return;
  if (count <= 0 || count > (1 << 16) || !(in_scale > 0.0f) || !(out_scale > 0.0f)) return;
  if (mean_find(in_zp, in_scale, out_zp, out_scale, count) != nullptr || g_mean_ntab == kMeanTabs) return;
  MeanTab& t = g_mean_tab[g_mean_ntab];
  t.in_zp = in_zp; t.out_zp = out_zp; t.count = count; t.in_scale = in_scale; t.out_scale = out_scale;
  const float scale = in_scale / out_scale;
  const float bias = -in_zp * scale;
  const int32_t lo = -128 * count, hi = 127 * count;
  for (int v = -127; v <= 127; ++v) {
    // smallest S in [lo, hi + 1] with out(S) >= v (hi + 1: never reached)
    int32_t a = lo, b = hi + 1;
    while (a < b) {
      const int32_t m = a + (b - a) / 2;
      if (mean_float(m, count, scale, bias, out_zp) >= v) b = m; else a = m + 1;
    }
    t.th[v + 128] = a;
  }
  ++g_mean_ntab;
}

bool fp_mean_int8(const int8_t* in, const int* in_dims, int in_num_dims, int8_t* out,
                  const int* axis, int num_axis, int32_t in_zp, float in_scale,
                  int32_t out_zp, float out_scale) {
  if (num_axis != 1 || in_num_dims < 1) return false;
  int ax = axis[0] < 0 ? axis[0] + in_num_dims : axis[0];
  if (ax != in_num_dims - 1) return false;
  const int count = in_dims[in_num_dims - 1];
  int outer = 1;
  for (int i = 0; i < in_num_dims - 1; ++i) outer *= in_dims[i];
  if (count <= 0) return false;
  const bool same = in_zp == out_zp && in_scale == out_scale;
#ifndef FP_MEAN_TH
#define FP_MEAN_TH 0   // threshold search: exact but slower than the fixed-point path (branchy)
#endif
  const MeanTab* mt = (same || !FP_MEAN_TH) ? nullptr : mean_find(in_zp, in_scale, out_zp, out_scale, count);
  const float scale = in_scale / out_scale;
  const float bias = -in_zp * scale;
  // row sums on the NPU elementwise engine (row-sum mode, identity table)
  bool hw_sums = false;
  FP_ACCT_BEGIN();
#if FP_EW_NPU && FP_MEAN_NPU
  if (((uintptr_t)in & 3) == 0 && count % 4 == 0 && count >= 4 && count <= 2048 && outer <= 2048 &&
      outer * count >= 1024) {
#if FP_EW_GEN
    cfu_op4_hw(6, (uint32_t)((1u << 31) | (1u << 16)), 0);   // identity tables
    cfu_op4_hw(8, 1u << 30, 1u << 30);
#else
    for (int v = -128; v < 128; ++v) { g_ew_lut[(uint8_t)v] = (uint32_t)v; g_ew_lut[256 + (uint8_t)v] = (uint32_t)v; }
    fp_cache_clean(g_ew_lut, sizeof(g_ew_lut));
#endif
    fp_cache_clean(in, outer * count);
    fp_cache_clean(g_mean_sum, outer * 4);
    cfu_op4_hw(0, (uintptr_t)in, (uintptr_t)in);
    cfu_op4_hw(1, (uintptr_t)g_mean_sum, (uintptr_t)g_ew_lut);
    cfu_op4_hw(2, outer, count);
    cfu_op4_hw(3, (uint32_t)(EW_FULL | (EW_SCALAR << 2) | (1 << 12)), 0);
    cfu_op4_hw(7, 0, FP_NPU_FLUSH);
    FP_CANARY("MEAN", (uintptr_t)g_mean_sum, (uintptr_t)in);
    fp_cache_invalidate(g_mean_sum, outer * 4);
    hw_sums = true;
  }
#endif
  FP_ACCT_END(FP_ACCT_MEAN_HW);
  // Fast exact evaluation of the float formula (no soft-float per row):
  //   E = sum / count * scale + bias  computed in Q40 fixed point from the exact float values.
  // The float code's rounding errors are < 2^-15 here, so unless E is within 2^-12 of a .5
  // boundary, TfLiteRound(float result) == nearest integer of E; otherwise use the float code.
  const int kQ = 40;
  int64_t ms = 0, mb = 0;
  int es = 0, eb = 0;
  const bool pow2 = (count & (count - 1)) == 0;
  int lg = 0;
  while ((1 << lg) < count) ++lg;
  bool fast = !same && pow2 && float_parts(scale, &ms, &es) && float_parts(bias, &mb, &eb) &&
              ms >= 0 && es + kQ - lg <= 20 && es + kQ - lg >= -40;
  int64_t bq = 0;
  if (fast) fast = shift_q(mb, eb + kQ, &bq);
  for (int r = 0; r < outer; ++r) {
    const int8_t* x = in + r * count;
    int32_t sum = 0;
    if (hw_sums) {
      sum = g_mean_sum[r];
#ifdef FP_CHECK
      if (r < 8 || r == outer - 1) {
        if (r == 0) ++g_fp_check_ops;
        int32_t cs = 0;
        for (int c = 0; c < count; ++c) cs += x[c];
        if (cs != sum) fp_check_report("MEAN_SUM", r, sum, cs);
      }
#endif
    } else {
    int c = 0;
    if (((uintptr_t)x & 3) == 0) {
      // word loads: four signed bytes per load, four words per iteration
      const uint32_t* w = (const uint32_t*)x;
      const int nw = count >> 2;
      int i = 0;
      for (; i + 4 <= nw; i += 4) {
        const uint32_t a0 = w[i], a1 = w[i + 1], a2 = w[i + 2], a3 = w[i + 3];
        sum += (int8_t)a0 + (int8_t)(a0 >> 8) + (int8_t)(a0 >> 16) + ((int32_t)a0 >> 24);
        sum += (int8_t)a1 + (int8_t)(a1 >> 8) + (int8_t)(a1 >> 16) + ((int32_t)a1 >> 24);
        sum += (int8_t)a2 + (int8_t)(a2 >> 8) + (int8_t)(a2 >> 16) + ((int32_t)a2 >> 24);
        sum += (int8_t)a3 + (int8_t)(a3 >> 8) + (int8_t)(a3 >> 16) + ((int32_t)a3 >> 24);
      }
      for (; i < nw; ++i) {
        const uint32_t a0 = w[i];
        sum += (int8_t)a0 + (int8_t)(a0 >> 8) + (int8_t)(a0 >> 16) + ((int32_t)a0 >> 24);
      }
      c = nw << 2;
    }
    for (; c < count; ++c) sum += x[c];
    }
    if (same) {
      out[r] = static_cast<int8_t>(sum / static_cast<int32_t>(count));
      continue;
    }
    if (mt != nullptr) {
      // largest v with th[v] <= sum (thresholds are non-decreasing); -128 below th[-127]
      int a = 1, b = 256;     // search over th[1 .. 255]
      while (a < b) {
        const int m = (a + b) >> 1;
        if (mt->th[m] <= sum) a = m + 1; else b = m;
      }
      out[r] = (int8_t)(a - 1 - 128);
      continue;
    }
    if (fast) {
      int64_t aq;
      if (shift_q((int64_t)sum * ms, es + kQ - lg, &aq)) {
        const int64_t e = aq + bq;
        const int64_t frac = e & (((int64_t)1 << kQ) - 1);
        const int64_t half = (int64_t)1 << (kQ - 1);
        const int64_t dist = frac > half ? frac - half : half - frac;
        if (dist > ((int64_t)1 << (kQ - 12))) {
          int32_t q = (int32_t)((e + half) >> kQ) + out_zp;
          q = q > 127 ? 127 : (q < -128 ? -128 : q);
          out[r] = (int8_t)q;
          FP_MEAN_STAT(g_mean_fast_rows);
          continue;
        }
      }
    }
    {
      FP_MEAN_STAT(g_mean_slow_rows);
      const float float_mean = static_cast<float>(sum) / static_cast<float>(count);
      float result = tflite::TfLiteMin(tflite::TfLiteRound(float_mean * scale + bias) + out_zp,
                                       static_cast<float>(127));
      result = tflite::TfLiteMax(result, static_cast<float>(-128));
      out[r] = static_cast<int8_t>(result);
    }
  }
  return true;
}

// ---------------------------------------------------------------- copies / transposes
bool fp_transpose_int8_impl(const tflite::TransposeParams& params, const tflite::RuntimeShape& in_shape,
                            const int8_t* in, const tflite::RuntimeShape& out_shape, int8_t* out);
namespace {
// for i1 < n1: for i0 < n0: copy L bytes src + i1*ss1 + i0*ss0 -> dst + i1*ds1 + i0*ds0
void block_copy(int8_t* dst, const int8_t* src, uint32_t L, int n0, int n1, uint32_t ss0, uint32_t ss1,
                uint32_t ds0, uint32_t ds1) {
  const uint32_t total = L * (uint32_t)n0 * (uint32_t)n1;
#if FP_DMA_NPU
  const bool aligned = ((uintptr_t)src | (uintptr_t)dst | L | ss0 | ss1 | ds0 | ds1) % 4 == 0;
  if (aligned && total >= 1024 && L < (1u << 20) && n0 < 4096 && n1 < 4096) {
    const uint32_t src_span = (uint32_t)(n1 - 1) * ss1 + (uint32_t)(n0 - 1) * ss0 + L;
    const uint32_t dst_span = (uint32_t)(n1 - 1) * ds1 + (uint32_t)(n0 - 1) * ds0 + L;
    fp_cache_clean(src, src_span);
    fp_cache_clean(dst, dst_span);
    cfu_op5_hw(0, (uintptr_t)src, (uintptr_t)dst);
    cfu_op5_hw(1, L, n0);
    cfu_op5_hw(2, n1, 0);
    cfu_op5_hw(3, ss0, ss1);
    cfu_op5_hw(4, ds0, ds1);
    cfu_op5_hw(7, 0, FP_NPU_FLUSH);
    FP_CANARY("DMA", (uintptr_t)dst, (uintptr_t)src);
    fp_cache_invalidate(dst, dst_span);
#ifdef FP_CHECK
    ++g_fp_check_ops;
    for (int k = 0; k < FP_CHECK_SAMPLES; ++k) {
      const long e = fp_check_sample(k, (long)total);
      const uint32_t i1 = (uint32_t)(e / ((long)L * n0)), rem = (uint32_t)(e % ((long)L * n0));
      const uint32_t i0 = rem / L, b = rem % L;
      const int8_t g = dst[i1 * ds1 + i0 * ds0 + b], w = src[i1 * ss1 + i0 * ss0 + b];
      if (g != w) fp_check_report("DMA", e, g, w);
    }
#endif
    return;
  }
#endif
  (void)total;
  for (int i1 = 0; i1 < n1; ++i1)
    for (int i0 = 0; i0 < n0; ++i0) memcpy(dst + i1 * ds1 + i0 * ds0, src + i1 * ss1 + i0 * ss0, L);
}
}  // namespace

void fp_gather_copy(void* dst, const void* src, uint32_t bytes, bool flush) {
#if FP_DMA_NPU
  if ((((uintptr_t)src | (uintptr_t)dst | bytes) & 3) == 0 && bytes >= 64 && bytes < (1u << 20)) {
    cfu_op5_hw(0, (uintptr_t)src, (uintptr_t)dst);
    cfu_op5_hw(1, bytes, 1);
    cfu_op5_hw(2, 1, 0);
    cfu_op5_hw(3, 0, 0);
    cfu_op5_hw(4, 0, 0);
    cfu_op5_hw(7, 0, flush ? FP_NPU_FLUSH : 0u);
    FP_CANARY("GATHER", (uintptr_t)dst, (uintptr_t)src);
    return;
  }
#endif
  (void)flush;
  memcpy(dst, src, bytes);
}

void fp_copy_bytes(void* dst, const void* src, uint32_t bytes) {
  block_copy((int8_t*)dst, (const int8_t*)src, bytes, 1, 1, 0, 0, 0, 0);
}

bool fp_transpose_int8(const tflite::TransposeParams& params, const tflite::RuntimeShape& in_shape,
                       const int8_t* in, const tflite::RuntimeShape& out_shape, int8_t* out) {
  FP_ACCT_BEGIN();
  const bool ok = fp_transpose_int8_impl(params, in_shape, in, out_shape, out);
  FP_ACCT_END(FP_ACCT_BMM_T);
  return ok;
}

bool fp_transpose_int8_impl(const tflite::TransposeParams& params, const tflite::RuntimeShape& in_shape,
                            const int8_t* in, const tflite::RuntimeShape& out_shape, int8_t* out) {
  const int n = in_shape.DimensionsCount();
  if (n < 2 || n > 4 || params.perm_count != n) return false;
  int d[4], pm[4];
  for (int i = 0; i < 4; ++i) { d[i] = 1; pm[i] = i; }
  // left-pad to 4-D
  for (int i = 0; i < n; ++i) { d[4 - n + i] = in_shape.Dims(i); pm[4 - n + i] = params.perm[i] + (4 - n); }
  (void)out_shape;
  if (pm[0] != 0) return false;
  if (pm[3] == 3) {
    // keep last dim: [1][A][B][C] with perm (0, p1, p2, 3)
    const uint32_t A = d[1], B = d[2], C = d[3];
    if (pm[1] == 1 && pm[2] == 2) { block_copy(out, in, A * B * C, 1, 1, 0, 0, 0, 0); return true; }
    if (pm[1] == 2 && pm[2] == 1) {
      // out[b][a][:] = in[a][b][:]; output order: outer b, inner a
      block_copy(out, in, C, (int)A, (int)B, B * C, C, C, A * C);
      return true;
    }
    return false;
  }
  if (pm[1] == 1 && pm[2] == 3 && pm[3] == 2) {
    // batched 2-D transpose of the last two dims: [A][R][C] -> [A][C][R]
    const int A = d[0] * d[1], R = d[2], C = d[3];
    for (int a = 0; a < A; ++a) {
      const int8_t* x = in + a * R * C;
      int8_t* y = out + a * R * C;
      for (int r0 = 0; r0 < R; r0 += 16)
        for (int c0 = 0; c0 < C; c0 += 16) {
          const int r1 = r0 + 16 < R ? r0 + 16 : R, c1 = c0 + 16 < C ? c0 + 16 : C;
          for (int c = c0; c < c1; ++c)
            for (int r = r0; r < r1; ++r) y[c * R + r] = x[r * C + c];
        }
    }
    return true;
  }
  return false;
}
