// Final Project: fast, bit-exact int8 kernels for the CPU-side BERT ops.
// Each function returns false when it does not handle the case; the caller then runs the
// TFLM reference code unchanged.
#ifndef FP_OPS_H_
#define FP_OPS_H_

#include <stdint.h>

namespace tflite {
struct ArithmeticParams;
struct SoftmaxParams;
struct TransposeParams;
class RuntimeShape;
}  // namespace tflite

enum FpBinaryKind { FP_BIN_ADD = 0, FP_BIN_SUB = 1, FP_BIN_SQDIFF = 2, FP_BIN_MUL = 3 };

// ADD / SUB / SQUARED_DIFFERENCE / MUL with TFLM int8 semantics and numpy broadcasting.
bool fp_binary_int8(int kind, const tflite::ArithmeticParams& params,
                    const tflite::RuntimeShape& shape1, const int8_t* in1,
                    const tflite::RuntimeShape& shape2, const int8_t* in2,
                    const tflite::RuntimeShape& out_shape, int8_t* out);

// int8 -> int8 softmax over the last dimension. `state` (optional) is the kernel's persistent
// state prepared by fp_softmax_prepare (tables computed once, outside the timed Invoke).
bool fp_softmax_int8(const tflite::SoftmaxParams& params, const tflite::RuntimeShape& in_shape,
                     const int8_t* in, const tflite::RuntimeShape& out_shape, int8_t* out,
                     const void* state = nullptr);
// Persistent softmax kernel state: SoftmaxParams (padded to 256 bytes), a ready flag, then the
// 512-entry exp tables.
#define FP_SOFTMAX_STATE_BYTES (256 + 32 + 2048)
void fp_softmax_prepare(const tflite::SoftmaxParams& params, bool int8_io, void* state);
// the tables prepared in state (E then R, 256 int32 each), or nullptr
const int32_t* fp_softmax_tables(const void* state);

// Everything the NPU needs to evaluate one int8 binary op exactly like fp_binary_int8: input tables
// (ADD / SUB / SQDIFF), input offsets (MUL) and the output requantization.
struct FpBinDesc {
  int32_t lut1[256], lut2[256];   // index = (uint8)value
  int32_t off1, off2;             // MUL
  int32_t om, ooff, amin, amax;
  int ols, ors;
};
bool fp_bin_desc(int kind, const tflite::ArithmeticParams& params, FpBinDesc* d);
// MEAN thresholds over the row sum S: out = #{i in 1..255 : th[i] <= S} - 128 (th[0] unused)
void fp_mean_thresholds(int32_t in_zp, float in_scale, int32_t out_zp, float out_scale, int count,
                        int32_t* th);
// NPU LayerNorm engine (descriptor layout in hw/srcs/fp_ln.v)
// addm: x = ADD(a, b) first (residual add fused); otherwise x = a
// lanes: y rows are also written into the GEMM lanes (R <= 128; bitstream v24+), the next GEMM
// may keep them as its A
// gsh >= 0: gather mode, row r of a at a + (desc index r << gsh) (bitstream v34+)
// bbc (bitstream v43+): b is one row added to every row (dead-QK attention output)
void fp_ln_run(const int8_t* a, const int8_t* b, int8_t* y, const uint32_t* desc, int R, int C, bool addm,
               bool lanes = false, int gsh = -1, bool bbc = false, int pw = 0);
// gamma (as list indices ^ 0x80), beta, the 64-word gamma list (bitstream v39+), then gather indices
// bitstream v50+: the residual ADD runs on its own engine; its 32 rounding words Z sit at 0xA60 and
// gamma starts at FP_LN_GB (the engine is add mode only: other LayerNorms stay on the CPU kernels)
#define FP_LN_ZT 0xA60u
#define FP_LN_GB 0xA80u
#define FP_LN_DESC_WORDS(C) (FP_LN_GB + (uint32_t)(C) / 2u + 64u)
// pw: pair mode (bitstream v45+): beta is replaced by the pair betas (pw words), the pair gamma
// indices (pw words) and a 16-bit pair index per column (C / 4 words); the gamma list follows them
// Precompute the MEAN output as a step function of the row sum (thresholds) for these params.
void fp_mean_prepare(int32_t in_zp, float in_scale, int32_t out_zp, float out_scale, int count);
// int8 MEAN over the last axis (keep_dims or not), both reference paths.
bool fp_mean_int8(const int8_t* in, const int* in_dims, int in_num_dims, int8_t* out,
                  const int* axis, int num_axis, int32_t in_zp, float in_scale,
                  int32_t out_zp, float out_scale);

// int8 TRANSPOSE: permutations that keep the last dimension (block copy, NPU DMA when
// aligned) or that swap only the last two dimensions (batched 2-D transpose).
bool fp_transpose_int8(const tflite::TransposeParams& params, const tflite::RuntimeShape& in_shape,
                       const int8_t* in, const tflite::RuntimeShape& out_shape, int8_t* out);

// memcpy replacement for large tensor copies (NPU DMA when aligned).
void fp_copy_bytes(void* dst, const void* src, uint32_t bytes);
// one row of a GATHER: NPU DMA when aligned; flush = first row of the op (the CPU writes nothing
// the DMA touches between the rows of one GATHER)
void fp_gather_copy(void* dst, const void* src, uint32_t bytes, bool flush);

#endif  // FP_OPS_H_
