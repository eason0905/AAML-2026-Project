// Final Project: graph-level plan built once after AllocateTensors (outside the timed Invoke).
//
// BERT splits every Q / K / V projection into heads with RESHAPE + TRANSPOSE copies and merges
// the attention output back the same way. The plan removes those copies: the batch matmuls read
// and write the [tokens][heads * depth] activations through strided views (the GEMM engine
// supports row strides), and the RESHAPE / TRANSPOSE ops whose results are no longer needed are
// skipped. A rewrite is only kept when a check over the final arena layout proves that no
// tensor sharing memory with a buffer whose lifetime got longer (or starts earlier) is in use
// at the same time, and when the NPU supports the resulting views.
#ifndef FP_PLAN_H_
#define FP_PLAN_H_

#include <stddef.h>
#include <stdint.h>

#include "fp_npu.h"

struct TfLiteContext;
namespace tflite { struct Model; }

#ifndef FP_PLAN
#define FP_PLAN 1
#endif

// arena: the tensor arena (only tensors inside it are planned / checked)
void fp_plan_build(const tflite::Model* model, const TfLiteContext* context, const uint8_t* arena,
                   size_t arena_bytes);
// the op producing this tensor does nothing (its result is not needed or already in place)
bool fp_plan_skip(int tensor_index);
// tensor elements (b, r, c) live at view.base + b * bstride + r * rstride + c
bool fp_plan_view(int tensor_index, FpView* view);
// The batch matmul producing this tensor applies an output table per column class: the value x
// of column j becomes table[(uint8)mask[j] * 256 + (uint8)x] (fused scale / mask / bias chain
// in front of the attention softmax).
struct FpPost {
  const int8_t* table;   // 256 x 256
  const int8_t* mask;    // n values
  int n;
};
bool fp_plan_post(int tensor_index, FpPost* post);
// Small ADD / SUB / MUL with a constant scalar operand: out[i] = table[(uint8)in[i]], where in is
// the input at index *operand. Tables are built with the exact kernels when the plan is made.
bool fp_plan_unary(int out_tensor_index, const int8_t** table, int* operand);
// The op producing this tensor is the last op of a fused LayerNorm: runs the NPU LayerNorm engine.
bool fp_plan_run_ln(int out_tensor_index);
// dead QK: decide per inference (after the op fp_plan_dqk_decide_op(); -1 = before op 0, -2 = none)
void fp_plan_dqk_decide();
void fp_plan_inference_start();   // computed inputs of this inference (mask chain, dead QK)
int fp_plan_dqk_decide_op();
// rows of the output tensor that are needed (min(rows, limit)); the rest may stay undefined
int fp_plan_rows(int out_tensor_index, int rows);
// GATHER fused into the LayerNorm after it: copies the row indices (returns false: run the kernel)
bool fp_plan_gather(int out_tensor_index, const int32_t* ids, int n);
#ifndef FP_LN
#define FP_LN 1   // bitstream v19+: LayerNorm engine (funct3 = 7)
#endif
// FCs sharing their input (Q / K / V projections): around the FC producing this tensor.
// begin: the lanes already hold its input (sets g_fp_fc_keep); end: runs the FC of a later
// projection with the same input early, into its private buffer (that FC is then skipped).
// The batch matmul producing this tensor (attention scores) streams its result into the softmax
// that follows (which is skipped): job = softmax state and the padded per-head output.
bool fp_plan_smg(int out_tensor_index, FpSmgJob* job);
// The batch matmul producing this tensor (attention output) uses the probabilities the streamed
// softmax left in the lanes and V^T written by the early V projection.
bool fp_plan_pv(int out_tensor_index, FpPvJob* job);
void fp_plan_fc_begin(int out_tensor_index);
void fp_plan_fc_end(int out_tensor_index);
// number of rewrites applied / rejected (diagnostics)
extern int g_fp_plan_applied, g_fp_plan_rejected;

#endif  // FP_PLAN_H_
