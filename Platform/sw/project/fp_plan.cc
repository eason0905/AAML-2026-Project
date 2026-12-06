// Final Project: graph-level plan (see fp_plan.h).
#include "fp_plan.h"

#include <stdio.h>
#include <string.h>

#include "tensorflow/lite/kernels/internal/reference/integer_ops/add.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/mul.h"
#include "tensorflow/lite/micro/kernels/add.h"
#include "tensorflow/lite/micro/kernels/mul.h"
#include "tensorflow/lite/micro/kernels/sub.h"
#include "tensorflow/lite/micro/kernels/reduce.h"
#include "tensorflow/lite/micro/kernels/fully_connected.h"
#include "tensorflow/lite/kernels/internal/types.h"
#include "tensorflow/lite/kernels/internal/reference/softmax.h"
#include "tensorflow/lite/kernels/internal/reference/quantize.h"
#include "tensorflow/lite/micro/kernels/quantize.h"
#include "fp_ops.h"
#include "tensorflow/lite/c/builtin_op_data.h"
#include "tensorflow/lite/micro/memory_helpers.h"
#include "tensorflow/lite/micro/micro_context.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "tensorflow/lite/schema/schema_utils.h"

int g_fp_plan_applied = 0, g_fp_plan_rejected = 0;

namespace {

#ifndef FP_PLAN_VERBOSE
#define FP_PLAN_VERBOSE 1
#endif
constexpr int kMaxTensors = 1024;
constexpr int kMaxOps = 1024;

int g_nt = 0;                          // tensors covered by the plan (0 = no plan)
uint8_t g_skip[kMaxTensors];           // producer of the tensor is skipped
uint8_t g_has_view[kMaxTensors];
FpView g_view[kMaxTensors];
uint8_t g_has_post[kMaxTensors];
constexpr int kMaxUnary = 64;
int8_t g_unary_tab[kMaxUnary][256];
int16_t g_unary_of[kMaxTensors];       // table index + 1 (0 = none)
uint8_t g_unary_operand[kMaxTensors];
int g_nunary = 0;
// fused LayerNorms
struct LnRun {
  const int8_t* a; const int8_t* b; int8_t* y; const uint32_t* desc; int R, C; bool addm, lanes; int last_op;
  // gather mode (bitstream v34+): a = GATHER(table, ids) is not materialized; the GATHER op copies
  // ids into the descriptor (gok) and the engine reads table rows by index
  const int8_t* gtab; int gsh; int32_t gV; bool gok;
  int ta, tb;                          // tensors read as a / b (b = -1 without the residual ADD)
  int dqk;                             // dead-QK layer whose O projection is b (one row when dead) or -1
  int a0op;                            // the residual ADD op (add mode) or -1
  int pw;                              // pair mode words (bitstream v45+, 0: off)
};
// rows of a tensor that are needed (0 = all): the graph output depends on token 0 only
uint8_t g_rows[kMaxTensors];
#ifndef FP_CLS_ONLY
#define FP_CLS_ONLY 1
#endif
#ifndef FP_LN_GATHER
#define FP_LN_GATHER 1
#endif
int16_t g_gather_of[kMaxTensors];      // GATHER output fused into LayerNorm: index + 1
constexpr int kMaxLn = 32;
LnRun g_ln[kMaxLn];
int16_t g_ln_of[kMaxTensors];          // index + 1
int g_nln = 0;
FpPost g_post[kMaxTensors];
// FCs sharing their input
uint8_t g_fc_keep[kMaxTensors];        // the FC producing the tensor keeps the lanes' A
int8_t g_fc_extra[kMaxTensors];        // job index + 1: FC run right after it
// FC -> FC lane forwarding (pattern G): index + 1 into g_lf
int8_t g_lf_of[kMaxTensors];
int8_t g_dqk_ofc_of[kMaxTensors];     // dead-QK layer + 1 whose O projection produces the tensor
constexpr int kMaxLf = 64;
FpLaneFwd g_lf[kMaxLf];
int g_nlf = 0;
constexpr int kMaxJobs = 32;
FpFcJob g_jobs[kMaxJobs];
int g_njobs = 0;
constexpr int kMaxChains = 8;
int g_nchains = 0;
int8_t g_tall[kMaxChains][65536];      // fused chain tables, [mask value][x]
int16_t g_chain_S[kMaxChains], g_chain_sm[kMaxChains], g_chain_mm[kMaxChains];
// attention scores streamed into the softmax (pattern I)
int8_t g_smg_of[kMaxTensors];          // job index + 1
FpSmgJob g_smg[kMaxChains];
int16_t g_smg_pt[kMaxChains], g_smg_mm[kMaxChains];
int16_t g_post_maskt[kMaxTensors];     // mask tensor of a post table
int16_t g_pv_smg[kMaxChains], g_pv_vjob[kMaxChains], g_pv_out[kMaxChains];
// LayerNorm pair mode (bitstream v45+): S15 = SUB(beta, b') runs over the distinct (beta, gamma)
// pairs of the row instead of every column (the engine expands the results per column)
#ifndef FP_LN_PAIRS
#define FP_LN_PAIRS 1
#endif
// dead QK layers (see plan_dqk)
#ifndef FP_DQK
#define FP_DQK 1
#endif
#ifndef FP_DQK_ROW1
#define FP_DQK_ROW1 FP_GEMM_V43   // dead QK: one row through PV / O projection, b broadcast
#endif
struct DqkLayer {
  int pv, smg, kop, qop, mmop, S, M, N, kp, pad;
  int8_t* P;                 // M rows of kp: the constant probability row (padded with pad)
  int8_t cst[256];           // per mask value (uint8 index): constant softmax input, cst_ok
  uint8_t cst_ok[256];
  int8_t prow[128];
  int8_t xrow[128];          // the softmax input row P was computed for
  bool prow_valid;
  bool uniform;              // P holds the row of a constant softmax input (the usual case)
};
// P = M copies of softmax(x) padded with pad (CPU writes: the next NPU run flushes)
void dqk_fill(DqkLayer& d, const int8_t* x, bool uniform) {
  int8_t pr[128];
  const int32_t dd[2] = {1, d.N};
  const tflite::RuntimeShape sh(2, dd);
  tflite::reference_ops::Softmax(*(const tflite::SoftmaxParams*)g_smg[d.smg].sm_state, sh, x, sh, pr);
  for (int r = 0; r < d.M; ++r) {
    memcpy(d.P + r * d.kp, pr, d.N);
    memset(d.P + r * d.kp + d.N, d.pad, d.kp - d.N);
  }
  memcpy(d.prow, pr, d.N); memcpy(d.xrow, x, d.N); d.prow_valid = true; d.uniform = uniform;
  g_fp_cpu_dirty = true;
}
DqkLayer g_dqk[kMaxChains];
int g_ndqk = 0, g_dqk_decide_op = -1;
uint8_t g_op_dskip[kMaxOps];           // ops skipped in this inference (dead QK)
int g_nsmg = 0;
int8_t g_pv_of[kMaxTensors];           // job index + 1
FpPvJob g_pv[kMaxChains];
int g_npv = 0;
// Private buffers for tensors whose lifetime the plan changes: outside the arena, one per
// rewritten tensor, so they never alias anything the memory planner placed.
constexpr uint32_t kPoolBytes = 6144u * 1024u;
uint8_t g_pool[kPoolBytes] __attribute__((aligned(64)));
uint32_t g_pool_used = 0;
int8_t* pool_alloc(uint32_t bytes) {
  const uint32_t a = (g_pool_used + 63u) & ~63u;
  if (a + bytes > kPoolBytes) return nullptr;
  g_pool_used = a + bytes;
  return (int8_t*)(g_pool + a);
}

// analysis state (only valid inside fp_plan_build)
int16_t g_prod[kMaxTensors];           // producing op, -1 = none (model input / constant)
int16_t g_ncons[kMaxTensors];          // number of consuming ops
int16_t g_first[kMaxTensors];          // interval in which the buffer holds live data
int16_t g_last[kMaxTensors];
uint8_t g_arena[kMaxTensors];          // tensor lives in the arena
uint8_t g_virtual[kMaxTensors];        // never written nor read any more
uint8_t g_output[kMaxTensors];         // model output
uintptr_t g_lo[kMaxTensors], g_hi[kMaxTensors];
uint8_t g_opcode[kMaxOps];             // BuiltinOperator (truncated, only small codes used)

const tflite::Model* g_model;
const tflite::SubGraph* g_sg;
tflite::MicroContext* g_mc;

TfLiteEvalTensor* ev(int t) { return g_mc->GetEvalTensor(t); }
int op_in(int op, int k) {
  const auto* v = g_sg->operators()->Get(op)->inputs();
  return k < (int)v->size() ? v->Get(k) : -1;
}
int op_out(int op, int k) {
  const auto* v = g_sg->operators()->Get(op)->outputs();
  return k < (int)v->size() ? v->Get(k) : -1;
}
int dims(int t, int32_t* d) {
  const TfLiteIntArray* a = ev(t)->dims;
  for (int i = 0; i < a->size && i < 8; ++i) d[i] = a->data[i];
  return a->size;
}
int flat(int t) {
  int32_t d[8];
  const int n = dims(t, d);
  int f = 1;
  for (int i = 0; i < n; ++i) f *= d[i];
  return f;
}
// the only op reading t (or -1)
int sole_consumer(int t) {
  if (g_ncons[t] != 1 || g_output[t]) return -1;
  const int nops = g_sg->operators()->size();
  for (int i = 0; i < nops; ++i) {
    const auto* v = g_sg->operators()->Get(i)->inputs();
    for (unsigned k = 0; k < v->size(); ++k)
      if (v->Get(k) == t) return i;
  }
  return -1;
}
bool perm_0213(int perm_tensor) {
  const TfLiteEvalTensor* p = ev(perm_tensor);
  if (p == nullptr || p->type != kTfLiteInt32 || p->dims->size != 1 || p->dims->data[0] != 4) return false;
  const int32_t* q = p->data.i32;
  return q[0] == 0 && q[1] == 2 && q[2] == 1 && q[3] == 3;
}

// t must not share memory with any other live buffer while it is live
__attribute__((unused)) bool no_conflict(int t) {
  if (!g_arena[t] || g_virtual[t]) return true;
  for (int u = 0; u < g_nt; ++u) {
    if (u == t || !g_arena[u] || g_virtual[u]) continue;
    if (g_lo[u] >= g_hi[t] || g_lo[t] >= g_hi[u]) continue;            // memory disjoint
    if (g_last[u] < g_first[t] || g_last[t] < g_first[u]) continue;    // lifetimes disjoint
    if (FP_PLAN_VERBOSE) printf("FPPLAN t%d [%d,%d] overlaps t%d [%d,%d]\n", t, g_first[t], g_last[t], u, g_first[u], g_last[u]);
    return false;
  }
  return true;
}

bool rej(const char* what, int op, int reason) {
  if (FP_PLAN_VERBOSE && op < 80) printf("FPPLAN no %s op%d (%d)\n", what, op, reason);
  return false;
}

FpView default_view(int t) {
  int32_t d[8];
  const int n = dims(t, d);
  FpView v;
  v.base = (int8_t*)ev(t)->data.data;
  v.rstride = n >= 1 ? d[n - 1] : 1;
  v.bstride = n >= 2 ? d[n - 1] * d[n - 2] : v.rstride;
  return v;
}
FpView view_of(int t) { return g_has_view[t] ? g_view[t] : default_view(t); }

// a batch matmul whose operands / output may be views must map onto the NPU
bool bmm_supported(int op) {
  const int l = op_in(op, 0), r = op_in(op, 1), o = op_out(op, 0);
  if (ev(l)->type != kTfLiteInt8 || ev(r)->type != kTfLiteInt8 || ev(o)->type != kTfLiteInt8) return false;
  // the kernel's parsed parameters (what BatchMatMulEval sees)
  const auto* bp = (const TfLiteBatchMatMulParams*)g_mc->graph().GetAllocations()[0].node_and_registrations[op].node.builtin_data;
  if (bp == nullptr) return false;
  const bool adj_x = bp->adj_x, adj_y = bp->adj_y;
  if (adj_x) return false;
  int32_t dl[8], dr[8], dout[8];
  const int nl = dims(l, dl), nr = dims(r, dr), no = dims(o, dout);
  if (nl != nr || nl != no || nl < 3) return false;
  for (int i = 0; i < nl - 2; ++i)
    if (dl[i] != dr[i] || dl[i] != dout[i]) return false;
  const int M = dl[nl - 2], K = dl[nl - 1];
  const int N = adj_y ? dr[nr - 2] : dr[nr - 1];
  if ((adj_y ? dr[nr - 1] : dr[nr - 2]) != K || dout[no - 2] != M || dout[no - 1] != N) return false;
  int batches = 1;
  for (int i = 0; i < nl - 2; ++i) batches *= dl[i];
  return fp_bmm_view_ok(batches, M, K, N, adj_y, view_of(l), view_of(r), view_of(o));
}

struct Saved {
  int t[6];
  int16_t first[6], last[6];
  uint8_t virt[6], skip[6], has_view[6], has_post[6];
  FpView view[6];
  FpPost post[6];
  int n;
};
void save(Saved& s, int t) {
  const int i = s.n++;
  s.t[i] = t; s.first[i] = g_first[t]; s.last[i] = g_last[t]; s.virt[i] = g_virtual[t];
  s.skip[i] = g_skip[t]; s.has_view[i] = g_has_view[t]; s.view[i] = g_view[t];
  s.has_post[i] = g_has_post[t]; s.post[i] = g_post[t];
}
void restore(const Saved& s) {
  for (int i = s.n - 1; i >= 0; --i) {
    const int t = s.t[i];
    g_first[t] = s.first[i]; g_last[t] = s.last[i]; g_virtual[t] = s.virt[i];
    g_skip[t] = s.skip[i]; g_has_view[t] = s.has_view[i]; g_view[t] = s.view[i];
    g_has_post[t] = s.has_post[i]; g_post[t] = s.post[i];
  }
}

// consumers of t that are batch matmuls; false if t has another kind of consumer
bool bmm_consumers(int t, int* last_op) {
  const int nops = g_sg->operators()->size();
  int found = 0, last = -1;
  for (int i = 0; i < nops; ++i) {
    const auto* v = g_sg->operators()->Get(i)->inputs();
    for (unsigned k = 0; k < v->size(); ++k) {
      if (v->Get(k) != t) continue;
      if (g_opcode[i] != tflite::BuiltinOperator_BATCH_MATMUL || k > 1) return false;
      ++found; last = i;
    }
  }
  *last_op = last;
  return found > 0 && !g_output[t];
}
bool consumers_are(int t, int opcode) {
  const int nops = g_sg->operators()->size();
  int found = 0;
  for (int i = 0; i < nops; ++i) {
    const auto* v = g_sg->operators()->Get(i)->inputs();
    for (unsigned k = 0; k < v->size(); ++k) {
      if (v->Get(k) != t) continue;
      if (g_opcode[i] != opcode || k != 0) return false;
      ++found;
    }
  }
  return found > 0 && !g_output[t];
}
FpView contiguous(int t, int8_t* base) {
  FpView v = default_view(t);
  v.base = base;
  return v;
}
bool bmm_consumers_supported(int t) {
  const int nops = g_sg->operators()->size();
  for (int i = 0; i < nops; ++i) {
    const auto* v = g_sg->operators()->Get(i)->inputs();
    for (unsigned k = 0; k < v->size(); ++k)
      if (v->Get(k) == t && !bmm_supported(i)) return false;
  }
  return true;
}

// Pattern A: F --RESHAPE--> R [1,S,H,D] --TRANSPOSE(0,2,1,3)--> X [1,H,S,D] --> batch matmuls.
// X becomes a view of F; both copies are skipped; F stays live until the last matmul.
bool try_split(int rs) {
  const int op_arg = rs;
  const int F = op_in(rs, 0), R = op_out(rs, 0);
  if (F < 0 || R < 0 || !g_arena[F] || !g_arena[R] || g_virtual[F] || g_ncons[F] != 1 || g_output[F]) return rej("split", op_arg, 1);
  if (ev(F)->type != kTfLiteInt8 || ev(R)->type != kTfLiteInt8) return rej("split", op_arg, 2);
  const int tr = sole_consumer(R);
  if (tr < 0 || g_opcode[tr] != tflite::BuiltinOperator_TRANSPOSE || !perm_0213(op_in(tr, 1))) return rej("split", op_arg, 3);
  const int X = op_out(tr, 0);
  int32_t dR[8], dF[8];
  if (dims(R, dR) != 4 || dR[0] != 1) return rej("split", op_arg, 4);
  const int nF = dims(F, dF);
  const int S = dR[1], H = dR[2], D = dR[3];
  if (nF < 2 || dF[nF - 1] != H * D || flat(F) != S * H * D) return rej("split", op_arg, 5);
  int last = -1;
  if (!bmm_consumers(X, &last)) return rej("split", op_arg, 6);
  const int pf = g_prod[F];
  if (pf < 0 || g_opcode[pf] != tflite::BuiltinOperator_FULLY_CONNECTED || g_has_view[F]) return rej("split", op_arg, 9);
  int8_t* P = pool_alloc((uint32_t)flat(F));
  if (P == nullptr) return rej("split", op_arg, 10);
  Saved s; s.n = 0;
  save(s, F); save(s, R); save(s, X);
  // the FC writes F into P; the matmuls read the heads of P through strided views
  g_virtual[R] = g_virtual[X] = 1;
  g_skip[R] = g_skip[X] = 1;
  g_has_view[F] = 1; g_view[F] = contiguous(F, P);
  g_has_view[X] = 1;
  g_view[X].base = P; g_view[X].bstride = D; g_view[X].rstride = H * D;
  if (bmm_consumers_supported(X)) {
    if (FP_PLAN_VERBOSE) printf("FPPLAN split op%d/%d: t%d = heads of t%d (private) until op%d\n", rs, tr, X, F, last);
    return true;
  }
  restore(s);
  return rej("split", op_arg, 8);
}

// Pattern B: matmul --> Y [1,H,S,D] --TRANSPOSE(0,2,1,3)--> Z [1,S,H,D] --RESHAPE--> G [..,S,H*D].
// The matmul writes G directly (Y is a view of G); both copies are skipped.
bool try_merge(int tr) {
  const int op_arg = tr;
  const int Y = op_in(tr, 0), Z = op_out(tr, 0);
  if (Y < 0 || Z < 0 || !perm_0213(op_in(tr, 1))) return rej("merge", op_arg, 1);
  const int mm = g_prod[Y];
  if (mm < 0 || g_opcode[mm] != tflite::BuiltinOperator_BATCH_MATMUL || g_ncons[Y] != 1 || g_output[Y]) return rej("merge", op_arg, 2);
  if (!g_arena[Y] || !g_arena[Z] || g_virtual[Y]) return rej("merge", op_arg, 3);
  const int rs = sole_consumer(Z);
  if (rs < 0 || g_opcode[rs] != tflite::BuiltinOperator_RESHAPE) return rej("merge", op_arg, 4);
  const int G = op_out(rs, 0);
  if (G < 0 || !g_arena[G] || ev(G)->type != kTfLiteInt8) return rej("merge", op_arg, 5);
  int32_t dY[8], dG[8];
  if (dims(Y, dY) != 4 || dY[0] != 1) return rej("merge", op_arg, 6);
  const int H = dY[1], S = dY[2], D = dY[3];
  const int nG = dims(G, dG);
  if (nG < 2 || dG[nG - 1] != H * D || flat(G) != S * H * D) return rej("merge", op_arg, 7);
  if (!consumers_are(G, tflite::BuiltinOperator_FULLY_CONNECTED) || g_has_view[G]) return rej("merge", op_arg, 10);
  int8_t* P = pool_alloc((uint32_t)flat(G));
  if (P == nullptr) return rej("merge", op_arg, 11);
  Saved s; s.n = 0;
  save(s, Y); save(s, Z); save(s, G);
  // the matmul writes the merged heads into P, the FCs read G from P
  g_virtual[Y] = g_virtual[Z] = 1;
  g_skip[Z] = 1;                       // TRANSPOSE
  g_skip[G] = 1;                       // RESHAPE
  g_has_view[Y] = 1;
  g_view[Y].base = P; g_view[Y].bstride = D; g_view[Y].rstride = H * D;
  g_has_view[G] = 1; g_view[G] = contiguous(G, P);
  if (bmm_supported(mm)) {
    if (FP_PLAN_VERBOSE) printf("FPPLAN merge op%d/%d: op%d writes t%d heads into t%d (private)\n", tr, rs, mm, Y, G);
    return true;
  }
  restore(s);
  return rej("merge", op_arg, 8);
}

// ---------------- pattern C: matmul -> MUL(c1) -> ADD(mask) -> ADD(c2) -> SOFTMAX ----------------
const TfLiteNode& node_of(int op) { return g_mc->graph().GetAllocations()[0].node_and_registrations[op].node; }
bool scalar_const(int t) {
  const TfLiteEvalTensor* e = ev(t);
  return t >= 0 && !g_arena[t] && e != nullptr && e->data.data != nullptr && e->type == kTfLiteInt8 &&
         flat(t) == 1 && g_prod[t] < 0;
}
void mul_params(int op, tflite::ArithmeticParams* p) {
  const tflite::OpDataMul* d = (const tflite::OpDataMul*)node_of(op).user_data;
  *p = tflite::ArithmeticParams();
  p->quantized_activation_min = d->output_activation_min;
  p->quantized_activation_max = d->output_activation_max;
  p->input1_offset = -d->input1_zero_point;
  p->input2_offset = -d->input2_zero_point;
  p->output_offset = d->output_zero_point;
  p->output_multiplier = d->output_multiplier;
  p->output_shift = d->output_shift;
}
void add_params(int op, tflite::ArithmeticParams* p) {
  const tflite::OpDataAdd* d = (const tflite::OpDataAdd*)node_of(op).user_data;
  *p = tflite::ArithmeticParams();
  p->left_shift = d->left_shift;
  p->input1_offset = d->input1_offset;
  p->input1_multiplier = d->input1_multiplier;
  p->input1_shift = d->input1_shift;
  p->input2_offset = d->input2_offset;
  p->input2_multiplier = d->input2_multiplier;
  p->input2_shift = d->input2_shift;
  p->output_offset = d->output_offset;
  p->output_multiplier = d->output_multiplier;
  p->output_shift = d->output_shift;
  p->quantized_activation_min = d->output_activation_min;
  p->quantized_activation_max = d->output_activation_max;
}
void sub_params(int op, tflite::ArithmeticParams* p) {
  const tflite::OpDataSub* d = (const tflite::OpDataSub*)node_of(op).user_data;
  *p = tflite::ArithmeticParams();
  p->left_shift = d->left_shift;
  p->input1_offset = d->input1_offset;
  p->input1_multiplier = d->input1_multiplier;
  p->input1_shift = d->input1_shift;
  p->input2_offset = d->input2_offset;
  p->input2_multiplier = d->input2_multiplier;
  p->input2_shift = d->input2_shift;
  p->output_offset = d->output_offset;
  p->output_multiplier = d->output_multiplier;
  p->output_shift = d->output_shift;
  p->quantized_activation_min = d->output_activation_min;
  p->quantized_activation_max = d->output_activation_max;
}
// small elementwise op against a constant scalar -> 256-entry table (uses the runtime kernel code)
bool try_unary(int op) {
  if (g_nunary == kMaxUnary) return false;
  const int code = g_opcode[op];
  int kind;
  if (code == tflite::BuiltinOperator_ADD) kind = FP_BIN_ADD;
  else if (code == tflite::BuiltinOperator_SUB) kind = FP_BIN_SUB;
  else if (code == tflite::BuiltinOperator_MUL) kind = FP_BIN_MUL;
  else return false;
  const int i0 = op_in(op, 0), i1 = op_in(op, 1), o = op_out(op, 0);
  if (i0 < 0 || i1 < 0 || o < 0 || g_skip[o] || g_has_view[o]) return false;
  int operand;
  if (scalar_const(i1) && !scalar_const(i0)) operand = 0;
  else if (scalar_const(i0) && !scalar_const(i1)) operand = 1;
  else return false;
  const int x = operand == 0 ? i0 : i1, c = operand == 0 ? i1 : i0;
  if (ev(x)->type != kTfLiteInt8 || ev(o)->type != kTfLiteInt8 || flat(x) != flat(o) || flat(o) > 4096) return false;
  if (g_has_view[x]) return false;
  tflite::ArithmeticParams p;
  if (kind == FP_BIN_ADD) add_params(op, &p);
  else if (kind == FP_BIN_SUB) sub_params(op, &p);
  else mul_params(op, &p);
  int8_t xs[256], cs[1] = {ev(c)->data.int8[0]};
  for (int v = 0; v < 256; ++v) xs[v] = (int8_t)v;   // index = (uint8)value
  const int32_t d256[1] = {256}, d1[1] = {1};
  const tflite::RuntimeShape sx(1, d256), sc(1, d1);
  int8_t* tab = g_unary_tab[g_nunary];
  const bool ok = operand == 0 ? fp_binary_int8(kind, p, sx, xs, sc, cs, sx, tab)
                               : fp_binary_int8(kind, p, sc, cs, sx, xs, sx, tab);
  if (!ok) return false;
  g_unary_of[o] = (int16_t)(g_nunary + 1);
  g_unary_operand[o] = (uint8_t)operand;
  ++g_nunary;
  return true;
}

// out[i] = op(x[i], y) or op(y, x[i]) (x_first tells which operand x is)
void eval_vs_scalar(bool is_mul, int op, const int8_t* x, int8_t y, bool x_first, int8_t* out) {
  int8_t ys[256];
  memset(ys, y, sizeof(ys));
  tflite::ArithmeticParams p;
  if (is_mul) {
    mul_params(op, &p);
    tflite::reference_integer_ops::MulElementwise(256, p, x_first ? x : ys, x_first ? ys : x, out);
  } else {
    add_params(op, &p);
    tflite::reference_integer_ops::AddElementwise(256, p, x_first ? x : ys, x_first ? ys : x, out);
  }
}
bool try_chain(int mop) {
  if (!FP_GEMM_V14 || g_nchains == kMaxChains) return false;
  int S, C1;
  bool s_first;
  const int i0 = op_in(mop, 0), i1 = op_in(mop, 1);
  if (i0 >= 0 && g_arena[i0] && scalar_const(i1)) { S = i0; C1 = i1; s_first = true; }
  else if (i1 >= 0 && g_arena[i1] && scalar_const(i0)) { S = i1; C1 = i0; s_first = false; }
  else return false;
  const int mm = g_prod[S];
  if (mm < 0 || g_opcode[mm] != tflite::BuiltinOperator_BATCH_MATMUL || g_ncons[S] != 1 || g_output[S] ||
      g_virtual[S] || ev(S)->type != kTfLiteInt8 || g_has_view[S])
    return false;
  int32_t dS[8];
  const int nS = dims(S, dS);
  const int N = dS[nS - 1];
  const int T1 = op_out(mop, 0);
  const int a1 = sole_consumer(T1);
  if (a1 < 0 || g_opcode[a1] != tflite::BuiltinOperator_ADD) return false;
  const bool t1_first = op_in(a1, 0) == T1;
  const int M = t1_first ? op_in(a1, 1) : op_in(a1, 0);
  if (M < 0 || M == T1 || ev(M)->type != kTfLiteInt8 || flat(M) != N || g_first[M] >= mm) return false;
  { int32_t dM[8]; const int nM = dims(M, dM); if (dM[nM - 1] != N) return false; }
  const int T2 = op_out(a1, 0);
  const int a2 = sole_consumer(T2);
  if (a2 < 0 || g_opcode[a2] != tflite::BuiltinOperator_ADD) return false;
  const bool t2_first = op_in(a2, 0) == T2;
  const int C2 = t2_first ? op_in(a2, 1) : op_in(a2, 0);
  if (!scalar_const(C2)) return false;
  const int T3 = op_out(a2, 0);
  const int sm = sole_consumer(T3);
  if (sm < 0 || g_opcode[sm] != tflite::BuiltinOperator_SOFTMAX) return false;
  const int fS = flat(S);
  if (flat(T1) != fS || flat(T2) != fS || flat(T3) != fS || ev(T1)->type != kTfLiteInt8 ||
      ev(T2)->type != kTfLiteInt8 || ev(T3)->type != kTfLiteInt8)
    return false;
  int8_t* P = pool_alloc((uint32_t)fS);
  if (P == nullptr) return false;
  Saved s; s.n = 0;
  save(s, S); save(s, T1); save(s, T2); save(s, T3);
  // the matmul writes the fused result into P, the softmax reads it from there
  g_virtual[T1] = g_virtual[T2] = g_virtual[T3] = 1;
  g_skip[T1] = g_skip[T2] = g_skip[T3] = 1;
  g_has_view[S] = 1; g_view[S] = contiguous(S, P);
  g_has_view[T3] = 1; g_view[T3] = contiguous(T3, P);
  g_has_post[S] = 1;
  g_post[S].table = g_tall[g_nchains]; g_post[S].mask = (const int8_t*)ev(M)->data.data; g_post[S].n = N;
  g_post_maskt[S] = (int16_t)M;
  if (!bmm_supported(mm)) { restore(s); return false; }
  // the fused table over (mask value, x)
  int8_t xs[256], t1v[256], t2v[256];
  for (int x = 0; x < 256; ++x) xs[x] = (int8_t)x;   // index = (uint8)value
  eval_vs_scalar(true, mop, xs, ev(C1)->data.int8[0], s_first, t1v);
  int8_t* tab = g_tall[g_nchains];
  for (int m = 0; m < 256; ++m) {
    eval_vs_scalar(false, a1, t1v, (int8_t)m, t1_first, t2v);
    eval_vs_scalar(false, a2, t2v, ev(C2)->data.int8[0], t2_first, tab + 256 * m);
  }
  g_chain_S[g_nchains] = (int16_t)S; g_chain_sm[g_nchains] = (int16_t)sm; g_chain_mm[g_nchains] = (int16_t)mm;
  ++g_nchains;
  if (FP_PLAN_VERBOSE) printf("FPPLAN chain op%d..%d: op%d writes t%d through a per-column table (mask t%d)\n", mop, a2, mm, S, M);
  return true;
}

// ---------------- pattern E: LayerNorm (ten ops) -> NPU LayerNorm engine ----------------
// ops reading t (pos: input position), at most n recorded; returns the total count
int consumers(int t, int* ops, int* pos, int n) {
  const int nops = g_sg->operators()->size();
  int c = 0;
  for (int i = 0; i < nops; ++i) {
    const auto* v = g_sg->operators()->Get(i)->inputs();
    for (unsigned k = 0; k < v->size(); ++k)
      if (v->Get(k) == t) { if (c < n) { ops[c] = i; pos[c] = (int)k; } ++c; }
  }
  return c;
}
bool const_vec(int t, int n) {
  const TfLiteEvalTensor* e = ev(t);
  return t >= 0 && !g_arena[t] && e != nullptr && e->data.data != nullptr && e->type == kTfLiteInt8 &&
         flat(t) == n && g_prod[t] < 0;
}
int other_in(int op, int t) { return op_in(op, 0) == t ? op_in(op, 1) : op_in(op, 0); }
bool mean_last_axis(int m, int x) {
  const int ax = op_in(m, 1);
  const TfLiteEvalTensor* a = ev(ax);
  if (a == nullptr || a->type != kTfLiteInt32 || flat(ax) != 1) return false;
  int32_t d[8];
  const int n = dims(x, d);
  const int v = a->data.i32[0];
  return v == -1 || v == n - 1;
}
bool fp_sqdiff_params_of(int op, tflite::ArithmeticParams* p);
bool rsqrt_lut_of(int op, int8_t* lut);
bool try_ln(int m7) {
  if (!FP_LN || g_nln == kMaxLn) return false;
  const int x = op_in(m7, 0), mu = op_out(m7, 0);
  if (x < 0 || mu < 0 || ev(x)->type != kTfLiteInt8 || !g_arena[x] || g_has_view[x]) return false;
  int32_t dx[8];
  const int nx = dims(x, dx);
  const int C = dx[nx - 1], R = flat(x) / C;
  if (C % 4 != 0 || C > 2048 || R > 2048 || R < 1 || flat(mu) != R || !mean_last_axis(m7, x)) return false;
  if (((uintptr_t)ev(x)->data.data & 3) != 0) return false;
  int ops[4], pos[4];
  // mu -> SQUARED_DIFFERENCE(x, mu), MUL(mu, g)
  if (consumers(mu, ops, pos, 4) != 2 || g_output[mu]) return false;
  int s8 = -1, m14 = -1;
  for (int i = 0; i < 2; ++i) {
    if (g_opcode[ops[i]] == tflite::BuiltinOperator_SQUARED_DIFFERENCE) s8 = ops[i];
    else if (g_opcode[ops[i]] == tflite::BuiltinOperator_MUL) m14 = ops[i];
  }
  if (s8 < 0 || m14 < 0 || other_in(s8, mu) != x) return false;
  const int d = op_out(s8, 0);
  const int m9 = sole_consumer(d);
  if (m9 < 0 || g_opcode[m9] != tflite::BuiltinOperator_MEAN || !mean_last_axis(m9, d) || flat(d) != R * C) return false;
  const int var = op_out(m9, 0);
  const int a10 = sole_consumer(var);
  if (a10 < 0 || g_opcode[a10] != tflite::BuiltinOperator_ADD || !scalar_const(other_in(a10, var))) return false;
  const int v2 = op_out(a10, 0);
  const int r11 = sole_consumer(v2);
  if (r11 < 0 || g_opcode[r11] != tflite::BuiltinOperator_RSQRT) return false;
  const int rs = op_out(r11, 0);
  const int m12 = sole_consumer(rs);
  if (m12 < 0 || g_opcode[m12] != tflite::BuiltinOperator_MUL) return false;
  const int gamma = other_in(m12, rs);
  if (!const_vec(gamma, C)) return false;
  const int g = op_out(m12, 0);
  if (consumers(g, ops, pos, 4) != 2 || g_output[g]) return false;
  const int m13 = ops[0] == m14 ? ops[1] : ops[0];
  if ((ops[0] != m14 && ops[1] != m14) || g_opcode[m13] != tflite::BuiltinOperator_MUL || other_in(m13, g) != x ||
      other_in(m14, g) != mu)
    return false;
  const int a = op_out(m13, 0), b = op_out(m14, 0);
  const int s15 = sole_consumer(b);
  if (s15 < 0 || g_opcode[s15] != tflite::BuiltinOperator_SUB || op_in(s15, 1) != b) return false;
  const int beta = op_in(s15, 0);
  if (!const_vec(beta, C)) return false;
  const int cc = op_out(s15, 0);
  const int a16 = sole_consumer(cc);
  if (a16 < 0 || g_opcode[a16] != tflite::BuiltinOperator_ADD || sole_consumer(a) != a16 || other_in(a16, cc) != a)
    return false;
  const int y = op_out(a16, 0);
  if (y < 0 || ev(y)->type != kTfLiteInt8 || flat(y) != R * C || g_has_view[y] || !g_arena[y] ||
      ((uintptr_t)ev(y)->data.data & 3) != 0)
    return false;
  const int mids[9] = {mu, d, var, v2, rs, g, a, b, cc};
  for (int i = 0; i < 9; ++i)
    if (mids[i] < 0 || g_output[mids[i]] || ev(mids[i])->type != kTfLiteInt8) return false;
  // nothing outside the LayerNorm may run between its first and last op (the sources must still be
  // there when the engine reads them at the last op)
  {
    const int lnops[10] = {m7, s8, m9, a10, r11, m12, m13, m14, s15, a16};
    for (int i = m7; i <= a16; ++i) {
      bool in = false;
      for (int k = 0; k < 10; ++k) in = in || lnops[k] == i;
      if (!in) return false;
    }
  }
  // residual ADD in front: x = ADD(pa, pb) used only by this LayerNorm -> fused (add mode)
  int a0 = g_prod[x];
  bool addm = false;
  int ta_id = x, tb_id = -1;
  const int8_t* srcA = (const int8_t*)ev(x)->data.data;
  const int8_t* srcB = srcA;
  if (a0 >= 0 && a0 == m7 - 1 && g_opcode[a0] == tflite::BuiltinOperator_ADD && !g_output[x]) {
    int cops[4], cpos[4];
    const int pa = op_in(a0, 0), pb = op_in(a0, 1);
    const bool cons_ok = consumers(x, cops, cpos, 4) == 3;
    const bool shapes_ok = pa >= 0 && pb >= 0 && flat(pa) == R * C && flat(pb) == R * C &&
                           ev(pa)->type == kTfLiteInt8 && ev(pb)->type == kTfLiteInt8;
    if (cons_ok && shapes_ok) {
      const FpView va = view_of(pa), vb = view_of(pb);
      const bool contig = va.rstride == C && vb.rstride == C;   // (default views are contiguous)
      if (contig && (((uintptr_t)va.base | (uintptr_t)vb.base) & 3) == 0) {
        addm = true; srcA = va.base; srcB = vb.base; ta_id = pa; tb_id = pb;
      }
    }
  }
  // bitstream v50+: the engine is add mode only (the residual ADD has its own requantizers running
  // ahead of the rest), rows of at least 64 columns
  if (!addm || C < 64) return false;
  // embedding GATHER feeding the residual ADD: the engine reads the table rows by index
  int gop = -1, gsh = -1;
  int32_t gV = 0;
  const int8_t* gtab = nullptr;
  if (FP_LN_GATHER && addm && R <= 128 && (C & (C - 1)) == 0) {
    for (int k = 0; k < 2 && gop < 0; ++k) {
      const int pt = op_in(a0, k), go = g_prod[pt];
      if (go < 0 || g_opcode[go] != tflite::BuiltinOperator_GATHER || g_output[pt] || sole_consumer(pt) != a0 ||
          g_has_view[pt])
        continue;
      const auto* gp = (const TfLiteGatherParams*)node_of(go).builtin_data;
      const int tab = op_in(go, 0), ids = op_in(go, 1);
      int32_t dt[8];
      if (gp == nullptr || gp->axis != 0 || gp->batch_dims != 0 || tab < 0 || ids < 0 || dims(tab, dt) != 2 ||
          dt[1] != C || dt[0] > 65536 || ev(tab)->type != kTfLiteInt8 || ev(ids)->type != kTfLiteInt32 ||
          flat(ids) != R || g_prod[tab] >= 0 || ((uintptr_t)ev(tab)->data.data & 3) != 0)
        continue;
      gop = go; gV = dt[0]; gtab = (const int8_t*)ev(tab)->data.data;
      gsh = 0;
      while ((1 << gsh) < C) ++gsh;
      if (k == 1) {   // the gathered operand is the engine's a
        const int8_t* t = srcA; srcA = srcB; srcB = t;
        const int ti = ta_id; ta_id = tb_id; tb_id = ti;
      }
    }
  }
  // the engine writes y row by row behind its reads: y must not start inside a source
  {
    const uintptr_t y0 = (uintptr_t)ev(y)->data.data, y1 = y0 + (uintptr_t)(R * C);
    const int8_t* srcs[2] = {srcA, srcB};
    for (int k = 0; k < (addm ? 2 : 1); ++k) {
      const uintptr_t s0 = (uintptr_t)srcs[k], s1 = s0 + (uintptr_t)(R * C);
      if (y0 > s0 && y0 < s1) return false;
      (void)y1;
    }
  }
  // gamma as indices into the list of its distinct values; pair mode: the distinct (beta, gamma
  // index) pairs and the pair of every column
  static uint8_t gidx[2048], glist[256], pbet[512], pgix[512];
  static uint16_t pcol[2048];
  int ng = 0, np = 0;
  {
    const int8_t* ga = (const int8_t*)ev(gamma)->data.data;
    const int8_t* be = (const int8_t*)ev(beta)->data.data;
    int idx[256];
    for (int v = 0; v < 256; ++v) idx[v] = -1;
    for (int c = 0; c < C; ++c) {
      const uint8_t g = (uint8_t)ga[c];
      if (idx[g] < 0) { idx[g] = ng; glist[ng] = g; ++ng; }
      gidx[c] = (uint8_t)idx[g];
    }
    static int16_t pix[65536];
    bool ok = FP_LN_PAIRS && addm && gop < 0 && C >= 64 && C <= 1024 && (C & 3) == 0;
    if (ok) {
      memset(pix, 0xFF, sizeof(pix));
      for (int c = 0; c < C && ok; ++c) {
        const int key = (uint8_t)be[c] | (gidx[c] << 8);
        if (pix[key] < 0) {
          if (np == 512) { ok = false; break; }
          pix[key] = (int16_t)np; pbet[np] = (uint8_t)be[c]; pgix[np] = (uint8_t)(gidx[c] ^ 0x80); ++np;
        }
        pcol[c] = (uint16_t)pix[key];
      }
    }
    // worth it when the pass gets clearly shorter (the descriptor grows by 2 PW + C / 4 words)
    if (!ok || (np + 3) / 4 + 8 > C / 4) np = 0;
  }
  const uint32_t pw = (uint32_t)((np + 3) / 4);
  if (FP_PLAN_VERBOSE && addm) printf("FPPLAN ln C=%d gamma %d pairs %d (%u words)\n", C, ng, np, (unsigned)pw);
  // ---- descriptor ----
  const uint32_t dwords = FP_LN_DESC_WORDS(C) + (pw ? 2u * pw + (uint32_t)C / 4u : 0u) + (gop >= 0 ? (uint32_t)R : 0u);
  uint32_t* D = (uint32_t*)pool_alloc(dwords * 4u);
  if (D == nullptr) return false;
  memset(D, 0, dwords * 4u);
  static FpBinDesc bd;
  tflite::ArithmeticParams p;
  auto put_rq = [&](int i, const FpBinDesc& q) {
    D[0xA40 + 4 * i] = (uint32_t)q.om;
    D[0xA41 + 4 * i] = (uint32_t)(q.ols | (q.ors << 8));
    D[0xA42 + 4 * i] = (uint32_t)q.ooff;
    D[0xA43 + 4 * i] = ((uint32_t)(q.amax & 0xFFFF) << 16) | (uint32_t)(q.amin & 0xFFFF);
  };
  auto put_off = [&](int i, int32_t o1, int32_t o2) {
    D[0xA5C + i] = (uint32_t)(o1 & 0x1FF) | ((uint32_t)(o2 & 0x1FF) << 16);
  };
  // SQUARED_DIFFERENCE (x side in LA8)
  if (!fp_sqdiff_params_of(s8, &p) || !fp_bin_desc(FP_BIN_SQDIFF, p, &bd)) return false;
  const bool x1 = op_in(s8, 0) == x;
  int32_t ma = 0, mb = 0;
  for (int v = 0; v < 256; ++v) {
    const int32_t la = x1 ? bd.lut1[v] : bd.lut2[v], lb = x1 ? bd.lut2[v] : bd.lut1[v];
    D[0x000 + v] = (uint32_t)la; D[0x400 + v] = (uint32_t)lb;
    const int32_t aa = la < 0 ? -la : la, ab = lb < 0 ? -lb : lb;
    if (aa > ma) ma = aa;
    if (ab > mb) mb = ab;
  }
  if (ma + mb >= 65536) return false;   // the engine squares 17-bit differences
  put_rq(0, bd);
  // MUL(rs, gamma), MUL(x, g), MUL(mu, g): offsets in engine operand order
  mul_params(m12, &p); if (!fp_bin_desc(FP_BIN_MUL, p, &bd)) return false;
  put_rq(1, bd); if (op_in(m12, 0) == rs) put_off(0, bd.off1, bd.off2); else put_off(0, bd.off2, bd.off1);
  mul_params(m13, &p); if (!fp_bin_desc(FP_BIN_MUL, p, &bd)) return false;
  put_rq(2, bd); if (op_in(m13, 0) == x) put_off(1, bd.off1, bd.off2); else put_off(1, bd.off2, bd.off1);
  mul_params(m14, &p); if (!fp_bin_desc(FP_BIN_MUL, p, &bd)) return false;
  put_rq(3, bd); if (op_in(m14, 0) == mu) put_off(2, bd.off1, bd.off2); else put_off(2, bd.off2, bd.off1);
  // SUB(beta, b)
  sub_params(s15, &p); if (!fp_bin_desc(FP_BIN_SUB, p, &bd)) return false;
  for (int v = 0; v < 256; ++v) { D[0x100 + v] = (uint32_t)bd.lut1[v]; D[0x500 + v] = (uint32_t)bd.lut2[v]; }
  put_rq(4, bd);
  // ADD(a, cc) (a side in LA16)
  add_params(a16, &p); if (!fp_bin_desc(FP_BIN_ADD, p, &bd)) return false;
  const bool a1 = op_in(a16, 0) == a;
  for (int v = 0; v < 256; ++v) {
    D[0x200 + v] = (uint32_t)(a1 ? bd.lut1[v] : bd.lut2[v]);
    D[0x600 + v] = (uint32_t)(a1 ? bd.lut2[v] : bd.lut1[v]);
  }
  put_rq(5, bd);
  // ADD(pa, pb) in front, on the engine's own two requantizers (bitstream v50+): the sum of the two
  // table values times the multiplier, with the rounding of its low 4 bits from the table Z
  //   out = floor((raw * M + 2^30 + 2^(rs + 30) - neg * 2^31) / 2^(31 + rs)),  neg = raw < 0
  //   Z[{neg, rl}] = floor((rl * M + 2^30 - neg * 2^31) / 16),  rl = raw & 15
  {
    add_params(a0, &p); if (!fp_bin_desc(FP_BIN_ADD, p, &bd)) return false;
    // (operands swapped when the gathered one was the second input: ADD is symmetric in its tables)
    const bool sw = gop >= 0 && op_in(a0, 1) == op_out(gop, 0);
    int32_t m1 = 0, m2 = 0;
    for (int v = 0; v < 256; ++v) {
      D[0x300 + v] = (uint32_t)(sw ? bd.lut2[v] : bd.lut1[v]);
      D[0x700 + v] = (uint32_t)(sw ? bd.lut1[v] : bd.lut2[v]);
      const int32_t a1v = bd.lut1[v] < 0 ? -bd.lut1[v] : bd.lut1[v], a2v = bd.lut2[v] < 0 ? -bd.lut2[v] : bd.lut2[v];
      if (a1v > m1) m1 = a1v;
      if (a2v > m2) m2 = a2v;
    }
    // what the two-DSP unit covers (everything else stays on the CPU kernels)
    if (bd.ols != 0 || bd.ors < 16 || bd.ors > 19 || bd.om < (1 << 30) || bd.ooff < -255 || bd.ooff > 255 ||
        bd.amin != -128 || bd.amax != 127 || (int64_t)m1 + m2 >= (1 << 28))
      return false;
    put_rq(6, bd);
    for (int neg = 0; neg < 2; ++neg)
      for (int rl = 0; rl < 16; ++rl)
        D[FP_LN_ZT + neg * 16 + rl] =
            (uint32_t)(int32_t)(((int64_t)rl * bd.om + (1ll << 30) - neg * (1ll << 31)) >> 4);
  }
  // MEAN thresholds
  const tflite::OpDataReduce* r7 = (const tflite::OpDataReduce*)node_of(m7).user_data;
  const tflite::OpDataReduce* r9 = (const tflite::OpDataReduce*)node_of(m9).user_data;
  fp_mean_thresholds(r7->input_zp, r7->input_scale, r7->output_zp, r7->output_scale, C, (int32_t*)&D[0x800]);
  fp_mean_thresholds(r9->input_zp, r9->input_scale, r9->output_zp, r9->output_scale, C, (int32_t*)&D[0x900]);
  // RSQ = RSQRT(ADD(var, eps)) as one table
  {
    tflite::ArithmeticParams pa;
    add_params(a10, &pa);
    int8_t xs[256], cs[1] = {ev(other_in(a10, var))->data.int8[0]}, t10[256], rl[256];
    for (int v = 0; v < 256; ++v) xs[v] = (int8_t)v;
    const int32_t d256[1] = {256}, d1[1] = {1};
    const tflite::RuntimeShape sx(1, d256), sc(1, d1);
    const bool ok = op_in(a10, 0) == var ? fp_binary_int8(FP_BIN_ADD, pa, sx, xs, sc, cs, sx, t10)
                                         : fp_binary_int8(FP_BIN_ADD, pa, sc, cs, sx, xs, sx, t10);
    if (!ok || !rsqrt_lut_of(r11, rl)) return false;
    uint8_t* q = (uint8_t*)&D[0xA00];
    for (int v = 0; v < 256; ++v) q[v] = (uint8_t)rl[(uint8_t)t10[v]];
#ifdef FP_LN_PROBE
    {
      int lo = 255, hi = 0, nd = 0; uint32_t seen[8] = {0};
      for (int v = 0; v < 256; ++v) { lo = q[v] < lo ? q[v] : lo; hi = q[v] > hi ? q[v] : hi;
        if (!(seen[q[v] >> 5] & (1u << (q[v] & 31)))) { seen[q[v] >> 5] |= 1u << (q[v] & 31); ++nd; } }
      // the variance values the T2 thresholds can produce: v = #{T2[i] <= sum} - 128 over sums of R x int8
      const int32_t* T2 = (const int32_t*)&D[0x900];
      int vmin = 127, vmax = -128;
      const int32_t smin = -128 * C, smax = 127 * C;
      for (int i = 0; i < 256; ++i) { (void)i; }
      { int c0 = 0, c1 = 0; for (int i = 1; i < 256; ++i) { c0 += T2[i] <= smin; c1 += T2[i] <= smax; } vmin = c0 - 128; vmax = c1 - 128; }
      int rlo = 255, rhi = 0;
      for (int v = vmin; v <= vmax; ++v) { const int r = (int8_t)q[(uint8_t)v]; rlo = r < rlo ? r : rlo; rhi = r > rhi ? r : rhi; }
      printf("LNPROBE C=%d RSQ distinct=%d range %d..%d | var range %d..%d -> rs %d..%d\n", C, nd, (int)(int8_t)lo, (int)(int8_t)hi, vmin, vmax, rlo, rhi);
    }
#endif
  }
#ifdef FP_LN_PROBE
  {
    const int8_t* ga = (const int8_t*)ev(gamma)->data.data; const int8_t* be = (const int8_t*)ev(beta)->data.data;
    static uint8_t seenp[65536 / 8]; memset(seenp, 0, sizeof(seenp));
    uint32_t sg[8] = {0}, sb[8] = {0}; int ng = 0, nb = 0, np = 0;
    for (int c = 0; c < C; ++c) {
      const uint8_t g8 = (uint8_t)ga[c], b8 = (uint8_t)be[c]; const uint16_t pr = (uint16_t)(g8 << 8 | b8);
      if (!(sg[g8 >> 5] & (1u << (g8 & 31)))) { sg[g8 >> 5] |= 1u << (g8 & 31); ++ng; }
      if (!(sb[b8 >> 5] & (1u << (b8 & 31)))) { sb[b8 >> 5] |= 1u << (b8 & 31); ++nb; }
      if (!(seenp[pr >> 3] & (1u << (pr & 7)))) { seenp[pr >> 3] |= (uint8_t)(1u << (pr & 7)); ++np; }
    }
    printf("LNPROBE2 C=%d gamma distinct=%d beta distinct=%d pairs=%d\n", C, ng, nb, np);
  }
#endif
  {   // gamma (list index ^ 0x80), beta or the pairs, then the gamma list (T12 / T14 per list entry)
    uint8_t* gd = (uint8_t*)&D[FP_LN_GB];
    for (int c = 0; c < C; ++c) gd[c] = (uint8_t)(gidx[c] ^ 0x80);
    uint32_t gls = FP_LN_GB + (uint32_t)C / 2;
    if (pw) {
      memcpy(&D[FP_LN_GB + C / 4], pbet, (size_t)np);
      memcpy(&D[FP_LN_GB + C / 4 + pw], pgix, (size_t)np);
      memcpy(&D[FP_LN_GB + C / 4 + 2 * pw], pcol, 2 * (size_t)C);
      gls += 2 * pw + (uint32_t)C / 4;
    } else {
      memcpy(&D[FP_LN_GB + C / 4], ev(beta)->data.data, C);
    }
    memcpy(&D[gls], glist, (size_t)ng);
    D[0xA5F] = (uint32_t)((ng + 3) / 4);
  }
  // ---- rewrite ----
  for (int i = 0; i < 9; ++i) { g_skip[mids[i]] = 1; g_virtual[mids[i]] = 1; }
  if (addm) { g_skip[x] = 1; g_virtual[x] = 1; }
  LnRun& l = g_ln[g_nln];
  l.a = srcA; l.b = srcB; l.y = (int8_t*)ev(y)->data.data; l.desc = D; l.R = R; l.C = C; l.addm = addm;
  l.lanes = false; l.last_op = a16;
  l.gtab = gtab; l.gsh = gsh; l.gV = gV; l.gok = false;
  l.ta = ta_id; l.tb = tb_id; l.dqk = -1; l.a0op = addm ? a0 : -1; l.pw = (int)pw;
  g_ln_of[y] = (int16_t)(++g_nln);
  if (gop >= 0) {
    g_gather_of[op_out(gop, 0)] = (int16_t)g_nln;
    if (FP_PLAN_VERBOSE) printf("FPPLAN gather op%d fused into the layernorm (rows of %d)\n", gop, C);
  }
  if (FP_PLAN_VERBOSE) printf("FPPLAN layernorm op%d..op%d: t%d -> t%d (%dx%d)%s\n", addm ? a0 : m7, a16, x, y, R, C, addm ? " +residual add" : "");
  return true;
}

}  // namespace

bool fp_sqdiff_arith(const void* user_data, tflite::ArithmeticParams* p);   // squared_difference.cc
bool fp_rsqrt_lut(const void* user_data, int8_t* out);                       // elementwise.cc
namespace {
bool fp_sqdiff_params_of(int op, tflite::ArithmeticParams* p) { return fp_sqdiff_arith(node_of(op).user_data, p); }
bool rsqrt_lut_of(int op, int8_t* lut) { return fp_rsqrt_lut(node_of(op).user_data, lut); }
// Pattern F: FCs sharing one input (Q / K / V projections). The second runs right after the
// first (only skipped ops in between) and reuses the A the lanes hold. A later FC with the same
// input whose output is a private buffer is run right after the second (also without reloading
// A) and skipped at its own place: its input stays live (and unchanged) until it, its weights are
// constant, and nothing else touches its private output before it would have run.
bool op_skipped(int i) { const int o = op_out(i, 0); return o >= 0 && g_skip[o]; }
bool fc_job_of(int k, FpFcJob* j) {
  const int A = op_in(k, 0), Wt = op_in(k, 1), Bt = op_in(k, 2), F = op_out(k, 0);
  if (A < 0 || Wt < 0 || F < 0 || ev(A) == nullptr || ev(Wt) == nullptr || ev(F) == nullptr) return false;
  if (ev(A)->type != kTfLiteInt8 || ev(Wt)->type != kTfLiteInt8 || ev(F)->type != kTfLiteInt8) return false;
  if (Bt >= 0 && (ev(Bt) == nullptr || ev(Bt)->type != kTfLiteInt32)) return false;
  int32_t dw[8];
  if (dims(Wt, dw) != 2) return false;
  const int N = dw[0], K = dw[1];
  if (K <= 0 || flat(A) % K != 0 || flat(F) != flat(A) / K * N) return false;
  const auto* d = (const tflite::OpDataFullyConnected*)node_of(k).user_data;
  if (d == nullptr) return false;
  j->A = g_has_view[A] ? g_view[A].base : ev(A)->data.int8;
  j->T = flat(A) / K; j->K = K; j->W = ev(Wt)->data.int8; j->N = N;
  j->bias = Bt >= 0 ? ev(Bt)->data.i32 : nullptr;
  j->out = g_has_view[F] ? g_view[F].base : ev(F)->data.int8;
  j->a_off = -d->input_zero_point; j->w_off = -d->filter_zero_point;
  j->mult = d->output_multiplier; j->shift = d->output_shift; j->ooff = d->output_zero_point;
  j->amin = d->output_activation_min; j->amax = d->output_activation_max;
  j->mode = 0; j->ostride = N;
  uint32_t lda = 0, ldw = 0;
  return fp_npu_gemm_check(j->A, j->T, K, j->W, N, j->out, N, j->a_off, j->w_off, 0u, lda, ldw);
}
bool private_out(int k, int F) {
  if (!g_has_view[F] || g_prod[F] != k || g_output[F]) return false;
  const uintptr_t b = (uintptr_t)g_view[F].base;
  return b >= (uintptr_t)g_pool && b + (uintptr_t)flat(F) <= (uintptr_t)g_pool + g_pool_used;
}
// Pattern G: FC i -> FC j (only skipped ops in between), j the only reader of i's output H, j's
// K = i's N: i also writes H's columns n < lim into the lanes at byte K_i + n, and j finds them
// there (lane byte (k + K_i) mod 2048) and loads only H's columns >= lim. Nothing touches the
// lanes in between; the driver checks the lane state and falls back to a full load otherwise.
void plan_fc_forward() {
  const int nops = g_sg->operators()->size();
  for (int i = 0; i < nops && g_nlf + 2 <= kMaxLf; ++i) {
    if (g_opcode[i] != tflite::BuiltinOperator_FULLY_CONNECTED || op_skipped(i)) continue;
    const int H = op_out(i, 0);
    if (H < 0 || g_fc_extra[H] != 0 || g_lf_of[H] != 0 || g_ncons[H] != 1 || g_output[H]) continue;
    int j = i + 1;
    while (j < nops && op_skipped(j)) ++j;
    if (j >= nops || g_opcode[j] != tflite::BuiltinOperator_FULLY_CONNECTED || op_in(j, 0) != H) continue;
    FpFcJob ji, jj;
    if (!fc_job_of(i, &ji) || !fc_job_of(j, &jj)) continue;
    if (jj.A != ji.out || jj.T != ji.T || jj.K != ji.N || ji.N > 2048 || (ji.K & 3) != 0 || ji.K >= 2048) continue;
    const uint32_t lim = (uint32_t)(ji.N + ji.K <= 2048 ? ji.N : 2048 - ji.K);
    if (lim != (uint32_t)ji.N && ((ji.N & 3) != 0 || ((uintptr_t)jj.A & 3) != 0)) continue;
    g_lf[g_nlf] = FpLaneFwd{true, lim, (uint32_t)ji.K, true};   // j is the only reader of H
    g_lf_of[H] = (int8_t)(++g_nlf);
    const int F = op_out(j, 0);
    g_lf[g_nlf] = FpLaneFwd{false, lim, (uint32_t)ji.K, false};
    g_lf_of[F] = (int8_t)(++g_nlf);
    ++g_fp_plan_applied;
    if (FP_PLAN_VERBOSE) printf("FPPLAN fcforward op%d -> op%d: %u of %d columns through the lanes\n", i, j, lim, ji.N);
    i = j;
  }
}
// Pattern H: a fused LayerNorm whose output y is the input of the next op, an FC: the engine also
// writes y into the GEMM lanes and the FC keeps them (no A load).
void plan_ln_lanes() {
  const int nops = g_sg->operators()->size();
  for (int k = 0; k < g_nln; ++k) {
    LnRun& l = g_ln[k];
    if (l.R > 128 || (l.C & 3) != 0) continue;
    int j = l.last_op + 1;
    while (j < nops && op_skipped(j)) ++j;
    if (j >= nops || g_opcode[j] != tflite::BuiltinOperator_FULLY_CONNECTED) continue;
    FpFcJob jj;
    if (!fc_job_of(j, &jj) || jj.A != l.y || jj.T != l.R || jj.K != l.C) continue;
    l.lanes = true;
    g_fc_keep[op_out(j, 0)] = 1;
    ++g_fp_plan_applied;
    if (FP_PLAN_VERBOSE) printf("FPPLAN lnlanes op%d -> op%d\n", l.last_op, j);
  }
}
// Pattern I: a chain (attention scores S of QK^T, adj_y) feeding a SOFTMAX whose output P is only
// read by batch matmuls: the matmul streams every head through the softmax engine and writes P
// into a private buffer with word aligned heads (P becomes a view); the SOFTMAX op is skipped.
void plan_smg() {
  for (int c = 0; c < g_nchains && g_nsmg < kMaxChains; ++c) {
    const int S = g_chain_S[c], sm = g_chain_sm[c], mm = g_chain_mm[c];
    const int Pt = op_out(sm, 0);
    if (Pt < 0 || g_output[Pt] || g_has_view[Pt] || ev(Pt)->type != kTfLiteInt8) continue;
    const auto* bp = (const TfLiteBatchMatMulParams*)node_of(mm).builtin_data;
    if (bp == nullptr || !bp->adj_y || bp->adj_x) continue;
    int32_t d[8];
    const int nd = dims(S, d);
    if (nd < 3) continue;
    const int M = d[nd - 2], N = d[nd - 1];
    if (N < 1 || N > 128 || M < 1 || M > 4095 || flat(Pt) != flat(S)) continue;
    const int batches = flat(S) / (M * N);
    const int32_t* tab = fp_softmax_tables(node_of(sm).user_data);
    if (tab == nullptr) continue;
    int last = -1;
    if (!bmm_consumers(Pt, &last)) continue;
    const int32_t hs = (M * N + 3) & ~3;
    int8_t* P2 = pool_alloc((uint32_t)(batches * hs + 4));
    if (P2 == nullptr) continue;
    Saved sv; sv.n = 0;
    save(sv, Pt);
    g_has_view[Pt] = 1; g_view[Pt].base = P2; g_view[Pt].bstride = hs; g_view[Pt].rstride = N;
    if (!bmm_consumers_supported(Pt)) { restore(sv); continue; }
    g_skip[Pt] = 1;
    g_smg[g_nsmg] = FpSmgJob{tab, P2, hs, node_of(sm).user_data, false, 0, 0, 0};
    // the keys: the FC producing them also forwards its output to lane byte 1024 (row t = key t)
    {
      const int Xk = op_in(mm, 1);
      if (Xk >= 0 && g_has_view[Xk] && N <= 128) {
        for (int f = 0; f < g_sg->operators()->size(); ++f) {
          if (g_opcode[f] != tflite::BuiltinOperator_FULLY_CONNECTED) continue;
          const int Fk = op_out(f, 0);
          FpFcJob kj;
          if (Fk < 0 || !g_has_view[Fk] || g_view[Fk].base != g_view[Xk].base || g_lf_of[Fk] != 0 || g_nlf >= kMaxLf) continue;
          if (!fc_job_of(f, &kj) || kj.T != N || kj.N > 512 || kj.K > 1024 || g_view[Xk].rstride != kj.N) break;
          g_lf[g_nlf] = FpLaneFwd{true, (uint32_t)kj.N, 1024u};
          g_lf_of[Fk] = (int8_t)(++g_nlf);
          if (FP_PLAN_VERBOSE) printf("FPPLAN smg op%d: keys from op%d through the lanes\n", mm, f);
          break;
        }
      }
    }
    g_smg_pt[g_nsmg] = (int16_t)Pt; g_smg_mm[g_nsmg] = (int16_t)mm;
    g_smg_of[S] = (int8_t)(++g_nsmg);
    ++g_fp_plan_applied;
    if (FP_PLAN_VERBOSE) printf("FPPLAN smg op%d -> op%d: %d heads %dx%d streamed into the softmax\n", mm, sm, batches, M, N);
  }
}
// Pattern J: the PV matmul after a streamed softmax. The softmax also leaves every head's
// probabilities in the lanes (head h at lane byte 128 + h * kp, rows padded to kp with P's zero
// point, so those terms vanish), the early V projection writes V^T (rows of kp), and the PV runs
// per head without loading A: lanes = P_h (rot), W = V^T rows of head h.
void plan_pv_lanes() {
  const int nops = g_sg->operators()->size();
  for (int i = 0; i < g_nsmg; ++i) {
    const int Pt = g_smg_pt[i];
    int pv = -1, n = 0;
    for (int o = 0; o < nops; ++o) {
      const auto* v = g_sg->operators()->Get(o)->inputs();
      for (unsigned k = 0; k < v->size(); ++k) if (v->Get(k) == Pt) { pv = (k == 0) ? o : -2; ++n; }
    }
    if (n != 1 || pv < 0 || g_opcode[pv] != tflite::BuiltinOperator_BATCH_MATMUL) continue;
    const auto* bp = (const TfLiteBatchMatMulParams*)node_of(pv).builtin_data;
    if (bp == nullptr || bp->adj_x || bp->adj_y) continue;
    const int Xv = op_in(pv, 1), O = op_out(pv, 0);
    if (Xv < 0 || O < 0 || !g_has_view[Xv] || !g_has_view[O]) continue;
    int32_t dp[8], dx[8];
    const int np = dims(Pt, dp), nx = dims(Xv, dx);
    if (np < 3 || nx != np) continue;
    const int M = dp[np - 2], K = dp[np - 1], D = dx[nx - 1];
    const int H = flat(Pt) / (M * K);
    if (dx[nx - 2] != K || M > 128) continue;
    const uint32_t kp = (uint32_t)((K + 3) & ~3), lb0 = 128;
    int32_t dq[8];
    const int nq = dims(op_in(g_smg_mm[i], 0), dq);
    if (dq[nq - 1] > (int)lb0 || lb0 + (uint32_t)H * kp > 2048u) continue;
    int jv = -1;
    for (int k = 0; k < g_njobs; ++k)
      if (g_jobs[k].out == g_view[Xv].base && g_jobs[k].T == K && g_jobs[k].N == H * D && g_jobs[k].mode == 0) jv = k;
    if (jv < 0) continue;
    const auto* q = g_sg->tensors()->Get(Pt)->quantization();
    if (q == nullptr || q->zero_point() == nullptr || q->zero_point()->size() < 1) continue;
    const int zp = (int)q->zero_point()->Get(0);
    int8_t* VT = pool_alloc((uint32_t)(H * D) * kp + 4u);
    if (VT == nullptr) continue;
    FpFcJob vj = g_jobs[jv];
    vj.out = VT; vj.mode = FP_GEMM_TMODE; vj.ostride = (int)kp;
    uint32_t lda = 0, ldw = 0;
    if (!fp_npu_gemm_check(vj.A, vj.T, vj.K, vj.W, vj.N, vj.out, vj.ostride, vj.a_off, vj.w_off, FP_GEMM_TMODE, lda, ldw))
      continue;
    g_jobs[jv] = vj;
    g_smg[i].lanes = true; g_smg[i].lb0 = lb0; g_smg[i].kp = kp; g_smg[i].pad = zp;
    g_pv[g_npv] = FpPvJob{g_smg[i].out, g_smg[i].hstride, VT, (int32_t)((uint32_t)D * kp), lb0, kp, nullptr, 0, 0};
    // the output (merged heads G, rows of H * D) also into the lanes for the next op, an FC on G
    {
      const uint32_t fb0 = lb0 + (uint32_t)H * kp;
      int f = pv + 1;
      while (f < nops && op_skipped(f)) ++f;
      FpFcJob fj;
      if (f < nops && g_opcode[f] == tflite::BuiltinOperator_FULLY_CONNECTED && fc_job_of(f, &fj) &&
          fj.A == g_view[O].base && fj.T == M && fj.K == H * D && fb0 + (uint32_t)(H * D) <= 2048u &&
          (fb0 & 3) == 0 && g_view[O].rstride == H * D && g_view[O].bstride == D && g_nlf < kMaxLf &&
          g_lf_of[op_out(f, 0)] == 0 && !g_fc_keep[op_out(f, 0)]) {
        g_pv[g_npv].fwd_out = fj.A; g_pv[g_npv].fwd_n = H * D; g_pv[g_npv].fwd_base0 = fb0;
        g_lf[g_nlf] = FpLaneFwd{false, (uint32_t)(H * D), fb0};
        g_lf_of[op_out(f, 0)] = (int8_t)(++g_nlf);
        if (FP_PLAN_VERBOSE) printf("FPPLAN pvlanes op%d -> op%d: output through the lanes\n", pv, f);
      }
    }
    g_pv_smg[g_npv] = (int16_t)i; g_pv_vjob[g_npv] = (int16_t)jv; g_pv_out[g_npv] = (int16_t)O;
    g_pv[g_npv].dqk_on = false; g_pv[g_npv].dqk_P = nullptr; g_pv[g_npv].dqk_vjob = nullptr;
    g_pv_of[O] = (int8_t)(++g_npv);
    ++g_fp_plan_applied;
    if (FP_PLAN_VERBOSE) printf("FPPLAN pvlanes op%d: P in the lanes, V^T from the early V job (kp %u)\n", pv, kp);
  }
}
// The graph output only depends on token 0 of the last LayerNorm (STRIDED_SLICE of row 0): the
// last layer's attention (query rows), output projection, LayerNorms and FFN run on row 0 only:
//   QK^T(+softmax) -> PV -> O-FC -> LN1 -> FFN1 -> FFN2 -> LN2 -> slice
// (the K / V / Q projections keep all rows: the keys and values of every token are needed)
// TANH's op data (sw/tflm_patches kernels/tanh.cc): its int8 result table
struct FpTanhOpData { int32_t izp, irr, imul; int ils; bool lut_ready; int8_t lut[256]; };
// the pooler: STRIDED_SLICE (row 0) becomes a view, TANH after the FC its post table
uint8_t* g_fc_post[kMaxTensors];
void plan_tail(int s, int x, int o) {
  const int fc = sole_consumer(o);
  if (fc < 0 || g_opcode[fc] != tflite::BuiltinOperator_FULLY_CONNECTED || op_in(fc, 0) != o || g_has_view[o] ||
      ((uintptr_t)ev(x)->data.data & 3) != 0)
    return;
  g_has_view[o] = 1; g_view[o] = contiguous(o, (int8_t*)ev(x)->data.data); g_skip[o] = 1;
  if (FP_PLAN_VERBOSE) printf("FPPLAN tail: slice op%d is a view of row 0\n", s);
  const int f = op_out(fc, 0), th = f >= 0 ? sole_consumer(f) : -1;
  if (th < 0 || g_opcode[th] != tflite::BuiltinOperator_TANH || g_output[f] || g_has_view[f]) return;
  const int u = op_out(th, 0);
  const auto* td = (const FpTanhOpData*)node_of(th).user_data;
  if (u < 0 || td == nullptr || !td->lut_ready || ev(u)->type != kTfLiteInt8 || flat(u) != flat(f) || g_output[u] ||
      g_has_view[u] || ((uintptr_t)ev(u)->data.data & 3) != 0 || flat(f) > 2048)
    return;
  uint8_t* blk = (uint8_t*)pool_alloc(1024u + (uint32_t)flat(f) + 4u);
  if (blk == nullptr) return;
  for (int c = 0; c < 4; ++c) memcpy(blk + 256 * c, td->lut, 256);
  memset(blk + 1024, 0, (size_t)flat(f));
  g_has_view[f] = 1; g_view[f] = contiguous(f, (int8_t*)ev(u)->data.data); g_skip[u] = 1;
  g_fc_post[f] = blk;
  if (FP_PLAN_VERBOSE) printf("FPPLAN tail: tanh op%d as the post table of op%d\n", th, fc);
}
int skip_views_back(int t) {   // through RESHAPE / TRANSPOSE ops the plan turned into views
  for (int n = 0; n < 4 && t >= 0; ++n) {
    const int p = g_prod[t];
    if (p < 0 || !g_skip[t] || (g_opcode[p] != tflite::BuiltinOperator_RESHAPE &&
                                g_opcode[p] != tflite::BuiltinOperator_TRANSPOSE)) break;
    t = op_in(p, 0);
  }
  return t;
}
void plan_cls_only() {
  if (!FP_CLS_ONLY) return;
  const int nops = g_sg->operators()->size();
  for (int s = 0; s < nops; ++s) {
    if (g_opcode[s] != tflite::BuiltinOperator_STRIDED_SLICE) continue;
    const int x = op_in(s, 0), o = op_out(s, 0);
    int32_t dx[8];
    int32_t dout[8];
    const int no = o >= 0 ? dims(o, dout) : 0;
    if (x < 0 || o < 0 || dims(x, dx) != 3 || dx[0] != 1 || flat(o) != dx[2] || no < 1 || dout[no - 1] != dx[2] ||
        sole_consumer(x) != s || g_output[x])
      continue;
    // begin all 0, strides all 1: the C output elements are the first C, i.e. row 0
    bool ok = true;
    for (int k = 1; k <= 3 && ok; ++k) {
      const int c = op_in(s, k);
      const TfLiteEvalTensor* e = c >= 0 ? ev(c) : nullptr;
      if (e == nullptr || e->type != kTfLiteInt32 || g_arena[c] || flat(c) != 3) { ok = false; break; }
      for (int i = 0; i < 3; ++i) if (e->data.i32[i] != (k == 3 ? 1 : 0) && k != 2) ok = false;
    }
    if (!ok || g_ln_of[x] == 0) continue;
    LnRun& l2 = g_ln[g_ln_of[x] - 1];
    if (!l2.addm || l2.ta < 0 || l2.tb < 0) continue;
    // LN2(a, b): one is LN1's output, the other FFN2's
    const int y1 = g_ln_of[l2.ta] ? l2.ta : l2.tb, f2 = y1 == l2.ta ? l2.tb : l2.ta;
    if (g_ln_of[y1] == 0) continue;
    const int f2op = g_prod[f2];
    if (f2op < 0 || g_opcode[f2op] != tflite::BuiltinOperator_FULLY_CONNECTED || g_output[f2] || g_ncons[f2] != 1) continue;
    const int f1 = op_in(f2op, 0), f1op = f1 >= 0 ? g_prod[f1] : -1;
    if (f1op < 0 || g_opcode[f1op] != tflite::BuiltinOperator_FULLY_CONNECTED || g_output[f1] || g_ncons[f1] != 1 ||
        op_in(f1op, 0) != y1 || g_ncons[y1] != 2 || g_output[y1])
      continue;
    LnRun& l1 = g_ln[g_ln_of[y1] - 1];
    if (!l1.addm || l1.ta < 0 || l1.tb < 0) continue;
    // LN1(a, b): one is the output projection's, the other the residual (all rows, row 0 read)
    int oo = -1;
    for (int k = 0; k < 2; ++k) {
      const int t = k == 0 ? l1.ta : l1.tb, p = g_prod[t];
      if (p >= 0 && g_opcode[p] == tflite::BuiltinOperator_FULLY_CONNECTED && g_ncons[t] == 1 && !g_output[t]) oo = t;
    }
    if (oo < 0) continue;
    const int oop = g_prod[oo];
    const int pvo = skip_views_back(op_in(oop, 0));
    if (pvo < 0 || g_pv_of[pvo] == 0) continue;
    const int pvop = g_prod[pvo];
    // the probabilities: SOFTMAX <- ADD <- ADD <- MUL <- BATCH_MATMUL (scores, the streamed softmax)
    int sc = op_in(pvop, 0);
    for (int n = 0; n < 5 && sc >= 0 && g_smg_of[sc] == 0; ++n) {
      const int p = g_prod[sc];
      if (p < 0) { sc = -1; break; }
      const int c = g_opcode[p];
      if (c != tflite::BuiltinOperator_SOFTMAX && c != tflite::BuiltinOperator_ADD && c != tflite::BuiltinOperator_MUL) { sc = -1; break; }
      sc = op_in(p, 0);
    }
    if (sc < 0 || g_smg_of[sc] == 0) continue;
    g_rows[sc] = 1; g_rows[pvo] = 1; g_rows[oo] = 1; g_rows[f1] = 1; g_rows[f2] = 1;
    l1.R = 1; l2.R = 1;
    plan_tail(s, x, o);
    ++g_fp_plan_applied;
    if (FP_PLAN_VERBOSE) printf("FPPLAN cls-only: op%d .. op%d run on row 0 (slice op%d)\n", g_prod[sc], g_prod[x], s);
    return;
  }
}
// Dead QK: when the table mapping a score to the softmax input (MUL / ADD mask / ADD) is constant
// for the mask values present, every probability row is the same constant row: the Q and K
// projections and QK^T + softmax are not needed, P is that row (decided per inference after the
// mask is computed; otherwise the layer runs normally).
int fc_of_view(int t) {   // the FC whose private output buffer the view t points into
  if (t < 0 || !g_has_view[t]) return -1;
  for (int f = 0; f < g_sg->operators()->size(); ++f) {
    if (g_opcode[f] != tflite::BuiltinOperator_FULLY_CONNECTED) continue;
    const int F = op_out(f, 0);
    if (F >= 0 && g_has_view[F] && g_view[F].base == g_view[t].base) return f;
  }
  return -1;
}
void plan_dqk() {
  if (!FP_DQK) return;
  for (int n = 0; n < g_npv && g_ndqk < kMaxChains; ++n) {
    const int i = g_pv_smg[n], mm = g_smg_mm[i];
    const int S = op_out(mm, 0);
    if (S < 0 || !g_has_post[S] || g_post[S].table == nullptr || g_post_maskt[S] < 0) continue;
    const int qop = fc_of_view(op_in(mm, 0)), kop = fc_of_view(op_in(mm, 1));
    if (qop < 0 || kop < 0 || qop == kop) continue;
    // the V projection job must be the one run after the Q FC (or the K FC)
    const int Fq = op_out(qop, 0), Fk = op_out(kop, 0);
    const int vj = g_pv_vjob[n];
    if (vj < 0 || !((g_fc_extra[Fq] == vj + 1) || (g_fc_extra[Fk] == vj + 1))) continue;
    if (g_fc_extra[Fq] != 0 && g_fc_extra[Fq] != vj + 1) continue;
    if (g_fc_extra[Fk] != 0 && g_fc_extra[Fk] != vj + 1) continue;
    int32_t dp[8];
    const int Pt = g_smg_pt[i], np = dims(Pt, dp);
    const int M = dp[np - 2], N = dp[np - 1];
    if (N > 128 || M > 128) continue;
    DqkLayer& d = g_dqk[g_ndqk];
    d.pv = n; d.smg = i; d.kop = kop; d.qop = qop; d.mmop = mm; d.S = S; d.M = M; d.N = N;
    d.kp = (int)g_pv[n].kp; d.pad = g_smg[i].pad;
    bool any = false;
    for (int v = 0; v < 256; ++v) {
      const int8_t* row = g_post[S].table + 256 * v;
      bool c = true;
      for (int x = 1; x < 256 && c; ++x) c = row[x] == row[0];
      d.cst_ok[v] = c; d.cst[v] = row[0]; any = any || c;
    }
    if (!any) continue;
    d.P = pool_alloc((uint32_t)(M * d.kp) + 4u);
    if (d.P == nullptr) continue;
    d.prow_valid = false;
    {   // the softmax of a constant row (any value): uniform probabilities
      int8_t x0[128];
      memset(x0, 0, sizeof(x0));
      dqk_fill(d, x0, true);
    }
    g_pv[n].dqk_P = d.P; g_pv[n].dqk_vjob = &g_jobs[vj];
    g_pv[n].dqk_row1 = false; g_pv[n].dqk_cbias = nullptr; g_pv[n].dqk_cbv = 0;
    // column sum PV: bias = (P + input_offset) * K * weights_offset for every column (P uniform)
    {
      const int O = g_pv_out[n], pvop = g_prod[O];
      const int lt = pvop >= 0 ? op_in(pvop, 0) : -1, rt = pvop >= 0 ? op_in(pvop, 1) : -1;
      const int NC = (int)(g_jobs[vj].N);
      auto zp = [&](int t) -> int {
        const auto* q = g_sg->tensors()->Get(t)->quantization();
        return (q != nullptr && q->zero_point() != nullptr && q->zero_point()->size() > 0) ? (int)q->zero_point()->Get(0) : 0;
      };
      int32_t* cb = (lt >= 0 && rt >= 0 && NC <= 512) ? (int32_t*)pool_alloc((uint32_t)NC * 4u) : nullptr;
      if (cb != nullptr) {
        const int32_t v = ((int32_t)d.P[0] - zp(lt)) * d.N * (-zp(rt));
        for (int c = 0; c < NC; ++c) cb[c] = v;
        g_pv[n].dqk_cbias = cb; g_pv[n].dqk_cbv = v;
      }
    }
    // the O projection (the next FC, on the PV output) and the LayerNorm adding it (as b; ADD is
    // symmetric: a / b and their tables are swapped when needed): one row when the layer is dead
    if (FP_DQK_ROW1) {
      const int O = g_pv_out[n], pvop = g_prod[O], nops = g_sg->operators()->size();
      int f = pvop + 1;
      while (f < nops && op_skipped(f)) ++f;
      FpFcJob fj;
      if (pvop >= 0 && f < nops && g_opcode[f] == tflite::BuiltinOperator_FULLY_CONNECTED && fc_job_of(f, &fj) &&
          fj.A == view_of(O).base && fj.mode == 0u && fj.ostride == fj.N) {
        const int Fo = op_out(f, 0);
        // the LayerNorm whose residual ADD comes first after the FC (arena buffers are reused
        // by every layer: the address alone does not identify it)
        int best = -1;
        for (int k = 0; k < g_nln; ++k) {
          const LnRun& l = g_ln[k];
          if (!l.addm || l.gtab != nullptr || l.a0op <= f) continue;
          if (best < 0 || l.a0op < g_ln[best].a0op) best = k;
        }
        LnRun* lp = best >= 0 ? &g_ln[best] : nullptr;
        if (lp != nullptr && lp->dqk < 0 && lp->C == fj.N && lp->R == fj.T && (lp->a == fj.out || lp->b == fj.out)) {
          LnRun& l = *lp;
          if (l.a == fj.out) {
            const int8_t* t = l.a; l.a = l.b; l.b = t;
            const int ti = l.ta; l.ta = l.tb; l.tb = ti;
            uint32_t* D = const_cast<uint32_t*>(l.desc);
            for (int v = 0; v < 256; ++v) { const uint32_t w = D[0x300 + v]; D[0x300 + v] = D[0x700 + v]; D[0x700 + v] = w; }
          }
          l.dqk = g_ndqk;
          g_dqk_ofc_of[Fo] = (int8_t)(g_ndqk + 1);
          g_pv[n].dqk_row1 = true;
          if (FP_PLAN_VERBOSE) printf("FPPLAN dqk row1: O-FC op%d, LayerNorm %d (b broadcast)\n", f, best);
        }
      }
    }
    const int mp = g_prod[g_post_maskt[S]];
    if (mp > g_dqk_decide_op) g_dqk_decide_op = mp;
    ++g_ndqk;
    if (FP_PLAN_VERBOSE) printf("FPPLAN dqk candidate: op%d (Q op%d, K op%d) PV out t%d\n", mm, qop, kop, g_pv_out[n]);
  }
}

// The attention mask chain M = MUL(SUB(c1, QUANTIZE(CAST(RESHAPE(I)))), c2) (SUB / MUL already
// 256-entry tables) is computed per inference before the first op, memoized per input value
// (the mask is 0 / 1): the five small CPU ops are skipped.
struct MaskChain {
  bool on; int I, M, N; const int8_t* tsub; const int8_t* tmul; tflite::QuantizationParams qp;
  int nk; int32_t key[4]; int8_t val[4];
};
MaskChain g_mchain;
#ifndef FP_MASK_CHAIN
#define FP_MASK_CHAIN 1
#endif
void plan_mask_chain() {
  g_mchain.on = false;
  if (!FP_MASK_CHAIN) return;
  int M = -1;
  for (int t = 0; t < g_nt && M < 0; ++t) if (g_has_post[t] && g_post_maskt[t] >= 0) M = g_post_maskt[t];
  if (M < 0 || g_output[M] || g_unary_of[M] == 0) return;
  const int m4 = g_prod[M];
  if (m4 < 0 || g_opcode[m4] != tflite::BuiltinOperator_MUL) return;
  const int x3 = op_in(m4, g_unary_operand[M]), s3 = x3 >= 0 ? g_prod[x3] : -1;
  if (s3 < 0 || g_opcode[s3] != tflite::BuiltinOperator_SUB || g_unary_of[x3] == 0 || g_ncons[x3] != 1) return;
  const int x2 = op_in(s3, g_unary_operand[x3]), q2 = x2 >= 0 ? g_prod[x2] : -1;
  if (q2 < 0 || g_opcode[q2] != tflite::BuiltinOperator_QUANTIZE || g_ncons[x2] != 1 || ev(x2)->type != kTfLiteInt8) return;
  const int x1 = op_in(q2, 0), c1 = x1 >= 0 ? g_prod[x1] : -1;
  if (c1 < 0 || g_opcode[c1] != tflite::BuiltinOperator_CAST || g_ncons[x1] != 1 || ev(x1)->type != kTfLiteFloat32) return;
  int x0 = op_in(c1, 0);
  if (x0 < 0 || g_ncons[x0] != 1) return;
  int r0 = g_prod[x0];
  int I = x0;
  if (r0 >= 0) {
    if (g_opcode[r0] != tflite::BuiltinOperator_RESHAPE) return;
    I = op_in(r0, 0);
  }
  const int N = flat(M);
  if (I < 0 || g_prod[I] >= 0 || ev(I)->type != kTfLiteInt32 || flat(I) != N || flat(x0) != N || flat(x1) != N ||
      flat(x2) != N || flat(x3) != N || ev(x0)->type != kTfLiteInt32)
    return;
  const auto* qd = (const tflite::OpDataQuantizeReference*)node_of(q2).user_data;
  if (qd == nullptr) return;
  g_mchain.qp = qd->quantization_params;
  g_mchain.tsub = g_unary_tab[g_unary_of[x3] - 1];
  g_mchain.tmul = g_unary_tab[g_unary_of[M] - 1];
  g_mchain.I = I; g_mchain.M = M; g_mchain.N = N; g_mchain.nk = 0; g_mchain.on = true;
  if (r0 >= 0) g_skip[x0] = 1;
  g_skip[x1] = 1; g_skip[x2] = 1; g_skip[x3] = 1; g_skip[M] = 1;
  if (g_ndqk > 0) g_dqk_decide_op = -1;   // decided at the start of the inference (after the mask)
  if (FP_PLAN_VERBOSE) printf("FPPLAN mask chain op%d..op%d computed by the plan\n", r0 >= 0 ? r0 : c1, m4);
}
void mask_chain_run() {
  MaskChain& c = g_mchain;
  const int32_t* in = ev(c.I)->data.i32;
  int8_t* out = (int8_t*)ev(c.M)->data.data;
  for (int n = 0; n < c.N; ++n) {
    const int32_t v = in[n];
    int k = 0;
    while (k < c.nk && c.key[k] != v) ++k;
    if (k == c.nk) {   // CAST -> QUANTIZE (the kernels' reference code) -> SUB / MUL tables
      const float f = static_cast<float>(v);
      int8_t q;
      const int32_t one = 1;
      const tflite::RuntimeShape s1(1, &one);
      tflite::reference_ops::AffineQuantize(c.qp, s1, &f, s1, &q);
      const int8_t y = c.tmul[(uint8_t)c.tsub[(uint8_t)q]];
      if (c.nk < 4) { c.key[c.nk] = v; c.val[c.nk] = y; ++c.nk; }
      out[n] = y;
      continue;
    }
    out[n] = c.val[k];
  }
}

void plan_fc_share() {
  const int nops = g_sg->operators()->size();
  for (int i = 0; i < nops; ++i) {
    if (g_opcode[i] != tflite::BuiltinOperator_FULLY_CONNECTED || op_skipped(i)) continue;
    const int A = op_in(i, 0);
    int j = i + 1;
    while (j < nops && op_skipped(j)) ++j;
    if (j >= nops || g_opcode[j] != tflite::BuiltinOperator_FULLY_CONNECTED || op_in(j, 0) != A) continue;
    FpFcJob ji, jj;
    if (!fc_job_of(i, &ji) || !fc_job_of(j, &jj) || ji.A != jj.A || ji.T != jj.T || ji.K != jj.K) continue;
    const int Fj = op_out(j, 0);
    g_fc_keep[Fj] = 1;
    ++g_fp_plan_applied;
    int early = -1;
    for (int k = j + 1; k < nops && g_njobs < kMaxJobs; ++k) {
      if (g_opcode[k] != tflite::BuiltinOperator_FULLY_CONNECTED || op_in(k, 0) != A) continue;
      const int Fk = op_out(k, 0);
      FpFcJob jk;
      if (!op_skipped(k) && private_out(k, Fk) && fc_job_of(k, &jk) && jk.A == ji.A && jk.T == ji.T && jk.K == ji.K) {
        g_jobs[g_njobs++] = jk;
        g_fc_extra[Fj] = (int8_t)g_njobs;
        g_skip[Fk] = 1;
        early = k;
        ++g_fp_plan_applied;
      }
      break;
    }
    if (FP_PLAN_VERBOSE) printf("FPPLAN fcshare op%d -> op%d keeps A%s%d\n", i, j, early >= 0 ? ", runs op" : " (no early op) ", early);
    i = j;
  }
}
}  // namespace

#ifdef FP_CHECK
uint32_t fp_plan_checksum() {
  uint32_t s = 0;
  const uint32_t* w = (const uint32_t*)g_view;
  for (unsigned i = 0; i < sizeof(g_view) / 4; ++i) s = s * 31u + w[i];
  w = (const uint32_t*)g_post;
  for (unsigned i = 0; i < sizeof(g_post) / 4; ++i) s = s * 31u + w[i];
  w = (const uint32_t*)g_skip;
  for (unsigned i = 0; i < sizeof(g_skip) / 4; ++i) s = s * 31u + w[i];
  w = (const uint32_t*)g_has_view;
  for (unsigned i = 0; i < sizeof(g_has_view) / 4; ++i) s = s * 31u + w[i];
  return s;
}
#endif

bool fp_plan_post(int t, FpPost* p) {
  if (t < 0 || t >= g_nt || !g_has_post[t]) return false;
  *p = g_post[t];
  return true;
}

bool fp_plan_skip(int t) { return t >= 0 && t < g_nt && g_skip[t]; }

// ops whose (only) output the plan skips: their kernels would return at once
uint8_t g_op_skip[kMaxOps];
int g_nops = 0;
bool fp_plan_skip_op(int op) { return op >= 0 && op < g_nops && (g_op_skip[op] || g_op_dskip[op]); }

// per inference, once the mask is known: which candidate layers have a dead QK
void fp_plan_dqk_decide() {
  const int8_t* lmask = nullptr;
  int lN = -1, nv = 0;
  uint8_t vals[256];
  for (int k = 0; k < g_ndqk; ++k) {
    DqkLayer& d = g_dqk[k];
    const int8_t* mask = g_post[d.S].mask;
    if (mask != lmask || d.N != lN) {   // the distinct mask values (all layers share one mask)
      uint32_t seen[8] = {0, 0, 0, 0, 0, 0, 0, 0};
      nv = 0;
      for (int n = 0; n < d.N; ++n) {
        const uint8_t v = (uint8_t)mask[n];
        if (!(seen[v >> 5] & (1u << (v & 31)))) { seen[v >> 5] |= 1u << (v & 31); vals[nv++] = v; }
      }
      lmask = mask; lN = d.N;
    }
    bool on = true, flat_row = true;
    for (int i = 0; i < nv && on; ++i) {
      on = d.cst_ok[vals[i]] != 0;
      flat_row = flat_row && d.cst[vals[i]] == d.cst[vals[0]];
    }
    int8_t x[128];
    if (on && !flat_row)
      for (int n = 0; n < d.N; ++n) x[n] = d.cst[(uint8_t)mask[n]];
    else if (on)
      memset(x, d.cst[vals[0]], sizeof(x));
    if (on) {
      if (flat_row) { if (!d.uniform) dqk_fill(d, x, true); }   // precomputed (the usual case)
      else if (d.uniform || memcmp(x, d.xrow, d.N) != 0) dqk_fill(d, x, false);
    }
    g_pv[d.pv].dqk_on = on;
    g_pv[d.pv].dqk_flat = on && flat_row;
    g_op_dskip[d.kop] = on; g_op_dskip[d.qop] = on; g_op_dskip[d.mmop] = on;
  }
}
int fp_plan_dqk_decide_op() { return g_ndqk > 0 ? g_dqk_decide_op : -2; }
// before the first op of every inference
void fp_plan_inference_start() {
  if (g_nt == 0) return;
  if (g_mchain.on) mask_chain_run();
  if (fp_plan_dqk_decide_op() == -1) fp_plan_dqk_decide();
}

bool fp_plan_pv(int t, FpPvJob* job) {
  if (t < 0 || t >= g_nt || g_pv_of[t] == 0) return false;
  *job = g_pv[g_pv_of[t] - 1];
  return true;
}

bool fp_plan_smg(int t, FpSmgJob* job) {
  if (t < 0 || t >= g_nt || g_smg_of[t] == 0) return false;
  *job = g_smg[g_smg_of[t] - 1];
  return true;
}

int fp_plan_rows(int t, int rows) {
  return (t >= 0 && t < g_nt && g_rows[t] != 0 && g_rows[t] < rows) ? (int)g_rows[t] : rows;
}
void fp_plan_fc_begin(int t) {
  g_fp_fc_keep = t >= 0 && t < g_nt && g_fc_keep[t];
  g_fp_fc_rows = fp_plan_rows(t, 1 << 30);
  // O projection of a dead-QK layer: one row (all rows of its input are the same)
  if (t >= 0 && t < g_nt && g_dqk_ofc_of[t] != 0 && g_pv[g_dqk[g_dqk_ofc_of[t] - 1].pv].dqk_on) g_fp_fc_rows = 1;
  g_fp_fc_post = (t >= 0 && t < g_nt) ? g_fc_post[t] : nullptr;
  g_fp_fc_lf = (t >= 0 && t < g_nt && g_lf_of[t] != 0) ? &g_lf[g_lf_of[t] - 1] : nullptr;
}
void fp_plan_fc_end(int t) {
  g_fp_fc_keep = false;
  g_fp_fc_lf = nullptr;
  if (t >= 0 && t < g_nt && g_fc_extra[t] != 0) fp_fc_job_run(g_jobs[g_fc_extra[t] - 1]);
}

bool fp_plan_run_ln(int t) {
  if (t < 0 || t >= g_nt || g_ln_of[t] == 0) return false;
  const LnRun& l = g_ln[g_ln_of[t] - 1];
  const bool bbc = l.dqk >= 0 && g_pv[g_dqk[l.dqk].pv].dqk_on;   // b = the one row of a dead-QK O projection
  if (l.gtab != nullptr && l.gok) fp_ln_run(l.gtab, l.b, l.y, l.desc, l.R, l.C, l.addm, l.lanes, l.gsh);
  else fp_ln_run(l.a, l.b, l.y, l.desc, l.R, l.C, l.addm, l.lanes, -1, bbc, l.pw);
#if FP_GEMM_V49
  // the descriptor of the next LayerNorm is read while the engines before it run
  {
    const int k = g_ln_of[t];   // (index + 1: the next one)
    if (k < g_nln && g_ln[k].gtab == nullptr)
      cfu_raw_op_hw(7, 4, (uintptr_t)g_ln[k].desc, (uint32_t)g_ln[k].C | ((uint32_t)g_ln[k].pw << 16));
  }
#endif
  return true;
}

bool fp_plan_gather(int t, const int32_t* ids, int n) {
  if (t < 0 || t >= g_nt || g_gather_of[t] == 0) return false;
  LnRun& l = g_ln[g_gather_of[t] - 1];
  l.gok = false;
  if (n != l.R) return false;
  for (int r = 0; r < n; ++r)
    if (ids[r] < 0 || ids[r] >= l.gV) return false;   // the regular kernel handles it
  uint32_t* ix = const_cast<uint32_t*>(l.desc) + FP_LN_DESC_WORDS(l.C);
  for (int r = 0; r < n; ++r) ix[r] = (uint32_t)ids[r];
  l.gok = true;
  return true;
}

bool fp_plan_unary(int t, const int8_t** table, int* operand) {
  if (t < 0 || t >= g_nt || g_unary_of[t] == 0) return false;
  *table = g_unary_tab[g_unary_of[t] - 1];
  *operand = g_unary_operand[t];
  return true;
}

bool fp_plan_view(int t, FpView* v) {
  if (t < 0 || t >= g_nt || !g_has_view[t]) return false;
  *v = g_view[t];
  return true;
}

void fp_plan_build(const tflite::Model* model, const TfLiteContext* context, const uint8_t* arena,
                   size_t arena_bytes) {
  g_nt = 0;
  g_nops = 0;
  g_fp_plan_applied = g_fp_plan_rejected = 0;
  if (!FP_PLAN || model == nullptr || model->subgraphs()->size() != 1) return;
  g_model = model;
  g_sg = model->subgraphs()->Get(0);
  g_mc = tflite::GetMicroContext(context);
  const int nt = g_sg->tensors()->size(), nops = g_sg->operators()->size();
  if (nt > kMaxTensors || nops > kMaxOps) return;
  memset(g_skip, 0, sizeof(g_skip));
  memset(g_has_view, 0, sizeof(g_has_view));
  memset(g_has_post, 0, sizeof(g_has_post));
  memset(g_unary_of, 0, sizeof(g_unary_of));
  memset(g_ln_of, 0, sizeof(g_ln_of));
  memset(g_gather_of, 0, sizeof(g_gather_of));
  memset(g_rows, 0, sizeof(g_rows));
  memset(g_fc_post, 0, sizeof(g_fc_post));
  memset(g_post_maskt, 0xFF, sizeof(g_post_maskt));
  memset(g_op_dskip, 0, sizeof(g_op_dskip));
  g_ndqk = 0; g_dqk_decide_op = -1;
  memset(g_fc_keep, 0, sizeof(g_fc_keep));
  memset(g_fc_extra, 0, sizeof(g_fc_extra));
  memset(g_lf_of, 0, sizeof(g_lf_of));
  memset(g_dqk_ofc_of, 0, sizeof(g_dqk_ofc_of));
  memset(g_smg_of, 0, sizeof(g_smg_of));
  memset(g_pv_of, 0, sizeof(g_pv_of));
  g_nsmg = 0;
  g_npv = 0;
  g_njobs = 0;
  g_nlf = 0;
  g_nln = 0;
  g_nunary = 0;
  g_nchains = 0;
  g_pool_used = 0;
  memset(g_virtual, 0, sizeof(g_virtual));
  memset(g_output, 0, sizeof(g_output));
  memset(g_ncons, 0, sizeof(g_ncons));
  for (int t = 0; t < nt; ++t) { g_prod[t] = -1; g_first[t] = -1; g_last[t] = -1; }
  for (int i = 0; i < nops; ++i) {
    const auto* op = g_sg->operators()->Get(i);
    const int code = tflite::GetBuiltinCode(model->operator_codes()->Get(op->opcode_index()));
    g_opcode[i] = code < 255 ? (uint8_t)code : 255;
    for (unsigned k = 0; k < op->outputs()->size(); ++k) {
      const int t = op->outputs()->Get(k);
      if (t >= 0) { g_prod[t] = i; g_first[t] = i; if (g_last[t] < i) g_last[t] = i; }
    }
    for (unsigned k = 0; k < op->inputs()->size(); ++k) {
      const int t = op->inputs()->Get(k);
      if (t >= 0) { ++g_ncons[t]; if (g_last[t] < i) g_last[t] = i; }
    }
  }
  for (unsigned k = 0; k < g_sg->outputs()->size(); ++k) {
    const int t = g_sg->outputs()->Get(k);
    g_output[t] = 1; g_last[t] = nops;
  }
  const uintptr_t a0 = (uintptr_t)arena, a1 = a0 + arena_bytes;
  for (int t = 0; t < nt; ++t) {
    const TfLiteEvalTensor* e = ev(t);
    g_arena[t] = 0;
    if (e == nullptr || e->data.data == nullptr || e->dims == nullptr) continue;
    size_t es = 0;
    if (tflite::TfLiteTypeSizeOf(e->type, &es) != kTfLiteOk) continue;
    const uintptr_t lo = (uintptr_t)e->data.data;
    const uintptr_t hi = lo + (uintptr_t)flat(t) * es;
    if (lo < a0 || hi > a1) continue;
    g_arena[t] = 1; g_lo[t] = lo; g_hi[t] = hi;
  }
  g_nt = nt;
  for (int i = 0; i < nops; ++i) {
    bool ok = false, tried = false;
    const int out0 = op_out(i, 0);
    if (out0 >= 0 && g_skip[out0]) continue;   // already removed by an earlier rewrite
    if (g_opcode[i] == tflite::BuiltinOperator_RESHAPE) { tried = true; ok = try_split(i); }
    else if (g_opcode[i] == tflite::BuiltinOperator_TRANSPOSE) { tried = true; ok = try_merge(i); }
    else if (g_opcode[i] == tflite::BuiltinOperator_MUL) { ok = try_chain(i); tried = ok; }
    else if (g_opcode[i] == tflite::BuiltinOperator_MEAN) { ok = try_ln(i); tried = true; }
    if (ok) ++g_fp_plan_applied;
    else if (tried) ++g_fp_plan_rejected;
  }
  // after the fusions: remaining small scalar-operand elementwise ops become tables
  int nun = 0;
  for (int i = 0; i < nops; ++i) {
    const int out0 = op_out(i, 0);
    if (out0 >= 0 && g_skip[out0]) continue;
    if (try_unary(i)) ++nun;
  }
  if (FP_PLAN_VERBOSE) printf("FPPLAN unary tables=%d\n", nun);
  if (FP_GEMM_V23) plan_fc_share();
  if (FP_GEMM_V24) plan_fc_forward();
  if (FP_GEMM_V24) plan_ln_lanes();
  if (FP_SMG) plan_smg();
  if (FP_SMG) plan_pv_lanes();
  plan_cls_only();
  plan_dqk();
  plan_mask_chain();
  // ops to skip in the interpreter loop
  g_nops = nops;
  int nskip = 0;
  for (int i = 0; i < nops; ++i) {
    const auto* outs = g_sg->operators()->Get(i)->outputs();
    bool all = outs->size() > 0;
    for (unsigned k = 0; k < outs->size(); ++k) { const int t = outs->Get(k); if (t < 0 || !g_skip[t]) all = false; }
    g_op_skip[i] = all ? 1 : 0;
    nskip += all;
  }
  if (FP_PLAN_VERBOSE) printf("FPPLAN %d of %d ops skipped in the interpreter\n", nskip, nops);
}
