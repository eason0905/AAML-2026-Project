#include "tflm_runner.h"

#include <stdint.h>
#include <stdio.h>

#include "model_data.h"
#include "model_io.h"
#include "perf.h"
#include "platform_config.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "tflm_ops.h"
#include "fp_plan.h"   // Final Project: graph plan, built after allocation (not timed)

namespace {
// exposes the interpreter context to the graph plan
class FpInterpreter : public tflite::MicroInterpreter {
 public:
  using tflite::MicroInterpreter::MicroInterpreter;
  const TfLiteContext* fp_context() const { return &context(); }
};
}  // namespace


#ifdef FP_OP_PROFILE
// Development-only per-op cycle profiler (enable with APP_DEFINES += -DFP_OP_PROFILE).
#include <string.h>
#include "tensorflow/lite/micro/micro_profiler_interface.h"
extern uint64_t g_fp_acct[8];   // project/fp_kernels.cc
namespace {
class FpOpProfiler : public tflite::MicroProfilerInterface {
 public:
  static const int kMax = 32;
  const char* tag_[kMax]; uint64_t cyc_[kMax]; uint32_t cnt_[kMax]; int n_ = 0;
  uint64_t start_ = 0; int cur_ = -1;
  static const int kSeq = 100;         // per-op cycles of the first kSeq ops of the first invoke
  const char* seq_tag_[kSeq]; uint32_t seq_cyc_[kSeq]; int seq_n_ = 0;
  uint32_t BeginEvent(const char* tag) override {
    int i = 0;
    for (; i < n_; ++i) if (tag_[i] == tag || strcmp(tag_[i], tag) == 0) break;
    if (i == n_ && n_ < kMax) { tag_[n_] = tag; cyc_[n_] = 0; cnt_[n_] = 0; ++n_; }
#ifdef FP_OP_TRACE
    printf("TRACE %s\n", tag);
#endif
    cur_ = i; start_ = perf_get_mcycle64(); return (uint32_t)i;
  }
  void EndEvent(uint32_t h) override {
    uint64_t d = perf_get_mcycle64() - start_;
    if ((int)h < n_) { cyc_[h] += d; cnt_[h]++; }
    if (seq_n_ < kSeq && (int)h < n_) { seq_tag_[seq_n_] = tag_[h]; seq_cyc_[seq_n_] = (uint32_t)d; ++seq_n_; }
  }
  void Print() {
    uint64_t tot = 0; for (int i = 0; i < n_; ++i) tot += cyc_[i];
    printf("\n=== FP op profile (cycles) ===\n");
    for (int i = 0; i < n_; ++i)
      printf("OPPROF %-20s calls=%5u cycles=%12llu  %5.2f%%\n", tag_[i], (unsigned)cnt_[i],
             (unsigned long long)cyc_[i], tot ? 100.0 * (double)cyc_[i] / (double)tot : 0.0);
    printf("OPPROF TOTAL cycles=%llu\n", (unsigned long long)tot);
    for (int i = 0; i < seq_n_; ++i) printf("OPSEQ %3d %-20s %10u\n", i, seq_tag_[i], (unsigned)seq_cyc_[i]);
    static const char* names[8] = {"fc", "bmm_npu", "transpose", "ew", "mean_hw", "softmax", "dma", "-"};
    for (int i = 0; i < 7; ++i) printf("FPACCT %-10s cycles=%llu\n", names[i], (unsigned long long)::g_fp_acct[i]);
  }
};
}  // namespace
// note: no global instance -- this runtime does not run static constructors (vtable)
#define FP_PROFILER_ARG , nullptr, &g_fp_prof
#else
#define FP_PROFILER_ARG
#endif
extern void reset_profile_state();
extern void print_profile_summary();

#ifndef TENSOR_ARENA_SIZE
#define TENSOR_ARENA_SIZE PLATFORM_DEFAULT_TENSOR_ARENA_SIZE
#endif

#ifndef MODEL_NAME
#define MODEL_NAME "unknown"
#endif

namespace {

alignas(16) uint8_t tensor_arena[TENSOR_ARENA_SIZE];

void print_duration(uint64_t cycles) {
  printf("Cycles: ");
  perf_print_cycles(cycles);
  putchar('\n');
  perf_print_time_ms(cycles);
}

}  // namespace

void tflm_run_inference(void) {
  reset_profile_state();

  printf("\n=== TFLM Functional Verification ===\n");
  printf("Model: %s (%d bytes)\n", MODEL_NAME, g_model_len);
  printf("Tensor arena: %u bytes\n", (unsigned)sizeof(tensor_arena));
  model_io_print_profile();

  const tflite::Model* model = tflite::GetModel(g_model);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    printf("Model schema mismatch: got %d, expected %d\n", model->version(),
           TFLITE_SCHEMA_VERSION);
    return;
  }

#ifdef FP_OP_PROFILE
  FpOpProfiler g_fp_prof;
#endif
  ProjectOpResolver resolver;
  tflm_register_project_ops(&resolver);

  FpInterpreter interpreter(model, resolver, tensor_arena,
                                       sizeof(tensor_arena) FP_PROFILER_ARG);
  if (interpreter.AllocateTensors() != kTfLiteOk) {
    printf("AllocateTensors failed.\n");
    return;
  }
  fp_plan_build(model, interpreter.fp_context(), tensor_arena, sizeof(tensor_arena));
  printf("FPPLAN applied=%d rejected=%d\n", g_fp_plan_applied, g_fp_plan_rejected);

  TfLiteTensor* input_0 = interpreter.input(0);
  TfLiteTensor* input_1 = interpreter.input(1);
  TfLiteTensor* output = interpreter.output(0);

  if (input_0 == nullptr || input_1 == nullptr || output == nullptr) {
    printf("Model tensors are not available.\n");
    return;
  }

  const size_t sample_count = model_io_sample_count();
  uint64_t total_cycles = 0;

  for (size_t sample_index = 0; sample_index < sample_count; ++sample_index) {
    printf("\n========== Running Test Case %u ==========\n", (unsigned)sample_index);
    
    model_io_prepare_input(input_0, sample_index);
    model_io_prepare_input(input_1, sample_index);

    printf("Running inference...\n");
    uint64_t start_cycles = perf_get_mcycle64();
    TfLiteStatus status = interpreter.Invoke();
    uint64_t cycles = perf_get_mcycle64() - start_cycles;
#ifdef FP_CHECK
    { extern int g_fp_check_fail, g_fp_check_ops; printf("FPCHECK ops=%d fail=%d\n", g_fp_check_ops, g_fp_check_fail); }
#endif
    
    total_cycles += cycles;

    if (status != kTfLiteOk) {
      printf("Invoke failed.\n");
      print_duration(cycles);
      return;
    }

    printf("Inference complete.\n");
    printf("Output type: %d\n", (int)output->type);
    printf("Output bytes: %u\n", (unsigned)output->bytes);
        
    model_io_verify_output(output, sample_index);
    print_duration(cycles);
  }

  print_profile_summary();
#ifdef FP_OP_PROFILE
  g_fp_prof.Print();
#endif
#ifdef FP_BUS_PROBE
  { extern void fp_bus_probe(); fp_bus_probe(); }
#endif
  if (sample_count > 1) {
    printf("\nTotal for %u samples:\n", (unsigned)sample_count);
    print_duration(total_cycles);
  }
}