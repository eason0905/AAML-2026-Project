// Final Project (debug): sampled comparison of NPU results against the CPU reference.
// Build with APP_DEFINES += -DFP_CHECK; every NPU op checks ~64 output elements and prints the
// first mismatches. Not used in the measured build.
#ifndef FP_CHECK_H_
#define FP_CHECK_H_

#include <stdint.h>
#include <stdio.h>

#ifdef FP_CHECK
extern int g_fp_check_fail, g_fp_check_ops;
inline void fp_check_report(const char* tag, long idx, int got, int want) {
  if (g_fp_check_fail++ < 40) printf("CHECK FAIL %s op#%d idx=%ld got=%d want=%d\n", tag, g_fp_check_ops, idx, got, want);
}
// sample k of n (k < 64): spread over the range, includes the first and the last element
inline long fp_check_sample(int k, long n) {
  if (k == 0) return 0;
  if (k == 1) return n - 1;
  return (long)(((uint64_t)(uint32_t)k * 2654435761u + 12345u) % (uint64_t)n);
}
#define FP_CHECK_SAMPLES 64
// memory that must not change after the plan is built (plan arrays next to other globals);
// called after every NPU run with the engine and its two main addresses
void fp_check_canary(const char* tag, uint32_t a, uint32_t b);
uint32_t fp_plan_checksum();
#define FP_CANARY(tag, a, b) fp_check_canary(tag, (uint32_t)(a), (uint32_t)(b))
#else
#define FP_CANARY(tag, a, b) do {} while (0)
#endif

#endif  // FP_CHECK_H_
