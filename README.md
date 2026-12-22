# Final Project: BERT-Medium Accelerator

## Additional Comment
Please specify any additional comment you want the TAs to know when grading your project.

### Build settings
- Clock: 130 MHz (`PLATFORM_CLOCK_HZ` in `Platform/sw/app/platform_config.h`). Timing is met with the stock `build_SoC.tcl`
  (Vivado 2024.1, Linux): WNS +0.097 ns, WHS +0.009 ns.
- Model and `project.mk`: the default ones (`bert_medium_int8.tflite`, profile `bert_stream_fe`, arena 8000000). We do not ship a custom model.
- NPU ports: the NPU reads weights and activations only through its own `M_AXI` port, whose interface is unchanged. The only
  ports added are `cache_flush_req` / `cache_flush_ack` between the NPU and the CPU, for hardware coherence (D-cache write
  back + invalidate before an NPU run).

### Work done before the timed region (Prepare / plan build)
The measured cycles cover only `interpreter.Invoke()` (`Platform/sw/app/tflm_runner.cc`), as in the original runner.
Before the first test case, right after `AllocateTensors()`, the runner calls `fp_plan_build()` once
(`Platform/sw/project/fp_plan.cc`) and prints `FPPLAN applied=... rejected=...`. This step only looks at the
model graph and its constant tensors; it never reads the test inputs. It:
- assigns each op to an NPU engine (GEMM, softmax, LayerNorm, requant) and stores the NPU job parameters;
- precomputes constant data from the weights and quantization parameters: requant multipliers and shifts,
  softmax / elementwise lookup tables, LayerNorm tables, and column sums of the weights (bias terms);
- rewrites RESHAPE / TRANSPOSE head split and merge into strided views, so these copy ops are skipped;
- marks fused op chains (QK^T -> softmax streaming, residual ADD + LayerNorm, embedding GATHER + ADD + LayerNorm,
  FCs sharing one input) so that the later ops of a chain are skipped by the interpreter;
- limits the last layer to the rows the output reads (token 0 / [CLS]).

Work that depends on the input runs inside `Invoke()` and is counted: the attention mask chain is computed at the
start of each inference, and the dead-QK check is decided per inference. When the softmax input of a layer does not
depend on the attention scores for the current mask, the Q and K FCs, QK^T and softmax of that layer are skipped, and PV is
computed on the NPU from the constant softmax row (a column sum of V when that row is uniform).

All skips and fusions are exact for any input. We ran 128 inputs on the board (the 5 public test cases, 110 generated
inputs with different lengths, masks and token ids, and 13 repeats in another order) and compared them with a PC build of
the unmodified TFLM kernels: both INT8 outputs matched exactly for all 128.
