# From a slow request to a CUDA experiment

A slower service can spend time waiting for a worker, launching kernels, moving data, executing kernels or returning bytes. A throughput gap alone cannot identify the cause. This lab separates server counters, GPU timelines and a standalone implementation exercise.

## Isolate work on the GPU

The [capture client](../scripts/profile_requests.py) profiles one 1,024-token prompt at a time on vLLM, with prefix reuse disabled and eager execution. Four blocks alternate the order of one- and sixteen-token completions. A warmup precedes each pair. The two requests in a pair share prompt IDs. Repeat on the original Q8_0 GGUF and its FP16 reconstruction. Never use these instrumented requests to quote endpoint latency.

The [reducer](../scripts/kernel_report.py) accepts only CUDA kernel events. It shifts time to the start of the first kernel in each trace and replaces the names with categories. The hardware timeline is useful even without permission to collect detailed GPU performance counters.

- **Sum** adds all durations. Concurrent kernels can double-count time.
- **Union** merges overlapping kernel intervals. It gives the amount of time with at least one captured kernel executing.
- **Span** ends with the last kernel. Subtract the union to find gaps with no recorded kernel. A gap can contain CPU work, data transfer, synchronization or profiler interference. It is not necessarily idle hardware.
- **One output token** covers prefill and first-token selection, plus other kernels inside the profiling window. It is a proxy for front-loaded work.
- **Incremental work per token** subtracts the one-token sum from the sixteen-token sum for the same prompt and divides by 15. This paired diagnostic includes any other work that changes with output length. An incremental kernel sum differs from the time between text events at a client.

Categories use first-match name rules. Unrecognized kernels stay in `other`. Categories can combine several operations. A name cannot establish a cache miss, a memory bandwidth limit or Tensor Core occupancy. Inspect unredacted traces locally, then use a targeted Nsight Compute counter experiment if the system permits it. Compare against production traffic with independent timing runs.

## Where the GGUF gap showed up

![Summed GPU kernel times for matched one-token profiles and the paired incremental work per output token](../figures/profile.png)

| Eager launch | Kernel sum, 1 token | Largest category, 1 token | Attention share | Sum, 16 tokens | Extra kernel ms / token |
| --- | ---: | --- | ---: | ---: | ---: |
| [Q8_0 GGUF](../results/profile) | 1,340.96 ms | Quantized matmul, 97.98% | 0.37% | 1,440.43 ms | 6.36 |
| [Reconstructed FP16](../results/fprofile) | 73.48 ms | GEMM, 82.97% | 4.90% | 216.39 ms | 9.57 |

Each cell is a median across four matching blocks. In the first one-token GGUF trace, 144 kernel events in the quantized matrix multiplication family contributed 1,312 ms. The formal dequantize category contributed **under 0.01 ms**. Kernels can unpack or convert values internally. This trace isolates a family of kernels, not individual instructions inside them.

The one-token kernel sum fell by a factor of about 18.2 after reconstruction. In the paired **incremental** comparison the direction reversed. The GGUF path spent fewer summed kernel milliseconds on each additional output token. Its sixteen-token traces had about 511 ms of median gaps without a recorded kernel versus 396 ms for FP16. Those gaps help explain why kernel sums are insufficient to predict streaming performance. The [uninstrumented measurements](engines.md) use different prompt lengths and arrival patterns. Their latency is not the span of a profiling trace.

**Prioritize by measured share.** Even removing all measured attention work in the one-token GGUF trace would recover well under 1% of its summed kernel time at fixed other work. Optimizing attention first would need a different workload or new evidence. To investigate the dominant operation, vary matrix shape and batch size under the same kernel path and measure memory traffic and compute utilization. Do not equate 98% of kernel time to 98% of an entire user request.

[GGUF category table](../results/profile/families.csv) · [FP16 category table](../results/fprofile/families.csv) · [GGUF relative events](../results/profile/events.csv) · [FP16 relative events](../results/fprofile/events.csv)

## Did the faster graph run less GPU work?

Test a second pair. Keep the reconstructed FP16 matrices in place and use identical compilation settings. Switch only decode CUDA graphs. Use the same one-token control and 16-token workload in every block. The independent [serving benchmark](engines.md#decode-graph-replay) shows a 2.16× rate improvement at eight clients. Here the profiler observes one request at a time to investigate the mechanism.

![All eight profiled 16-token timelines colored by fraction of a millisecond with a recorded GPU kernel](../figures/activity.png)

| 16 output tokens | Kernels per trace | Median sum | Median union | Median gap | Median span |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Graphs off](../results/ngprofile/totals.csv) | 13,090 | 214.47 ms | 214.47 ms | 390.86 ms | 605.44 ms |
| [Decode replay](../results/gprofile/totals.csv) | 13,645 | 220.17 ms | 220.05 ms | 7.24 ms | 227.23 ms |

Replay produced **more** kernel events. The short window came from the much smaller gaps between recorded kernels. The median sum increased slightly. The one-token controls had similar median spans, 77.76 and 75.40 ms. One replay-side one-token run had a 19.89 ms gap, retained in the data. Medians of separately measured quantities need not add.

The trace is consistent with graphs allowing tighter submission of work. It does not show how much of a gap is CPU dispatch, synchronization, data transfer or instrumentation overhead. A next test would compare CPU and CUDA API lanes, copies and stream dependencies with a low-overhead system trace, then repeat uninstrumented endpoint timings under varied shapes. The profiler itself changes the execution environment. Do not equate 605 / 227 with an endpoint speedup.

[Off events](../results/ngprofile/events.csv) · [Replay events](../results/gprofile/events.csv) · [Coverage calculation](../plot_kernels.py) · [CUDA graph introduction](https://developer.nvidia.com/blog/cuda-graphs/)

## Implement and test a fused RMSNorm

The [Triton kernel](../kernels/rmsnorm.py) assigns one program to a row of activations. It loads a vector of FP16 values and scales, accumulates squares in FP32, multiplies by the inverse root mean square and learned scale, then stores once to FP16. A mask guards the extra lanes when the width is rounded up to a power of two. Divide by the true width. Missing that distinction would break the 2,051-column case.

```text
y[i,j] = w[j] × x[i,j] / sqrt(sum_k(x[i,k]²) / width + 0.000001)
```

Compare with both a direct FP32 PyTorch expression and the native PyTorch operation. A naive expression can launch several kernels. A native primitive might already use a tuned implementation. No serving-engine kernel was replaced.

The [measurement harness](../kernels/measure.py) checks seven shapes or value regimes against a CPU FP64 reference calculated from the same FP16 inputs and rounded once to FP16. It checks shape, layout, dtype, finite values and tolerances (relative 0.004, absolute 0.002). Repeated zeros, small values, large values and non-power-of-two width are included. Noncontiguous inputs must be rejected. Numerical closeness is weaker than bitwise agreement.

Timing covers 1, 8, 128 and 1,024 rows of width 2,048, each with a fresh input and shared weight per shape. Each scored block contains 128 invocations per method. Method order is randomized within each block. There are four discarded warmup blocks and 21 measured blocks per shape and execution mode. The eager timing includes device-side gaps between Python submissions. Graph mode captures 16 invocations at fixed addresses and replays that graph eight times per block. CUDA events are synchronized before reading. These are amortized intervals on reused buffers, not cold request timings. Compare methods within a shape and execution mode. No graphs are captured during scoring.

![Timing of three RMSNorm paths under eager invocation and CUDA graph replay](../figures/rmsnorm.png)

| Rows | Native eager | Triton eager | Native replay | Triton replay | Paired replay ratio, native / Triton |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 10.29 μs | 21.79 μs | 2.72 μs | 1.36 μs | 2.00× |
| 8 | 10.43 μs | 21.60 μs | 2.62 μs | 1.32 μs | 1.98× |
| 128 | 10.62 μs | 21.91 μs | 3.33 μs | 2.01 μs | 1.65× |
| 1,024 | 11.59 μs | 21.59 μs | 12.63 μs | 10.72 μs | 1.18× |

All [21 numerical cases](../results/rmsnorm/validation.jsonl) passed the tolerance check. The largest observed absolute difference for Triton was 0.00390625. The relative term in the tolerance matters. Some values rounded differently. The custom operation was slower than native in all 84 eager blocks and faster in all 84 graph blocks. Replaying a captured sequence removes much of the repeated Python validation and dispatch from this measurement. That mechanism is consistent with the direction change. We did not separately time each source of host overhead.

The one-row replay saves about 1.36 μs per invocation versus native on this exact test. Using the handwritten FP32 expression as the sole baseline would substantially overstate the engineering opportunity. The gap narrows in relative terms at 1,024 rows. Do not assume graph replay always wins either. Native took 11.59 μs eager and 12.63 μs replay at that size. The two execution modes ran sequentially, so order and clock differences remain possible.

[Raw timing blocks](../results/rmsnorm/timings.jsonl) · [Device, seed and source hashes](../results/rmsnorm/config-kernel.json) · [p10, median, p90 and paired ratios](../results/micro.csv)

## Decide whether to integrate

If a component accounts for fraction *f* of non-overlapping end-to-end time and becomes *s* times as fast, Amdahl’s law gives **1 / (1 − f + f / s)**. At 2% of the critical path and a 2× speedup, the whole request gains about 1%. A kernel’s share of summed GPU durations is only a screening statistic. It does not identify *f* for a user-facing request. Fused serving kernels can include residual addition, quantization or other work absent from the standalone exercise. Profile once more after any integration.

## Collect locally

Use the [dedicated vLLM environment](repeat.md). On a private machine with one idle GPU, run the following for the GGUF control. Repeat with `FORMAT=fp16`, the reconstructed `WEIGHTS`, a fresh private trace directory and a different output path. For the graph pair keep FP16 and use `EXECUTION=no-graph` and `EXECUTION=graph` with different empty trace directories and output roots. The published roots are `profile`, `fprofile`, `ngprofile` and `gprofile` in that order. Profiling endpoints must stay on loopback. Torch traces can include host identifiers, paths and source strings.

```bash
# Terminal A
export TRACE_ROOT="$(mktemp -d)"
echo "$TRACE_ROOT"  # Pass the path to the client terminal
APC=off EXECUTION=eager bash scripts/vllm.sh
```

```bash
# Terminal B. Set TRACE_ROOT to the directory printed above.
python scripts/profile_requests.py --out scratch/profile
python scripts/kernel_report.py --root scratch/profile --traces "$TRACE_ROOT"
# Stop the server before timing standalone kernels.
python kernels/measure.py --out scratch/rmsnorm
python kernels/report.py --root scratch/rmsnorm --dest scratch
```

[Profiling vLLM](https://docs.vllm.ai/en/latest/contributing/profiling/) · [PyTorch RMSNorm](https://docs.pytorch.org/docs/stable/generated/torch.nn.RMSNorm.html) · [CUDA event timing](https://docs.pytorch.org/docs/stable/generated/torch.cuda.Event.html) · [Triton row-wise reductions](https://triton-lang.org/main/getting-started/tutorials/05-layer-norm.html) · [CUDA performance guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)
