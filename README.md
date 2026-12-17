# How much inference capacity can one GPU sell?

A support application streams suggestions to an agent. The team pays for GPU time and cares about **answers that arrive within budget**. What happens when it doubles the number of customers using an already busy endpoint?

On one RTX 3090, going from 8 to 16 clients raised output from **272 to 274 tokens/s**. The first-text p95 rose from **0.81 to 3.60 seconds**. Only **3 of 144** answers at 16 met both latency limits. An average utilization panel alone would have missed the severity of the queue.

![Aggregate throughput, useful throughput and p95 first-text delay as concurrent clients increase](figures/capacity.png)

[Request traces](results/qwen4-concurrency/requests.jsonl) · [Device samples](results/qwen4-concurrency/gpu.jsonl) · [Every trial](results/by-trial.csv) · [Summary](results/summary.csv) · [Reproduce](#reproduce)

## A capacity decision

This first experiment uses Qwen4-35B-A3B GSQ-IQ3 on llama.cpp, eight serving slots, 192 input and 96 output tokens. The example contract is **first visible text ≤750 ms and average generation ≤35 ms per token**, both on the same response. The illustrative rate is $1/GPU-hour. Real costs and arrival patterns vary.

| Clients | Output tok/s | First text p95 | In budget | Good requests/s | $ per 1k good | J per output token |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 101 | 124 ms | 144/144 | 1.05 | 0.26 | 2.57 |
| 4 | 206 | 424 ms | 144/144 | 2.15 | 0.13 | 1.25 |
| 8 | 272 | 808 ms | 123/144 | 2.42 | 0.11 | 0.95 |
| 16 | 274 | 3,604 ms | 3/144 | 0.06 | 4.67 | 0.94 |

For the 48-request trials, four is the highest **tested** concurrency that clears a 95% attainment floor. Eight maximizes good responses per second in this sweep, but violates that floor. Sixteen uses about the same board energy per generated token as eight while multiplying the price of an in-budget response by about 41. The two business decisions have different denominators.

[All six levels, GPU load, fixed allocation and sensitivity to budgets](docs/method.md) · [Independent arrival-rate experiment](results/qwen4-rate) · [Files, placement and startup memory](docs/models.md)

### A release gate can change when the benchmark stops

At eight clients, changing only the number of scored requests moved attainment from **56.25%** at 16 to **85.42%** at 48 and **96.35%** at 192. Six matched blocks showed the same seven misses at the beginning of every trial. Only the longest run passed the 95% gate. A team serving a shift-start burst would still need to protect those first customers.

[Run-length experiment and raw requests](docs/windows.md) · [Every matched contrast](results/window-pairs.csv)

![Attainment by trial length and first text at the same prompt positions](figures/windows.png)

## Three serving engines, two different questions

Can the current GGUF files move to another server, and what execution path should a team deploy? The installed vLLM GGUF adapter rejected the local Qwen4 architecture mapping. I used the **same existing VibeThinker-3B Q8_0** control in all three engines for the comparison. The first behavior test failed. Wrapping the same tasks in the chat template changed the results enough to proceed. These are separate workloads. No Qwen4 performance number appears in an engine ranking.

![Three launch configurations compared on the identical GGUF workload](figures/engines.png)

[Control checks and engine measurements](docs/engines.md) · [Model verification and launch recipe](docs/repeat.md) · [GPU profiling and Triton](docs/profiling.md)

With the same stored values reconstructed as FP16 and graph replay **off**, SGLang delivered 374 output tokens/s at eight clients and vLLM delivered 310. Under an exploratory **150 ms** first-text limit, vLLM served **3.23 qualifying requests/s** and SGLang served **1.26**. [Vary either limit](docs/engines.md#would-the-choice-survive-a-tighter-contract) before picking a runtime.

![Qualifying throughput against first-text and per-token budgets](figures/contracts.png)

A support policy is repeated in every request. With the varying ID at the end, vLLM reused 960 of 1,024 input tokens and single-client p95 first text fell from 1,430 to 84 ms. Moving the ID to the front preserved almost all of the repeated words and erased almost all of the benefit. The [paired controls](docs/engines.md#one-flag-two-prefix-distributions) include two unexpected partial hits and the result with those pairs removed.

![First-text p95 with automatic prefix caching on and off for two distributions](figures/cache.png)

### Check the execution path before ranking engines

Give **both** engines decode graph replay. The same eight-client test now yields **669 tok/s on vLLM and 749 on SGLang**. A [separate vLLM trace](docs/profiling.md#did-the-faster-graph-run-less-gpu-work) found a shorter device timeline even though the number of kernels grew. The [full comparison](docs/engines.md#give-both-engines-the-graph-treatment) includes one incomplete SGLang attempt and the matching control launches.

![CUDA kernel coverage in four matched pairs with and without graph replay](figures/activity.png)

### Price a correct decision under a burst

The [application replay](docs/routing.md) removes the fixed output length. Both engines get the same 192 scheduled tickets and must return the right queue letter. At the original six-second limit, vLLM qualified **188** and SGLang **187**. Rescoring the same responses at four seconds gave **169** and **183**. SGLang cleared a 95% pooled floor at four seconds by one ticket. Only two of its four blocks cleared that floor individually.

![Full-response latency and exact decisions on matched ticket arrivals](figures/routing.png)

## The fast route that sent every ticket to B

What if the decoder can only return one of four valid queue letters? In a [separate vLLM test with changing directories](docs/choice.md), p95 response time fell from **5.50 seconds to 41 ms**. All 192 answers became valid. All were **B**. Correct replies within six seconds fell from 175 to 48. Energy per successful route nearly doubled.

![Unconstrained and constrained dispatch decisions by the four expected queues](figures/choice.png)

Reversing the list changed zero answers. [Scoring each candidate at the first token](docs/choice.md#was-b-a-side-effect-of-the-list-order) showed that a reasoning marker was the model’s preferred start on every ticket. B was the highest-scoring legal letter on every one. This is a result for the tested prompt, checkpoint and decoding setup.

## Follow the bottleneck

| Service question | Intervention | Inspect |
| --- | --- | --- |
| Can a long prompt interrupt an active chat? | Change the per-step scheduling budget. | [Mixed arrivals and stream pauses](docs/scheduling.md) |
| What if prompts fit, then answers grow? | Hold eight inputs fixed and vary the explicit KV allocation. | [Device memory and preemption](docs/pressure.md) |
| What happens when a customer closes a tab? | Forward cancellation or keep draining the upstream stream. | [Go gateway, client traces and vLLM counters](docs/cancellation.md) |
| Should an engineer write a custom GPU kernel? | Profile the real request, then test one RMSNorm implementation independently. | [Torch timelines and Triton microbenchmark](docs/profiling.md) |
| How sensitive is the result to the loader? | Reconstruct the stored Q8_0 values as FP16, then run a separate graph comparison. | [Execution path](docs/engines.md#separating-weight-storage-from-execution) |

### Look for pauses inside a stream

With two active chats, inject four long documents. Reducing vLLM’s per-step token budget from 2,048 to 256 brought **72/72** chats inside the pause and first-text limits, up from zero. Document p95 completion moved from 1.29 to 1.45 seconds. Both met a 1.5-second target on every document. Tighten the target to 1.4 seconds and the smaller budget loses 36 of 144. [Compare the two customer classes](docs/scheduling.md).

In a separate test, all eight prompts fit a 256 MiB KV pool. Their growing answers did not. The board used **768 MiB less memory**, yet the p95 of each response’s longest pause grew from 168 ms to **6.43 seconds**. First-text p95 barely moved. [Check the memory arithmetic and preemption counts](docs/pressure.md).

![Every text event in the same eight requests with two different vLLM cache allocations](figures/pressure.png)

### A backend fix with customer impact

Three users leave after 16 text events. Four more users arrive 600 ms after the start. In eight matched pairs, continuing to read abandoned streams left **8/32** later users inside the first-text budget. Propagating the disconnect through the Go gateway brought that to **32/32**. The server reported **zero** abort counter increments in both arms. [Follow the request across all three layers](docs/cancellation.md).

![Admission waiting and wasted serving time during the first pair of waves](figures/spans.png)

## From one device to a fleet

A second product scenario mixes short tickets and longer histories. The first simulator underpredicted measured p95 completion time by 18% and 43% on two held-out arrival traces. That failure prompted a controlled test of server slot placement. Four scattered slots were **2.42× slower** than four contiguous slots by the median paired ratio. The gap nearly disappeared with unified KV storage. Two new traces gave p95 errors of +1.8% and +3.5%. The evidence is specific to this build, model and workload.

![Controlled measurements of contiguous and scattered slot placement](figures/slots.png)

The **simulation** then asks how many independent replicas could handle a 15-minute sales event. It bills starting and failed replicas and checks the lower service class as well as overall attainment. Five warm replicas met the modeled floor in a healthy pool. With one replica lost for 90 seconds, six fixed replicas qualified. A reactive policy starting with two reached a median peak of ten and cost more. This is a candidate plan to validate on a real fleet. Only one physical GPU was used.

[Simulation assumptions and limitations](docs/fleet.md) · [Raw calibration waves](results/fleet-unified/calibration.jsonl) · [Holdout errors](projections-unified/holdout.csv) · [1,320 simulated runs](projections-unified/scenario-runs.csv)

## Reproduce

Offline analysis uses Python 3.12. Install the pinned analysis dependencies. A GPU, model access and Go are unnecessary for rescoring. `make verify` runs the unit tests, checks raw records, replays both stochastic studies with their original seeds and compares every regenerated table to the published version. The full fleet replay can take a few minutes.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
make verify plots
# Optional, with Go and a C compiler
make gateway-test
```

Try your own price and service limits without touching any published results.

```bash
python analyze.py --ttft-ms 500 --tpot-ms 30 --hourly 2 --dest scratch/strict
python fleet/plan.py --root results/fleet-unified --boot 120 --price 2 --dest scratch/slower-start
```

For a live Qwen4 replication, follow [the manifest](docs/models.md), start `bash scripts/llama.sh` in one terminal and run `bash scripts/run-load.sh scratch/replica` in another. Every capture requires a fresh directory. Only use authorized local weights. The exact 3B file has a verified local digest and no confirmed public mirror. The [reproduction guide](docs/repeat.md) describes the metadata, plugin fix and how to check alternate packaging.

The workloads are synthetic. Controlled generation budgets isolate performance but cannot certify answer quality. [Inference quality gates](https://github.com/marcllort/inference-quality-gates) tests incident-routing decisions under different policies and loads. [GPU serving on Kubernetes](https://github.com/marcllort/gpu-serving-on-kubernetes) tracks what users see during rollouts and scaling.
