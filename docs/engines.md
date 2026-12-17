# What an engine comparison can establish

A team has a working GGUF model and wants to move its endpoint to a different runtime. The first question is whether the new stack can interpret the **same file**. The second is whether it still answers the same task. Only then is a timing comparison useful.

[Capture recipe](repeat.md) · [Benchmark](../bench.py) · [Raw results](../results) · [Server counter checks](../controls.py) · [Paired text agreement](../results/agreement.csv)

## Why the comparison uses a different model from the capacity study

The local Qwen4-35B-A3B artifacts use the GGUF architecture tag `qwen4exp`. The [installed adapter probe](../scripts/check_gguf.py) failed name mapping with that tag and two common spellings in [this environment](../compatibility/qwen4-adapter.json). That is a specific format and version result. It says nothing about vLLM support for other Qwen4 representations. A [native Qwen4 recipe](https://github.com/vllm-project/vllm/blob/main/recipes/models/Qwen/Qwen4-35B-A3B.yaml) and a [GGUF loader](https://docs.vllm.ai/en/stable/features/quantization/gguf/) exercise different paths.

I kept the existing Qwen4 files for the service, evaluation and rollout studies. For the common-engine control I used another local file, **VibeThinker-3B Q8_0**, with Qwen2 architecture and tied embeddings. No Qwen4 number is used to calculate an engine speedup. The [control recipe](repeat.md) documents a required vLLM plugin fix and a limitation on external bit-for-bit replication.

## Test behavior before timing

An initial test sent a bare completion prompt and allowed one generated token. The expected answer was a single routing letter. [llama.cpp](../compatibility/rejected-llama-gguf.jsonl) got 7/16 and [vLLM](../compatibility/rejected-vllm-gguf.jsonl) got 6/16. Their answers agreed on 15/16 cases. Agreement was a poor proxy for correctness.

To identify whether a larger cap alone was enough, the [paired test](../scripts/chat_check.py) held the output cap at 1,536 for both arms. One prompt was bare and the other used explicit chat delimiters, a fixed system message and the assistant turn marker. The order alternated by balanced randomization in groups of four. The validator strips a completed reasoning section, accepts only the expected single letter and counts unfinished reasoning as a failure. No reasoning text is saved.

| Stack | Plain, 1,536 cap | Chat, 1,536 cap |
| --- | ---: | ---: |
| [llama.cpp](../compatibility/format-control.jsonl) | 0/16 | 15/16 |
| [vLLM, APC off](../compatibility/format-vllm-off.jsonl) | 0/16 | 16/16 |

Format includes the whole wrapper. The experiment cannot attribute the difference to one special token. Serving variants must get at least 14/16 on the chat check. This smoke gate rejects gross failures. Sixteen repeated tasks cannot establish general model equivalence. See the [complete format table](../results/format.csv) and [incident release evaluation](https://github.com/marcllort/inference-quality-gates) for the distinction.

## Same bytes across engines

The timing workload has 192 prompt tokens and 96 output tokens. Force the budget, use greedy decoding, suppress EOS stopping and exclude warmups. Each of three blocks contains the same 32 unique prompts at one, four and eight clients in seeded random order. The [comparison check](../scripts/verify_control.py) rejects mismatches in the ordered token-ID digests, counts, device, driver, power cap and workload settings. Each engine has a 2,048-token context limit per sequence and up to eight live sequences. Automatic prefix reuse is off.

The stack is the treatment. Kernels, numeric implementation, internal token budgets, batching and server overhead vary together. These are configurations a user can actually launch with these files. Each stack was measured in its own time window. Hardware stayed fixed but time effects are not randomized across engines. Throughput divides total tokens by total observed trial time. The range is the minimum and maximum of three trial rates.

![Three identical-workload GGUF launches with measured throughput ranges and first text p95](../figures/engines.png)

| Engine and build | 1 client, tok/s | 4 clients, tok/s | 8 clients, tok/s | p95 first text at 8 | J/token at 8 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [llama.cpp b12987](../results/engine-llama) | 166.5 | 354.8 | 670.5 | 232 ms | 0.38 |
| [vLLM 0.35.0 + GGUF plugin](../results/engine-vllm) | 35.4 | 106.5 | 163.1 | 2,198 ms | 1.58 |
| [SGLang 1.0.0](../results/engine-sglang) | 39.0 | 115.9 | 175.7 | 2,120 ms | 1.47 |

The three engines returned identical text hashes for all 288 matched requests. Across the 27 GGUF trials the [token audit](../results/budget-audit.csv) matched request usage to server counter deltas. SGLang did not report cached-token details on the client. Reuse was disabled at launch. These are 96 distinct input sequences, each repeated at three loads. The [SGLang chat check](../compatibility/format-sglang.jsonl) got 15/16. All three builds processed the same stored matrices. The llama.cpp path had the highest measured rate for this particular Q8_0 file. At four clients its trial rates ranged from **251 to 462 tok/s**. Do not treat its pooled 355 as a stable point estimate. Slot sensitivity on Qwen4 is a lead to investigate here, not a diagnosis for this different architecture.

At eight clients vLLM recorded a mean queue duration below 0.02 ms and a mean prefill duration around 1,925 ms. It recorded no preemption. The client's mean first-text time was about 1,953 ms. Increasing the queue limit would not address the main measured interval. The [profiles](profiling.md) test where the GPU work went. This result cannot predict an FP16 deployment, a different model family or a multi-GPU service.

## One flag, two prefix distributions

A support application can put the customer ID before or after a shared policy. Both input distributions here have 1,024 tokens and a 32-token output budget. Each workload uses unique job tags. The two sets differ in **where text starts to vary**. First run each set with prefix caching off. Then enable it on the same vLLM GGUF path, repeating the matched token sequences. This is a warmed-cache comparison. The first customer following a cold deployment has a different experience.

Automatic prefix caching (APC) uses computed KV state for matching token blocks at the **beginning** of a prompt. Reuse stops when the blocks diverge. Repeated words later in the prompt do not make a shared prefix. The reused state can skip prefill work. Output tokens still require generation. Keep authorization and tenant boundaries intact when deciding what can be cached or shared. See [the vLLM APC design](https://docs.vllm.ai/en/stable/features/automatic_prefix_caching/).

The client records `prompt_tokens_details.cached_tokens`. The server exports cumulative hit and query counters. Subtract the pre-trial sample from the post-trial sample and divide the **sum of hit deltas by the sum of query deltas**. Disabled-cache trials may report zero queries. That ratio is undefined. A measured zero cached-token count is still a valid client observation. An aligned snapshot matches the number of requests, input tokens and generated tokens seen by the client. The [raw counter differences](../results/metrics.csv) expose any delayed updates. The [phase summary](../results/phases.csv) reports separate means. Do not subtract marginal p95s to invent a per-request wait time.

![Effect of moving a unique field on first-text latency at concurrency one and four](../figures/cache.png)

| ID location | Clients | Cached input, on | p95 first text, off → on | Output tok/s, off → on | J per output token, off → on |
| --- | ---: | ---: | ---: | ---: | ---: |
| Late | 1 | 93.75% | 1,430 → 84 ms | 14.6 → 36.7 | 16.41 → 5.65 |
| Late | 4 | 93.75% | 5,759 → 397 ms | 19.6 → 107.3 | 13.17 → 2.37 |
| Early | 1 | 0.26% | 1,414 → 1,410 ms | 14.8 → 14.7 | 16.23 → 16.25 |
| Early | 4 | 0% | 5,667 → 5,652 ms | 19.8 → 19.9 | 13.01 → 13.00 |

With the late ID, all 192 requests used 960 cached tokens. At one client, the server's mean prefill time fell from 1,407 to 79 ms. Mean decode time stayed near 780–790 ms. At four clients the mean decode interval also fell substantially. Other requests can interrupt generation with prefill work. The next [scheduler experiment](scheduling.md) measures interruptions directly. Only 74 of the 96 four-client requests with caching met both the 750 ms first-text and 35 ms average token budgets.

**Two unexpected hits.** With the early ID, clients 0 and 1 of trial `b00-00` each reused 128 tokens. The short smoke check on this server used overlapping job tags. Its involvement is plausible but block provenance was not traced. The primary table keeps every observation. A [paired sensitivity check](../results/reuse-sensitivity.csv) removing these same two inputs on both sides gives p95 of 1,414 and 1,410 ms for the 94 remaining pairs. This changes neither the practical conclusion nor the experimental unit. Isolate the cache or use disjoint smoke-test IDs in a repeat.

All 24 trial snapshots reconciled on request, prompt and generated-token counts. On enabled trials the two sources agreed on cache totals. Generated-text hashes matched in 159/192 late-ID pairs and 192/192 early-ID pairs. No semantic checks were made on these forced-length completions. A cache speedup is insufficient evidence to approve a behavior change.

[Late ID off](../results/cache-off) · [Late ID on](../results/cache-on) · [Early ID off](../results/low-off) · [Early ID on](../results/low-on)

## Separating weight storage from execution

Reconstruct the same Q8_0 matrices locally into half-precision safetensors. Convert the floating-point norms and biases to FP16 as well. Check the parameter map, finite values and tensor hashes on re-read. Compare the GGUF path to FP16 safetensors in eager mode. This changes the execution path, including kernel choices, rounding and loader integration. Original pre-quantization detail cannot be recovered. The [manifest](../compatibility/reconstruction.json) allows comparing reconstructed tensor identities without shipping weights.

Both vLLM launches used Qwen2ForCausalLM through the Transformers modeling backend, FlashAttention 2 and a 29,120-token KV pool. The [GGUF startup evidence](../compatibility/backend-vllm-off.json) shows a GGUF embedding method and 144 GGUF linear modules. The [FP16 startup evidence](../compatibility/backend-vllm-eager.json) shows unquantized float16 modules. [The extractor](../scripts/backend.py) keeps only whitelisted fields. The control file has 434 tensors, 253 in Q8_0 and 181 in F32. All 434 passed the FP16 write-and-read check.

| vLLM eager | Clients | Output tok/s | p95 first text | p95 average token time | Within both budgets | Board J/token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [GGUF](../results/engine-vllm) | 1 | 35.4 | 245 ms | 26.2 ms | 96/96 | 5.72 |
| [FP16](../results/float-eager) | 1 | 41.3 | 51 ms | 24.1 ms | 96/96 | 5.94 |
| GGUF | 4 | 106.5 | 1,099 ms | 34.5 ms | 24/96 | 2.43 |
| FP16 | 4 | 159.9 | 78 ms | 24.8 ms | 96/96 | 1.51 |
| GGUF | 8 | 163.1 | 2,198 ms | 45.3 ms | 0/96 | 1.58 |
| FP16 | 8 | 309.9 | 140 ms | 25.5 ms | 96/96 | 0.79 |

Here a larger on-disk representation improved throughput under load. At eight clients, mean prefill fell from about 1,925 to 98 ms while mean queue time remained under 0.02 ms. The two paths produced 288/288 matching text hashes. The 750 ms first-text and 35 ms average token budgets apply **jointly to each request**. Board memory in use at eight clients averaged 9,155 and 9,949 MiB respectively, including other board users and memory reserved by the driver. These board-wide totals cannot isolate the bytes used by weights. At one client FP16 consumed slightly more energy per output token. Keep the traffic distribution in the cost model.

## Cross-check the reconstructed tensors

Repeat on [SGLang using safetensors](../results/float-sglang). Both serving stacks load the same files and use half precision with graph replay and prefix reuse disabled. Both passed 16/16 chat checks. SGLang uses Triton attention, a 16,384-token budget and its own scheduler. vLLM uses FlashAttention 2 and a 29,120-token pool. Eight sequences of 192 + 96 tokens fit easily in both. The stacks still differ in multiple ways. Treat each launch as a whole.

![Per-load tokens per second and first-text p95 for SGLang and vLLM using identical reconstructed FP16 files](../figures/fp16.png)

| Clients | Output tok/s, vLLM → SGLang | First-text p95, ms | Average token time p95, ms | Board J/token |
| --- | ---: | ---: | ---: | ---: |
| 1 | 41.3 → 50.8 | 51 → 44 | 24.1 → 19.7 | 5.94 → 5.10 |
| 4 | 159.9 → 195.0 | 78 → 98 | 24.8 → 20.5 | 1.51 → 1.33 |
| 8 | 309.9 → 374.4 | 140 → 166 | 25.5 → 21.1 | 0.79 → 0.69 |

Each launch met both example budgets on 288/288 requests, with identical returned text and reconciled usage in all 18 trials. At eight clients SGLang had **20.8% higher output throughput**, while vLLM delivered first text 26 ms sooner at p95. For the existing 750 ms contract, test an arrival replay, the real traffic mix and a release evaluation before comparing the cost of the two deployments. These runs did not measure regularly arriving traffic on either 3B engine.

The SGLang GGUF and safetensors outputs also matched on 288/288. That consistency across these fixed synthetic sequences cannot certify behavioral parity on arbitrary prompts.

### Would the choice survive a tighter contract?

![Qualifying requests per second when varying one latency limit at a time](../figures/contracts.png)

Change only the first-text limit to **150 ms**. At eight clients, vLLM still qualifies 96/96 requests, while SGLang qualifies 31/96. SGLang's qualifying counts range from 5 to 14 of 32 per trial. At the example rate of $1/GPU-hour, the timed work costs **$0.086 versus $0.221 per 1,000 qualifying responses**. At the original 750 ms limit the same engines deliver 3.23 versus 3.90 qualifying responses per second. Combining the faster stack's throughput with the other stack's latency would produce a configuration that was never measured.

This is an **exploratory** sensitivity analysis. I chose 150 ms after looking at the latency distributions. The [full threshold grid](../results/contracts.csv) holds the second objective fixed in each sweep. Each point applies both limits to the same requests. These are closed-loop replays at eight clients. The faster stack is offered jobs sooner. Define real user budgets before the next test and validate on a common arrival trace. Use `python analyze.py --ttft-ms 150 --tpot-ms 35 --dest scratch/strict` to reproduce this one scenario.

## Decode graph replay

For the next pair, leave the reconstructed files in place. Disable compilation in both arms. Change the CUDA graph mode from NONE to FULL_DECODE_ONLY with candidate capture sizes 1, 2, 4 and 8. Replaying a captured execution can reduce CPU submission overhead. Shapes that cannot be replayed may still take an eager path. Capture consumes startup time and memory, both excluded from the steady-state throughput calculation. See [the vLLM graph design](https://docs.vllm.ai/en/stable/design/cuda_graphs/).

![Eager storage comparison and separate decode-graph experiment](../figures/execution.png)

| Clients | Output tok/s, off → on | p95 first text, ms | p95 mean token time, ms | Board busy fraction | J/token |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 41.3 → 102.1 | 51 → 29 | 24.0 → 9.6 | 41.0 → 99.1% | 5.91 → 2.54 |
| 4 | 159.9 → 357.4 | 79 → 78 | 24.8 → 10.7 | 44.7 → 99.2% | 1.50 → 0.73 |
| 8 | 309.5 → 669.0 | 140 → 148 | 25.5 → 11.4 | 43.8 → 99.1% | 0.79 → 0.39 |

The [control log summary](../compatibility/backend-vllm-no-graph.json) and [treatment log summary](../compatibility/backend-vllm-graph.json) show the same reported module counts, FlashAttention 2, evaluation backend and cache capacity. Only the treatment reported completed capture. All 288 matched output hashes agree. At eight clients this launch delivered **2.16×** the rate with about half the energy per token. Its first-text tail did not improve there. Capturing decode can reduce repeated launches while leaving much of the first-token path outside the graph. The change in sampled device activity is consistent with shorter device gaps. A direct measurement of CPU submission and stream idle intervals would be needed to allocate the gain precisely.

The three client levels align with capture sizes and have tightly controlled token counts. A service also needs tests for partial batches, pad waste, alternate shapes, early stops, graph memory at startup and p99 with real arrivals. Never apply the 2.16× factor to a fleet by assumption. [Raw off](../results/float-no-graph) · [Raw on](../results/float-graph)

### Give both engines the graph treatment

![Matched launches, with and without decode graph replay in each engine](../figures/graphs.png)

| FP16, 8 clients | Output tok/s | p95 first text | p95 mean token time | Whole-board J/token |
| --- | ---: | ---: | ---: | ---: |
| vLLM, graphs off | 309.5 | 140 ms | 25.5 ms | 0.79 |
| vLLM, decode replay | 669.0 | 148 ms | 11.4 ms | 0.39 |
| SGLang, graphs off | 374.4 | 166 ms | 21.1 ms | 0.69 |
| [SGLang, decode replay](../results/float-sg-graph) | 749.3 | 143 ms | 10.3 ms | 0.35 |

The same prefill-graph prohibition, eight-sequence limit and 1, 2, 4 and 8 decode sizes apply on the two replay launches. SGLang's eight-client rate doubled. SGLang with replay delivered 12.0% more output tokens/s than the measured vLLM graph path. The earlier **no-replay** 150 ms sensitivity cannot settle the choice between these different launches. The [status extractor](../scripts/sg_graphs.py) saw [429 sampled eager lines](../compatibility/backend-sglang-fp16.json) in the control log and [455 graph lines](../compatibility/backend-sglang-graph.json) on the treatment process. Those counts include other activity such as warmups and checks. They indicate the execution path. They do not measure a hit ratio.

The **first** SGLang replay attempt [stopped during a warmup](../compatibility/sglang-graph-interrupted/status.json) before the second trial. The client saw a disconnect. A subsequent health check succeeded. The cause remains unresolved. The [32 completed requests](../compatibility/sglang-graph-interrupted/requests.jsonl) stay separate from the complete three-block repeat on the same live server with a new client. A release evaluation should count startup and disconnect failures independently of timing eligibility.

Each graph pair matched all 288 output text hashes, both SGLang FP16 launches passed all 16 chat checks, and all 72 completed engine/format timing trials across this page's fixed 192 → 96 token workload reconciled with engine totals. Changes in numeric behavior on other inputs remain possible.

Follow a timing difference into the [GPU kernel profiles](profiling.md), then test [competing prompt lengths](scheduling.md) and [what happens when a stream is abandoned](cancellation.md).
