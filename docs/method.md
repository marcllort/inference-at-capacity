# Reading a capacity benchmark

A support application streams a short recommendation to an agent. The example product owner wants the first visible text within 750 ms and average generation time at most 35 ms per output token. Both limits apply to **each** answer. The workload keeps output length fixed, including after a potential stop token. This controls work in a capacity experiment. It does not evaluate answer quality.

## Experiments on one board

| Question | Change | Keep fixed |
| --- | --- | --- |
| What does another client buy? | 1, 2, 4, 8, 12, 16 closed-loop clients | GSQ-IQ3, eight slots, separate KV, 192 input and 96 output tokens |
| What if users arrive independently? | 1.5, 2.5, 3 or 4 scheduled requests/s | Same server and budget, 48 events per run |
| Why does a four-request wave vary? | Exact IDs of four occupied slots | Same prompt quartet in a block, 192 → 48, no prompt cache |
| Is the effect specific to KV layout? | Separate or unified KV | Replay the same slot assignments, retain 2,048 tokens per slot |

[Model and launch details](models.md) · [Request code](../bench.py) · [Offline scorer](../analyze.py) · [Trial table](../results/by-trial.csv) · [Full summary](../results/summary.csv)

Each main load point comprises three randomized blocks. Each trial warms up with eight excluded requests and measures 48 more. The client pre-tokenizes synthetic inputs before timing and uses loopback HTTP with server-sent events. It reuses connections and counts errors. A failed trial prevents the `COMPLETE` marker. Prompt and output SHA-256 digests support pairing without storing generations. Clock readings inside a run use monotonic nanoseconds. The UTC trial timestamp provides provenance.

Closed-loop workers send the next request as soon as the previous stream ends. They self-throttle when latency rises. Scheduled arrivals use regular intervals on a clock and drain outstanding responses. Their latency starts at dispatch. The client also records target time so dispatch lag can be audited separately. The largest p95 dispatch lag across scheduled rates was 2.08 ms or less. Neither experiment includes cold start, WAN, TLS termination, authentication, rate limiting, retrieval or a browser.

### What gets counted

- **TTFT** is dispatch to the first nonempty text event. A status header, role or empty delta does not count. A buffered client can make this differ from time to the first sampled model token.
- **TPOT** here equals time between first and last text events divided by reported completion tokens minus one. It is an average per response. A long pause can hide inside that average. The [event deltas](../results/qwen4-concurrency/requests.jsonl) let you inspect individual gaps. SSE chunks may combine tokens or omit partial characters. The gap distribution is a chunk metric.
- **End-to-end time** ends when the stream closes. p95 uses linear interpolation over all successful responses at a level. The aggregate rate divides all completed output tokens by total trial seconds, including drain. Never average per-trial percentiles.
- **Goodput** counts only responses meeting both budgets per measured second. Attainment divides that count by all attempts. A level can maximize goodput yet violate a 95% attainment target. A request can meet first-text latency but stream too slowly.
- **Cost** uses a hypothetical $1 per GPU-hour, charging the measured window. Divide spend by good requests and multiply by 1,000. For energy, subtract cumulative board energy endpoints, convert mJ to J and divide by completed output tokens. Host energy, cooling, spare capacity, utilization outside the test and operator cost are excluded.
- **GPU busy time** is the time-weighted average of NVML utilization samples. [NVML defines this counter](https://docs.nvidia.com/deploy/nvml-api/620/api/structnvmlUtilization__t.html) in terms of kernel activity. It cannot establish arithmetic throughput, memory bandwidth, SM occupancy or a bottleneck on its own. Polling every 200 ms may read overlapping source windows. The busy, memory and power averages use the exact sampled interval, from the first device read to the last. The throughput denominator uses the full trial clock. Display activity and driver reservations affect whole-board measurements.

## Two different decisions

| Concurrent clients | Output tok/s, trial range | p95 TTFT | p95 TPOT | In budget | Good requests/s | $ per 1k good |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 100.3–101.5 | 124 ms | 9.0 ms | 144/144 | 1.05 | 0.26 |
| 2 | 154.6–157.0 | 244 ms | 11.6 ms | 144/144 | 1.62 | 0.17 |
| 4 | 204.5–207.0 | 424 ms | 18.1 ms | 144/144 | 2.15 | 0.13 |
| 8 | 270.5–274.8 | 808 ms | 27.2 ms | 123/144 | 2.42 | 0.11 |
| 12 | 272.5–275.6 | 3,558 ms | 26.4 ms | 18/144 | 0.36 | 0.78 |
| 16 | 272.8–276.0 | 3,604 ms | 26.5 ms | 3/144 | 0.06 | 4.67 |

With a 95% response-level floor, four is the highest **tested** closed-loop load that qualifies. Eight gives more good requests per second, but misses the floor. A batch user who tolerates waiting has a different decision. The trial ranges at eight and sixteen overlap. Extra clients beyond the eight server slots spend time waiting while TPOT stays near the value at eight. The trace cannot separate every source of queue time. Validate with server wait histograms and an admission experiment before committing to a cap.

![Goodput rescored at seven first-text budgets](../figures/budgets.png)

![GPU busy time, memory, latency and energy per generated token](../figures/resources.png)

Board usage remained near 16.68 GiB across levels. The process allocates model storage, KV and recurrent buffers at startup. Request occupancy inside those buffers can change without visibly changing board allocation. More useful tokens per second at similar power explain the energy drop. The decreasing busy-time reading alongside rising throughput rules out treating that percentage as a direct estimate of spare requests/s.

![Regular offered traffic and delivered service](../figures/rates.png)

At 2.5 scheduled requests/s, 142 of 144 met both limits. At 3/s, 52 did. At 4/s, 27 did. At 3/s, the p95 first-text delay was already 2.61 seconds. This is a finite-burst test. Validate real arrival bunching, cancellations, long histories and a longer soak before setting a quota. The [mixed replay](fleet.md) changes the workload and admission policy and should be interpreted separately.

## Check the stopping rule

The original sweep scores 48 requests per trial. In a [counterbalanced follow-up](windows.md), the same eight-client service crossed the 95% floor when the measured population grew to 192. Compare the first eight arrivals with later requests before applying a capacity recommendation to a different traffic pattern.

## Check the records

Run `python analyze.py --dest scratch/summary` from the repository root. Supply `--ttft-ms 500 --tpot-ms 30 --hourly 2` to re-price and re-score existing events. Each measurement directory includes a config, per-request rows, trial boundaries, anonymized cumulative server metrics and NVML samples. No warmup record enters the scored windows. Inspect [one closed-loop run](../results/qwen4-concurrency) and [the scheduled run](../results/qwen4-rate).

The first traces carry the [original harness digest](../results/qwen4-concurrency/config.json) from commit `b355ddbd80842f6a5fa905fa1dd8ad27fbe32bba`. The later cross-engine client added SGLang support and a chat-formatted control workload. The scorer recognizes the archived hash and the current source, rejects incomplete sets and checks token counts, event timing and energy endpoints. Three short trials reveal gross saturation. They give little confidence about p99.9 or day-to-day variance.
