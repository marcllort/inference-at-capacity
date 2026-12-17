# When the prompts fit but the answers might not

An application can fit a burst of input tokens and still run out of space during generation. The KV cache grows with every live sequence. Shrinking a reserved pool can also leave plenty of free GPU memory outside it. Watch the engine and the board separately.

## Check the memory budget

Use the [Qwen2 control configuration](https://huggingface.co/WeiboAI/VibeThinker-3B/blob/51e5928c3cc79ad954fc7a66cc17aa91be7581d7/config.json) with reconstructed FP16 weights and the default half-precision cache. This model has 36 layers, 16 query heads, **two KV heads** and width 2,048. Head width is 2,048 / 16 = 128. Each token position requires K and V in every layer.

```text
2 × 36 layers × 2 KV heads × 128 components × 2 bytes = 36,864 bytes = 36 KiB
8 × 768 prompts                 = 6,144 positions = 216 MiB
8 × (768 + 384) at completion  = 9,216 positions = 324 MiB
```

The last sampled token may not need a KV entry. Subtracting one token per sequence does not change the conclusion. Full blocks, reserved slots and allocation rules affect the usable count. The collector reads the actual cache size from each fresh startup log. This is KV payload only. Weights, framework allocations, scratch, graphs, display memory and other processes are additional. See [the different calculation for Qwen4](models.md) before generalizing.

## One intervention

Keep eight simultaneous clients, a 2,048-token context limit, 2,048 scheduled tokens per step, eager mode, chunked prefill, no prefix reuse, temperature zero and the same vLLM build. Change **only** the KV pool from 1,024 to 256 MiB. Both pools can hold the initial prompts. Only the larger one can hold all completed sequences at once.

Each arm launches a fresh process. Perform one unscored warmup and four measured waves of eight concurrent requests with the same per-wave IDs in both arms. Use three paired blocks in AB, BA, AB order. There are 96 completed responses per pool if every request succeeds. Force 384 generated tokens on every request. This is a stress case for a fixed memory reservation, not the distribution of natural answer lengths.

- Track the counter delta of `vllm:num_preemptions_total`. It counts **events**. One request may be preempted more than once.
- Sample running and waiting requests, KV usage and whole-board counters about every 200 ms. Each scrape adds overhead. Exporter freshness and sampling can hide short peaks. Use the maximum as an observed lower bound on the instantaneous peak.
- Score the maximum gap between adjacent non-empty streamed text events for every response. Flag a stall above **250 ms**. Keep the 95th percentile of request-level TPOT alongside that pause distribution. Inspect the event counts before interpreting gaps as token intervals.
- Divide all generated output tokens by total wave time, including the last response to finish. Match pre- and post-wave counters. Keep server timings separate from client measurements.

Preemption can free KV blocks and allow other sequences to finish. Restoring a request can require computing state again. A first-text SLO can pass while a user waits through a pause later in the stream. Inspect an individual response and corresponding engine telemetry before claiming a causal connection between one event and one user.

## Same first text, a six-second silence

![KV allocation, preemptions and the timing of every text event in the first paired wave](../figures/pressure.png)

| Reserved KV | Usable positions | Peak observed KV | Preemptions | Stalled streams | First text p95 | Max gap p95 | Finish p95 | Output tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,024 MiB | 29,120 | 31.7% | 0 | 0/96 | 506 ms | 168 ms | 10.07 s | 308 |
| 256 MiB | 7,232 | 100% | 24 | 30/96 | 497 ms | 6,435 ms | 16.21 s | 189 |

At 256 MiB the engine had 7,232 usable positions. The prompts consumed 6,144. The remaining 1,088 positions buy only **136 more tokens per stream** if shared evenly. Each request asked for 384. This is a pressure estimate before accounting for block boundaries or unequal progress. The larger pool held the entire batch with headroom.

**The device looked emptier.** Median peak board usage fell from 9,946 to 9,178 MiB. The smaller internal pool still reached 100% observed occupancy in every wave. First text arrived at similar p95 in both arms. Average time per subsequent token at p95 rose from 25.7 to 41.0 ms. That average compresses a six-second pause into a few extra milliseconds per token.

**Preemptions and frustrated users have different denominators.** Every small-pool wave recorded two preemption events. The last two client indices each had gaps over three seconds in all 12 waves. In one wave, the other six streams also paused for about 403 ms. Raising the stall threshold from 250 ms to one second changes the count from 30 to 24. This exploratory match to the number of events does not identify their victims. Client creation order can differ from engine scheduling order. The server counters are aggregate, and one interruption can affect several streams. Every measured response had 384 non-empty text events, and every wave reconciled its token totals.

[Every wave](../results/pressure-waves.csv) · [Client index and stall thresholds](../results/pressure-positions.csv) · [Summary](../results/pressure.csv) · [Raw requests and sampled counters](../results/pressure)

## Make an admission decision

For a fixed volume of this work, falling from 308 to 189 tokens/s implies about **63% more busy GPU time**. Measured board energy per output token rose from 0.82 to 1.33 joules. Reclaiming 768 MiB saved neither time nor board energy here. At eight simultaneous requests a 256 MiB pool cannot guarantee the full requested lengths. Six such requests need exactly 243 MiB of payload, leaving little margin. Six is an arithmetic candidate, not a measured operating point. If a separate workload requires that memory, test a token-aware admission cap, queue delay and rejection rate against an independent arrival trace. Reducing the output cap also changes what the product delivers.

## Repeat

Use the [local reconstructed files and vLLM environment](repeat.md), a free GPU, an unused lab port and no other server. The [runner](../scripts/run-mixed.sh) checks a 16-example chat gate on the first launch of each size. Keep the startup logs private. The offline result checks require only the public numeric observations.

```bash
export WEIGHTS=/path/to/reconstructed TOKENIZER="$PWD/tokenizer"
bash scripts/run-mixed.sh scratch/pool pool
python pressure/report.py --dest scratch/verification
```

[Protocol](../pressure/design.py) · [Capture](../pressure/capture.py) · [Offline scorer](../pressure/report.py) · [vLLM tuning and preemption](https://docs.vllm.ai/en/stable/configuration/optimization/) · [PagedAttention](https://arxiv.org/abs/2309.06180)
