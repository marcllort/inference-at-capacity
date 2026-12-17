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

## Repeat

Use the [local reconstructed files and vLLM environment](repeat.md), a free GPU, an unused lab port and no other server. The [runner](../scripts/run-mixed.sh) checks a 16-example chat gate on the first launch of each size. Keep the startup logs private. The offline result checks require only the public numeric observations.

```bash
export WEIGHTS=/path/to/reconstructed TOKENIZER="$PWD/tokenizer"
bash scripts/run-mixed.sh scratch/pool pool
python pressure/report.py --dest scratch/verification
```

[Protocol](../pressure/design.py) · [Capture](../pressure/capture.py) · [Offline scorer](../pressure/report.py) · [vLLM tuning and preemption](https://docs.vllm.ai/en/stable/configuration/optimization/) · [PagedAttention](https://arxiv.org/abs/2309.06180)
