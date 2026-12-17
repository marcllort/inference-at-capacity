# When long prompts interrupt a stream

Support agents draft live replies. A separate service is summarizing batches of incoming documents. A long prompt has no visible place on the agent’s screen. Its GPU work can still interrupt the letters appearing there. How much time can we move from one class to the other with the scheduler alone?

## Protocol fixed before collection

Use the reconstructed FP16 control on vLLM 0.35.0, eager mode, one GPU, no prefix reuse, up to 8 live sequences and a 2,048-token context. Enable chunked prefill in both arms. Vary only the scheduler’s **maximum batched tokens per iteration** between 2,048 and 256. The server records no sensitive command-line fields. The capture client checks the selected launch flags against the live process.

- At time zero launch two 192-token agent prompts with 128-token responses. At +250 ms in a mixed wave, inject four documents of 1,536 input tokens and 32 generated tokens each. The server sees a burst smaller than its slot limit. There is no client-side concurrency gate.
- Use 12 mixed waves and four chat-only waves in seeded random order per launch. Match prompt IDs, classes, arrival targets and wave order across the two launches in a block. Run three blocks in AB, BA, AB order, with fresh processes and two discarded mixed warmups per launch. This mitigates time drift without eliminating it.
- Include all waves. Check whether each document was actually dispatched between the first and last text events of **both** chat requests. Report the worst dispatch delay. A missed overlap is evidence about the workload generator, even if the request eventually succeeded.
- An example agent contract requires initial text within **250 ms** of scheduled arrival and no gap between consecutive non-empty chunks over **75 ms**. A document has **1.5 s** from scheduled arrival to stream close. These assumptions illustrate how to review a change with two customers. Neither budget is a universal threshold.
- Each chat contributes **one maximum pause** to the distribution. A pooled p95 over every event could hide a single long stall in each stream. A p95 of averages per output token has a different meaning again. Report whether text event counts were one-to-one with token counts. A proxy or tokenizer may combine or delay events.
- Use total scored wave time including drain for the throughput denominator. Exclude preparation, warmup and waits between waves. This coordinated burst is a stress case. It cannot price a day of random arrivals.

## What an average hid

![Burst-level maximum chat pause and last document completion under the two chunked prefill budgets](../figures/scheduling.png)

| Scored waves | Tokens/step | Chat first text p95 | Chat average token time p95 | Chat max pause p95 | Chats in budget | Doc p95 finish | Docs in budget |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 12 chat only | 2,048 | 92.5 ms | 24.4 ms | 30.2 ms | 24/24 | — | — |
| 12 chat only | 256 | 79.3 ms | 24.5 ms | 29.8 ms | 24/24 | — | — |
| 36 mixed | 2,048 | 79.0 ms | 27.5 ms | 164.8 ms | **0/72** | 1,294 ms | 144/144 |
| 36 mixed | 256 | 79.3 ms | 24.7 ms | 36.0 ms | **72/72** | 1,446 ms | 144/144 |

The documents overlapped both active chats in all 72 mixed waves. The two budgets gave nearly identical chat-only pauses. Under mixed arrivals the p95 of each chat’s **worst pause** differed by a factor of 4.6. Across all three blocks, no chat passed both limits at 2,048 and every chat passed at 256. The per-token averages differed by less than 3 ms. Output rate rose from 109.0 to 120.8 tokens/s, and the combined rate of qualifying chats and documents rose from 1.14 to 1.89 per second.

A scheduler can admit a large amount of prefill work alongside decode. A smaller token budget divides long prompts into more pieces and can give an existing stream more frequent opportunities to advance. The document now needs more iterations to finish prefill. Here doc first-text p95 rose from 530 to 682 ms. These client observations are consistent with that mechanism. We did not record internal scheduling decisions per iteration. The isolated wave controls narrow the explanation.

**Who pays?** With the original 1.5 s document objective both arms passed, but the slowest small-budget document had just 45 ms to spare. Re-scoring at **1.4 seconds** yields 144/144 versus 108/144. This second threshold was chosen after seeing the results. The [full sensitivity grid](../results/document-deadlines.csv) makes that visible. Ask the document customer about their deadline before picking a budget. A separate queue, engine or GPU pool carries its own utilization and failure costs.

All 96 scored waves reconciled server token counters with the client. No preemptions occurred. One mixed chat at 256 had unequal text-event and token counts. The primary metric remains a gap between visible text events. The worst dispatch lag across all waves was 27.7 ms. Synthetic outputs are forced to length, and the paired intervention uses one device and a fixed arrival offset. Check a realistic shape distribution, a wider budget grid, graph replay, answer quality and sustained utilization before a production rollout.

[Per-request streams](../results/interference) · [Per-wave evidence](../results/interference-waves.csv) · [Block contrasts](../results/interference-blocks.csv) · [Summary](../results/interference.csv)

## Repeat the intervention

From the repository root, prepare the same local FP16 files and dedicated Python environment as in [the engine lab](engines.md). The capture script requires Linux procfs access to the caller's own vLLM process. The [runner](../scripts/run-mixed.sh) starts and stops only its own server, checks the first launch of each budget against 16 routing examples and refuses an occupied lab port. Keep process logs private.

```bash
export WEIGHTS=/path/to/reconstructed TOKENIZER="$PWD/tokenizer"
bash scripts/run-mixed.sh scratch/mixed
# Offline reanalysis of the checked-in events
python interference/report.py --dest scratch/verification
```

[Workload definitions](../interference/design.py) · [Collector](../interference/capture.py) · [Offline scorer](../interference/report.py) · [vLLM tuning notes](https://docs.vllm.ai/en/stable/configuration/optimization/) · [Sarathi-Serve](https://arxiv.org/abs/2403.02310)
