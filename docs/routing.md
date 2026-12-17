# Which engine would I offer to a ticketing team?

The [fixed-token experiment](engines.md) shows how many tokens each runtime can produce on demand. A customer needs one correctly routed ticket. Generating hundreds of tokens on the way to a wrong letter is expensive work. It earns no credit in this replay.

## Contract and controls

The [design](../routing/design.py) and [collector](../routing/capture.py) were committed before the replay. Four paired blocks have different synthetic IDs and arrival clocks. Each arm starts a fresh engine process. Launch order is vLLM then SGLang, the reverse twice, then vLLM first again. Each window has eight excluded warm-up requests, followed by 48 scored tickets.

- A free-running clock schedules 1 request/s for eight seconds, 4/s for eight, then 1/s for eight. Seeded jitter stays inside each subinterval. Every phase has equal numbers of A, B, C and D. The client does not wait for a completion to send the next ticket.
- Hold the same reconstructed 3B model, tokenizer, chat wrapper, tokenized prompts, temperature zero, seed, 512-token cap, eight concurrent sequences, 2,048 context, prefix reuse disabled and decode graph sizes 1, 2, 4 and 8. The runtime changes as a package. Its scheduler, kernels, memory implementation and metrics differ. This is a deployment comparison.
- A completion must stop normally and exactly match the expected queue letter after parsing. Time runs from **planned arrival** through receipt of the full response, including dispatch lag. The original qualification limit is **six seconds**. The aggregate target is 95% of scheduled requests. Timeouts, wrong routes, truncation and late answers all count against it. Only the bounded response category and generated length are retained.
- Charge the longer of 24 seconds or the time to finish the last request, including drain. A $1/GPU-hour assumption isolates device exposure. It excludes process startup, queueing outside the replay, CPU, network, idle reserve, reviewer effort and support costs. Board energy includes other activity sampled during the run.

## A one-ticket difference at the agreed deadline

![Every offer by planned arrival and full result latency, with routing failures highlighted](../figures/routing.png)

| Engine | Correct in 6 s | p95 finish | Output tok/s | Good/s | $ per 1k good | Board J per good |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| vLLM | 188/192 | 4.55 s | 413.7 | 1.83 | 0.152 | 138.9 |
| SGLang | 187/192 | 3.69 s | 417.9 | 1.84 | 0.151 | 137.8 |

Both clear the original 95% target in every block. All 384 requests returned HTTP 200. No correct answer arrived late under this contract. The two runtimes passed on 187 common tickets and missed four together. Only `S-2131` changed the pass outcome. It hit the length limit in SGLang. The two engines produced different output lengths on 38/192 matched offers. The retained final category and stop reason changed together or separately on just one.

A length stop explains one shared failure. Two more shared cases produced text outside the required letter set. On `S-2135` both returned C instead of B. A fallback that switches engines on a transport error would catch none of those. A deterministic reference check can expose them.

The SGLang trials generated 42,474 output tokens over 101.63 seconds. vLLM generated 42,603 over 102.98 seconds. These windows are shaped by demand and natural stopping, unlike the [separate eight-client fixed-work benchmark](engines.md). Each engine’s prompt and output counter increments aligned with its clients in **all four** measured windows. The small differences in cost and energy at six seconds are too weak to justify a migration.

[All offers](../results/routing) · [Headline numbers](../results/routing.csv) · [Trial records](../results/routing-trials.csv) · [Pair outcomes](../results/routing-pairs.csv) · [Phase breakdown](../results/routing-phases.csv)

## Would the decision survive a stricter promise?

![Repricing each response from two to twelve seconds under both runtimes](../figures/routing-price.png)

| Allowed time | vLLM qualifies | SGLang qualifies | Decision at a 95% pooled floor |
| ---: | ---: | ---: | --- |
| 2 s | 23/192 | 67/192 | Neither |
| 3 s | 120/192 | 168/192 | Neither |
| 4 s | 169/192 | 183/192 | SGLang in the pooled sample |
| 5 s | 184/192 | 186/192 | Both |
| **6 s, original** | **188/192** | **187/192** | **Both** |

At four seconds, SGLang gained **14** qualifying replies. Its four block results were 47, 45, 47 and 44 out of 48, compared with vLLM’s 44, 41, 44 and 40. Only two SGLang blocks and no vLLM blocks individually cleared 95%. A pooled 183 out of 192 clears by a single request. Anyone considering a stricter contract should freeze a new decision policy and test unseen traces, multiple start windows and a much larger set of task families. The 2–12 second curve is a sensitivity analysis on the same observations.

The biggest generator delay was 92.864 ms on vLLM. It was the only dispatch over 10 ms across the two engines. Scoring from dispatch instead of planned arrival changed **none** of the block counts at any integer deadline from two to twelve seconds. That comparison cannot undo the impact a delayed launch might have had on its neighbors. The primary metric keeps the planned clock.

[Every deadline](../results/routing-deadlines.csv) · [Two clock definitions by block](../results/routing-clocks.csv) · [Offline scorer](../routing/report.py) · [Follow-up on constrained choices](choice.md)

## Reproduce

From the repository root, `python routing/report.py --dest scratch/summary` verifies the saved runs. `python plot_routing.py` draws both figures from the recorded arms. The offline checks compare source digests, device configuration, launch order, prompt hashes, runtime arguments and server-side token counts. The alignment column counts launches whose prompt and generation counter deltas both match the client.

For a new measurement, prepare the [two runtime environments and FP16 files](repeat.md#change-the-execution-path-within-vllm). Use the same metadata path for `TOKENIZER` in both environments. Keep unrestricted server logs outside your Git checkout. Run one of the following launches in terminal A with its own activated environment. The first line tells you which PID to pass to the collector. The final `exec` replaces that shell with the serving process.

```bash
# In a dedicated Bash shell, select vllm or sglang for this arm.
engine=vllm
source ".venv-$engine/bin/activate"
export FORMAT=fp16 WEIGHTS="$PWD/scratch/fp16" EXECUTION=graph APC=off
echo "$BASHPID"
exec bash "scripts/$engine.sh"
```

In terminal B, activate the analysis environment. Wait for the loopback health endpoint on port 18641 to respond. Replace the illustrative PID with the one from terminal A. Run one arm, stop only that dedicated server and repeat in the order below. Use a fresh output root for another series. Never mix results from a different checkpoint into the published tree.

```bash
python routing/capture.py --root scratch/routing --engine vllm --block 0 --pid 12345
# After all eight arms
python routing/report.py --root scratch/routing --dest scratch/summary
```

| Block | First process | Second process |
| ---: | --- | --- |
| 0 | vllm | sglang |
| 1 | sglang | vllm |
| 2 | sglang | vllm |
| 3 | vllm | sglang |

The workload is a controlled directory lookup. A deterministic table is cheaper and more reliable for a literal mapping. This replay tests measurement discipline. It is not evidence for deploying a model instead of a lookup.
