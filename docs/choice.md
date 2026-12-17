# Does forcing a legal queue letter improve routing?

A support operation changes its directory by site. The same department can correspond to any of queues A, B, C or D. A team wants to eliminate parsing errors by making only those four strings legal model outputs. This can change how a reasoning model spends its output budget. A valid answer can still send a ticket to the wrong desk.

## The decision, fixed before running

Use one warmed graph-enabled vLLM process and the local VibeThinker-3B FP16 reconstruction. Compare normal completion to the same request with exactly one additional field, `"structured_outputs": {"choice": ["A", "B", "C", "D"]}`. Use the same prompt token IDs, limit of 512, greedy settings, seed, eight slots, disabled prefix caching, KV allocation and offered clock. Include the same eight excluded warm-up records for each window. One model process serves all windows. Run free/choice, choice/free, choice/free, free/choice.

Take the original [arrival design](../routing/design.py) with new synthetic ticket IDs and a fresh directory. In each 48-ticket block every department occurs exactly three times with **each** correct letter. Each four-ticket group uses one directory, and the correct answers are shuffled. This breaks a constant-letter shortcut. A direct, deterministic lookup remains the reference implementation and the sensible production baseline for this exact task.

1. Grade form using a completed, permitted letter after the same final-answer parsing in both arms. Reject length stops. Never persist free-form generated text.
2. Grade semantic accuracy against the **current** directory. Count valid but incorrect letters separately.
3. Grade the primary product outcome on every scheduled offer. A correct answer must finish within six seconds of its planned arrival. Require at least 95% qualifying for the illustrative timing gate. An engine error or malformed answer remains a miss. For deployment, require independent tests of safety and behavior.
4. Account for the full offered interval and drain. Compare token consumption, latency, board energy per qualifying route and cost per 1,000 qualifying routes at an illustrative $1/GPU-hour. A faster response cannot shrink the fixed exposure below 24 seconds.

An improvement in form with a fall in the correct-by-deadline fraction would reject the proposed shortcut. If both improve, test richer and ambiguous tasks on an untouched sample before generalizing. Audit [the generator and intervention](../routing/choice.py), [the scorer](../routing/choice_report.py), [balance tests](../tests/test_choice.py) and [the vLLM structured outputs reference](https://docs.vllm.ai/en/v0.35.0/features/structured_outputs/).

## Every ticket went to B

![Four-by-five confusion matrices show all constrained answers collapsing to one letter](../figures/choice.png)

| vLLM decoding | Valid letter | Correct | Correct within 6 s | p95 response | Board J per qualifying route | $ per 1k qualifying |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Free | 178/192 | 176 | 175 | 5,497 ms | 147.6 | 0.162 |
| Choice | 192/192 | 48 | 48 | 41 ms | 286.7 | 0.556 |

The proposed change eliminated 14 formatting failures. It also replaced 135 previously qualifying routes with misses while rescuing eight. All 192 constrained responses returned **B**, so the only successes were the 48 tickets that belonged there. The 25% accuracy matches a constant answer on this balanced sample. Neither policy met the 95% release target.

The unconstrained arm had 13 length stops, one other invalid response, two legal but wrong letters and one correct reply outside six seconds. Its 43,178 output tokens fell to 384 in the constrained arm. The engine charged two output tokens per constrained completion. The [server counters](../results/choice-trials.csv) reconciled in all eight windows. The parser sees only a single visible decision.

Whole-board consumption declined from 25.83 to 13.76 kJ, yet **energy per qualifying route rose 1.94×**. At the example GPU-hour rate, each thousand usable decisions cost **3.43×** as much. That cost model charges the provisioned worker during the fixed arrival trace. With a shared pool, recovered compute might serve other tenants. Establish that separately with a mixed trace. A per-token invoice would be another cost model.

[Recorded runs](../results/choice) · [Gate summary](../results/choice.csv) · [Paired flips](../results/choice-pairs.csv) · [Return matrix](../results/choice-confusion.csv)

## Was B a side effect of the list order?

After observing the constant response, I ran a [separate diagnostic](../routing/diagnostic.py) on a fresh process with the same model and launch settings. This test reuses the 192 prompts and is excluded from all timing comparisons. It checks a mechanism on those prompts. It is not an independent holdout.

1. Repeat the choice request with the allowed list in forward and reverse order, alternating their order of execution by ticket. Verify each prompt ID hash against the timed experiment. **Both orders returned B for every ticket.**
2. Verify each letter is a single tokenizer ID. With constraints removed, append each letter ID separately to the model input. Read its log probability at that final prompt position via `prompt_logprobs`. The preceding context is the same in all four cases. This teacher-forced score asks how likely each letter was as the very next token. Discard the extra generated token. Store only four numeric scores and ranks per ticket, whether the vocabulary winner was the opening marker, and bounded decisions.
3. Compare the highest-scoring letter with the constrained answer. On **192/192**, the vocabulary winner was the opening `<think>` marker. B was the highest-scoring permitted letter **192/192** times. Even the best letter had a median rank around **2,217** over the full vocabulary. The four letters together had a median probability of about **1.05 × 10⁻¹⁰** at that position.

![Raw score share of the four letters for C-4000 and B's lead over the next letter on all 192 offers](../figures/diagnostic.png)

For `C-4000`, the correct answer is D. B received 47.7% of the four letters’ mass and D received 42.7%. Those percentages divide by **only the mass of A through D**. They are not calibrated probabilities of routing correctly. Greedy choice needs only the largest legal score.

The evidence is consistent with masking almost the entire preferred next-token distribution at the first generation position. An ordinary completion can emit intermediate tokens before the letter. Forcing a letter immediately changes the task. Reversing the list rules out simple list position on these prompts. It does not explain why this checkpoint scores B above D or prove how other templates or engines implement constraints.

[Four raw scores per ticket](../results/diagnostic/positions.jsonl) · [Joined observations](../results/diagnostic-tickets.csv) · [Summary](../results/diagnostic.csv) · [Verifier](../routing/diagnostic_report.py)

## What would block this launch?

Reject the proposed path. For a known directory, use the reference lookup. For unstructured triage, freeze a customer-level holdout, test a model and template intended for direct decisions, and compare them against a classifier or a constraint applied only at a supported final-answer boundary. Monitor label distributions by tenant and expected workload. A collapse alarm needs context because legitimate class prevalence can change. Keep sampled semantic review and balanced golden requests alongside syntax, latency and availability checks.

## Reproduce

From the repository root, recompute the saved evidence with the pinned analysis packages.

```bash
python routing/choice_report.py --dest scratch/summary
python routing/diagnostic_report.py --dest scratch/summary
python plot_choice.py
```

For a live replay use the [graph-enabled vLLM launch](routing.md#reproduce) and its server PID. Use one process for all eight timed windows. Start a fresh identical process for the diagnostic. This requires the documented original local weights or a separate experiment with your own verified checkpoint.

```bash
python routing/choice.py --root scratch/choice --pid 12345
python routing/choice_report.py --root scratch/choice --dest scratch/summary
# After restarting the server, supply its new PID
python routing/diagnostic.py --root scratch/diagnostic --pid 23456
python routing/diagnostic_report.py --root scratch/diagnostic --baseline scratch/choice --dest scratch/summary
```

The diagnostic uses the [vLLM completion protocol](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/entrypoints/openai/completion/protocol.py). A separate [Qwen4 incident study](https://github.com/marcllort/inference-quality-gates) tests JSON schema constraints with different artifacts and task semantics. Do not combine their rates.
