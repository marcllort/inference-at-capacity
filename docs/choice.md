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
