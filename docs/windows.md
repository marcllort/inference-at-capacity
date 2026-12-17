# Does the length of a benchmark change a launch decision?

A short onboarding run appeared to disagree with the longer Qwen4 result. In the original eight-client trials, all seven misses per 48 requests were among the first eight arrivals. The first 16-request exercise also had seven misses. This motivated a new experiment. Those pilot observations are excluded from the comparison.

## Design recorded before the follow-up

Use six new prompt blocks, 101 through 106. In each, run 16, 48 and 192 scored requests on a single warm Qwen4 GSQ-IQ3 process in llama.cpp. Use all six permutations of the three run lengths once, in a seeded order. Hold the model, eight closed-loop clients, eight active slots, 192 input tokens, 96 output tokens, cache policy, eight warmups per trial and local endpoint fixed. Tokenize the longest prompt list once per block, then use its first N requests in each condition. Keep every attempt.

The primary contrast is the paired change in share meeting **both** first text within 750 ms and average generation within 35 ms per later token, from 16 to 48 requests. Report the 192-request extension and the illustrative 95% release decision separately. Diagnose position effects by splitting the initially dispatched eight requests from subsequent work. Check prompt identity, first-text p95, TPOT p95, misses by position, time and output rate. Only the scored count changes. The device remains warm across runs, so six blocks are repeated observations on one system.

A synchronized first wave could add a fixed number of late replies. Diluting that count would improve the fraction even if no user in the first wave saw a faster response. Alternatively, sustained load could keep adding late replies or thermal drift could dominate. Inspect all blocks before choosing an explanation. The experiment does not identify a kernel or predict real arrivals.

## What changed

**The first eight customers saw the same pass pattern in every trial.** Only one of those eight met the contract. Every later request did. At 192 scored requests the overall pass rate cleared the release floor even though all seven initial misses remained.

![Whole-window attainment and first-text timing for all 16 shared request positions](../figures/windows.png)

| Scored per trial | In budget across six trials | Share | First text p95 | TPOT p95 | Output tok/s | Good/s | 95% floor |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 16 | 54/96 | 56.25% | 881 ms | 26.1 ms | 269.5 | 1.58 | Miss |
| 48 | 246/288 | 85.42% | 874 ms | 28.0 ms | 267.9 | 2.38 | Miss |
| 192 | 1,110/1,152 | 96.35% | 630 ms | 28.6 ms | 264.7 | 2.66 | Pass |

In each block the primary comparison gained **29.17 percentage points** from 16 to 48 requests. With the 192-request extension, the three trial scores were 9/16, 41/48 and 185/192. All 18 trials completed without transport errors. Every miss exceeded the first-text limit. None exceeded the average token limit.

[Design and file hashes](../results/windows/plan.json) · [Pooled table](../results/windows.csv) · [All 18 trials](../results/window-trials.csv) · [Matched prefixes](../results/window-pairs.csv) · [Initial and later groups](../results/window-cohorts.csv) · [Positions 1 to 16](../results/window-positions.csv)

## Read one block

Compare [16](../results/windows/b101-n16/requests.jsonl), [48](../results/windows/b101-n48/requests.jsonl) and [192 requests](../results/windows/b101-n192/requests.jsonl) in block 101. Client indices are zero-based in the raw rows. Position 1 on the chart is index 0 in a file. Indices 1 through 7 missed the budget. The figure orders requests by the client list. Actual dispatch and server execution order can differ.

Across all trials, the largest spread in first-eight dispatch timestamps was 1.08 ms. The initially synchronized clients entered before the first completion. The next requests could only start after a client finished its response. The model was already warm. The later arrival pattern was paced by service completions. A long run puts less weight on the initial burst.

Every input hash in a shorter run matched the corresponding prefix of the longer runs in its block. The first 16 pass flags changed on zero of 96 paired positions in each comparison. Generated text hashes differed on 12/96 and 0/96 positions for the 48- and 192-request comparisons against 16, respectively. Fixed token counts control the amount of output. They cannot establish semantic correctness.

## Why this matters for a service

With seven fixed misses, the pass fraction is `1 − 7/N`. At N = 140 it reaches 95%. That crossing is a mathematical consequence of the denominator. An endpoint handling repeated short shifts can expose more customers to the initial burst than a continuously busy queue. Picking a longer benchmark after seeing the results could approve the same system that disappointed those customers.

For a real launch I would specify the arrival process and stopping rule before measurement. Score shift-start bursts and continuing traffic separately. Report both the session-start experience and whole-service attainment. Replay real burst spacing, outstanding work and cancellations on a held-out schedule. Keep the 48-request baseline for the original comparison, and resist turning it into a universal production concurrency cap.

The evidence supports a change in **which requests carry weight**. It does not isolate a particular kernel, cache path or scheduler decision. Six paired prompt blocks on a single warm GPU do not measure between-host variability. The fixed length and forced output also limit transfer to interactive chat.

## Reproduce

From the repository root, use the [analysis environment](../README.md#reproduce). No GPU is needed to rescore the published runs.

```bash
python windows/report.py --dest scratch/window-check
diff -u results/windows.csv scratch/window-check/windows.csv
```

To collect new data, verify the local Qwen4 GSQ-IQ3 shards and engine with the [model manifest](models.md). Run `bash scripts/llama.sh` with its default separate layout in a dedicated terminal. Wait for readiness. In the analysis environment use a new directory.

```bash
python windows/capture.py --out scratch/new-windows
python windows/report.py --root scratch/new-windows --dest scratch/new-summary
```

Stop the dedicated server after the capture. The [collector](../windows/capture.py) records one plan and 18 trial directories. The [verifier](../windows/report.py) checks completion markers, collection order, identity of controlled settings, prompt prefixes, client counts, server token deltas, cache counters, timing, power samples and overlap of the initial wave. It recomputes findings without requiring a replication to match these pass counts.
