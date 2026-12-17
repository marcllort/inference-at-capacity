# From one GPU to a capacity proposal

A support team handles short tickets and longer customer histories. It wants a plan for a 15-minute sales event. The question is whether a bounded gateway can deliver **both** classes within budget during a replica outage, and what the successful responses cost.

The only hardware in these results is one RTX 3090. The simulator represents independent whole-model replicas behind a central queue. It samples **measured waves** of requests on a GPU. It does not model tensor parallelism, continuous batching across waves or distributed networking.

## 1. Predict a trace the GPU has never seen

| Class | Probability | Input → output | First visible text | Complete |
| --- | ---: | ---: | ---: | ---: |
| Ticket | 80% | 192 → 48 | 750 ms | 2 s |
| History | 20% | 768 → 96 | 2 s | 5 s |

The gateway maintains two FIFO queues, accepts at most 40 waiting jobs in total and selects the oldest head. It holds a partial batch until that head is 40 ms old, then sends up to four jobs of its class to one idle replica. A worker takes its next wave only after all responses in the previous wave finish. Every request is charged from its **scheduled arrival**, including gateway waiting. Excess arrivals are counted as rejections at their logical arrival. A replay uses a precomputed trace and accounts for arrivals that occurred during a wave after it drains. This is a timed admission model, not a live gateway returning HTTP 429s.

Ten randomized blocks of eight combinations produce 80 calibration waves, 200 responses per layout. Within each wave the simulator resamples all first/finish offsets and the wave duration together. This retains correlated delays. It draws independently between waves, a significant assumption. Validation uses a different, fixed 85-second piecewise Poisson trace for each seed. The simulator is run 40 times against each trace. Client timings feed the calibrator. Server slot IDs are for diagnosis only.

![Measured and simulated p95 completion times, with four traces under unified storage](../figures/validation.png)

| KV layout | Trace | Offered | Rejected | In budget | Measured p95 | Median predicted p95 | Error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Separate | 241 | 171 | 16 | 14 | 24.44 s | 20.05 s | −18.0% |
| Separate | 991 | 151 | 8 | 27 | 33.35 s | 18.86 s | −43.4% |
| Unified | 241 | 171 | 0 | 45 | 8.77 s | 9.36 s | +6.7% |
| Unified | 991 | 151 | 0 | 59 | 9.31 s | 9.76 s | +4.9% |
| Unified | 1907 | 144 | 0 | 56 | 6.95 s | 7.08 s | +1.8% |
| Unified | 2027 | 149 | 0 | 39 | 10.67 s | 11.04 s | +3.5% |

[First replay](../results/fleet) · [Second replay](../results/fleet-unified) · [Original errors](../projections/holdout.csv) · [Errors after the intervention](../projections-unified/holdout.csv)

The original simulation gave dangerously optimistic tail estimates. Both observations fell above their simulated p90. Replaying a known trace after a change is useful for diagnosis, but choosing the change using that trace makes it weaker validation. Seeds 1907 and 2027 were first used after the change. Even then, three of the four observed unified p95s fall below the simulated p10. The bands cover randomness in service draws only. Calibration is still imperfect and the small validation set cannot certify a fleet.

## 2. Investigate the missed tail

For four short tickets, three of ten original calibration waves used contiguous slot IDs. **Zero of 51** four-ticket waves did so across the two original holdouts. Median wave time rose from 1.71 s in calibration to 1.99 s and 2.20 s respectively. The same count of running sequences can conceal very different execution shapes.

[Numeric assignments](../results/fleet/assignments.jsonl) · [Grouped allocation statistics](../results/allocations.csv) · [Fixed-slot test](../fleet/placement.py) · [Eight paired blocks](../results/placement.csv)

Use the native completion endpoint to pin slot IDs. Send the same four inputs once per pattern per block. Randomize all five patterns in each of eight blocks after a discarded warmup. Verify the returned IDs, zero cached prompt tokens and the exact token budgets. Compare the lower four contiguous slots to the upper four as a control for absolute slot number. Then restart with unified storage and a 2,048-token per-slot cap. The request protocol stays fixed inside this experiment.

![Matched slot placements with separate and unified KV storage](../figures/slots.png)

With separate KV, slots 0, 2, 4 and 7 took a median 2.61 seconds against 1.08 seconds for slots 0–3. The scattered pattern was slower in all eight blocks. The median paired ratio was 2.42×. The two contiguous patterns differed by about 1 ms. The large gap was in decode, with median server timing 2,161 vs 663 ms. On unified KV the corresponding four-request times were 1.085 and 1.090 seconds.

A mechanism is visible in the pinned source. [Qwen4EXP uses a hybrid context](https://github.com/ggml-org/llama.cpp/blob/ef708d40d279b64536dc80cbdcd039ae28bbafda/src/llama-model.cpp#L3420-L3470). Its [hybrid memory code](https://github.com/ggml-org/llama.cpp/blob/ef708d40d279b64536dc80cbdcd039ae28bbafda/src/llama-memory-hybrid.cpp#L79-L93) requests sequential splitting for separate streams. In [split_equal](https://github.com/ggml-org/llama.cpp/blob/ef708d40d279b64536dc80cbdcd039ae28bbafda/src/llama-batch.cpp#L724-L755), an added sequence then needs the next consecutive ID. Gaps can force more microbatches. This explains why the intervention was worth testing. We did not instrument every kernel or directly count internal microbatches on this model. Hardware, runtime revision and architecture matter.

**Check correctness too.** For the most scattered pattern, 28 of 32 decoded text hashes differed from their low-slot counterparts with separate storage, even with greedy decoding. These are artificial fixed-length completions. A hash difference alone says nothing about correctness. [The incident evaluation](https://github.com/marcllort/inference-quality-gates) repeats scored decisions under both layouts and loads.

## 3. Price the degraded case

The [simulation](../fleet/model.py) reuses the unified calibration set. A traffic seed determines arrivals and classes. Independent keyed service streams supply the same sequence of draws for a given class and wave size where policies permit. Each cell has 30 seeds, with arrivals paired across the grid. The 15-minute schedule uses 2.4, 5.5, 8, 4 and 2.4 requests/s for 180, 180, 120, 180 and 240 seconds. The failure removes replica zero between seconds 380 and 470. Unfinished responses on it count as lost and receive no retries. The failed replica is still billed.

1. **Healthy** keeps a fixed fleet.
2. **Outage** changes only availability relative to Healthy.
3. **Earliest deadline** changes only routing relative to Outage. Choose the head with the earliest absolute first-text deadline.
4. **Reactive scaling** uses oldest-first with the same outage. Every five seconds, if two jobs are queued, order one more replica up to twelve. Charge immediately and mark ready after 45 seconds. There is no scale-in. This intentionally simple controller can accumulate several pending orders.

Success requires the **p10 across seeds** of attainment to reach 95% for the pooled population and separately for each class. The lower class statistic is the smaller of the two marginal p10s. It is not a joint guarantee on every event. Rejected, lost and late requests all fail. Each simulated run charges $1 per GPU-hour through drain. The cost ratio uses only in-budget responses in its denominator. Rank qualifying plans within each policy by median spend.

![Projected class floors and unit cost under simulated outages](../figures/fleet.png)

| Simulated policy | Initially ready | Median peak | Pooled p10 | Lower class p10 | Median spend | Median $/1k good | Clears floors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Healthy | 5 | 5 | 98.07% | 97.57% | $1.25 | $0.346 | Yes |
| Outage | 5 | 5 | 93.66% | 92.35% | $1.25 | $0.358 | No |
| Earliest deadline | 5 | 5 | 95.53% | 93.21% | $1.25 | $0.352 | No |
| Outage | 6 | 6 | 98.59% | 98.26% | $1.50 | $0.414 | Yes |
| Reactive scaling | 2 | 10 | 97.31% | 96.81% | $1.95 | $0.538 | Yes |

[Assumptions](../projections-unified/assumptions.json) · [1,320 scenarios and seeds](../projections-unified/scenario-runs.csv) · [44 decisions](../projections-unified/fleet.csv) · [Rejected first calibration for comparison](../projections/)

Starting with two GPUs looks inexpensive until the controller orders capacity repeatedly during boot. Five with a priority rule clears the pooled floor while missing a class floor. Six fixed replicas would be a **candidate to test** if these traffic, billing and failure assumptions matched a real service. The numbers are estimates for this gateway only. A different scheduler may admit new requests during decode, change cache locality or share a queue across tenants.

Before buying capacity, run a multi-replica shadow with measured routing overhead, node startup distributions, peak-length histograms, cancellations and correlated failures. Validate class-specific tail errors and spend on an unseen event. Repeat with a deadline-aware admission limit, paying for pending replicas in the controller, and compare the rejected share. A real release may also need surge headroom as demonstrated by the [Kubernetes experiment](https://github.com/marcllort/gpu-serving-on-kubernetes).

## Reproduce

Run from the repository root with the [local files](models.md) and benchmark dependencies. Start a dedicated server, redirecting its log outside the repository. Use a fresh destination every time. The extractor reads the final numeric 48/96-token server events in wave order. Keep the port private and send no other requests until extraction finishes.

```bash
# Terminal 1. Stop after extraction, then repeat with KV_LAYOUT=unified.
KV_LAYOUT=separate bash scripts/llama.sh > /tmp/serving-lab.log 2>&1
```

```bash
# Terminal 2. For unified, set tag=-unified and add --fresh to capture.py.
tag=
python fleet/placement.py --out "scratch/placement$tag"
python fleet/capture.py --out "scratch/fleet$tag"
python fleet/assignments.py "scratch/fleet$tag" /tmp/serving-lab.log
# After both captures
python fleet/diagnose.py --root scratch --dest scratch
```

The simulator and diagnostics can also be rerun entirely offline. Simulations take longer than analysis because every arrival and drain event is processed.

```bash
python fleet/diagnose.py --dest scratch/audit
python fleet/plan.py --root results/fleet-unified --dest scratch/replay
python fleet/plan.py --root results/fleet-unified --dest scratch/slow-boot --boot 120
```
