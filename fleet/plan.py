"""Plan a shared queue. All fleet numbers are scenario projections."""

import argparse
import json
from pathlib import Path
from statistics import median
import sys
from model import arrivals, profiles, simulate, CLASSES

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analyze import quantile, save

# One 15 minute sales event. Paid from t=0 through backlog drain.
PEAK = [(180, 2.4), (180, 5.5), (120, 8.0), (180, 4.0), (240, 2.4)]
FAIL = (380, 470)
SCENARIOS = {
    "steady": {},
    "outage": {"fault": FAIL},
    "deadline": {"fault": FAIL, "policy": "deadline"},
    "scale-out": {"fault": FAIL, "ceiling": 12},
}
# Hypothetical units for a candidate deployment, independent of board energy.
BASE_HOURLY = 1.0


def count(rows, meta, price):
    ok = [r for r in rows if r["status"] == "ok"]
    success = sum(r["passed"] for r in rows)
    costs = meta["billable_gpu_s"] * price / 3600
    stats = dict(
        offered=len(rows),
        completed=len(ok),
        budget_met=success,
        rejected=sum(r["status"] == "rejected" for r in rows),
        lost=sum(r["status"] == "lost" for r in rows),
        late=len(ok) - success,
        attainment=100 * success / len(rows),
        gpu_minutes=meta["billable_gpu_s"] / 60,
        spend=costs,
        cost_per_1k_good=1000 * costs / success if success else None,
        peak_replicas=meta["peak_replicas"],
        peak_queue=meta["peak_queue"],
        end_s=meta["seconds"],
        waves=meta["waves"],
    )
    if stats["lost"] + stats["rejected"] + stats["late"] + success != len(rows):
        raise ValueError("outcome mismatch")
    for k in CLASSES:
        cls = [r for r in rows if r["kind"] == k]
        stats[k + "_pct"] = (
            100 * sum(r["passed"] for r in cls) / len(cls) if cls else None
        )
    for field in ["ttft_s", "e2e_s", "wait_s"]:
        for q in [50, 95]:
            stats[f"{field}_p{q}"] = quantile([r[field] for r in ok], q / 100)
    return stats


def validate(root, table, n=40):
    """Fixed split. Calibration inputs and validation seeds are disjoint."""
    protocol = json.loads((root / "protocol.json").read_text())
    output = []
    for seed in protocol["seeds"]:
        observed = [
            json.loads(line)
            for line in (root / f"holdout-{seed}.jsonl").read_text().splitlines()
        ]
        trace, seconds = arrivals(seed, protocol["segments"])
        if sorted((r["i"], r["at"], r["kind"]) for r in observed) != [
            (r.i, r.at, r.kind) for r in trace
        ]:
            raise ValueError("holdout does not match specified trace")
        actual = count(
            observed,
            dict(
                billable_gpu_s=seconds,
                seconds=seconds,
                peak_replicas=1,
                peak_queue=0,
                waves=len({r["wave"] for r in observed if r["wave"] is not None}),
            ),
            0,
        )
        sims = [count(*simulate(trace, seconds, table, 1000 + i), 0) for i in range(n)]
        for field in (
            "attainment",
            "ttft_s_p50",
            "ttft_s_p95",
            "e2e_s_p50",
            "e2e_s_p95",
            "waves",
        ):
            v = [s[field] for s in sims]
            difference = median(v) - actual[field]
            output.append(
                dict(
                    seed=seed,
                    n=len(observed),
                    field=field,
                    observed=actual[field],
                    projected=median(v),
                    p10=quantile(v, 0.1),
                    p90=quantile(v, 0.9),
                    delta=difference,
                    relative_pct=100 * difference / actual[field]
                    if actual[field]
                    else None,
                )
            )
    return output


def plan(root, dest, seeds, price, target, boot):
    table = profiles(root / "calibration.jsonl")
    dest.mkdir(exist_ok=True, parents=True)
    save(dest / "holdout.csv", validate(root, table))
    raw = []
    for i in range(seeds):
        trace, duration = arrivals(5000 + i, PEAK)
        for scenario, settings in SCENARIOS.items():
            for n in range(2, 13):
                rows, meta = simulate(
                    trace, duration, table, 8000 + i, replicas=n, boot=boot, **settings
                )
                result = count(rows, meta, price)
                raw.append(
                    dict(
                        scenario=scenario,
                        base=n,
                        traffic_seed=5000 + i,
                        draw_seed=8000 + i,
                        **result,
                    )
                )
    save(dest / "scenario-runs.csv", raw)
    summary = []
    for scenario in SCENARIOS:
        for n in range(2, 13):
            rows = [r for r in raw if r["scenario"] == scenario and r["base"] == n]

            def values(k):
                return [r[k] for r in rows]

            stats = {
                k: median(values(k))
                for k in (
                    "attainment",
                    "ticket_pct",
                    "history_pct",
                    "spend",
                    "peak_replicas",
                    "lost",
                    "late",
                    "rejected",
                    "ttft_s_p95",
                    "e2e_s_p95",
                    "peak_queue",
                    "cost_per_1k_good",
                )
            }
            p10 = quantile(values("attainment"), 0.1)
            p10_s = min(
                quantile(values("ticket_pct"), 0.1),
                quantile(values("history_pct"), 0.1),
            )
            summary.append(
                dict(
                    scenario=scenario,
                    base=n,
                    **stats,
                    attainment_p10=p10,
                    attainment_p90=quantile(values("attainment"), 0.9),
                    worse_class_p10=p10_s,
                    eligible=p10 >= target and p10_s >= target,
                )
            )
        valid = [x for x in summary if x["scenario"] == scenario and x["eligible"]]
        cheapest = min(valid, key=lambda x: x["spend"]) if valid else None
        print(
            scenario,
            cheapest["base"] if cheapest else "no candidate meets both class floors",
        )
    save(dest / "fleet.csv", summary)
    (dest / "assumptions.json").write_text(
        json.dumps(
            dict(
                simulated=True,
                price_per_gpu_hour=price,
                budget_floor_pct=target,
                boot_s=boot,
                seeds=seeds,
                arrival_segments=PEAK,
                outage=FAIL,
                scenarios=SCENARIOS,
                holdout_repeats=40,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/fleet"))
    p.add_argument("--dest", type=Path, default=Path("projections"))
    p.add_argument("--seeds", type=int, default=30)
    p.add_argument("--price", type=float, default=BASE_HOURLY)
    p.add_argument("--target", type=float, default=95)
    p.add_argument("--boot", type=float, default=45)
    args = p.parse_args()
    if args.seeds < 1 or args.boot < 0 or args.price <= 0 or not 0 < args.target <= 100:
        p.error("bad scenario inputs")
    plan(args.root, args.dest, args.seeds, args.price, args.target, args.boot)
