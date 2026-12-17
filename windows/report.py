"""Verify every prefix, server counter and trial. Keep all scored requests."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import analyze
from windows.capture import COMMON, COUNTS, FIRST, design

WIDTH = COMMON["levels"][0]
CONTRACT = design()["contract"]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def good(r):
    return r["ttft_ms"] <= CONTRACT["ttft_ms"] and r["tpot_ms"] <= CONTRACT["tpot_ms"]


def measures(rows):
    n = len(rows)
    passed = sum(map(good, rows))
    return {
        "n": n,
        "passed": passed,
        "missed": n - passed,
        "pass_pct": 100 * passed / n,
        "clears_floor": passed / n >= CONTRACT["minimum_share"],
        "late_first": sum(x["ttft_ms"] > CONTRACT["ttft_ms"] for x in rows),
        "slow_avg": sum(x["tpot_ms"] > CONTRACT["tpot_ms"] for x in rows),
        "first95_ms": analyze.quantile([r["ttft_ms"] for r in rows], 0.95),
        "tpot95_ms": analyze.quantile([r["tpot_ms"] for r in rows], 0.95),
    }


def initial(rows):
    require([r["i"] for r in rows] == list(range(len(rows))), "client sequence")
    require(len(rows) > WIDTH, "need at least one refill")
    head = rows[:WIDTH]
    first_end = min(r["start_ms"] + r["e2e_ms"] for r in head)
    starts = [r["start_ms"] for r in head]
    require(max(starts) < first_end, "initial cohort was not concurrent")
    require(
        min(r["start_ms"] for r in rows[WIDTH:]) >= first_end - 0.01,
        "unexpected overlap",
    )
    return max(starts) - min(starts)


def check_tokens(t, n):
    for name, value in [
        ("prompt_tokens_total", n * COMMON["input"]),
        ("prompt_tokens_cached_total", 0),
        ("tokens_predicted_total", n * COMMON["output"]),
    ]:
        key = "llamacpp:" + name
        require(t["after"][key] - t["before"][key] == value, f"server volume {name}")


def paired(b, short, long):
    require(len(short) < len(long), "order windows from shorter to longer")
    prefix = long[: len(short)]
    require(
        [r["prompt_sha256"] for r in short] == [r["prompt_sha256"] for r in prefix],
        "unpaired prompts",
    )
    left = sum(map(good, short))
    right = sum(map(good, long))
    return {
        "block": b,
        "short": len(short),
        "long": len(long),
        "change_pp": 100 * (right / len(long) - left / len(short)),
        "common": len(short),
        "short_good": left,
        "long_prefix_good": sum(map(good, prefix)),
        "flips": sum(good(r) != good(s) for r, s in zip(short, prefix, strict=True)),
        "different_text": sum(
            r["text_sha256"] != s["text_sha256"]
            for r, s in zip(short, prefix, strict=True)
        ),
    }


def compute(root):
    plan = design()
    require((root / "COMPLETE").is_file(), "incomplete study")
    require(
        json.loads((root / "plan.json").read_text()) == plan, "design or source changed"
    )
    expected = {
        f"b{b}-n{n}" for b, order in enumerate(plan["order"], FIRST) for n in order
    }
    require({p.name for p in root.iterdir() if p.is_dir()} == expected, "trial set")
    trials, pairs, slices, summary = [], [], [], []
    pooled = {n: [] for n in COUNTS}
    device = None
    last = None
    for b, order in enumerate(plan["order"], FIRST):
        arms = {}
        for pos, n in enumerate(order, 1):
            folder = root / f"b{b}-n{n}"
            cfg, group = analyze.read(folder)
            expected_cfg = {
                **COMMON,
                "count": n,
                "offset": b,
                "bench_sha256": plan["files"]["bench.py"],
            }
            require(
                all(cfg[k] == v for k, v in expected_cfg.items()),
                "changed configuration",
            )
            identity = [cfg[k] for k in ("gpu", "driver", "vram_mib", "limit_w")]
            if device is None:
                device = identity
            require(identity == device, "device changed")
            (sample,) = group[WIDTH]
            t, rs, gpu = sample
            require(not t["errors"] and len(rs) == n, "unscored request")
            require(last is None or t["utc"] > last, "order differs from plan")
            last = t["utc"]
            check_tokens(t, n)
            spread = initial(rs)
            require(all(r["cached"] == 0 for r in rs), "unexpected prompt reuse")
            arms[n] = rs
            pooled[n].append(sample)
            trials.append(
                dict(
                    block=b,
                    order=pos,
                    count=n,
                    **measures(rs),
                    initial_missed=sum(not good(r) for r in rs[:WIDTH]),
                    later_missed=sum(not good(r) for r in rs[WIDTH:]),
                    first_spread_ms=spread,
                    seconds=t["seconds"],
                    output_tok_s=n * COMMON["output"] / t["seconds"],
                    peak_c=max(x["core_c"] for x in gpu),
                )
            )
        for n in COUNTS[1:]:
            pairs.append(paired(b, arms[COUNTS[0]], arms[n]))
        paired(b, arms[COUNTS[1]], arms[COUNTS[2]])
    for n, samples in pooled.items():
        total = analyze.summarize(samples, CONTRACT["ttft_ms"], CONTRACT["tpot_ms"])
        rows = [r for _, rs, _ in samples for r in rs]
        summary.append(
            dict(
                count=n,
                blocks=len(samples),
                **measures(rows),
                seconds=total["seconds"],
                output_tok_s=total["tok_s"],
                good_per_s=total["good_req_s"],
                energy_per_token=total["j_per_token"],
            )
        )
        for name, ids in [("initial", slice(0, WIDTH)), ("later", slice(WIDTH, None))]:
            subset = [r for _, rs, _ in samples for r in rs[ids]]
            slices.append(dict(count=n, cohort=name, **measures(subset)))
    positions = []
    for pos in range(min(COUNTS)):
        cohort = [rs[pos] for samples in pooled.values() for _, rs, _ in samples]
        latencies = [r["ttft_ms"] for r in cohort]
        positions.append(
            dict(
                position=pos + 1,
                **measures(cohort),
                min_first_ms=min(latencies),
                median_first_ms=analyze.quantile(latencies, 0.5),
                max_first_ms=max(latencies),
            )
        )
    return {
        "window-positions": positions,
        "windows": summary,
        "window-trials": trials,
        "window-cohorts": slices,
        "window-pairs": pairs,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path("results/windows"))
    cli.add_argument("--dest", type=Path, default=Path("results"))
    args = cli.parse_args()
    reports = compute(args.root)
    args.dest.mkdir(exist_ok=True, parents=True)
    for name, data in reports.items():
        analyze.save(args.dest / (name + ".csv"), data)
    for row in reports["windows"]:
        print(
            row["count"],
            "requests per trial,",
            row["passed"],
            "of",
            row["n"],
            "in budget",
        )
