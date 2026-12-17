"""Recompute all summary numbers from per-request events and NVML counters."""

import argparse
import csv
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path


def quantile(values, q):
    """Type 7 interpolation, including the endpoints."""
    v = sorted(values)
    i = (len(v) - 1) * q
    a = int(i)
    return v[a] + (i - a) * (v[min(a + 1, len(v) - 1)] - v[a])


def lines(path):
    return [json.loads(x) for x in path.read_text().splitlines()]


def benchmark_configs(root):
    """Keep the next-token study separate without hiding a partial benchmark."""
    for cfg in sorted(root.glob("*/config.json")):
        record = json.loads(cfg.read_text())
        if "routing/diagnostic.py" in record.get("files", {}) and "levels" not in record:
            # This independent dataset is checked by routing/diagnostic_report.py.
            continue
        yield cfg


def read(directory, verify=True):
    config = json.loads((directory / "config.json").read_text())
    trials = lines(directory / "trials.jsonl")
    req = defaultdict(list)
    gpu = defaultdict(list)
    for row in lines(directory / "requests.jsonl"):
        req[row["trial"]].append(row)
    for row in lines(directory / "gpu.jsonl"):
        gpu[row["trial"]].append(row)

    def require(ok, message):
        if not ok:
            raise ValueError(f"{directory.name} {message}")

    if verify:
        require((directory / "COMPLETE").exists(), "incomplete")
        require(set(req) == set(gpu) == {t["trial"] for t in trials}, "orphan records")
        require(
            len(trials) == len(req) == len(config["levels"]) * config["blocks"],
            "trial count",
        )
        expected = []
        for block in range(config["offset"], config["offset"] + config["blocks"]):
            levels = list(config["levels"])
            random.Random(config["seed"] + block).shuffle(levels)
            expected.extend(
                (f"b{block:02d}-{i:02d}", level) for i, level in enumerate(levels)
            )
        require(
            [(t["trial"], t["level"]) for t in trials] == expected, "seeded trial order"
        )
        require(
            config["bench_sha256"]
            in {
                # Original Qwen4 run before adding the SGLang CLI choice. See
                # git show b355ddbd80842f6a5fa905fa1dd8ad27fbe32bba:bench.py
                "aae4090bcade5def71a2e43f830fa48f11a7549941d58eb4b0e108820ad9689c",
                hashlib.sha256(
                    Path(__file__).with_name("bench.py").read_bytes()
                ).hexdigest(),
            },
            "bench.py hash",
        )
    groups = defaultdict(list)
    for t in trials:
        key = t["trial"]
        rows = req[key]
        samples = gpu[key]
        if verify:
            require(
                sorted(r["i"] for r in rows) == list(range(config["count"])),
                "request IDs",
            )
            require(
                len(samples) >= 2
                and samples[-1]["energy_mj"] > samples[0]["energy_mj"],
                "energy",
            )
            require(
                all(
                    a["t_ms"] < b["t_ms"] and a["energy_mj"] <= b["energy_mj"]
                    for a, b in zip(samples, samples[1:])
                ),
                "counter or timestamp reversal",
            )
            require(
                all(
                    0 <= x["busy"] <= 100
                    and 0 <= x["mem_busy"] <= 100
                    and 0 <= x["used_mib"] <= config["vram_mib"]
                    for x in samples
                ),
                "implausible device sample",
            )
            require(
                all(x["core_c"] < config["abort_c"] for x in samples), "core too hot"
            )
            require(
                samples[-1]["t_ms"] >= t["seconds"] * 1000 - 1, "early telemetry end"
            )
            require(sum("error" in row for row in rows) == t["errors"], "failure count")
            for r in rows:
                if "error" in r:
                    continue
                require(
                    r["status"] == 200
                    and r["output_tokens"] == config["output"]
                    and r["input_tokens"] == config["input"],
                    "token count or HTTP error",
                )
                require(
                    0 < r["ttft_ms"] <= r["last_ms"] <= r["e2e_ms"], "monotonic timing"
                )
                require(
                    r["start_ms"] >= 0
                    and r["start_ms"] + r["e2e_ms"] <= t["seconds"] * 1e3 + 0.01,
                    "request outside trial",
                )
                if config["mode"] == "rate":
                    require(
                        abs(r["schedule_ms"] - 1000 * r["i"] / t["level"]) <= 0.001,
                        "offered arrival times",
                    )
                require(
                    all(g >= 0 for g in r["event_deltas_us"])
                    and abs(
                        r["tpot_ms"]
                        - (r["last_ms"] - r["ttft_ms"]) / (r["output_tokens"] - 1)
                    )
                    < 0.001,
                    "per-token timing",
                )
                require(
                    len(r["event_deltas_us"]) == r["text_events"] - 1, "chunk count"
                )
                require(
                    abs(sum(r["event_deltas_us"]) / 1000 - r["last_ms"] + r["ttft_ms"])
                    < 0.15,
                    "gap duration",
                )
        groups[t["level"]].append((t, rows, samples))
    return config, groups


def summarize(group, ttft=750, tpot=35, hourly=1.0):
    elapsed = sum(t["seconds"] for t, _, _ in group)
    all_rows = [r for _, rs, _ in group for r in rs]
    rows = [r for r in all_rows if "error" not in r]
    samples = [s for _, _, gs in group for s in gs]
    ok = [r for r in rows if r["ttft_ms"] <= ttft and r["tpot_ms"] <= tpot]
    tokens = sum(r["output_tokens"] for r in rows)
    joules = sum(
        (gs[-1]["energy_mj"] - gs[0]["energy_mj"]) / 1000 for _, _, gs in group
    )
    rates = [
        sum(r.get("output_tokens", 0) for r in rs) / t["seconds"] for t, rs, _ in group
    ]
    sampled_ms = sum(gs[-1]["t_ms"] - gs[0]["t_ms"] for _, _, gs in group)

    def avg(field):
        # Left Riemann sum. The last sample is an endpoint, not an extra 200ms.
        return sum(
            a[field] * (b["t_ms"] - a["t_ms"])
            for _, _, gs in group
            for a, b in zip(gs, gs[1:])
        ) / sum(gs[-1]["t_ms"] - gs[0]["t_ms"] for _, _, gs in group)

    def pct(field, q):
        return quantile([r[field] for r in rows], q)

    waits = [r["start_ms"] - r["schedule_ms"] for r in rows if "schedule_ms" in r]
    gaps = [dt / 1000 for r in rows for dt in r["event_deltas_us"]]
    return dict(
        n=len(all_rows),
        trials=len(group),
        errors=len(all_rows) - len(rows),
        seconds=elapsed,
        tok_s=tokens / elapsed,
        min_tok_s=min(rates),
        max_tok_s=max(rates),
        req_s=len(rows) / elapsed,
        good_req_s=len(ok) / elapsed,
        good_tok_s=sum(r["output_tokens"] for r in ok) / elapsed,
        pass_pct=100 * len(ok) / len(all_rows),
        slo_pass=len(ok),
        output_tokens=tokens,
        ttft50_ms=pct("ttft_ms", 0.5),
        ttft95_ms=pct("ttft_ms", 0.95),
        tpot50_ms=pct("tpot_ms", 0.5),
        tpot95_ms=pct("tpot_ms", 0.95),
        e2e50_ms=pct("e2e_ms", 0.5),
        e2e95_ms=pct("e2e_ms", 0.95),
        chunk95_ms=quantile(gaps, 0.95) if gaps else None,
        single_token_stream_pct=100
        * sum(r["text_events"] == r["output_tokens"] for r in rows)
        / len(rows),
        gpu_pct=avg("busy"),
        mem_busy_pct=avg("mem_busy"),
        mean_mib=avg("used_mib"),
        peak_mib=max(s["used_mib"] for s in samples),
        peak_c=max(s["core_c"] for s in samples),
        watts=joules / (sampled_ms / 1000),
        joules=joules,
        j_per_token=joules / tokens,
        cost_per_million=hourly * elapsed / 3600 * 1e6 / tokens,
        cost_per_1k_good=hourly * elapsed / 3600 * 1e3 / len(ok) if ok else None,
        dispatch_lag95_ms=quantile(waits, 0.95) if waits else None,
    )


def tabulate(paths, ttft, tpot, hourly, verify=True):
    summaries = []
    trials = []
    for path in paths:
        c, groups = read(path, verify)
        for level, group in sorted(groups.items()):
            prefix = dict(run=path.name, mode=c["mode"], level=level)
            summaries.append({**prefix, **summarize(group, ttft, tpot, hourly)})
            for t, rs, gs in group:
                trials.append(
                    {
                        **prefix,
                        "trial": t["trial"],
                        **summarize([(t, rs, gs)], ttft, tpot, hourly),
                    }
                )
    return summaries, trials


def save(name, rows):
    with name.open("w", newline="") as out:
        w = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow(
                {k: round(v, 5) if isinstance(v, float) else v for k, v in row.items()}
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results"))
    p.add_argument("--dest", type=Path, default=Path("results"))
    p.add_argument("--ttft-ms", type=float, default=750)
    p.add_argument("--tpot-ms", type=float, default=35)
    p.add_argument("--hourly", type=float, default=1.0)
    args = p.parse_args()
    paths = [x.parent for x in benchmark_configs(args.root)]
    if not paths or min(args.ttft_ms, args.tpot_ms, args.hourly) <= 0:
        p.error("need measurements and positive budgets")
    args.dest.mkdir(exist_ok=True, parents=True)
    total, trials = tabulate(paths, args.ttft_ms, args.tpot_ms, args.hourly)
    save(args.dest / "summary.csv", total)
    save(args.dest / "by-trial.csv", trials)
    for row in total:
        print(
            f"{row['run']:<22} {row['level']:5g} {row['tok_s']:6.1f} tok/s  "
            f"{row['ttft95_ms']:6.0f} ms TTFT p95  {row['good_req_s']:5.2f} good req/s"
        )
