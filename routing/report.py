"""Re-score the same offers on both engines. Retain every deadline failure."""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analyze import lines, quantile, save
from routing.design import (
    DEADLINE_S,
    ENGINES,
    LIMIT,
    NOMINAL_S,
    ORDER,
    TARGET,
    WARM,
    N,
    cases,
    check_order,
    hashes,
)


def latency(row):
    return row["finish_s"] - row["scheduled_s"]


def exact(row):
    return (
        "error" not in row
        and row["status"] == 200
        and row.get("reason") == "stop"
        and row.get("answer") == row["expected"]
    )


def good(row, seconds=DEADLINE_S):
    return exact(row) and latency(row) <= seconds


def check_rows(rows, block, workload=cases):
    expected = workload(block)
    if len(rows) != N + WARM:
        raise ValueError("incomplete replay")
    identity = []
    for r, key in zip(rows, expected, strict=True):
        if any(r[k] != v for k, v in key.items() if k != "prompt"):
            raise ValueError("changed workload")
        if not (r["scheduled_s"] - 0.001 <= r["start_s"] < r["finish_s"]):
            raise ValueError("invalid timestamps")
        if not re.fullmatch("[a-f0-9]{64}", r["prompt_sha256"]):
            raise ValueError("invalid prompt hash")
        identity.append((r["prompt_sha256"], r["input_tokens"]))
        if "error" in r:
            if key["phase"] == "warmup":
                raise ValueError("warmup transport failure")
            continue
        if not (
            r["status"] == 200
            and r["answer"] in ("A", "B", "C", "D", "unfinished", "other")
            and 1 <= r["output_tokens"] <= LIMIT
            and r["reason"] in ("stop", "length", "unexpected")
        ):
            raise ValueError("invalid response fields")
    if len({x[0] for x in identity}) != len(identity):
        raise ValueError("duplicate tokenized prompt")
    return identity


def counters(cfg, rows):
    def delta(suffix):
        name = cfg["engine"] + ":" + suffix
        v = cfg["after"][name] - cfg["before"][name]
        if v < 0:
            raise ValueError("counter reset")
        return v

    p = delta("prompt_tokens_total")
    g = delta("generation_tokens_total")
    hits = (
        "vllm:prefix_cache_hits_total"
        if cfg["engine"] == "vllm"
        else "sglang:cached_tokens_total"
    )
    hit = cfg["after"].get(hits)
    if hit is not None and hit - cfg["before"].get(hits, 0) != 0:
        raise ValueError("unexpected cache hits")
    return dict(
        server_in=p,
        server_out=g,
        aligned=(
            p == sum(r["input_tokens"] for r in rows)
            and g == sum(r.get("output_tokens", 0) for r in rows)
        ),
    )


def trial(root, block, engine):
    d = root / f"b{block}-{engine}"
    if not (d / "COMPLETE").exists():
        raise ValueError("missing trial completion")
    cfg = json.loads((d / "trial.json").read_text())
    if cfg["engine"] != engine or cfg["block"] != block or cfg["files"] != hashes():
        raise ValueError("mixed launch or sources")
    check_order(cfg["order"], block, engine)
    return observations(d, cfg, cases)


def observations(d, cfg, workload):
    engine, block = cfg["engine"], cfg["block"]
    rows = lines(d / "requests.jsonl")
    keys = check_rows(lines(d / "warmup.jsonl") + rows, block, workload)
    samples = lines(d / "gpu.jsonl")
    if not (
        len(samples) > 30
        and samples[0]["s"] < 0.2
        and max(NOMINAL_S, max(r["finish_s"] for r in rows)) <= cfg["seconds"] + 0.00001
        and samples[-1]["s"] >= cfg["seconds"]
        and max(s["core_c"] for s in samples) < 83
        and all(
            a["s"] <= b["s"] and a["energy_mj"] <= b["energy_mj"]
            for a, b in zip(samples, samples[1:])
        )
    ):
        raise ValueError("invalid sample range")
    j = (samples[-1]["energy_mj"] - samples[0]["energy_mj"]) / 1000
    return dict(
        engine=engine,
        block=block,
        utc=cfg["utc"],
        rows=rows,
        identity=keys,
        seconds=cfg["seconds"],
        joules=j,
        flags=cfg["flags"],
        device=[cfg[k] for k in ("gpu", "driver", "vram_mib", "limit_w")],
        **counters(cfg, rows),
    )


def count(rs, seconds):
    ok = sum(exact(x) for x in rs)
    timely = sum(good(x, seconds) for x in rs)
    errors = sum("error" in x for x in rs)
    over = sum(x.get("reason") == "length" for x in rs)
    return dict(
        n=len(rs),
        errors=errors,
        limit=over,
        exact=ok,
        correct_late=ok - timely,
        good=timely,
        good_pct=100 * timely / len(rs),
        pass_floor=timely / len(rs) >= TARGET,
    )


def group(arms, deadline=DEADLINE_S):
    rs = [r for a in arms for r in a["rows"]]
    seconds = sum(a["seconds"] for a in arms)
    joules = sum(a["joules"] for a in arms)
    x = count(rs, deadline)
    output = sum(r.get("output_tokens", 0) for r in rs)
    return dict(
        engine=arms[0]["engine"],
        deadline_s=deadline,
        **x,
        seconds=seconds,
        p95_finish_s=quantile([latency(r) for r in rs], 0.95),
        max_lag_ms=1000 * max(r["start_s"] - r["scheduled_s"] for r in rs),
        tokens=output,
        tok_s=output / seconds,
        good_per_s=x["good"] / seconds,
        usd_1k=seconds / (3.6 * x["good"]) if x["good"] else None,
        joules=joules,
        joules_good=joules / x["good"] if x["good"] else None,
        aligned=sum(a["aligned"] for a in arms),
        launches=len(arms),
    )


def paired(first, second, deadline):
    if first["identity"] != second["identity"]:
        raise ValueError("different tokenized inputs")
    pairs = list(zip(first["rows"], second["rows"], strict=True))
    tally = Counter((good(x, deadline), good(y, deadline)) for x, y in pairs)
    return dict(
        block=first["block"],
        deadline_s=deadline,
        n=len(pairs),
        both=tally[True, True],
        only_vllm=tally[True, False],
        only_sglang=tally[False, True],
        neither=tally[False, False],
        changed_result=sum(
            (x.get("answer"), x.get("reason")) != (y.get("answer"), y.get("reason"))
            for x, y in pairs
        ),
        changed_length=sum(
            x.get("output_tokens") != y.get("output_tokens") for x, y in pairs
        ),
    )


def clock_sensitivity(arm, deadline):
    rows = arm["rows"]
    lag = [1000 * (r["start_s"] - r["scheduled_s"]) for r in rows]
    return dict(
        engine=arm["engine"],
        block=arm["block"],
        deadline_s=deadline,
        offers=len(rows),
        from_plan=sum(good(r, deadline) for r in rows),
        from_dispatch=sum(
            exact(r) and r["finish_s"] - r["start_s"] <= deadline for r in rows
        ),
        lag_p95_ms=quantile(lag, 0.95),
        lag_max_ms=max(lag),
        lag_above_10ms=sum(x > 10 for x in lag),
    )


def report(root, dest):
    groups = {e: [] for e in ENGINES}
    trials = []
    pairs = []
    previous = ""
    hardware = None
    for block, order in enumerate(ORDER):
        for engine in order:
            arm = trial(root, block, engine)
            if arm["utc"] <= previous:
                raise ValueError("wrong launch chronology")
            previous = arm["utc"]
            if hardware is None:
                hardware = arm["device"]
            if hardware != arm["device"]:
                raise ValueError("device changed")
            if groups[engine] and groups[engine][0]["flags"] != arm["flags"]:
                raise ValueError("changed runtime flags")
            groups[engine].append(arm)
            trials.append(
                dict(
                    block=block,
                    **group([arm]),
                    server_in=arm["server_in"],
                    server_out=arm["server_out"],
                )
            )
        pairs.append(paired(groups["vllm"][-1], groups["sglang"][-1], DEADLINE_S))
    summary = [group(g) for g in groups.values()]
    phases = []
    for engine, arms in groups.items():
        for phase in ("before", "burst", "after"):
            rs = [r for arm in arms for r in arm["rows"] if r["phase"] == phase]
            phases.append(
                dict(
                    engine=engine,
                    phase=phase,
                    **count(rs, DEADLINE_S),
                    p95_finish_s=quantile([latency(r) for r in rs], 0.95),
                )
            )
    budgets = [group(g, d) for g in groups.values() for d in range(2, 13)]
    sensitivity = [
        clock_sensitivity(arm, d)
        for g in groups.values()
        for arm in g
        for d in range(2, 13)
    ]
    dest.mkdir(exist_ok=True, parents=True)
    for name, rows in [
        ("routing", summary),
        ("routing-trials", trials),
        ("routing-pairs", pairs),
        ("routing-deadlines", budgets),
        ("routing-phases", phases),
        ("routing-clocks", sensitivity),
    ]:
        save(dest / (name + ".csv"), rows)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/routing"))
    p.add_argument("--dest", type=Path, default=Path("results"))
    args = p.parse_args()
    for r in report(args.root, args.dest):
        print(r["engine"], r["good"], "of", r["n"], "correct and on time")
