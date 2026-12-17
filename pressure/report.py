"""Audit each fixed-work burst and compare preemption to user-visible pauses."""

from collections import defaultdict
import argparse
import hashlib
import json
from pathlib import Path
import sys
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analyze import save, lines, quantile
from controls import metrics
from interference.report import worst_pause
from pressure.design import N, INPUT, OUTPUT, ORDER, WAVES, BYTES, SOURCES, PAUSE_MS


def trial(path, block, mib):
    cfg = json.loads((path / "design.json").read_text())
    if not (path / "COMPLETE").exists() or (cfg["block"], cfg["mib"]) != (block, mib):
        raise ValueError("incomplete or mislabelled trial")
    if cfg["files"] != {
        p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in SOURCES
    }:
        raise ValueError("source changed")
    size = int(cfg["flags"]["--kv-cache-memory-bytes"])
    if (
        size != mib * 2**20
        or BYTES != cfg["bytes_per_token"]
        or not 0 <= size // BYTES - cfg["capacity_tokens"] <= 256
    ):
        raise ValueError("wrong launch")
    req, samples = defaultdict(list), defaultdict(list)
    for r in lines(path / "requests.jsonl"):
        req[r["wave"]].append(r)
    for r in lines(path / "samples.jsonl"):
        samples[r["wave"]].append(r)
    waves = lines(path / "waves.jsonl")
    if (
        set(req) != set(samples)
        or set(req) != set(range(WAVES))
        or [w["wave"] for w in waves] != list(range(WAVES))
    ):
        raise ValueError("missing waves")
    signatures = []
    observed = []
    for w in waves:
        key = w["wave"]
        rows = req[key]
        if [r["i"] for r in rows] != list(range(N)):
            raise ValueError("missing requests")
        if any(
            (r["input_tokens"], r["output_tokens"], r["status"], r["cached"])
            != (INPUT, OUTPUT, 200, 0)
            or not 0
            < r["ttft_ms"]
            <= r["last_ms"]
            <= r["e2e_ms"]
            <= w["seconds"] * 1000 + 0.01
            for r in rows
        ):
            raise ValueError("different workload, failure or timing mismatch")
        if len({r["prompt_sha256"] for r in rows}) != N:
            raise ValueError("duplicate prompt")
        signatures.extend(r["prompt_sha256"] for r in rows)
        ss = samples[key]
        if (
            len(ss) < 4
            or ss[-1]["s"] > w["seconds"] + 0.01
            or any(a["s"] >= b["s"] for a, b in zip(ss, ss[1:]))
        ):
            raise ValueError("invalid timeline")
        if not (
            w["last"]["energy_mj"] > w["first"]["energy_mj"]
            and max(r["core_c"] for r in [w["first"], w["last"], *ss]) < 83
        ):
            raise ValueError("GPU samples")
        data = metrics(w, rows)
        if data["calls"] != N:
            raise ValueError("counter mismatch")
        base = w["before"]["vllm:num_preemptions_total"]
        counts = [s["num_preemptions_total"] - base for s in ss]
        if not (
            counts == sorted(counts)
            and min(counts) >= 0
            and max(counts) <= data["preemptions"]
        ):
            raise ValueError("inconsistent preemption count")
        pauses = [worst_pause(r) for r in rows]
        observed.append(
            dict(
                block=block,
                mib=mib,
                wave=key,
                seconds=w["seconds"],
                n=len(rows),
                capacity_tokens=cfg["capacity_tokens"],
                preemptions=data["preemptions"],
                prompt_tokens=data["prompt"],
                generated_tokens=data["generated"],
                aligned=data["aligned"],
                queue_mean_ms=data["queue_s"] * 1e3 / N,
                max_busy_pct=max(r["busy"] for r in ss),
                peak_used_mib=max(r["used_mib"] for r in ss),
                peak_running=max(s["num_requests_running"] for s in ss),
                peak_waiting=max(s["num_requests_waiting"] for s in ss),
                max_usage_pct=max(s["kv_cache_usage_perc"] for s in ss) * 100,
                joules=(w["last"]["energy_mj"] - w["first"]["energy_mj"]) / 1000,
                worst_pause_ms=max(pauses),
                stalls=sum(x > PAUSE_MS for x in pauses),
                rows=rows,
            )
        )
    shared = [cfg[k] for k in ("gpu", "driver", "vram_mib", "limit_w")] + [
        {k: v for k, v in cfg["flags"].items() if k != "--kv-cache-memory-bytes"}
    ]
    return cfg["utc"], shared, signatures, observed


def summarize(group):
    rows = [r for w in group for r in w["rows"]]
    pauses = [worst_pause(r) for r in rows]

    def total(k):
        return sum(r[k] for r in group)

    def p95(k):
        return quantile([r[k] for r in rows], 0.95)

    return dict(
        mib=group[0]["mib"],
        capacity_tokens=group[0]["capacity_tokens"],
        waves=len(group),
        requests=len(rows),
        aligned=total("aligned"),
        preemptions=total("preemptions"),
        with_preemption=sum(r["preemptions"] > 0 for r in group),
        peak_running=max(w["peak_running"] for w in group),
        peak_waiting=max(w["peak_waiting"] for w in group),
        peak_measured_cache_pct=max(w["max_usage_pct"] for w in group),
        median_peak_board_mib=median(r["peak_used_mib"] for r in group),
        p95_first_ms=p95("ttft_ms"),
        p95_tpot_ms=p95("tpot_ms"),
        p95_max_gap_ms=quantile(pauses, 0.95),
        p95_finish_ms=p95("e2e_ms"),
        stalled=total("stalls"),
        output_tok_s=len(rows) * OUTPUT / total("seconds"),
        j_per_token=total("joules") / (len(rows) * OUTPUT),
        one_to_one_events=sum(r["text_events"] == OUTPUT for r in rows),
    )


def report(root, dest):
    launch = ""
    common = None
    seen = {}
    groups = defaultdict(list)
    trials = []
    for block, arms in enumerate(ORDER):
        for size in arms:
            utc, setup, sig, obs = trial(root / f"b{block}-{size}", block, size)
            if launch >= utc:
                raise ValueError("launch order")
            if common is None:
                common = setup
            if common != setup:
                raise ValueError("mismatched launch flags or GPU")
            if seen.setdefault(block, sig) != sig:
                raise ValueError("unmatched token IDs")
            launch = utc
            groups[size].extend(obs)
            trials.extend({k: v for k, v in x.items() if k != "rows"} for x in obs)
    summary = [summarize(group) for group in groups.values()]
    dest.mkdir(exist_ok=True, parents=True)
    save(dest / "pressure.csv", summary)
    save(dest / "pressure-waves.csv", trials)
    positions = []
    for size, waves in groups.items():
        # IDs describe creation order in the client. We do not observe victim IDs.
        for i in range(N):
            pauses = [worst_pause(r) for w in waves for r in w["rows"] if r["i"] == i]
            if len(pauses) != len(waves):
                raise ValueError("missing request index")
            positions.append(
                dict(
                    mib=size,
                    client_index=i,
                    n=len(pauses),
                    over_250ms=sum(x > 250 for x in pauses),
                    over_1s=sum(x > 1000 for x in pauses),
                    over_3s=sum(x > 3000 for x in pauses),
                    shortest_max_gap_ms=min(pauses),
                    median_max_gap_ms=median(pauses),
                    longest_max_gap_ms=max(pauses),
                )
            )
    save(dest / "pressure-positions.csv", positions)
    for r in summary:
        print(
            r["mib"], "MiB,", r["preemptions"], "preemptions,", r["stalled"], "stalls"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/pressure"))
    p.add_argument("--dest", type=Path, default=Path("results"))
    args = p.parse_args()
    report(args.root, args.dest)
