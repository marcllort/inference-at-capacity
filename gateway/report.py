"""Audit policy pairs using independent edge spans, client streams and engine counters."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analyze import save, lines, quantile
from gateway.design import (
    ORDER,
    FILES,
    LEAVERS,
    FOLLOWERS,
    INPUT,
    LONG,
    SHORT,
    STOP,
    DELAY,
    BUDGET_MS,
)

N = LEAVERS + FOLLOWERS


def by_group(entries):
    groups = defaultdict(list)
    for r in entries:
        groups[r["block"], r["mode"]].append(r)
    return groups


def reconcile(w, clients, spans):
    if any([r["i"] for r in rows] != list(range(N)) for rows in (clients, spans)):
        raise ValueError("unmatched or unsorted IDs")
    for r, s in zip(clients, spans, strict=True):
        leaves = r["i"] < LEAVERS
        if not (
            r["leaves"] == leaves
            and s["downstream_closed"] == leaves
            and r["status"] == s["upstream_status"] == 200
        ):
            raise ValueError("unexpected client or server outcome")
        if not (
            0
            <= s["wait_ms"]
            <= s["first_body_ms"]
            <= s["finished_ms"]
            <= w["seconds"] * 1e3 + 2
        ):
            raise ValueError("bad span")
        if (r["schedule_ms"], r["input_tokens"], r["cap"]) != (
            (0, INPUT, LONG) if leaves else (DELAY * 1000, INPUT, SHORT)
        ):
            raise ValueError("input changed")
        if r["start_ms"] < r["schedule_ms"] - 1:
            raise ValueError("early dispatch")
        if leaves:
            if (
                r["text_events"] != STOP
                or "output_tokens" in r
                or s["state"] not in ("eof", "canceled")
            ):
                raise ValueError("incomplete disconnect evidence")
        elif (
            s["state"] != "eof"
            or r["output_tokens"] != SHORT
            or not (0 < r["ttft_ms"] <= r["last_ms"] <= r["e2e_ms"])
        ):
            raise ValueError("follower did not complete")
    if (
        w["first"]["core_c"] >= 83
        or w["last"]["core_c"] >= 83
        or w["last"]["energy_mj"] <= w["first"]["energy_mj"]
    ):
        raise ValueError("board observation")
    d = {k: v - w["before"][k] for k, v in w["after"].items()}
    if (
        min(d.values()) < 0
        or d["length"] < sum(s["state"] == "eof" for s in spans)
        or d["length"] + d["abort"] > N
        or d["prompt_tokens_total"] != INPUT * N
    ):
        raise ValueError("server counters do not reconcile")
    if any(
        d[k]
        for k in (
            "running",
            "waiting",
            "prefix_cache_hits_total",
            "num_preemptions_total",
            "error",
            "stop",
            "repetition",
        )
    ):
        raise ValueError("confounding server events")
    if any(w[k][v] for k in ("before", "after") for v in ("running", "waiting")):
        raise ValueError("service not drained")
    if (
        not N * SHORT - (SHORT - STOP) * LEAVERS
        <= d["generation_tokens_total"]
        <= LONG * LEAVERS + SHORT * FOLLOWERS
    ):
        raise ValueError("unexpected generation count")
    return d


def measure(w, clients, spans):
    d = reconcile(w, clients, spans)
    followers = clients[LEAVERS:]
    return dict(
        block=w["block"],
        mode=w["mode"],
        utc=w["utc"],
        n=N,
        aborts=d["abort"],
        missing_terminal=N - d["length"] - d["abort"],
        length=d["length"],
        generated=d["generation_tokens_total"],
        leaver_tokens=d["generation_tokens_total"] - FOLLOWERS * SHORT,
        canceled_at_edge=sum(s["state"] == "canceled" for s in spans),
        followers=FOLLOWERS,
        all_closed_before_followers=max(x["closed_ms"] for x in clients[:LEAVERS])
        < min(x["start_ms"] for x in followers),
        max_lag_ms=max(x["start_ms"] - x["schedule_ms"] for x in clients),
        seconds=w["seconds"],
        joules=(w["last"]["energy_mj"] - w["first"]["energy_mj"]) / 1000,
        first95_ms=quantile(
            [r["ttft_ms"] + r["start_ms"] - r["schedule_ms"] for r in followers], 0.95
        ),
        timely=sum(
            r["ttft_ms"] + r["start_ms"] - r["schedule_ms"] <= BUDGET_MS
            for r in followers
        ),
        max_wait_ms=max(s["wait_ms"] for s in spans[LEAVERS:]),
    )


def report(root, dest):
    if not (root / "COMPLETE").exists():
        raise ValueError("incomplete capture")
    cfg = json.loads((root / "design.json").read_text())
    if cfg["files"] != {
        p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in FILES
    }:
        raise ValueError("source changed")
    clients = by_group(lines(root / "clients.jsonl"))
    edges = by_group(lines(root / "gateway.jsonl"))
    waves = lines(root / "waves.jsonl")
    keys = [(idx, mode) for idx, order in enumerate(ORDER) for mode in order]
    if (
        [(w["block"], w["mode"]) for w in waves] != keys
        or set(edges) != set(clients)
        or set(clients) != set(keys)
    ):
        raise ValueError("missing or reordered waves")
    if any(a["utc"] >= b["utc"] for a, b in zip(waves, waves[1:])):
        raise ValueError("launch order")
    signatures = {}
    trials = []
    for key, w in zip(keys, waves, strict=True):
        sig = [c["prompt_sha256"] for c in clients[key]]
        if signatures.setdefault(key[0], sig) != sig or len(set(sig)) != N:
            raise ValueError("mismatched prompts")
        trials.append(measure(w, clients[key], edges[key]))
    out = []
    for mode in ("drain", "cancel"):
        group = [t for t in trials if t["mode"] == mode]
        f = [r for k in keys if k[1] == mode for r in clients[k][LEAVERS:]]
        spans = [r for k in keys if k[1] == mode for r in edges[k][LEAVERS:]]

        def p95(field):
            return quantile(
                [r["start_ms"] - r["schedule_ms"] + r[field] for r in f], 0.95
            )

        def total(field):
            return sum(r[field] for r in group)

        out.append(
            dict(
                mode=mode,
                waves=len(group),
                disconnects=len(group) * LEAVERS,
                before_followers=total("all_closed_before_followers"),
                followers=len(f),
                timely=total("timely"),
                edge_canceled=total("canceled_at_edge"),
                vllm_aborted=total("aborts"),
                missing_terminal=total("missing_terminal"),
                generated=total("generated"),
                leaver_tokens=total("leaver_tokens"),
                leaver_tokens_per_job=total("leaver_tokens") / (LEAVERS * len(group)),
                p95_wait_ms=quantile([s["wait_ms"] for s in spans], 0.95),
                p95_first_ms=p95("ttft_ms"),
                p95_finish_ms=p95("e2e_ms"),
                max_dispatch_lag_ms=max(r["max_lag_ms"] for r in group),
                measured_s=total("seconds"),
                board_j=total("joules"),
                board_j_per_complete=total("joules") / len(f),
                cost_per_1k_complete=total("seconds") / 3600 * 1000 / len(f),
            )
        )
    pairs = []
    for a, b in zip(trials[::2], trials[1::2]):
        x, y = (a, b) if a["mode"] == "drain" else (b, a)
        pairs.append(
            dict(
                block=a["block"],
                first=a["mode"],
                generated_saved=x["generated"] - y["generated"],
                joules_saved=x["joules"] - y["joules"],
                wave_s_saved=x["seconds"] - y["seconds"],
                timely_delta=y["timely"] - x["timely"],
            )
        )
    dest.mkdir(exist_ok=True, parents=True)
    save(dest / "disconnect-trials.csv", trials)
    save(dest / "disconnect-pairs.csv", pairs)
    save(dest / "disconnect.csv", out)
    print(
        "median paired generated-token difference",
        median(r["generated_saved"] for r in pairs),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/gateway"))
    p.add_argument("--dest", type=Path, default=Path("results"))
    args = p.parse_args()
    report(args.root, args.dest)
