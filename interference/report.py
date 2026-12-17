"""Pair interactive pauses with document latency. No GPU or server required."""

from collections import defaultdict
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analyze import lines, quantile, save
from controls import metrics
from interference.design import (
    PAUSE_MS,
    DOC_MS,
    FIRST_MS,
    N_CHATS,
    N_DOCS,
    order,
    PROFILES,
    ORDER,
    SOURCES,
)


def worst_pause(row):
    # A pause is a gap between consecutive non-empty text events. Exclude network teardown.
    if len(row["event_deltas_us"]) != row["text_events"] - 1 or row["text_events"] < 2:
        raise ValueError("unscorable stream")
    if abs(sum(row["event_deltas_us"]) / 1000 + row["ttft_ms"] - row["last_ms"]) > 0.15:
        raise ValueError("inconsistent gaps")
    return max(row["event_deltas_us"]) / 1000


def audit(rows, mixed):
    n = N_CHATS + (N_DOCS if mixed else 0)
    if [r["i"] for r in rows] != list(range(n)):
        raise ValueError("incomplete wave")
    for r in rows:
        role = "chat" if r["i"] < N_CHATS else "document"
        if r["role"] != role or r["status"] != 200 or r["cached"] != 0 or "error" in r:
            raise ValueError("wrong class, HTTP failure or cache reuse")
        if (r["input_tokens"], r["output_tokens"], r["schedule_ms"]) != PROFILES[role]:
            raise ValueError("workload changed")
        if not (
            0 < r["ttft_ms"] <= r["last_ms"] <= r["e2e_ms"]
            and r["start_ms"] - r["schedule_ms"] >= -1
        ):
            raise ValueError("timing")
        worst_pause(r)


def load(path, block, budget):
    if not (path / "COMPLETE").exists():
        raise ValueError("incomplete capture")
    cfg = json.loads((path / "design.json").read_text())
    if (cfg["block"], cfg["budget"], cfg["order"]) != (
        block,
        budget,
        ORDER[block].index(budget),
    ):
        raise ValueError("incorrect order")
    if cfg["files"] != {
        p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in SOURCES
    }:
        raise ValueError("source changed")
    if cfg["flags"]["--max-num-batched-tokens"] != str(budget):
        raise ValueError("wrong token budget")
    waves = lines(path / "waves.jsonl")
    if [t["mixed"] for t in waves] != order(block):
        raise ValueError("incorrect plan")
    ids = set(range(len(waves)))
    req, gpu = defaultdict(list), defaultdict(list)
    for r in lines(path / "requests.jsonl"):
        req[r["wave"]].append(r)
    for s in lines(path / "gpu.jsonl"):
        gpu[s["wave"]].append(s)
    if (
        set(req) != set(gpu)
        or set(req) != ids
        or [t["wave"] for t in waves] != list(range(len(waves)))
    ):
        raise ValueError("orphan rows")
    observed = []
    signature = []
    for t in waves:
        key = t["wave"]
        rows = req[key]
        samples = gpu[key]
        audit(rows, t["mixed"])
        if (
            len(samples) < 2
            or max(x["core_c"] for x in samples) >= 83
            or samples[-1]["energy_mj"] <= samples[0]["energy_mj"]
            or samples[-1]["t_ms"] + 1 < t["seconds"] * 1e3
        ):
            raise ValueError("telemetry")
        signature.extend((key, r["i"], r["prompt_sha256"]) for r in rows)
        chat = rows[:N_CHATS]
        docs = rows[N_CHATS:]
        overlap = all(
            c["start_ms"] + c["ttft_ms"] < d["start_ms"] < c["start_ms"] + c["last_ms"]
            for c in chat
            for d in docs
        )
        counters = metrics(t, rows)
        observed.append(
            dict(
                block=block,
                budget=budget,
                wave=key,
                mixed=t["mixed"],
                overlap=overlap if docs else None,
                seconds=t["seconds"],
                joules=(samples[-1]["energy_mj"] - samples[0]["energy_mj"]) / 1000,
                worst_pause_ms=max(map(worst_pause, chat)),
                last_doc_ms=max(
                    (r["start_ms"] - r["schedule_ms"] + r["e2e_ms"] for r in docs),
                    default=None,
                ),
                preemptions=counters["preemptions"],
                aligned=counters["aligned"],
                queue_s=counters["queue_s"],
                rows=rows,
            )
        )
    shared = [cfg[k] for k in ("gpu", "driver", "vram_mib", "limit_w")] + [
        {k: v for k, v in cfg["flags"].items() if k != "--max-num-batched-tokens"}
    ]
    return cfg["utc"], shared, signature, observed


def summarize(group):
    mixed = group[0]["mixed"]
    rows = [r for w in group for r in w["rows"]]
    chat = [r for r in rows if r["role"] == "chat"]
    docs = [r for r in rows if r["role"] == "document"]

    def since_due(r, metric):
        return r["start_ms"] - r["schedule_ms"] + r[metric]

    def p95(values):
        return quantile(values, 0.95) if values else None

    t = sum(w["seconds"] for w in group)
    chats_ok = sum(
        since_due(c, "ttft_ms") <= FIRST_MS and worst_pause(c) <= PAUSE_MS for c in chat
    )
    docs_ok = sum(since_due(d, "e2e_ms") <= DOC_MS for d in docs)
    return dict(
        mixed=mixed,
        budget=group[0]["budget"],
        waves=len(group),
        overlapping_waves=sum(bool(w["overlap"]) for w in group) if mixed else None,
        chats=len(chat),
        docs=len(docs),
        chats_ok=chats_ok,
        docs_ok=docs_ok,
        first95_ms=p95([since_due(c, "ttft_ms") for c in chat]),
        pause50_ms=median(map(worst_pause, chat)),
        pause95_ms=p95(list(map(worst_pause, chat))),
        chat_tpot95_ms=p95([r["tpot_ms"] for r in chat]),
        chat_e2e95_ms=p95([since_due(c, "e2e_ms") for c in chat]),
        doc_first95_ms=p95([since_due(d, "ttft_ms") for d in docs]),
        doc_e2e95_ms=p95([since_due(d, "e2e_ms") for d in docs]),
        max_dispatch_lag_ms=max(r["start_ms"] - r["schedule_ms"] for r in rows),
        chat_non_1to1_pct=sum(c["text_events"] != c["output_tokens"] for c in chat)
        * 100
        / len(chat),
        output_tok_s=sum(r["output_tokens"] for r in rows) / t,
        good_per_s=(chats_ok + docs_ok) / t,
        aligned_waves=sum(w["aligned"] for w in group),
        preemptions=sum(w["preemptions"] for w in group),
        energy_j=sum(w["joules"] for w in group),
    )


def run(root, dest):
    pairs = {}
    observed = []
    start = ""
    setup = None
    for block, order_ in enumerate(ORDER):
        for budget in order_:
            date, hardware, prompts, rows = load(
                root / f"b{block}-{budget}", block, budget
            )
            if setup is None:
                setup = hardware
            if hardware != setup or date <= start:
                raise ValueError("different flags, GPU, or actual launch order")
            start = date
            if pairs.setdefault(block, prompts) != prompts:
                raise ValueError("unmatched token IDs")
            observed += rows
    dest.mkdir(exist_ok=True, parents=True)
    save(
        dest / "interference-waves.csv",
        [{k: v for k, v in w.items() if k != "rows"} for w in observed],
    )
    # Post-hoc deadlines. Preserve the protocol's 1,500 ms objective above.
    sweep = []
    for budget in ORDER[0]:
        latencies = [
            r["start_ms"] - r["schedule_ms"] + r["e2e_ms"]
            for w in observed
            if w["mixed"] and w["budget"] == budget
            for r in w["rows"]
            if r["role"] == "document"
        ]
        for limit in range(1200, 1551, 50):
            sweep.append(
                dict(
                    budget=budget,
                    deadline_ms=limit,
                    n=len(latencies),
                    in_budget=sum(ms <= limit for ms in latencies),
                    max_ms=max(latencies),
                )
            )
    save(dest / "document-deadlines.csv", sweep)
    for name, blocks in (
        ("interference", [None]),
        ("interference-blocks", range(len(ORDER))),
    ):
        report = []
        for block in blocks:
            for mixed in (False, True):
                for budget in ORDER[0]:
                    group = [
                        w
                        for w in observed
                        if w["mixed"] == mixed
                        and w["budget"] == budget
                        and (block is None or w["block"] == block)
                    ]
                    row = summarize(group)
                    if block is not None:
                        row = {"block": block, **row}
                    report.append(row)
        save(dest / f"{name}.csv", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/interference"))
    p.add_argument("--dest", type=Path, default=Path("results"))
    args = p.parse_args()
    run(args.root, args.dest)
