"""Audit fixed-slot probes and summarize allocation patterns in the timed gateway."""

from collections import defaultdict
from pathlib import Path
from statistics import median
import argparse
import json
import random
import sys

from assignments import boundaries

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analyze import lines, save, quantile

LAYOUTS = {"separate": "", "unified": "-unified"}


def audit(root, prompts):
    hdr = json.loads((root / "layouts.json").read_text())
    rows = lines(root / "waves.jsonl")
    patterns = hdr["patterns"]
    rng = random.Random(hdr["seed"])
    order = list(patterns)
    rng.shuffle(order)  # discarded warmup
    if not (root / "COMPLETE").exists() or len(rows) != hdr["blocks"] * len(patterns):
        raise ValueError("incomplete placement test")
    by_name = defaultdict(list)
    for block in range(hdr["blocks"]):
        order = list(patterns)
        rng.shuffle(order)
        for name in order:
            w = rows.pop(0)
            slots = [r["slot"] for r in w["rows"]]
            if (
                (w["layout"], w["block"], slots) != (name, block, patterns[name])
                or len(set(slots)) != 4
                or w["runs"] != 1 + sum(b - a != 1 for a, b in zip(slots, slots[1:]))
            ):
                raise ValueError("assignment mismatch")
            for j, r in enumerate(w["rows"]):
                if (r["prompt_n"], r["generated"], r["cached"]) != (
                    192,
                    48,
                    0,
                ) or not 0 <= r["start_ms"] < r["end_ms"] <= w["seconds"] * 1000 + 0.01:
                    raise ValueError("budget mismatch")
                if prompts.setdefault((block, j), r["prompt_hash"]) != r["prompt_hash"]:
                    raise ValueError("unmatched input")
            by_name[name].append(w)
    return by_name, hdr


def placement(root):
    prompts = {}
    rows = []
    for layout, suffix in LAYOUTS.items():
        data, hdr = audit(root / ("placement" + suffix), prompts)
        for name, slots in hdr["patterns"].items():
            group = data[name]
            base = data["low"]
            seconds = [w["seconds"] for w in group]
            ratios = [
                a["seconds"] / b["seconds"] for a, b in zip(group, base, strict=True)
            ]
            differences = sum(
                r["text_hash"] != q["text_hash"]
                for w, u in zip(group, base, strict=True)
                for r, q in zip(w["rows"], u["rows"], strict=True)
            )
            rows.append(
                dict(
                    layout=layout,
                    pattern=name,
                    slots=" ".join(map(str, slots)),
                    runs=group[0]["runs"],
                    blocks=len(group),
                    wave_s=median(seconds),
                    min_s=min(seconds),
                    max_s=max(seconds),
                    paired_ratio=median(ratios),
                    slower_blocks=sum(v > 1 for v in ratios),
                    changed_text_vs_low=differences,
                    matched_prompts=len(prompts),
                    prompt_ms=median(r["prompt_ms"] for w in group for r in w["rows"]),
                    decode_ms=median(r["decode_ms"] for w in group for r in w["rows"]),
                )
            )
    return rows


def allocations(root):
    rows = []
    for layout, suffix in LAYOUTS.items():
        d = root / ("fleet" + suffix)
        if not (d / "COMPLETE").exists():
            raise ValueError("missing held-out data")
        assigned = lines(d / "assignments.jsonl")
        observed = boundaries(d)
        groups = defaultdict(list)
        for i, (w, (phase, kind, size, seconds)) in enumerate(
            zip(assigned, observed, strict=True)
        ):
            ids = w["assigned"]
            if (
                (w["phase"], w["seq"], w["kind"], w["size"]) != (phase, i, kind, size)
                or len(set(ids)) != size
                or not all(0 <= idx < 8 for idx in ids)
                or w["runs"] != 1 + sum(b - a != 1 for a, b in zip(ids, ids[1:]))
                or abs(w["seconds"] - seconds) > 0.00001
            ):
                raise ValueError("inconsistent assignment data")
            groups[phase, kind, size].append(w)
        for (phase, kind, size), waves in groups.items():
            durations = [w["seconds"] for w in waves]
            rows.append(
                dict(
                    layout=layout,
                    phase=phase,
                    kind=kind,
                    size=size,
                    n=len(waves),
                    contiguous=sum(w["runs"] == 1 for w in waves),
                    median_runs=median(w["runs"] for w in waves),
                    median_s=median(durations),
                    p95_s=quantile(durations, 0.95),
                )
            )
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results"))
    p.add_argument("--dest", type=Path, default=Path("results"))
    args = p.parse_args()
    args.dest.mkdir(exist_ok=True, parents=True)
    save(args.dest / "placement.csv", placement(args.root))
    save(args.dest / "allocations.csv", allocations(args.root))
