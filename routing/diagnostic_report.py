"""Audit the next-token and order controls against the original treatment."""

import argparse
import json
import math
import sys
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analyze import lines, save
from routing.choice import LETTERS, ORDER
from routing.diagnostic import ORDERINGS, hashes


def metrics(row, baseline):
    if any(row[k] != baseline[k] for k in ("ticket", "i", "prompt_sha256")):
        raise ValueError("unmatched diagnostic prompt")
    labels = row["outcomes"]
    if (
        set(labels) != set(ORDERINGS)
        or set(row["scores"]) != set(LETTERS)
        or any(x not in tuple(LETTERS) for x in labels.values())
    ):
        raise ValueError("missing trial, label or score")
    scores = {k: r["logp"] for k, r in row["scores"].items()}
    ranks = [v["rank"] for v in row["scores"].values()]
    if not all(math.isfinite(x) and x <= 0 for x in scores.values()) or min(ranks) < 1:
        raise ValueError("invalid log probability or rank")
    ordered = sorted(scores, key=scores.get, reverse=True)
    total = sum(math.exp(v) for v in scores.values())
    if not 0 < total <= 1.00001:
        raise ValueError("invalid probability mass")
    gap = scores[ordered[0]] - scores[ordered[1]]
    forward, reverse = (labels[key] for key in ORDERINGS)
    return dict(
        block=row["block"],
        ticket=row["ticket"],
        target=baseline["expected"],
        forward=forward,
        reverse=reverse,
        original=baseline.get("answer", "failed"),
        raw_winner=ordered[0] if gap > 0 else "tie",
        raw_margin_nats=gap,
        letter_mass=total,
        best_rank=min(ranks),
        top_is_marker=all(s["top_is_marker"] for s in row["scores"].values()),
        winner_share=math.exp(scores[ordered[0]]) / total,
    )


def report(root, baseline, dest):
    cfg = json.loads((root / "config.json").read_text())
    if not (root / "COMPLETE").exists() or cfg["files"] != hashes():
        raise ValueError("incomplete or changed diagnostic")
    if cfg["ids"] != {"A": 32, "B": 33, "C": 34, "D": 35, "<think>": 151665}:
        raise ValueError("different tokenization")
    items = lines(root / "positions.jsonl")
    rows = []
    for b in range(len(ORDER)):
        folder = baseline / f"b{b}-choice"
        first = json.loads((folder / "trial.json").read_text())
        if any(
            first[k] != cfg[k]
            for k in ("gpu", "driver", "vram_mib", "limit_w", "flags")
        ):
            raise ValueError("changed runtime")
        part = [r for r in items if r["block"] == b]
        current = lines(folder / "requests.jsonl")
        rows.extend(metrics(r, old) for r, old in zip(part, current, strict=True))
    if len(rows) != len(items) or len(rows) != 192:
        raise ValueError("wrong number of scores")
    stats = dict(
        n=len(rows),
        same_original=sum(r["forward"] == r["original"] for r in rows),
        same_reversed=sum(r["forward"] == r["reverse"] for r in rows),
        same_raw_winner=sum(r["forward"] == r["raw_winner"] for r in rows),
        marker=sum(r["top_is_marker"] for r in rows),
        min_margin_nats=min(r["raw_margin_nats"] for r in rows),
        median_margin_nats=median(r["raw_margin_nats"] for r in rows),
        median_best_rank=median(r["best_rank"] for r in rows),
        median_winner_share=median(r["winner_share"] for r in rows),
        median_log10_letter_mass=median(math.log10(r["letter_mass"]) for r in rows),
    )
    for r in rows:
        r["letter_mass"] = f"{r['letter_mass']:.8e}"
    dest.mkdir(exist_ok=True, parents=True)
    save(dest / "diagnostic.csv", [stats])
    save(dest / "diagnostic-tickets.csv", rows)
    return stats


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/diagnostic"))
    p.add_argument("--baseline", type=Path, default=Path("results/choice"))
    p.add_argument("--dest", type=Path, default=Path("results"))
    a = p.parse_args()
    print(report(a.root, a.baseline, a.dest))
