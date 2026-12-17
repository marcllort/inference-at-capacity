"""Cross-check paired constrained decisions including format and service failures."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analyze import save
from routing.choice import LETTERS, ORDER, directories, hashes
from routing.design import DEADLINE_S
from routing.report import exact, good, group, observations


def valid(row):
    return (
        "error" not in row
        and row["reason"] == "stop"
        and row["answer"] in tuple(LETTERS)
    )


def compare(left, right):
    if left["identity"] != right["identity"] or left["block"] != right["block"]:
        raise ValueError("unmatched clock or input")
    rows = zip(left["rows"], right["rows"], strict=True)
    flips = [
        (
            "both"
            if good(a) and good(b)
            else "free_only"
            if good(a)
            else "choice_only"
            if good(b)
            else "neither"
        )
        for a, b in rows
    ]
    return dict(
        block=left["block"],
        **{k: flips.count(k) for k in ("both", "free_only", "choice_only", "neither")},
    )


def summary(mode, arms):
    rows = [r for t in arms for r in t["rows"]]
    return dict(
        mode=mode,
        form=sum(map(valid, rows)),
        valid_wrong=sum(valid(r) and not exact(r) for r in rows),
        **group(arms, DEADLINE_S),
    )


def report(root, dest):
    if not (root / "COMPLETE").exists():
        raise ValueError("partial experiment")
    groups = {"free": [], "choice": []}
    pairs = []
    trials = []
    confusion = []
    dates = []
    ref = None
    for b, order in enumerate(ORDER):
        for mode in order:
            d = root / f"b{b}-{mode}"
            cfg = json.loads((d / "trial.json").read_text())
            if not (d / "COMPLETE").exists() or (
                cfg["files"] != hashes()
                or cfg["engine"] != "vllm"
                or cfg["mode"] != mode
                or cfg["block"] != b
            ):
                raise ValueError("wrong treatment or inputs")
            record = observations(d, cfg, directories)
            if ref is None:
                ref = record["device"], record["flags"]
            if ref != (record["device"], record["flags"]):
                raise ValueError("engine changed")
            if not record["aligned"]:
                raise ValueError("unreconciled token counts")
            dates.append(record["utc"])
            groups[mode].append(record)
            trials.append(dict(block=b, **summary(mode, [record])))
        pairs.append(compare(groups["free"][-1], groups["choice"][-1]))
    if sorted(set(dates)) != dates:
        raise ValueError("incorrect ordering")
    for mode, arms in groups.items():
        for label in LETTERS:
            rows = [r for a in arms for r in a["rows"] if r["expected"] == label]
            counts = {
                k: sum(valid(r) and r["answer"] == k for r in rows) for k in LETTERS
            }
            confusion.append(
                dict(
                    mode=mode,
                    expected=label,
                    **counts,
                    invalid=len(rows) - sum(counts.values()),
                )
            )
    dest.mkdir(exist_ok=True, parents=True)
    results = [summary(m, arms) for m, arms in groups.items()]
    for name, rows in [
        ("choice", results),
        ("choice-trials", trials),
        ("choice-pairs", pairs),
        ("choice-confusion", confusion),
    ]:
        save(dest / (name + ".csv"), rows)
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/choice"))
    p.add_argument("--dest", type=Path, default=Path("results"))
    args = p.parse_args()
    for r in report(args.root, args.dest):
        print(
            r["mode"], r["form"], "valid", r["good"], "correct on time out of", r["n"]
        )
