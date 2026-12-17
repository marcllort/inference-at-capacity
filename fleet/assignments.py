"""Extract only numeric slot assignments from a dedicated llama.cpp log.

Run immediately after the final replay, before sending other 48/96-token jobs.
No log lines, prompts, addresses, paths or model replies enter the report.
"""

import argparse
import itertools
import json
from pathlib import Path
import re


def extract(stream):
    rx = re.compile(
        r"slot print_timing: id +(\d+) \| task [0-9]+ \| +eval time = +([\d.]+) ms / +(48|96) tokens"
    )
    return [
        (int(m[1]), float(m[2]), int(m[3])) for line in stream if (m := rx.search(line))
    ]


def lines(p):
    return [json.loads(l) for l in p.read_text().splitlines()]


def boundaries(root):
    waves = [
        ("calibration", w["kind"], len(w["rows"]), w["duration"])
        for w in lines(root / "calibration.jsonl")
    ]
    for seed in json.loads((root / "protocol.json").read_text())["seeds"]:
        data = [
            r for r in lines(root / f"holdout-{seed}.jsonl") if r["wave"] is not None
        ]
        for _, it in itertools.groupby(data, key=lambda x: x["wave"]):
            batch = list(it)
            waves.append(
                (
                    str(seed),
                    batch[0]["kind"],
                    len(batch),
                    max(x["e2e_s"] - x["wait_s"] for x in batch),
                )
            )
    return waves


def associate(events, waves):
    events = events[-sum(w[2] for w in waves) :]
    records = []
    for n, (part, kind, count, duration) in enumerate(waves):
        batch, events = events[:count], events[count:]
        slots = sorted(x[0] for x in batch)
        if (
            len(set(slots)) != count
            or any(x[2] != (96 if kind == "history" else 48) for x in batch)
            or any(x[1] / 1000 > duration for x in batch)
        ):
            raise ValueError(f"unmatched server timings at wave {n}")
        runs = 1 + sum(b - a != 1 for a, b in itertools.pairwise(slots))
        records.append(
            dict(
                phase=part,
                seq=n,
                kind=kind,
                size=count,
                assigned=slots,
                runs=runs,
                seconds=round(duration, 5),
            )
        )
    return records


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("log", type=Path)
    args = p.parse_args()
    with args.log.open() as src:
        items = associate(extract(src), boundaries(args.root))
    (args.root / "assignments.jsonl").write_text(
        "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in items)
    )
