"""Refuse to compare engines unless prompts and generation budgets match."""

from pathlib import Path
import argparse
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analyze import read


def workloads(path):
    cfg, groups = read(path)
    rows = {}
    for load, group in groups.items():
        for trial, requests, _ in group:
            for r in requests:
                key = (load, trial["trial"].split("-")[0], r["i"])
                if key in rows or "error" in r:
                    raise ValueError(f"{path} missing or duplicate response")
                rows[key] = (r["prompt_sha256"], r["input_tokens"], r["output_tokens"])
    return cfg, rows


def verify(paths):
    ref, _rows = workloads(paths[0])
    for candidate in paths[1:]:
        c, rows = workloads(candidate)
        for key in (
            "gpu",
            "driver",
            "limit_w",
            "input",
            "output",
            "seed",
            "count",
            "warm",
            "mode",
            "shared",
            "control_template",
            "unique_trials",
        ):
            if c[key] != ref[key]:
                raise ValueError(f"Different {key} in {candidate}")
        if rows != _rows:
            raise ValueError(f"Unmatched token IDs or budgets in {candidate}")
    print(f"{len(_rows)} prompts matched across {len(paths)} runs")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths", nargs="+", type=Path)
    args = p.parse_args()
    if len(args.paths) < 2:
        p.error("supply at least two input directories")
    verify(args.paths)
