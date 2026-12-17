"""Recompute amortized per-call time and paired block ratios from CUDA events."""

from collections import defaultdict
import argparse
from pathlib import Path
import sys
import hashlib
import json
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analyze import save, lines, quantile

NAMES = ["eager-fp32", "torch", "triton"]


def summary(root, dest):
    cfg = json.loads((root / "config-kernel.json").read_text())
    if not (root / "COMPLETE").exists():
        raise ValueError("no completion marker")
    for p, digest in cfg["files"].items():
        if hashlib.sha256(Path(p).read_bytes()).hexdigest() != digest:
            raise ValueError("harness changed")
    checks = lines(root / "validation.jsonl")
    if len(checks) != 21 or not all(r["passed"] for r in checks):
        raise ValueError("invalid numeric checks")
    if len({(c["case"], c["method"]) for c in checks}) != 21:
        raise ValueError("duplicate numerical check")
    times = defaultdict(dict)
    for r in lines(root / "timings.jsonl"):
        key = r["rows"], r["graph"], r["method"]
        if (
            r["block"] in times[key]
            or r["calls"] != cfg["calls"]
            or r["us"] <= 0
            or r["temperature"] >= 83
        ):
            raise ValueError("bad sample")
        times[key][r["block"]] = r["us"]
    if len(times) != len(cfg["rows"]) * 2 * len(NAMES):
        raise ValueError("bad matrix")
    out = []
    for n in cfg["rows"]:
        for graph in (False, True):
            for method in NAMES:
                obs = times[n, graph, method]
                if set(obs) != set(range(cfg["blocks"])):
                    raise ValueError("missing timings")
                t = list(obs.values())
                native_ratio = [times[n, graph, "torch"][i] / v for i, v in obs.items()]
                out.append(
                    dict(
                        rows=n,
                        width=cfg["width"],
                        execution="graph" if graph else "eager",
                        method=method,
                        blocks=len(obs),
                        calls_per_block=cfg["calls"],
                        p10_us=quantile(t, 0.1),
                        median_us=median(t),
                        p90_us=quantile(t, 0.9),
                        median_paired_native_ratio=median(native_ratio),
                        faster_than_native=sum(x > 1 for x in native_ratio),
                    )
                )
    dest.mkdir(exist_ok=True, parents=True)
    save(dest / "micro.csv", out)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/rmsnorm"))
    p.add_argument("--dest", type=Path, default=Path("results"))
    a = p.parse_args()
    for r in summary(a.root, a.dest):
        print(r["rows"], r["execution"], r["method"], round(r["median_us"], 3), "us")
