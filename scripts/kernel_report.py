"""Reduce private torch traces to anonymous CUDA event durations and categories.

Traces may contain absolute file names, hostnames, code and metadata. No trace
string enters the dataset. Only relative timings and fixed categories are exported.
"""

import argparse
from collections import defaultdict
import csv
import gzip
import json
import math
from pathlib import Path
import sys
import re
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analyze import save, lines


def family(name):
    """First matching name wins. Do not infer tensor-core utilization from a name."""
    name = name.lower()
    for label, keys in [
        ("quantized matvec", ("mul_mat_vec", "mul_mat_v", "mmvq", "gemv_q", "vec_q")),
        ("quantized matmul", ("mul_mat_q", "mmq_", "_mmq", "gemm_q")),
        ("dequantize", ("dequant",)),
        ("quantize", ("quantize", "quant_")),
        (
            "attention",
            (
                "fmha",
                "flash_fwd",
                "paged_attention",
                "flashinfer",
                "attention",
                "splitkv",
            ),
        ),
        ("GEMM", ("gemm", "cutlass", "gemv", "matmul", "s1688", "s16816")),
        (
            "RMSNorm",
            (
                "rms_norm",
                "rmsnorm",
            ),
        ),
        (
            "rotary",
            (
                "rotary",
                "rope_",
            ),
        ),
        ("KV update", ("reshape_and_cache", "store_kv", "concat_and_cache")),
        ("activation", ("silu", "swiglu", "gelu")),
        ("elementwise", ("elementwise", "vectorized", "pointwise")),
        ("reduction", ("reduce", "softmax", "argmax")),
    ]:
        if any(k in name for k in keys):
            return label
    return "other"


def reduce_trace(trace):
    data = []
    for ev in trace["traceEvents"]:
        if ev.get("ph") != "X" or ev.get("cat") != "kernel":
            continue
        start = float(ev["ts"])
        duration = float(ev["dur"])
        if not math.isfinite(start) or not math.isfinite(duration) or duration < 0:
            raise ValueError("invalid timeline")
        data.append((start, duration, family(ev["name"])))
    if not data:
        raise ValueError("no CUDA kernels captured")
    data.sort()
    t0 = data[0][0]
    return [
        dict(start_us=round(t - t0, 3), duration_us=round(d, 3), family=g)
        for t, d, g in data
    ]


def reduce_files(traces, root):
    expected = lines(root / "requests.jsonl")
    if not (root / "COMPLETE").exists() or len(expected) != 8:
        raise ValueError("incomplete profile workload")
    rows = []
    for r in expected:
        label = r["label"]
        if not re.fullmatch(r"block[0-3]_out(01|16)", label):
            raise ValueError("unexpected label")
        (file,) = [
            f
            for f in traces.rglob("*.json*")
            if label in f.name and f.name.endswith((".json", ".json.gz"))
        ]
        with (gzip.open if file.suffix == ".gz" else open)(file, "rt") as f:
            data = json.load(f)
        rows.extend(dict(label=label, **row) for row in reduce_trace(data))
    save(root / "events.csv", rows)


def intervals(rows):
    end = 0.0
    total = 0.0
    union = 0.0
    for r in rows:
        t, d = float(r["start_us"]), float(r["duration_us"])
        if not math.isfinite(t + d) or t < 0 or d < 0:
            raise ValueError("bad interval")
        union += max(0, t + d - max(t, end))
        end = max(end, t + d)
        total += d
    return len(rows), total, union, end


def profile_requests(root):
    requests = lines(root / "requests.jsonl")
    if not (root / "COMPLETE").exists():
        raise ValueError("incomplete profile")
    order = ((1, 16), (16, 1), (16, 1), (1, 16))
    expected = [
        (k, n, f"block{k}_out{n:02d}", 1024)
        for k, outputs in enumerate(order)
        for n in outputs
    ]
    if [
        (r["block"], r["output_tokens"], r["label"], r["input_tokens"])
        for r in requests
    ] != expected:
        raise ValueError("different profiling sequence")
    hashes = [r["prompt"] for r in requests]
    if (
        hashes[::2] != hashes[1::2]
        or len(set(hashes)) != 4
        or not all(re.fullmatch(r"[a-f0-9]{64}", h) for h in hashes)
    ):
        raise ValueError("unmatched profile inputs")
    return requests


def report(root, dest):
    by_key = defaultdict(list)
    with (root / "events.csv").open() as f:
        for r in csv.DictReader(f):
            by_key[r["label"]].append(r)
    totals = []
    fractions = []
    pairs = defaultdict(dict)
    for r in profile_requests(root):
        key = r["label"]
        batch = by_key.pop(key)
        if (
            not batch
            or float(batch[0]["start_us"]) != 0
            or any(
                float(a["start_us"]) > float(b["start_us"])
                for a, b in zip(batch, batch[1:])
            )
        ):
            raise ValueError("invalid order")
        n, total, union, span = intervals(batch)
        totals.append(
            dict(
                label=key,
                kernels=n,
                sum_ms=total / 1000,
                union_ms=union / 1000,
                span_ms=span / 1000,
                gap_ms=(span - union) / 1000,
            )
        )
        pairs[r["block"]][r["output_tokens"]] = (r["prompt"], total)
        for group in sorted({x["family"] for x in batch}):
            hits = [x for x in batch if x["family"] == group]
            t = sum(float(x["duration_us"]) for x in hits)
            fractions.append(
                dict(
                    label=key,
                    family=group,
                    kernels=len(hits),
                    sum_ms=t / 1000,
                    share_pct=100 * t / total,
                )
            )
    if by_key or len(pairs) != 4 or len(totals) != 8:
        raise ValueError("unmatched profiles")
    diffs = []
    for block, parts in pairs.items():
        a, b = parts[1], parts[16]
        if a[0] != b[0]:
            raise ValueError("unmatched prefix")
        diffs.append(
            dict(block=block, incremental_kernel_ms_per_token=(b[1] - a[1]) / 15_000)
        )
    dest.mkdir(exist_ok=True, parents=True)
    save(dest / "totals.csv", totals)
    save(dest / "families.csv", fractions)
    save(dest / "paired.csv", diffs)
    print(
        "median extra kernel ms per token",
        round(median(r["incremental_kernel_ms_per_token"] for r in diffs), 3),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--traces",
        type=Path,
        help="private trace directory, needed only to regenerate events.csv",
    )
    p.add_argument("--root", type=Path, default=Path("results/profile"))
    p.add_argument("--dest", type=Path, default=None)
    args = p.parse_args()
    if args.traces:
        reduce_files(args.traces, args.root)
    report(args.root, args.dest or args.root)
