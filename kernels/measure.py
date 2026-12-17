"""Microbenchmark only. No inference server should be running on the GPU."""

import argparse
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import random
import sys
import torch
import triton
from rmsnorm import fused, eager, native

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench import Board, write, append

METHODS = {"eager-fp32": eager, "torch": native, "triton": fused}
ROWS = [1, 8, 128, 1024]
WIDTH = 2048
EPS = 1e-6
BLOCKS = 21
CALLS = 128
CAPTURE = 16


def numerical(root):
    for case, n, d in [
        ("decode", 1, 2048),
        ("batch", 8, 2048),
        ("prefill", 1024, 2048),
        ("uneven", 13, 2051),
        ("zero", 8, 2048),
        ("tiny", 16, 2048),
        ("large", 16, 2048),
    ]:
        x = torch.randn(n, d, device="cuda", dtype=torch.float16)
        weight = torch.randn(d, device="cuda", dtype=torch.float16)
        if case == "zero":
            x.zero_()
        if case == "tiny":
            x.mul_(1e-4)
        if case == "large":
            x.mul_(1000)
        # CPU FP64 uses the same FP16 inputs and a single FP16 reference cast.
        a = x.cpu().double()
        oracle = (
            (
                a
                * (a.square().mean(dim=1, keepdim=True) + EPS).rsqrt()
                * weight.cpu().double()
            )
            .half()
            .float()
        )
        for name, method in METHODS.items():
            raw = method(x, weight, EPS)
            if raw.shape != x.shape or raw.dtype != x.dtype or not raw.is_contiguous():
                raise RuntimeError("shape, layout or type changed")
            y = raw.cpu().float()
            diff = (oracle - y).abs()
            ok = bool(torch.isfinite(y).all()) and torch.allclose(
                oracle, y, rtol=0.004, atol=0.002
            )
            append(
                root / "validation.jsonl",
                dict(
                    case=case,
                    rows=n,
                    width=d,
                    method=name,
                    max_abs=float(diff.max()),
                    mean_abs=float(diff.mean()),
                    mismatched=int((diff != 0).sum()),
                    passed=ok,
                ),
            )
            if not ok:
                raise RuntimeError("numerical check failed: " + case + " " + name)
    try:
        fused(
            torch.zeros(8, 4096, device="cuda", dtype=torch.float16)[:, ::2],
            weight,
            EPS,
        )
    except ValueError:
        pass
    else:
        raise RuntimeError("accepted non-contiguous input")


def workload(method, x, w, graph):
    def call():
        return method(x, w, EPS)

    for _ in range(25):
        call()
    torch.cuda.synchronize()
    if not graph:
        return call, 1
    plan = torch.cuda.CUDAGraph()
    with torch.cuda.graph(plan):
        for _ in range(CAPTURE):
            y = call()
    plan.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(y, call(), rtol=0.004, atol=0.002)
    return plan.replay, CAPTURE


def run(root):
    import pynvml as nv

    board = Board()
    root.mkdir(exist_ok=False, parents=True)
    if any(
        (p.usedGpuMemory or 0) > 1024**3
        for p in nv.nvmlDeviceGetComputeRunningProcesses(board.g)
    ):
        raise RuntimeError("stop other compute workloads")
    torch.manual_seed(4802)
    torch.set_num_threads(4)
    rng = random.Random(301)
    info = dict(
        utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **board.spec,
        seed=4802,
        torch=torch.__version__,
        cuda=torch.version.cuda,
        triton=triton.__version__,
        rows=ROWS,
        width=WIDTH,
        epsilon=EPS,
        blocks=BLOCKS,
        calls=CALLS,
        calls_per_graph=CAPTURE,
        rtol=0.004,
        atol=0.002,
        files={
            p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
            for p in ("kernels/measure.py", "kernels/rmsnorm.py")
        },
    )
    write(root / "config-kernel.json", info)
    numerical(root)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for n in ROWS:
            x = torch.randn(n, WIDTH, device="cuda", dtype=torch.float16)
            w = torch.randn(WIDTH, device="cuda", dtype=torch.float16)
            for graph in [False, True]:
                definitions = {
                    name: workload(method, x, w, graph)
                    for name, method in METHODS.items()
                }
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                for block in range(-4, BLOCKS):
                    order = list(METHODS)
                    rng.shuffle(order)
                    for i, key in enumerate(order):
                        fn, unit = definitions[key]
                        sample = board.sample()
                        if sample["core_c"] >= 83:
                            raise RuntimeError("core temperature limit")
                        start.record()
                        for _ in range(CALLS // unit):
                            fn()
                        end.record()
                        end.synchronize()
                        us = start.elapsed_time(end) * 1e3 / CALLS
                        if block >= 0:
                            append(
                                root / "timings.jsonl",
                                dict(
                                    graph=graph,
                                    rows=n,
                                    method=key,
                                    block=block,
                                    position=i,
                                    calls=CALLS,
                                    us=round(us, 6),
                                    clock_mhz=sample["sm_mhz"],
                                    temperature=sample["core_c"],
                                ),
                            )
                del definitions
                print("timed", n, "rows", "graph" if graph else "eager", flush=True)
    torch.cuda.synchronize()
    (root / "COMPLETE").write_text("ok\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    with torch.inference_mode():
        run(a.out)
