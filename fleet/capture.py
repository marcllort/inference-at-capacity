"""Collect service profiles and a separate, real single-worker replay."""

import argparse
import asyncio
import hashlib
import random
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
import sys
import aiohttp

from model import BATCH_LIMIT, CLASSES, FIXED_QUEUE, Queue, arrivals, result

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench import Board, append, clock, infer, tokenize, write

# Holdout schedule is fixed before sampling. The calibrator never reads the holdout.
HOLDOUT = [(18, 0.65), (15, 2.4), (12, 4.0), (25, 1.0), (15, 1.8)]
SEEDS = [241, 991]


def text(i, kind):
    return (
        f"Support case {i:05d}. An order arrived in two shipments. "
        "A customer reported a missing item. The agent verified the delivery window. "
        "The warehouse issued an updated tracking reference. "
        + (
            "An earlier reply noted a partial dispatch and a replacement in transit. "
            * 65
        ),
        " Summarize the history, the current status and next action for the support team.\nSummary:",
    )


async def input_ids(client, i, kind):
    left, right = text(i, kind)
    a = await tokenize(client, "llama", "qwen4", left)
    b = await tokenize(client, "llama", "qwen4", right)
    ids = a[: CLASSES[kind][0] - len(b)] + b
    if len(ids) != CLASSES[kind][0]:
        raise RuntimeError("prompt size")
    return ids


async def wave(client, board, kind, ids):
    board.check(12000)
    before = board.sample()
    if before["core_c"] >= 83:
        raise RuntimeError("temperature limit")
    p = SimpleNamespace(input=CLASSES[kind][0], output=CLASSES[kind][1], alias="qwen4")
    start = clock()
    records = await asyncio.gather(
        *(infer(client, p, x, i, start) for i, x in enumerate(ids))
    )
    finish = clock()
    rows = []
    for r in records:
        if "error" in r or r["cached"] != 0:
            raise ValueError(f"invalid calibration request {r['i']}")
        rows.append(
            dict(
                first=(r["ttft_ms"] + r["start_ms"]) / 1000,
                last=(r["e2e_ms"] + r["start_ms"]) / 1000,
                raw=r,
            )
        )
    return start, dict(kind=kind, rows=rows, duration=finish - start, board=before)


async def calibrate(client, board, root):
    rng = random.Random(301)
    matrix = [(k, b) for k in CLASSES for b in range(1, BATCH_LIMIT + 1)]
    for block in range(-1, 10):
        rng.shuffle(matrix)
        for j, (kind, n) in enumerate(matrix):
            ids = [
                await input_ids(client, 10000 + (block + 1) * 100 + j * 10 + i, kind)
                for i in range(n)
            ]
            _, data = await wave(client, board, kind, ids)
            if block >= 0:
                append(root / "calibration.jsonl", dict(block=block, **data))
        print("calibration", block, flush=True)


async def holdout(client, board, root, seed):
    trace, duration = arrivals(seed, HOLDOUT)
    ids = {r.i: await input_ids(client, r.i + seed, r.kind) for r in trace}
    start = clock()
    cursor = 0
    q = Queue()
    count = 0
    while cursor < len(trace) or q:
        now = clock() - start
        while cursor < len(trace) and trace[cursor].at <= now:
            if len(q) >= FIXED_QUEUE:
                # This is a timed input trace. Arrivals during a wave wait at
                # the gateway, and any excess is shed at its logical arrival.
                req = trace[cursor]
                rejected = result(req, None, req.at, None, None, "rejected")
                append(
                    root / f"holdout-{seed}.jsonl",
                    dict(**rejected, wave=None, size=0, raw=None),
                )
            else:
                q.push(trace[cursor])
            cursor += 1
        batch, due = q.next(now)
        if not batch:
            target = min(
                x
                for x in (due, trace[cursor].at if cursor < len(trace) else None)
                if x is not None
            )
            await asyncio.sleep(max(0, target - (clock() - start)))
            continue
        t0, data = await wave(client, board, batch[0].kind, [ids[r.i] for r in batch])
        rel = t0 - start
        for req, m in zip(batch, data["rows"], strict=True):
            r = result(req, 0, rel, rel + m["first"], rel + m["last"])
            append(
                root / f"holdout-{seed}.jsonl",
                dict(**r, wave=count, size=len(batch), raw=m["raw"]),
            )
        count += 1
    print("holdout", seed, len(trace), count, flush=True)


async def collect(root, seeds):
    root.mkdir(exist_ok=False, parents=True)
    board = Board()
    info = dict(
        utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **board.spec,
        segments=HOLDOUT,
        seeds=seeds,
        classes=CLASSES,
        code={
            f: hashlib.sha256(Path(f).read_bytes()).hexdigest()
            for f in ["bench.py", "fleet/model.py", "fleet/capture.py"]
        },
    )
    write(root / "protocol.json", info)
    async with aiohttp.ClientSession(
        "http://127.0.0.1:18641", timeout=aiohttp.ClientTimeout(total=90)
    ) as client:
        await calibrate(client, board, root)
        for seed in seeds:
            await holdout(client, board, root, seed)
    (root / "COMPLETE").write_text("ok\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("results/fleet"))
    p.add_argument(
        "--fresh",
        action="store_true",
        help="also collect two previously unseen traffic seeds",
    )
    args = p.parse_args()
    asyncio.run(collect(args.out, SEEDS + ([1907, 2027] if args.fresh else [])))
