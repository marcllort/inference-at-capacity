"""Bracket each wave with vLLM counters and sample engine and board occupancy."""

import asyncio
import argparse
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import re
import sys
import aiohttp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench import Board, clock, write, append, infer, prompts, metrics
from interference.capture import check_launch
from pressure.design import ORDER, N, INPUT, OUTPUT, WAVES, BYTES, SOURCES


def capacity(path):
    hits = re.findall(
        r"GPU KV cache size: ([0-9,]+) tokens", path.read_text(errors="replace")
    )
    if len(hits) != 1:
        raise ValueError("need a fresh startup log from one GPU")
    return int(hits[0].replace(",", ""))


def gauges(text):
    out = {}
    for line in text.splitlines():
        for key in (
            "num_requests_running",
            "num_requests_waiting",
            "kv_cache_usage_perc",
            "num_preemptions_total",
        ):
            if line.startswith("vllm:" + key + "{"):
                if key in out:
                    raise ValueError("multiple engines")
                out[key] = float(line.rsplit(None, 1)[-1])
    if len(out) != 4 or not 0 <= out["kv_cache_usage_perc"] <= 1:
        raise ValueError("missing metric")
    return out


async def observe(client):
    async with client.get("/metrics") as r:
        r.raise_for_status()
        return await r.text()


async def settle(client, before=None):
    until = clock() + 12
    while clock() < until:
        raw = await observe(client)
        state = gauges(raw)
        counters = metrics(raw)
        key = "vllm:request_queue_time_seconds_count"
        if state["num_requests_running"] == state["num_requests_waiting"] == 0 and (
            before is None or counters[key] - before[key] == N
        ):
            return counters
        await asyncio.sleep(0.2)
    raise RuntimeError("metrics do not account for a drained wave")


async def run(client, board, root, block, idx):
    cfg = argparse.Namespace(
        input=INPUT,
        output=OUTPUT,
        engine="vllm",
        alias="control",
        shared=False,
        control_template=True,
        warm=0,
        count=N,
    )
    ids = await prompts(client, cfg, 540 + block * 10 + idx)
    board.check(5700)
    before = await settle(client)
    samples = []
    first = board.sample()
    start = clock()

    async def monitor():
        while True:
            raw = await observe(client)
            dev = board.sample()
            if dev["core_c"] >= 83:
                raise RuntimeError("temperature limit")
            samples.append(
                dict(wave=idx, s=round(clock() - start, 6), **gauges(raw), **dev)
            )
            await asyncio.sleep(0.20)

    async with asyncio.TaskGroup() as group:
        watch = group.create_task(monitor())
        rows = await asyncio.gather(
            *(infer(client, cfg, x, i, start) for i, x in enumerate(ids))
        )
        seconds = clock() - start
        watch.cancel()
    last = board.sample()
    if any("error" in row or row.get("cached") != 0 for row in rows):
        raise RuntimeError("request failed or prefix reuse occurred")
    after = await settle(client, before)
    if idx < 0:
        return
    for s in samples:
        append(root / "samples.jsonl", s)
    for r in rows:
        append(root / "requests.jsonl", dict(wave=idx, **r))
    append(
        root / "waves.jsonl",
        dict(
            wave=idx,
            seconds=round(seconds, 6),
            first=first,
            last=last,
            before=before,
            after=after,
        ),
    )
    key = "vllm:num_preemptions_total"
    print(
        idx,
        "duration",
        round(seconds, 3),
        "preemptions",
        after[key] - before[key],
        "samples",
        len(samples),
        flush=True,
    )


async def main(args):
    board = Board()
    root = args.dest / f"b{args.block}-{args.mib}"
    pool = args.mib * 2**20
    flags = check_launch(args.pid, 2048, pool)
    usable = capacity(args.log)
    if usable > pool // BYTES or usable < pool // BYTES - 256:
        raise ValueError("unexpected usable KV pool")
    root.mkdir(exist_ok=False, parents=True)
    write(
        root / "design.json",
        dict(
            **board.spec,
            block=args.block,
            mib=args.mib,
            capacity_tokens=usable,
            bytes_per_token=BYTES,
            flags=flags,
            utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            files={
                p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in SOURCES
            },
        ),
    )
    async with aiohttp.ClientSession(
        "http://127.0.0.1:18641", timeout=aiohttp.ClientTimeout(total=150)
    ) as client:
        for i in range(-1, WAVES):
            await run(client, board, root, args.block, i)
    (root / "COMPLETE").write_text("ok\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dest", type=Path, default=Path("results/pressure"))
    p.add_argument("--pid", required=True, type=int)
    p.add_argument(
        "--log",
        required=True,
        type=Path,
        help="local server log, used only to verify KV capacity",
    )
    p.add_argument("--mib", type=int, required=True, choices=ORDER[0])
    p.add_argument("--block", type=int, required=True, choices=range(len(ORDER)))
    asyncio.run(main(p.parse_args()))
