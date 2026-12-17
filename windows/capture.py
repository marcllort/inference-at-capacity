"""Vary only finite window length on the eight-client Qwen4 endpoint."""

import argparse
import asyncio
import hashlib
import random
import sys
from itertools import permutations
from pathlib import Path
from types import SimpleNamespace

import aiohttp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import bench

COUNTS = (16, 48, 192)
SEED = 7631
FIRST = 101
COMMON = {
    "engine": "llama",
    "alias": "qwen4",
    "mode": "closed",
    "port": 18641,
    "levels": [8],
    "blocks": 1,
    "warm": 8,
    "input": 192,
    "output": 96,
    "seed": SEED,
    "minimum_mib": 12000,
    "abort_c": 83,
    "shared": False,
    "control_template": False,
    "unique_trials": False,
}


def orders():
    result = list(permutations(COUNTS))
    random.Random(SEED).shuffle(result)
    return [list(order) for order in result]


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def design():
    return {
        "order": orders(),
        "first": FIRST,
        "common": COMMON,
        "contract": {"ttft_ms": 750, "tpot_ms": 35, "minimum_share": 0.95},
        "files": {
            p: sha(ROOT / p)
            for p in ("bench.py", "windows/capture.py", "scripts/llama.sh")
        },
    }


async def run(dest):
    plan = design()
    board = bench.Board()
    dest.mkdir(exist_ok=False, parents=True)
    bench.write(dest / "plan.json", plan)
    async with aiohttp.ClientSession(
        "http://127.0.0.1:18641",
        timeout=aiohttp.ClientTimeout(total=150),
        connector=aiohttp.TCPConnector(limit=256),
    ) as client:
        for b, order in enumerate(plan["order"], FIRST):
            # One tokenization pass per block. All three arms use identical prefix IDs.
            ids = await bench.prompts(
                client, SimpleNamespace(**COMMON, count=max(COUNTS)), b
            )
            for n in order:
                path = dest / f"b{b}-n{n}"
                path.mkdir()
                spec = dict(**COMMON, offset=b, count=n)
                bench.write(
                    path / "config.json",
                    dict(**spec, **board.spec, bench_sha256=plan["files"]["bench.py"]),
                )
                print(f"Block {b} | {n} scored requests", flush=True)
                await bench.trial(
                    client,
                    SimpleNamespace(**spec, out=path),
                    board,
                    f"b{b}-00",
                    8,
                    ids[: n + COMMON["warm"]],
                )
                (path / "COMPLETE").write_text("ok\n")
    (dest / "COMPLETE").write_text("ok\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    asyncio.run(run(cli.parse_args().out))
