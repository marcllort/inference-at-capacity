"""Inject four long prefills into two live streams. Use a fresh server per arm."""

import argparse
import asyncio
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import sys
import aiohttp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench import Board, write, append, prompts, snapshot, clock, infer
from interference.design import ORDER, PROFILES, N_CHATS, N_DOCS, order, SOURCES


def settings(role):
    inp, out, _ = PROFILES[role]
    return argparse.Namespace(
        input=inp,
        output=out,
        engine="vllm",
        alias="control",
        shared=False,
        control_template=True,
        warm=0,
        count=N_CHATS if role == "chat" else N_DOCS,
    )


def check_launch(pid, budget, kv_bytes=1073741824):
    # Check only known flags. Never persist the command line or any local paths.
    args = Path(f"/proc/{pid}/cmdline").read_bytes().decode().strip("\0").split("\0")

    def value(key):
        if args.count(key) != 1:
            raise ValueError(f"expected exactly one {key}")
        return args[args.index(key) + 1]

    expected = {
        "--max-num-batched-tokens": str(budget),
        "--max-model-len": "2048",
        "--max-num-seqs": "8",
        "--dtype": "half",
        "--kv-cache-memory-bytes": str(kv_bytes),
        "--load-format": "safetensors",
        "--served-model-name": "control",
    }
    for key, v in expected.items():
        if value(key) != v:
            raise ValueError("unexpected " + key)
    for flag in (
        "--enable-chunked-prefill",
        "--no-enable-prefix-caching",
        "--enforce-eager",
    ):
        if flag not in args:
            raise ValueError("missing " + flag)
        expected[flag] = True
    return expected


async def wave(client, board, root, block, idx, mixed):
    calls = []
    for role in ["chat", "document"] if mixed else ["chat"]:
        cfg = settings(role)
        data = await prompts(client, cfg, 100 * block + idx + 10)
        calls.extend((role, cfg, ids, PROFILES[role][2] / 1000) for ids in data)
    board.check(5700)
    before = await snapshot(client)
    samples = []
    start = clock()

    def sample():
        s = board.sample()
        if s["core_c"] >= 83:
            raise RuntimeError("temperature limit")
        samples.append(dict(wave=idx, t_ms=round((clock() - start) * 1000, 3), **s))

    async def monitor():
        while True:
            sample()
            await asyncio.sleep(0.2)

    task = asyncio.create_task(monitor())
    try:
        rows = await asyncio.gather(
            *(
                infer(client, cfg, ids, i, start, due)
                for i, (_, cfg, ids, due) in enumerate(calls)
            )
        )
        elapsed = clock() - start
        sample()
    finally:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
    if any("error" in row for row in rows):
        raise RuntimeError("incomplete wave")
    if idx < 0:
        return
    await asyncio.sleep(0.25)
    after = await snapshot(client)
    for (role, _, _, _), row in zip(calls, rows, strict=True):
        append(root / "requests.jsonl", dict(wave=idx, role=role, **row))
    for sample_row in samples:
        append(root / "gpu.jsonl", sample_row)
    append(
        root / "waves.jsonl",
        dict(wave=idx, mixed=mixed, seconds=elapsed, before=before, after=after),
    )
    print(
        "wave",
        idx,
        "mixed" if mixed else "isolated",
        round(elapsed, 3),
        "s",
        flush=True,
    )


async def main(args):
    board = Board()
    root = args.dest / f"b{args.block}-{args.budget}"
    flags = check_launch(args.pid, args.budget)
    root.mkdir(exist_ok=False, parents=True)
    write(
        root / "design.json",
        dict(
            block=args.block,
            budget=args.budget,
            utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            **board.spec,
            order=ORDER[args.block].index(args.budget),
            flags=flags,
            files={
                p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in SOURCES
            },
        ),
    )
    async with aiohttp.ClientSession(
        "http://127.0.0.1:18641", timeout=aiohttp.ClientTimeout(total=90)
    ) as client:
        for i in [-2, -1]:
            await wave(client, board, root, args.block, i, True)
        await asyncio.sleep(0.5)
        for i, mixed in enumerate(order(args.block)):
            await wave(client, board, root, args.block, i, mixed)
    (root / "COMPLETE").write_text("ok\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dest", type=Path, default=Path("results/interference"))
    p.add_argument(
        "--pid",
        required=True,
        type=int,
        help="vllm serve process, used to validate launch flags",
    )
    p.add_argument("--budget", type=int, required=True, choices=ORDER[0])
    p.add_argument("--block", type=int, required=True, choices=range(len(ORDER)))
    asyncio.run(main(p.parse_args()))
