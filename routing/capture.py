"""Replay a customer clock against one already running, dedicated engine."""

import argparse
import asyncio
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import aiohttp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench import Board, append, clock, digest, snapshot, tokenize, write
from routing.design import ENGINES, LIMIT, NOMINAL_S, ORDER, WARM, cases, hashes
from scripts.chat_check import parse


def launch_flags(pid, engine):
    words = Path(f"/proc/{pid}/cmdline").read_bytes().decode().strip("\0").split("\0")

    def option(key):
        if words.count(key) != 1:
            raise ValueError("launch option missing or ambiguous: " + key)
        return words[words.index(key) + 1]

    expected = {
        "--dtype": "half" if engine == "vllm" else "float16",
        "--port": "18641",
        "--served-model-name": "control",
        "--load-format": "safetensors",
    }
    if engine == "vllm":
        expected.update(
            {
                "--max-num-seqs": "8",
                "--max-model-len": "2048",
                "--kv-cache-memory-bytes": "1073741824",
                "--max-num-batched-tokens": "2048",
            }
        )
        graph = json.loads(option("--compilation-config"))
        if graph != {
            "mode": 0,
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "cudagraph_capture_sizes": [1, 2, 4, 8],
        }:
            raise ValueError("graph configuration")
        marker = "--no-enable-prefix-caching"
    else:
        expected.update(
            {
                "--max-running-requests": "8",
                "--context-length": "2048",
                "--max-total-tokens": "16384",
                "--attention-backend": "triton",
            }
        )
        left = words.index("--cuda-graph-bs-decode") + 1
        if (
            words[left : left + 4] != ["1", "2", "4", "8"]
            or "--disable-prefill-cuda-graph" not in words
        ):
            raise ValueError("graph configuration")
        marker = "--disable-radix-cache"
    if marker not in words or any(option(k) != v for k, v in expected.items()):
        raise ValueError("unexpected serving options")
    # Persist only recognized, fixed choices. Do not copy any paths or environment.
    return dict(**expected, cache_flag=marker, decode_graph_sizes=[1, 2, 4, 8])


async def prepare(client, engine, case):
    row = case.copy()
    text = row.pop("prompt")
    ids = await tokenize(client, engine, "control", text)
    if (
        ids[0] != 151644
        or ids.count(151645) != 2
        or ids[-3:] != [151644, 77091, 198]
        or len(ids) + LIMIT > 2048
    ):
        raise ValueError("template tokens or length")
    row.update(input_tokens=len(ids), prompt_sha256=digest(ids))
    return row, dict(
        model="control", prompt=ids, temperature=0, seed=7, max_tokens=LIMIT
    )


async def issue(client, start, row, body):
    due = row["scheduled_s"]
    await asyncio.sleep(max(0, start + due - clock()))
    row["start_s"] = round(clock() - start, 6)
    row["status"] = 0
    try:
        async with client.post("/v1/completions", json=body) as response:
            row["status"] = response.status
            response.raise_for_status()
            obj = await response.json()
        row["finish_s"] = round(clock() - start, 6)
        usage = obj["usage"]
        choice = obj["choices"][0]
        if (
            usage["prompt_tokens"] != row["input_tokens"]
            or not 1 <= usage["completion_tokens"] <= LIMIT
        ):
            raise ValueError("token budget")
        reason = choice["finish_reason"]
        # Discard intermediate generation. Only a bounded routing decision survives.
        row.update(
            answer=parse(choice["text"]),
            reason=reason if reason in ("length", "stop") else "unexpected",
            output_tokens=usage["completion_tokens"],
        )
    except (
        TimeoutError,
        aiohttp.ClientError,
        ValueError,
        TypeError,
        KeyError,
        IndexError,
    ) as error:
        row.update(error=type(error).__name__, finish_s=round(clock() - start, 6))
    return row


async def settled(client, engine, before, records):
    key = engine + ":generation_tokens_total"
    needed = sum(r.get("output_tokens", 0) for r in records)
    for i in range(25):
        after = await snapshot(client)
        if after.get(key, 0) - before.get(key, 0) >= needed:
            return after
        await asyncio.sleep(0.2)
    return after


async def run(root, block, engine, pid):
    out = root / f"b{block}-{engine}"
    out.mkdir(exist_ok=False, parents=True)
    board = Board()
    board.check(2500)
    flags = launch_flags(pid, engine)
    order = ORDER[block].index(engine)
    cfg = dict(
        block=block,
        engine=engine,
        order=order,
        version=1,
        flags=flags,
        files=hashes(),
        **board.spec,
    )
    async with aiohttp.ClientSession(
        "http://127.0.0.1:18641", timeout=aiohttp.ClientTimeout(total=90)
    ) as client:
        records = cases(block)
        prepared = []
        for i in range(0, len(records), 8):
            group = await asyncio.gather(
                *(prepare(client, engine, c) for c in records[i : i + 8])
            )
            prepared.extend(group)
        warm, scored = prepared[:WARM], prepared[WARM:]
        origin = clock()
        warmup = await asyncio.gather(*(issue(client, origin, r, b) for r, b in warm))
        for r in warmup:
            append(out / "warmup.jsonl", r)
        if len(warmup) != WARM or any("error" in r for r in warmup):
            raise RuntimeError("transport or budget failure in warmup")
        await asyncio.sleep(2)
        cfg["before"] = await snapshot(client)
        cfg["utc"] = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
        t0 = clock()
        tasks = [asyncio.create_task(issue(client, t0, r, b)) for r, b in scored]

        def sample():
            point = board.sample()
            if point["core_c"] >= 83:
                raise RuntimeError("temperature ceiling")
            append(out / "gpu.jsonl", dict(s=round(clock() - t0, 6), **point))

        sample()
        remaining = set(tasks)
        while remaining:
            _, remaining = await asyncio.wait(
                remaining, timeout=0.2, return_when=asyncio.FIRST_COMPLETED
            )
            sample()
        rows = [t.result() for t in tasks]
        await asyncio.sleep(max(0, t0 + NOMINAL_S - clock()))
        cfg["seconds"] = round(clock() - t0, 6)
        sample()
        for row in rows:
            append(out / "requests.jsonl", row)
        cfg["after"] = await settled(client, engine, cfg["before"], rows)
        board.check(2500)
        write(out / "trial.json", cfg)
        (out / "COMPLETE").write_text("ok\n")
        print(
            engine,
            block,
            len(rows),
            "attempts,",
            sum("error" in r for r in rows),
            "errors,",
            round(cfg["seconds"], 2),
            "s",
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/routing"))
    p.add_argument("--engine", choices=ENGINES, required=True)
    p.add_argument("--block", type=int, choices=range(len(ORDER)), required=True)
    p.add_argument("--pid", type=int, required=True)
    a = p.parse_args()
    asyncio.run(run(a.root, a.block, a.engine, a.pid))
