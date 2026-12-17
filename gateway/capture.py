"""Measure cancellation propagation across client, Go gateway and vLLM."""

import argparse
import asyncio
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import re
import sys
import aiohttp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench import Board, Stream, append, write, digest, clock, prompts, metrics
from gateway.design import (
    ORDER,
    FILES,
    LEAVERS,
    FOLLOWERS,
    INPUT,
    LONG,
    SHORT,
    STOP,
    DELAY,
)

ENGINE = "http://127.0.0.1:18641"
EDGE = "http://127.0.0.1:18642"


def counts(text):
    totals = metrics(text)
    result = {
        k: totals["vllm:" + k]
        for k in (
            "generation_tokens_total",
            "prompt_tokens_total",
            "num_preemptions_total",
            "prefix_cache_hits_total",
        )
    }
    for line in text.splitlines():
        if line.startswith("vllm:request_success_total{"):
            name = re.search(
                'finished_reason="(length|abort|stop|error|repetition)"', line
            )
            if name:
                key = name.group(1)
                result[key] = result.get(key, 0) + float(line.rsplit(None, 1)[-1])
        for key in ["running", "waiting"]:
            if line.startswith("vllm:num_requests_" + key + "{"):
                result[key] = result.get(key, 0) + float(line.rsplit(None, 1)[-1])
    if not {"abort", "length", "running", "waiting"}.issubset(result):
        raise ValueError("unrecognized vLLM metrics")
    return result


async def snapshot(client):
    async with client.get("/metrics") as response:
        response.raise_for_status()
        return counts(await response.text())


def reconciled(now, previous, ended):
    """Client disconnects need not increment request_success_total{...abort...}."""
    if previous is None:
        return True
    length = now["length"] - previous["length"]
    abort = now["abort"] - previous["abort"]
    prompt = now["prompt_tokens_total"] - previous["prompt_tokens_total"]
    count = LEAVERS + FOLLOWERS
    return (
        FOLLOWERS <= ended <= length <= count
        and 0 <= abort <= count - length
        and prompt == count * INPUT
    )


async def settled(engine, previous=None, ended=None):
    end = clock() + 15
    prior = None
    repeats = 0
    while clock() < end:
        x = await snapshot(engine)
        repeats = repeats + 1 if x == prior else 0
        if (
            x["running"] == x["waiting"] == 0
            and repeats >= 3
            and reconciled(x, previous, ended)
        ):
            return x
        prior = x
        await asyncio.sleep(0.2)
    raise RuntimeError("no stable, drained counter window")


async def send(client, i, ids, start):
    leave = i < LEAVERS
    due = 0 if leave else DELAY
    await asyncio.sleep(max(0, start + due - clock()))
    output = LONG if leave else SHORT
    body = dict(
        model="control",
        prompt=ids,
        temperature=0,
        max_tokens=output,
        stream=True,
        stream_options=dict(include_usage=True),
        ignore_eos=True,
        seed=7,
    )
    stream = Stream()
    t = clock()
    row = dict(
        i=i,
        leaves=leave,
        prompt_sha256=digest(ids),
        input_tokens=len(ids),
        cap=output,
        start_ms=round((t - start) * 1e3, 3),
        schedule_ms=due * 1e3,
    )
    async with client.post(
        "/v1/completions", headers={"X-Lab-ID": str(i)}, json=body
    ) as response:
        response.raise_for_status()
        row["status"] = response.status
        async for line in response.content:
            stream.feed(line, clock())
            if leave and len(stream.events) >= STOP:
                response.close()
                return dict(
                    **row,
                    ttft_ms=round((stream.events[0] - t) * 1e3, 3),
                    text_events=len(stream.events),
                    closed_ms=round((clock() - start) * 1e3, 3),
                )
        if leave:
            raise ValueError("stream ended before test disconnect")
        row.update(stream.result(t, clock(), INPUT, output))
        return row


async def wait_ready(client, server):
    deadline = clock() + 5
    while clock() < deadline:
        if server.returncode is not None:
            raise RuntimeError("local proxy exited")
        try:
            async with client.get("/health") as r:
                if r.status == 204:
                    return
        except aiohttp.ClientError:
            pass
        await asyncio.sleep(0.05)
    raise RuntimeError("gateway did not listen")


async def wave(mode, block, engine, exe, board, root, ids):
    board.check(5700)
    # Reserve the lab port. Abort if any process is listening before we launch.
    try:
        _, writer = await asyncio.open_connection("127.0.0.1", 18642)
    except ConnectionRefusedError:
        pass
    else:
        writer.close()
        raise RuntimeError("gateway port already in use")
    server = await asyncio.create_subprocess_exec(
        str(exe.resolve()), "-policy=" + mode, stdout=asyncio.subprocess.PIPE
    )
    try:
        async with aiohttp.ClientSession(
            EDGE, timeout=aiohttp.ClientTimeout(total=48)
        ) as client:
            await wait_ready(client, server)
            before = await settled(engine)
            start_utc = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
            first = board.sample()
            if first["core_c"] >= 83:
                raise RuntimeError("temperature limit")
            start = clock()
            async with asyncio.timeout(55):
                responses = await asyncio.gather(
                    *(send(client, i, x, start) for i, x in enumerate(ids))
                )
                spans = [json.loads(await server.stdout.readline()) for _ in ids]
            elapsed = clock() - start
            last = board.sample()
            if last["core_c"] >= 83:
                raise RuntimeError("temperature limit")
            ended = sum(span["state"] == "eof" for span in spans)
            after = await settled(engine, before, ended)
    finally:
        if server.returncode is None:
            server.terminate()
            await server.wait()
    if block < 0:
        return
    meta = dict(mode=mode, block=block)
    for r in responses:
        append(root / "clients.jsonl", dict(**meta, **r))
    for s in sorted(spans, key=lambda x: x["i"]):
        if s.pop("mode") != mode:
            raise ValueError("wrong gateway policy")
        append(root / "gateway.jsonl", dict(**meta, **s))
    append(
        root / "waves.jsonl",
        dict(
            **meta,
            utc=start_utc,
            before=before,
            after=after,
            first=first,
            last=last,
            seconds=round(elapsed, 6),
        ),
    )
    print(
        "wave",
        block,
        mode,
        "aborts",
        after["abort"] - before["abort"],
        "generated",
        after["generation_tokens_total"] - before["generation_tokens_total"],
        flush=True,
    )


async def main(exe, root):
    board = Board()
    root.mkdir(exist_ok=False, parents=True)
    spec = dict(
        **board.spec,
        exe_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),
        files={p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in FILES},
    )
    write(root / "design.json", spec)
    cfg = argparse.Namespace(
        input=INPUT,
        engine="vllm",
        alias="control",
        control_template=True,
        warm=0,
        count=LEAVERS + FOLLOWERS,
        shared=False,
    )
    async with aiohttp.ClientSession(
        ENGINE, timeout=aiohttp.ClientTimeout(total=10)
    ) as client:
        for i, kinds in enumerate([("cancel", "drain"), *ORDER], start=-1):
            ids = await prompts(client, cfg, 880 + i)
            for mode in kinds:
                await wave(mode, i, client, exe, board, root, ids)
    (root / "COMPLETE").write_text("ok\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--binary", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("results/gateway"))
    args = p.parse_args()
    asyncio.run(main(args.binary, args.out))
