"""Closed-loop and scheduled-arrival streaming tests against a local OpenAI server.

The measurement path uses monotonic timestamps. The only persisted prompt data
are hashes of token IDs, constructed from synthetic text. One directory per run.
"""

import argparse
import asyncio
import hashlib
import json
import math
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import aiohttp
import pynvml as nv


def digest(obj):
    return hashlib.sha256(json.dumps(obj, separators=(",", ":")).encode()).hexdigest()


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def append(path, obj):
    with path.open("a") as out:
        print(json.dumps(obj, separators=(",", ":"), allow_nan=False), file=out)


def clock():
    return time.perf_counter_ns() / 1e9


class Board:
    """NVML index 0. No GPU serial, device UUID or process ids in the artifact."""

    def __init__(self):
        nv.nvmlInit()
        self.g = nv.nvmlDeviceGetHandleByIndex(0)
        self.spec = {
            "gpu": nv.nvmlDeviceGetName(self.g),
            "driver": nv.nvmlSystemGetDriverVersion(),
            "limit_w": nv.nvmlDeviceGetPowerManagementLimit(self.g) / 1000,
            "vram_mib": nv.nvmlDeviceGetMemoryInfo(self.g).total // 2**20,
        }

    def check(self, minimum_mib):
        workers = nv.nvmlDeviceGetComputeRunningProcesses(self.g)
        large = [p for p in workers if (p.usedGpuMemory or 0) > 1024**3]
        if len(large) != 1 or large[0].usedGpuMemory < minimum_mib * 2**20:
            raise RuntimeError(
                "Expected one GPU worker above the VRAM floor. Check CUDA/offload and other jobs."
            )

    def sample(self):
        util = nv.nvmlDeviceGetUtilizationRates(self.g)
        return dict(
            busy=util.gpu,
            mem_busy=util.memory,
            used_mib=round(nv.nvmlDeviceGetMemoryInfo(self.g).used / 2**20, 1),
            watts=nv.nvmlDeviceGetPowerUsage(self.g) / 1000,
            energy_mj=nv.nvmlDeviceGetTotalEnergyConsumption(self.g),
            core_c=nv.nvmlDeviceGetTemperature(self.g, nv.NVML_TEMPERATURE_GPU),
            sm_mhz=nv.nvmlDeviceGetClockInfo(self.g, nv.NVML_CLOCK_SM),
        )


CONTROL_HEADER = (
    "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n"
)
CONTROL_FOOTER = "<|im_end|>\n<|im_start|>assistant\n"


def synthetic(i, block, prefix):
    # A short common chat header can still occupy a block on the low-reuse path.
    tag = f"Work item {block:03d}-{i:04d}."
    paragraph = (
        " A request arrives at the gateway. The scheduler records the time, "
        "places it in a queue, and streams an answer. To investigate load, "
        "compare the latency budget, available memory and batch size."
    ) * 48
    suffix = (
        " Write a detailed, numbered operating procedure for the on-call engineer.\n1."
    )
    return ("" if prefix else tag) + paragraph, (tag if prefix else "") + suffix


async def tokenize(client, engine, alias, text):
    payload = (
        dict(content=text, add_special=False)
        if engine == "llama"
        else dict(model=alias, prompt=text, add_special_tokens=False)
    )
    async with client.post("/tokenize", json=payload) as r:
        r.raise_for_status()
        return (await r.json())["tokens"]


async def prompts(client, args, block):
    async def prompt(i):
        start, end = synthetic(i, block, args.shared)
        if args.control_template:
            start = CONTROL_HEADER + start
            end = end.removesuffix("\n1.") + CONTROL_FOOTER
        left = await tokenize(client, args.engine, args.alias, start)
        right = await tokenize(client, args.engine, args.alias, end)
        ids = left[: args.input - len(right)] + right
        if args.control_template and (
            ids[0] != 151644
            or ids.count(151645) != 2
            or ids[-3:] != [151644, 77091, 198]
        ):
            raise ValueError("control template tokens differ")
        if len(ids) != args.input:
            raise ValueError("Invalid prompt length")
        return ids

    return [await prompt(i) for i in range(-args.warm, args.count)]


def metrics(text):
    """Retain numeric, unlabelled totals only. Drop server and model paths."""
    allowed = {
        "llamacpp:tokens_predicted_total",
        "llamacpp:prompt_tokens_total",
        "llamacpp:prompt_tokens_cached_total",
        "llamacpp:n_decode_total",
        "vllm:prefix_cache_queries_total",
        "vllm:prefix_cache_hits_total",
        "vllm:prompt_tokens_total",
        "vllm:generation_tokens_total",
        "vllm:num_preemptions_total",
        "vllm:request_queue_time_seconds_sum",
        "vllm:request_queue_time_seconds_count",
        "vllm:request_prefill_time_seconds_sum",
        "vllm:request_decode_time_seconds_sum",
        "sglang:prompt_tokens_total",
        "sglang:generation_tokens_total",
        "sglang:cached_tokens_total",
        "sglang:time_to_first_token_seconds_sum",
        "sglang:queue_time_seconds_sum",
    }
    values = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        key = line.split("{")[0].split()[0]
        if key in allowed:
            values[key] = values.get(key, 0) + float(line.rsplit(None, 1)[-1])
    return values


async def snapshot(client):
    async with client.get("/metrics") as r:
        r.raise_for_status()
        return metrics(await r.text())


class Stream:
    def __init__(self):
        self.events = []
        self.usage = None
        self.finished = False
        self.stop = None
        self.output = hashlib.sha256()

    def feed(self, line, stamp):
        if not line.startswith(b"data:"):
            return
        data = line[5:].strip()
        if data == b"[DONE]":
            self.finished = True
            return
        item = json.loads(data)
        if item.get("error"):
            raise ValueError("in-stream error")
        if item.get("usage"):
            self.usage = item["usage"]
        for choice in item.get("choices", []):
            if choice.get("text"):
                self.events.append(stamp)
                self.output.update(choice["text"].encode())
            if choice.get("finish_reason"):
                self.stop = choice["finish_reason"]

    def result(self, start, end, n_in, n_out):
        if not self.finished or not self.usage or not self.events:
            raise ValueError("missing terminal event, usage or generated content")
        used = self.usage
        if (used["completion_tokens"], used["prompt_tokens"]) != (n_out, n_in):
            raise ValueError("unexpected token budget")

        def elapsed(t):
            return round((t - start) * 1000, 3)

        return dict(
            ttft_ms=elapsed(self.events[0]),
            e2e_ms=elapsed(end),
            last_ms=elapsed(self.events[-1]),
            tpot_ms=round((self.events[-1] - self.events[0]) * 1000 / (n_out - 1), 4),
            output_tokens=n_out,
            input_tokens=n_in,
            text_events=len(self.events),
            cached=(used.get("prompt_tokens_details") or {}).get("cached_tokens"),
            reason=self.stop,
            text_sha256=self.output.hexdigest(),
            event_deltas_us=[
                round((b - a) * 1e6) for a, b in zip(self.events, self.events[1:])
            ],
        )


async def infer(client, args, ids, i, t0, due=None):
    if due is not None:
        await asyncio.sleep(max(0, t0 + due - clock()))
    body = dict(
        model=args.alias,
        prompt=ids,
        temperature=0,
        max_tokens=args.output,
        stream=True,
        stream_options={"include_usage": True},
        ignore_eos=True,
        seed=7,
    )
    stream = Stream()
    row = dict(i=i, prompt_sha256=digest(ids))
    start = clock()
    row["start_ms"] = round((start - t0) * 1000, 3)
    if due is not None:
        row["schedule_ms"] = round(due * 1000, 3)
    try:
        async with client.post("/v1/completions", json=body) as r:
            row["status"] = r.status
            r.raise_for_status()
            async for line in r.content:
                stream.feed(line, clock())
            end = clock()
            row.update(stream.result(start, end, args.input, args.output))
    except (aiohttp.ClientError, TimeoutError, ValueError, KeyError) as err:
        row.update(
            error=type(err).__name__, elapsed_ms=round((clock() - start) * 1000, 3)
        )
    return row


async def trial(client, args, board, trial_id, level, ids):
    c = int(level) if args.mode == "closed" else args.warm
    for i in range(0, args.warm, c):
        batch = await asyncio.gather(
            *(
                infer(client, args, x, -1, clock())
                for x in ids[i : min(i + c, args.warm)]
            )
        )
        if any("error" in x for x in batch):
            raise RuntimeError(
                f"warmup failed: {batch[0].get('error')} ({batch[0].get('status')})"
            )
    board.check(args.minimum_mib)
    before = await snapshot(client)
    samples = []
    rows = []
    payloads = list(enumerate(ids[args.warm :]))
    start_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
    t0 = clock()

    def sample():
        s = board.sample()
        samples.append(dict(t_ms=round((clock() - t0) * 1000, 3), **s))
        if s["core_c"] >= args.abort_c:
            raise RuntimeError("GPU temperature limit reached")

    async def monitor():
        while True:
            await asyncio.sleep(0.2)
            sample()

    async def work():
        if args.mode == "closed":
            pending = iter(payloads)

            async def worker():
                for i, ids_ in pending:
                    rows.append(await infer(client, args, ids_, i, t0))

            await asyncio.gather(*(worker() for _ in range(c)))
        else:
            rows.extend(
                await asyncio.gather(
                    *(infer(client, args, x, i, t0, i / level) for i, x in payloads)
                )
            )

    sample()
    async with asyncio.TaskGroup() as group:
        watcher = group.create_task(monitor())
        await work()
        duration = clock() - t0
        watcher.cancel()
    sample()
    after = await snapshot(client)
    board.check(args.minimum_mib)
    for frame in samples:
        append(args.out / "gpu.jsonl", dict(trial=trial_id, **frame))
    for row in sorted(rows, key=lambda x: x["i"]):
        append(args.out / "requests.jsonl", dict(trial=trial_id, **row))
    data = dict(
        trial=trial_id,
        level=level,
        utc=start_utc,
        seconds=round(duration, 6),
        errors=sum("error" in row for row in rows),
        before=before,
        after=after,
    )
    append(args.out / "trials.jsonl", data)
    print(trial_id, level, data["errors"], round(duration, 2), "s", flush=True)
    if data["errors"]:
        raise RuntimeError("request failure, see requests.jsonl")


async def run(args):
    board = Board()
    args.out.mkdir(exist_ok=False, parents=True)
    params = {k: v for k, v in vars(args).items() if k != "out"}
    write(
        args.out / "config.json",
        {
            **params,
            **board.spec,
            "bench_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        },
    )
    async with aiohttp.ClientSession(
        f"http://127.0.0.1:{args.port}",
        timeout=aiohttp.ClientTimeout(total=150),
        connector=aiohttp.TCPConnector(limit=256),
    ) as client:
        for block in range(args.blocks):
            ids = (
                None
                if args.unique_trials
                else await prompts(client, args, block + args.offset)
            )
            levels = list(args.levels)
            random.Random(args.seed + block + args.offset).shuffle(levels)
            for pos, level in enumerate(levels):
                if args.unique_trials:
                    # Prevent a warm full-prompt hit from a previous trial.
                    ids = await prompts(client, args, 100 * (block + args.offset) + pos)
                await trial(
                    client,
                    args,
                    board,
                    f"b{block + args.offset:02d}-{pos:02d}",
                    level,
                    ids,
                )
    (args.out / "COMPLETE").write_text("ok\n")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--engine", choices=["llama", "vllm", "sglang"], required=True)
    p.add_argument("--alias", default="qwen4")
    p.add_argument("--port", type=int, default=18641)
    p.add_argument("--mode", choices=["closed", "rate"], default="closed")
    p.add_argument("--levels", type=float, nargs="+", default=[1, 2, 4, 8, 12, 16])
    p.add_argument("--blocks", type=int, default=3)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--count", type=int, default=48)
    p.add_argument("--warm", type=int, default=8)
    p.add_argument("--input", type=int, default=192)
    p.add_argument("--output", type=int, default=96)
    p.add_argument("--seed", type=int, default=3090)
    p.add_argument("--minimum-mib", type=int, default=12000)
    p.add_argument("--abort-c", type=int, default=83)
    p.add_argument("--shared", action="store_true")
    p.add_argument(
        "--unique-trials",
        action="store_true",
        help="distinct synthetic job tags at each trial and level",
    )
    p.add_argument(
        "--control-template",
        action="store_true",
        help="wrap the control model's requests in the pinned chat template before tokenization",
    )
    args = p.parse_args()
    if args.control_template and args.alias != "control":
        p.error("the pinned chat template is only for the control")
    if (
        args.input < 1
        or args.output < 2
        or min(args.warm, args.count, args.blocks, args.minimum_mib) < 1
    ):
        p.error("positive sample sizes and at least two generated tokens required")
    if any(
        not math.isfinite(n)
        or n <= 0
        or (args.mode == "closed" and (n != int(n) or n > min(256, args.count)))
        for n in args.levels
    ):
        p.error("invalid load levels")
    return args


if __name__ == "__main__":
    asyncio.run(run(parse_args()))
