"""Isolate prompt formatting on 16 matched routing questions with equal output caps."""

import argparse
import asyncio
import hashlib
import json
from pathlib import Path
import random
import re
import sys
import aiohttp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench import tokenize, CONTROL_HEADER as HEADER, CONTROL_FOOTER as FOOTER
from scripts.control_check import cases

LIMIT = 1536


def parse(text):
    if "<think>" in text and "</think>" not in text:
        return "unfinished"
    final = text.split("</think>")[-1].strip()
    return final if re.fullmatch("[ABCD]", final) else "other"


async def ask(c, engine, i, text, key, mode):
    prompt = HEADER + text + FOOTER if mode == "chat" else text
    ids = await tokenize(c, engine, "control", prompt)
    if mode == "chat" and (
        ids[0] != 151644 or ids.count(151645) != 2 or ids[-3:] != [151644, 77091, 198]
    ):
        raise ValueError("special tokens differ")
    body = dict(model="control", prompt=ids, seed=7, max_tokens=LIMIT, temperature=0)
    async with c.post("/v1/completions", json=body) as r:
        r.raise_for_status()
        result = await r.json()
    usage = result["usage"]
    if (
        usage["prompt_tokens"] != len(ids)
        or not 1 <= usage["completion_tokens"] <= LIMIT
    ):
        raise ValueError("unexpected budget")
    choice = result["choices"][0]
    return dict(
        i=i,
        mode=mode,
        expected=key,
        answer=parse(choice["text"]),
        prompt_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
        input_tokens=len(ids),
        output_tokens=usage["completion_tokens"],
        cap=LIMIT,
        reason=choice["finish_reason"],
    )


async def collect(engine, out, only):
    out.parent.mkdir(exist_ok=True, parents=True)
    records = cases()
    order = [True, False] * 2
    random.Random(331).shuffle(order)
    async with aiohttp.ClientSession(
        "http://127.0.0.1:18641", timeout=aiohttp.ClientTimeout(total=360)
    ) as client:
        with out.open("x") as f:
            for j, first in enumerate(order):
                for mode in ("chat", "plain") if first else ("plain", "chat"):
                    if only and mode != "chat":
                        continue
                    batch = await asyncio.gather(
                        *(
                            ask(client, engine, i, *records[i], mode)
                            for i in range(4 * j, 4 * j + 4)
                        )
                    )
                    for r in batch:
                        print(json.dumps(r, separators=(",", ":")), file=f, flush=True)
                    print(
                        j,
                        mode,
                        sum(x["expected"] == x["answer"] for x in batch),
                        "of 4",
                        flush=True,
                    )


def verify(paths):
    signatures = {}
    for path in paths:
        data = list(map(json.loads, path.read_text().splitlines()))
        if {r["mode"] for r in data} not in ({"plain", "chat"}, {"chat"}):
            raise ValueError("invalid condition")
        for mode in sorted({r["mode"] for r in data}):
            rows = [r for r in data if r["mode"] == mode]
            if [(r["i"], r["expected"], r["cap"]) for r in rows] != [
                (i, x[1], LIMIT) for i, x in enumerate(cases())
            ]:
                raise ValueError("incomplete control set")
            sig = [(r["prompt_sha256"], r["input_tokens"]) for r in rows]
            if signatures.setdefault(mode, sig) != sig:
                raise ValueError("input tokens differ by engine")
            score = sum(r["answer"] == r["expected"] for r in rows)
            print(path.name, mode, score, "of 16", flush=True)
            if mode == "chat" and score < 14:
                raise ValueError("behavior check failed, review before timing")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--engine", choices=["llama", "vllm", "sglang"])
    mode.add_argument("--verify", type=Path, nargs="+")
    p.add_argument("--out", type=Path)
    p.add_argument(
        "--chat-only",
        action="store_true",
        help="check a serving variant after the paired format intervention",
    )
    args = p.parse_args()
    if args.engine:
        if not args.out:
            p.error("--out required")
        asyncio.run(collect(args.engine, args.out, args.chat_only))
        verify([args.out])
    else:
        verify(args.verify)
