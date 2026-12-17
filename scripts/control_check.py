"""Small behavioral control before comparing measurements from different runtimes."""

import argparse
import asyncio
import hashlib
import json
from pathlib import Path
import random
import sys
import aiohttp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench import tokenize

TEMPLATE = """Write only the dispatch letter for the named queue.
Atlas = A
Birch = B
Cedar = C
Delta = D

Queue: Birch
Letter: B
Queue: Atlas
Letter: A
Queue: Delta
Letter: D
Queue: Cedar
Letter: C
Record: {code}
Queue: {queue}
Letter:"""


def cases():
    queues = ["Atlas", "Birch", "Cedar", "Delta"] * 4
    rng = random.Random(231)
    rng.shuffle(queues)
    return [
        (TEMPLATE.format(queue=q, code=f"R-{rng.randrange(1000, 9999)}"), q[0])
        for q in queues
    ]


async def collect(engine, out):
    out.parent.mkdir(exist_ok=True, parents=True)
    data = []
    async with aiohttp.ClientSession(
        "http://127.0.0.1:18641", timeout=aiohttp.ClientTimeout(total=60)
    ) as client:
        for i, (prompt, letter) in enumerate(cases()):
            ids = await tokenize(client, engine, "control", prompt)
            body = dict(
                prompt=ids, model="control", temperature=0, seed=7, max_tokens=1
            )
            async with client.post("/v1/completions", json=body) as r:
                r.raise_for_status()
                result = await r.json()
            if (
                result["usage"]["prompt_tokens"] != len(ids)
                or result["usage"]["completion_tokens"] != 1
            ):
                raise ValueError("bad control budget")
            answer = result["choices"][0]["text"].strip()
            data.append(
                dict(
                    i=i,
                    prompt_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                    input_tokens=len(ids),
                    expected=letter,
                    answer=answer if answer in ("A", "B", "C", "D") else "other",
                )
            )
    with out.open("x") as out_file:
        for row in data:
            print(json.dumps(row, separators=(",", ":")), file=out_file)
    return data


def verify(paths):
    signatures = []
    for p in paths:
        data = list(map(json.loads, p.read_text().splitlines()))
        if [(r["i"], r["expected"]) for r in data] != [
            (i, x[1]) for i, x in enumerate(cases())
        ]:
            raise ValueError("control suite changed")
        signatures.append([(r["prompt_sha256"], r["input_tokens"]) for r in data])
        correct = sum(r["expected"] == r["answer"] for r in data)
        print(p.name, correct, "of", len(data))
        if correct < 14:
            raise ValueError("failed behavior check")
    if any(s != signatures[0] for s in signatures[1:]):
        raise ValueError("unmatched control inputs")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--engine", choices=["llama", "vllm", "sglang"])
    mode.add_argument("--verify", type=Path, nargs="+")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.engine:
        if not args.out:
            p.error("--out required")
        asyncio.run(collect(args.engine, args.out))
        verify([args.out])
    else:
        verify(args.verify)
