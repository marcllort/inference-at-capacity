"""Diagnose a constant legal answer without retaining generated reasoning or server logs."""

import argparse
import asyncio
import hashlib
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import aiohttp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench import Board, append, tokenize, write
from routing.capture import launch_flags, prepare
from routing.choice import FILES, LETTERS, ORDER, WARM, directories

FILES = (*FILES, "routing/diagnostic.py")
ORDERINGS = (LETTERS, LETTERS[::-1])


def hashes():
    return {f: hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in FILES}


async def query(client, body):
    async with client.post("/v1/completions", json=body) as response:
        response.raise_for_status()
        result = await response.json()
    (answer,) = result["choices"]
    if result["usage"]["prompt_tokens"] != len(body["prompt"]):
        raise ValueError("unexpected prompt size")
    return answer


def read_probability(choices, token, marker):
    given = choices[str(token)]
    (first,) = [int(k) for k, v in choices.items() if v["rank"] == 1]
    score = given["logprob"]
    if not math.isfinite(score) or score > 0 or given["rank"] < 1:
        raise ValueError("bad next-token score")
    return dict(logp=score, rank=given["rank"], top_is_marker=first == marker)


async def score(client, body, token, marker):
    # For an autoregressive model P(t | input) is the score of t when it
    # immediately follows the input. Supply t as the last teacher-forced ID.
    reply = await query(
        client,
        dict(body, prompt=body["prompt"] + [token], max_tokens=1, prompt_logprobs=1),
    )
    records = reply["prompt_logprobs"]
    if len(records) != len(body["prompt"]) + 1:
        raise ValueError("prompt logprobs missing")
    return read_probability(records[-1], token, marker)


async def constrained(client, body, alphabet):
    r = await query(client, dict(body, structured_outputs=dict(choice=list(alphabet))))
    if r["finish_reason"] != "stop" or r["text"] not in tuple(LETTERS):
        raise ValueError("unexpected constrained output")
    return r["text"]


async def run(root, pid):
    root.mkdir(exist_ok=False, parents=True)
    board = Board()
    board.check(2500)
    flags = launch_flags(pid, "vllm")
    async with aiohttp.ClientSession(
        "http://127.0.0.1:18641", timeout=aiohttp.ClientTimeout(total=70)
    ) as c:
        ids = {}
        for label in [*LETTERS, "<think>"]:
            (token,) = await tokenize(c, "vllm", "control", label)
            ids[label] = token
        if len(set(ids.values())) != len(ids):
            raise ValueError("non-distinct labels")
        write(
            root / "config.json",
            dict(
                files=hashes(),
                flags=flags,
                **board.spec,
                ids=ids,
                utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            ),
        )
        for block in range(len(ORDER)):
            for case in directories(block)[WARM:]:
                rec, body = await prepare(c, "vllm", case)
                i = rec["i"]
                outcomes = {}
                for alphabet in ORDERINGS if i % 2 == 0 else ORDERINGS[::-1]:
                    outcomes[alphabet] = await constrained(c, body, alphabet)
                raw = await asyncio.gather(
                    *(score(c, body, ids[k], ids["<think>"]) for k in LETTERS)
                )
                append(
                    root / "positions.jsonl",
                    dict(
                        block=block,
                        i=i,
                        ticket=rec["ticket"],
                        prompt_sha256=rec["prompt_sha256"],
                        outcomes=outcomes,
                        scores=dict(zip(LETTERS, raw, strict=True)),
                    ),
                )
                if board.sample()["core_c"] >= 83:
                    raise RuntimeError("temperature ceiling")
            print("Scored block", block, flush=True)
    board.check(2500)
    (root / "COMPLETE").write_text("ok\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/diagnostic"))
    p.add_argument("--pid", type=int, required=True)
    args = p.parse_args()
    asyncio.run(run(args.root, args.pid))
