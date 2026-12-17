"""One-factor intervention. Hold four requests fixed, vary only server slot IDs."""

import asyncio
import argparse
import hashlib
import json
from pathlib import Path
import random

import aiohttp

from capture import input_ids, Board, clock, append, write

LAYOUTS = {
    "low": [0, 1, 2, 3],
    "high": [4, 5, 6, 7],
    "two": [0, 1, 6, 7],
    "three": [0, 2, 3, 7],
    "four": [0, 2, 4, 7],
}


def runs(ids):
    s = sorted(ids)
    return 1 + sum(b - a != 1 for a, b in zip(s, s[1:]))


async def request(client, ids, slot, start):
    body = dict(
        prompt=ids,
        temperature=0,
        seed=7,
        n_predict=48,
        cache_prompt=False,
        ignore_eos=True,
        id_slot=slot,
    )
    t0 = clock()
    async with client.post("/completion", json=body) as r:
        r.raise_for_status()
        reply = await r.json()
    end = clock()
    if (
        reply["id_slot"] != slot
        or reply["tokens_predicted"] != 48
        or reply["timings"]["prompt_n"] != 192
        or reply["timings"]["cache_n"] != 0
    ):
        raise ValueError(f"server refused assigned slot or budget {slot}")
    return dict(
        slot=reply["id_slot"],
        start_ms=round((t0 - start) * 1e3, 3),
        end_ms=round((end - start) * 1e3, 3),
        prompt_n=reply["timings"]["prompt_n"],
        generated=reply["tokens_predicted"],
        cached=reply["timings"]["cache_n"],
        prompt_ms=reply["timings"]["prompt_ms"],
        decode_ms=reply["timings"]["predicted_ms"],
        prompt_hash=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
        text_hash=hashlib.sha256(reply["content"].encode()).hexdigest(),
    )


async def main(root):
    root.mkdir(exist_ok=False, parents=True)
    b = Board()
    rng = random.Random(582)
    write(root / "layouts.json", dict(**b.spec, seed=582, patterns=LAYOUTS, blocks=8))
    async with aiohttp.ClientSession(
        "http://127.0.0.1:18641", timeout=aiohttp.ClientTimeout(total=60)
    ) as c:
        for i in range(-1, 8):
            inputs = [
                await input_ids(c, 50000 + 10 * i + j, "ticket") for j in range(4)
            ]
            order = list(LAYOUTS)
            rng.shuffle(order)
            for name in order:
                slots = LAYOUTS[name]
                b.check(12000)
                s = b.sample()
                if s["core_c"] >= 83:
                    raise RuntimeError("GPU temperature limit reached")
                t0 = clock()
                rows = await asyncio.gather(
                    *(
                        request(c, ids, k, t0)
                        for ids, k in zip(inputs, slots, strict=True)
                    )
                )
                elapsed = clock() - t0
                if i >= 0:
                    append(
                        root / "waves.jsonl",
                        dict(
                            block=i,
                            layout=name,
                            runs=runs(slots),
                            seconds=elapsed,
                            gpu=s,
                            rows=rows,
                        ),
                    )
            print("placement", i, flush=True)
    (root / "COMPLETE").write_text("ok\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("results/placement"))
    asyncio.run(main(p.parse_args().out))
