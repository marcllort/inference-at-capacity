"""Bracket matched one-token and 16-token requests with the vLLM profiling API.

This produces private traces. Publish only the output of scripts/kernel_report.py.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench import synthetic, CONTROL_HEADER, CONTROL_FOOTER

SEQUENCE = ((1, 16), (16, 1), (16, 1), (1, 16))


def post(endpoint, payload=None):
    raw = json.dumps(payload).encode() if payload is not None else b""
    req = urllib.request.Request(
        "http://127.0.0.1:18641/" + endpoint,
        data=raw,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(
        req, timeout=240
    ) as resp:
        return resp.read()


def tokens(text):
    return json.loads(
        post("tokenize", dict(model="control", prompt=text, add_special_tokens=False))
    )["tokens"]


def generate(ids, n):
    r = json.loads(
        post(
            "v1/completions",
            dict(
                model="control",
                prompt=ids,
                temperature=0,
                ignore_eos=True,
                seed=7,
                max_tokens=n,
            ),
        )
    )
    usage = r["usage"]
    if (usage["prompt_tokens"], usage["completion_tokens"]) != (1024, n) or (
        usage.get("prompt_tokens_details") or {}
    ).get("cached_tokens"):
        raise ValueError("budget or cache mismatch")
    return dict(
        prompt=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
        input_tokens=len(ids),
        output_tokens=n,
    )


def main(root):
    root.mkdir(exist_ok=False, parents=True)
    for block, order in enumerate(SEQUENCE):
        left, right = synthetic(block, 703, False)
        a, b = (
            tokens(CONTROL_HEADER + left),
            tokens(right.removesuffix("\n1.") + CONTROL_FOOTER),
        )
        ids = a[: 1024 - len(b)] + b
        generate(ids, 16)
        for n in order:
            prefix = f"block{block}_out{n:02d}"
            post("start_profile", {"profile_prefix": prefix})
            try:
                info = generate(ids, n)
            finally:
                post("stop_profile")
            print(prefix, flush=True)
            with (root / "requests.jsonl").open("a") as f:
                print(json.dumps(dict(label=prefix, block=block, **info)), file=f)
    (root / "COMPLETE").write_text("ok\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    main(p.parse_args().out)
