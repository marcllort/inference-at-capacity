"""Export only recognized vLLM startup features. Do not copy the log."""

import argparse
import json
from pathlib import Path
import re


def summarize(text):
    capacities = re.findall(r"GPU KV cache size: ([0-9,]+) tokens", text)
    if len(capacities) != 1 or "Resolved architecture: Qwen2ForCausalLM" not in text:
        raise ValueError("use one complete control server log")
    # Keys and enum values are fixed here so that absolute paths cannot leak.
    layers = {}
    for line in text.splitlines():
        found = re.search(
            r"\b(?:attention|linear)\s+\|\s*(\d+)\s+\|\s*([^|]+?)\s*\|", line
        )
        if found:
            count, backend = found.groups()
            if backend not in (
                "GGUFEmbeddingMethod",
                "GGUFLinearMethod",
                "unquantized [w=float16]",
                "FLASH_ATTN",
            ):
                raise ValueError("unknown backend in table")
            layers[backend] = layers.get(backend, 0) + int(count)
    if layers.get("FLASH_ATTN") != 36 or len(layers) < 2:
        raise ValueError("unexpected layer table")
    return dict(
        architecture="Qwen2ForCausalLM",
        kv_tokens=int(capacities[0].replace(",", "")),
        transformers="Using Transformers modeling backend" in text,
        flash_attention_2="Using FlashAttention version 2" in text,
        reported_modules=layers,
        capture_finished=bool(
            re.search("graph captur(?:e|ing) (?:finished|complete)", text, re.I)
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("log", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    info = summarize(a.log.read_text(errors="replace"))
    with a.out.open("x") as f:
        print(json.dumps(info, indent=2, sort_keys=True), file=f)
