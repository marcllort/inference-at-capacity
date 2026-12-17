"""Count only explicit decode status lines. Do not copy prompts or log labels."""

import argparse
import json
from pathlib import Path
import re


def observe(text):
    counts = {"graph": 0, "eager": 0}
    for line in text.splitlines():
        if "Decode batch," not in line:
            continue
        found = re.search(r"cuda graph: (True|False)\b", line)
        if found:
            counts["graph" if found.group(1) == "True" else "eager"] += 1
    if sum(counts.values()) == 0:
        raise ValueError("no recognized SGLang decode reports")
    return counts


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("log", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    result = observe(args.log.read_text(errors="replace"))
    with args.out.open("x") as f:
        print(json.dumps(result, sort_keys=True, indent=2), file=f)
