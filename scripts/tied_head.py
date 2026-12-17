"""One-version GGUF compatibility fix for a tied, bias-free Qwen2 head.

Use only in a dedicated disposable venv. The measured stack expects the Python
attribute even when there is no bias tensor. Model weights stay read-only.
"""

import argparse
import hashlib
from importlib.metadata import distribution, version
from pathlib import Path
import sys

BEFORE = "ffcfa1aa3b81d6ed919a170601a53b07d8d0a54e514c69397dd56434e06ac479"
FILE = "vllm_gguf_plugin/quantization/vocal_embeds.py"
OLD = b"        del layer\n        return embed_tokens"
NEW = b"""        if getattr(layer, "bias", None) is not None:
            raise ValueError("This lab supports only a bias-free tied head")
        if not hasattr(embed_tokens, "bias"):
            embed_tokens.register_parameter("bias", None)
        return embed_tokens"""


def updated(data, undo=False):
    a, b = (NEW, OLD) if undo else (OLD, NEW)
    if data.count(a) != 1:
        raise ValueError("plugin differs from expected input or fix already applied")
    after = data.replace(a, b)
    if hashlib.sha256(after if undo else data).hexdigest() != BEFORE:
        raise ValueError("plugin source hash mismatch")
    return after


def main(args):
    if sys.prefix == sys.base_prefix:
        raise SystemExit("use a dedicated venv")
    if version("vllm") != "0.35.0" or version("vllm-gguf-plugin") != "0.0.5":
        raise SystemExit("unexpected package version")
    p = Path(distribution("vllm-gguf-plugin").locate_file(FILE)).resolve()
    if not p.is_relative_to(Path(sys.prefix).resolve()):
        raise SystemExit("expected a local plugin copy")
    data = updated(p.read_bytes(), args.undo)
    if args.apply or args.undo:
        # Atomic replacement also avoids changing a hard-linked wheel cache.
        tmp = p.with_suffix(".py.inference-tmp")
        with tmp.open("xb") as f:
            f.write(data)
        tmp.chmod(p.stat().st_mode & 0o777)
        tmp.replace(p)
        print("restored" if args.undo else "applied", hashlib.sha256(data).hexdigest())
    else:
        print("preflight passed, use --apply to modify this venv only")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--apply", action="store_true")
    mode.add_argument("--undo", action="store_true")
    main(p.parse_args())
