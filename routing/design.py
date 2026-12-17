"""Frozen before collection. This is a joint behavior and service test."""

import hashlib
import random
from pathlib import Path

from bench import CONTROL_FOOTER, CONTROL_HEADER
from scripts.control_check import TEMPLATE

ENGINES = ("vllm", "sglang")
ORDER = (ENGINES, ENGINES[::-1], ENGINES[::-1], ENGINES)
N = 48
WARM = 8
SEED = 37181
DEADLINE_S = 6
NOMINAL_S = 24
TARGET = 0.95
LIMIT = 512
SOURCES = (
    "bench.py",
    "scripts/control_check.py",
    "scripts/chat_check.py",
    "scripts/vllm.sh",
    "scripts/sglang.sh",
    "routing/design.py",
    "routing/capture.py",
)


def hashes():
    return {f: hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in SOURCES}


def cases(block):
    """Balanced classes in each phase, one arrival in each jittered subinterval."""
    if block not in range(len(ORDER)):
        raise ValueError("unknown block")
    rows = []
    rng = random.Random(SEED + block)
    for name, start, rate in [
        ("warmup", 0, 1),
        ("before", 0, 1),
        ("burst", 8, 4),
        ("after", 16, 1),
    ]:
        queues = ["Atlas", "Birch", "Cedar", "Delta"] * (rate * 2)
        rng.shuffle(queues)
        for k, queue in enumerate(queues):
            i = len(rows) - WARM
            # Keep ticket IDs separate from the prompt-format check and release test.
            code = f"S-{2000 + 100 * block + i}"
            prompt = (
                CONTROL_HEADER
                + TEMPLATE.format(queue=queue, code=code)
                + CONTROL_FOOTER
            )
            due = (
                round(start + (k + rng.uniform(0.05, 0.95)) / rate, 6)
                if name != "warmup"
                else 0
            )
            rows.append(
                dict(
                    i=i,
                    phase=name,
                    scheduled_s=due,
                    expected=queue[0],
                    ticket=code,
                    prompt=prompt,
                )
            )
    return rows


def check_order(order, block, engine):
    if ORDER[block][order] != engine:
        raise ValueError("frozen launch order changed")
