"""Fixed workload, paired order and service objectives. Shared by capture and audit."""

import random

ORDER = ((2048, 256), (256, 2048), (2048, 256))
N_CHATS = 2
N_DOCS = 4
PROFILES = {"chat": (192, 128, 0), "document": (1536, 32, 250)}
PAUSE_MS = 75
DOC_MS = 1500
FIRST_MS = 250
MIXED = 12
ISOLATED = 4
SOURCES = [
    "interference/design.py",
    "interference/capture.py",
    "bench.py",
    "scripts/vllm.sh",
]


def order(block):
    plan = [True] * MIXED + [False] * ISOLATED
    random.Random(317 + block).shuffle(plan)
    return plan
