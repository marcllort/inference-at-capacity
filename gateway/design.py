"""One control and one intervention per block. Balanced temporal order."""

ORDER = (
    ("drain", "cancel"),
    ("cancel", "drain"),
    ("cancel", "drain"),
    ("drain", "cancel"),
    ("cancel", "drain"),
    ("drain", "cancel"),
    ("drain", "cancel"),
    ("cancel", "drain"),
)
FILES = [
    "gateway/main.go",
    "gateway/go.mod",
    "gateway/design.py",
    "gateway/capture.py",
    "bench.py",
    "scripts/vllm.sh",
]
LEAVERS = 3
FOLLOWERS = 4
INPUT = 192
LONG = 384
SHORT = 64
STOP = 16
DELAY = 0.60
BUDGET_MS = 750
