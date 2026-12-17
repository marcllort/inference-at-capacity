"""One token pool for eight generations. All sizes use binary MiB."""

ORDER = ((1024, 256), (256, 1024), (1024, 256))
N = 8
INPUT = 768
OUTPUT = 384
WAVES = 4
PAUSE_MS = 250
BYTES = 2 * 36 * 2 * 128 * 2
SOURCES = (
    "bench.py",
    "scripts/vllm.sh",
    "interference/capture.py",
    "pressure/design.py",
    "pressure/capture.py",
)
