#!/usr/bin/env bash
# Start scripts/llama.sh in a separate terminal first.
set -euo pipefail
dest=${1:-scratch}
python bench.py --engine llama --out "$dest/qwen4-concurrency"
python bench.py --engine llama --out "$dest/qwen4-rate" --mode rate --levels 1.5 2.5 3 4
