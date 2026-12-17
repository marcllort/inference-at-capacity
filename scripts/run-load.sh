#!/usr/bin/env bash
# Start scripts/llama.sh in a separate terminal first.
set -euo pipefail
python bench.py --engine llama --out results/qwen4-concurrency
python bench.py --engine llama --out results/qwen4-rate --mode rate --levels 1.5 2.5 3 4
