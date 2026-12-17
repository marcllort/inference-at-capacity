#!/usr/bin/env bash
set -euo pipefail
: "${WEIGHTS:?set WEIGHTS to the Q8_0 control GGUF}" "${TOKENIZER:?set TOKENIZER to local config and vocabulary files}"
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1
export OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
exec python -m sglang.launch_server --model-path "$WEIGHTS" --tokenizer-path "$TOKENIZER" \
  --served-model-name control --host 127.0.0.1 --port 18641 \
  --load-format gguf --quantization gguf --dtype float16 \
  --context-length 2048 --max-running-requests 8 --max-total-tokens 16384 \
  --disable-radix-cache --disable-cuda-graph --attention-backend triton --enable-metrics
