#!/usr/bin/env bash
set -euo pipefail
: "${WEIGHTS:?set WEIGHTS to the control artifact}" "${TOKENIZER:?set TOKENIZER to local config and vocabulary files}"
case "${FORMAT:-gguf}" in
  gguf) loader=(--load-format gguf --quantization gguf) ;;
  fp16) loader=(--load-format safetensors) ;;
  *) exit 2 ;;
esac
case "${EXECUTION:-eager}" in
  eager) decode=(--disable-decode-cuda-graph) ;;
  graph)
    [[ "${FORMAT:-gguf}" == fp16 ]] || exit 2
    decode=(--cuda-graph-bs-decode 1 2 4 8)
    ;;
  *) exit 2 ;;
esac
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1
export OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
exec python -m sglang.launch_server --model-path "$WEIGHTS" --tokenizer-path "$TOKENIZER" \
  --served-model-name control --host 127.0.0.1 --port 18641 \
  "${loader[@]}" --dtype float16 \
  --context-length 2048 --max-running-requests 8 --max-total-tokens 16384 \
  --disable-radix-cache "${decode[@]}" --disable-prefill-cuda-graph --attention-backend triton --enable-metrics
