#!/usr/bin/env bash
set -euo pipefail
: "${LLAMA:?set LLAMA to the llama-server binary}" "${WEIGHTS:?set WEIGHTS to a local GGUF}"
"$LLAMA" --list-devices 2>&1 | grep -q 'CUDA0:' || { echo 'CUDA0 unavailable' >&2; exit 1; }
case "${KV_LAYOUT:-separate}" in
  separate) layout=() ;;
  unified) layout=(--kv-unified --kv-unified-per-slot 2048) ;;
  *) exit 2 ;;
esac
exec "$LLAMA" -lv 4 -m "$WEIGHTS" --alias "${ALIAS:-qwen4}" --host 127.0.0.1 --port 18641 \
  -ngl 99 -c 16384 -np 8 -b 1024 -ub 256 -fa on --metrics --no-cache-prompt \
  --no-context-shift --cache-ram 0 -t 8 --reasoning off --fit off "${layout[@]}"
