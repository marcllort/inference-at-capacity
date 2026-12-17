#!/usr/bin/env bash
# Use dedicated vLLM and SGLang Python environments. Run from the repository root.
set -euo pipefail
umask 077
: "${VLLM_BIN:?set to vLLM venv bin}" "${SGLANG_BIN:?set to SGLang venv bin}"
: "${WEIGHTS:?set to reconstructed weights}" "${TOKENIZER:?set to the pinned tokenizer directory}"
export FORMAT=fp16 EXECUTION=graph APC=off
unset MIXED_BUDGET KV_BYTES TRACE_ROOT
root=${1:-scratch/routing}
mkdir -p "$root"
active=
finish() {
  if [[ -n "$active" ]]; then
    kill -TERM "$active" 2>/dev/null || true
    wait "$active" || true
    active=
  fi
}
trap finish EXIT
trap 'exit 130' INT TERM
for pair in 0-vllm 0-sglang 1-sglang 1-vllm 2-sglang 2-vllm 3-vllm 3-sglang; do
  block=${pair%-*}
  engine=${pair#*-}
  bin=$VLLM_BIN
  if [[ "$engine" == sglang ]]; then bin=$SGLANG_BIN; fi
  log="$root/b$pair.log"
  [[ ! -e "$log" && ! -e "$root/captures/b$pair" ]] || { echo "Use a fresh destination" >&2; exit 1; }
  if curl --silent --max-time 2 http://127.0.0.1:18641/health >/dev/null; then
    echo "Port 18641 is already in use" >&2; exit 1
  fi
  PATH="$bin:$PATH" bash "scripts/$engine.sh" >"$log" 2>&1 &
  active=$!
  for _ in {1..240}; do
    kill -0 "$active"
    if curl -sf --max-time 2 http://127.0.0.1:18641/health >/dev/null; then break; fi
    sleep 2
  done
  curl -sf --max-time 2 http://127.0.0.1:18641/health >/dev/null
  python routing/capture.py --root "$root/captures" --engine "$engine" --block "$block" --pid "$active"
  finish
done
python routing/report.py --root "$root/captures" --dest "$root"

