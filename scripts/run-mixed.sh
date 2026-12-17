#!/usr/bin/env bash
# Run only in a dedicated vLLM environment with no other workload on GPU 0.
set -euo pipefail
export FORMAT=fp16 EXECUTION=eager APC=off
: "${WEIGHTS:?set to reconstructed weights}" "${TOKENIZER:?set to pinned metadata}"
unset TRACE_ROOT
root=${1:-scratch/mixed}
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
for pair in 0-2048 0-256 1-256 1-2048 2-2048 2-256;do
  block=${pair%-*}
  budget=${pair#*-}
  [[ ! -e "$root/captures/b$pair" ]] || { echo "Use a fresh destination" >&2; exit 1; }
  if curl --silent --max-time 2 http://127.0.0.1:18641/health >/dev/null;then
    echo "Port 18641 is already in use" >&2; exit 1
  fi
  MIXED_BUDGET="$budget" bash scripts/vllm.sh &
  active=$!
  for _ in {1..240}; do
    kill -0 "$active"
    if curl -sf --max-time 2 http://127.0.0.1:18641/health >/dev/null; then break; fi
    sleep 2
  done
  curl -sf --max-time 2 http://127.0.0.1:18641/health >/dev/null
  if [[ "$block" == 0 ]];then
    python scripts/chat_check.py --engine vllm --chat-only --out "$root/format-$budget.jsonl"
    python scripts/chat_check.py --verify "$root"/format-*.jsonl
  fi
  python interference/capture.py --block "$block" --budget "$budget" --pid "$active" --dest "$root/captures"
  finish
done
python interference/report.py --root "$root/captures" --dest "$root"
