#!/usr/bin/env bash
# Run only in a dedicated vLLM environment with no other workload on GPU 0.
set -euo pipefail
export FORMAT=fp16 EXECUTION=eager APC=off
: "${WEIGHTS:?set to reconstructed weights}" "${TOKENIZER:?set to pinned metadata}"
unset TRACE_ROOT KV_BYTES MIXED_BUDGET
case "${2:-scheduler}" in
  scheduler) plan=(0-2048 0-256 1-256 1-2048 2-2048 2-256); experiment=interference ;;
  pool) plan=(0-1024 0-256 1-256 1-1024 2-1024 2-256); experiment=pressure ;;
  *) exit 2 ;;
esac
root=${1:-scratch/$experiment}
umask 077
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
for pair in "${plan[@]}";do
  block=${pair%-*}
  budget=${pair#*-}
  [[ ! -e "$root/captures/b$pair" ]] || { echo "Use a fresh destination" >&2; exit 1; }
  if curl --silent --max-time 2 http://127.0.0.1:18641/health >/dev/null;then
    echo "Port 18641 is already in use" >&2; exit 1
  fi
  if [[ "$experiment" == pressure ]];then
    log="$root/b$pair.log"
    test ! -e "$log"
    KV_BYTES=$((budget * 1024 * 1024)) MIXED_BUDGET=2048 bash scripts/vllm.sh >"$log" 2>&1 &
  else
    MIXED_BUDGET="$budget" bash scripts/vllm.sh &
  fi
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
  if [[ "$experiment" == pressure ]];then
    python pressure/capture.py --block "$block" --mib "$budget" --log "$log" --pid "$active" --dest "$root/captures"
  else
    python interference/capture.py --block "$block" --budget "$budget" --pid "$active" --dest "$root/captures"
  fi
  finish
done
python "$experiment/report.py" --root "$root/captures" --dest "$root"
