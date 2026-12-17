#!/usr/bin/env bash
# Run only after chat_check.py has passed on this specific engine.
set -euo pipefail
engine=${1:?choose llama, vllm-off, vllm-on or sglang}
root=${2:-scratch}
case "$engine" in
  llama|sglang) client=$engine ;;
  vllm-off|vllm-on) client=vllm ;;
  *) exit 2 ;;
esac
cmd=(python bench.py --engine "$client" --alias control --control-template --minimum-mib 2500 --count 32 --warm 8 --blocks 3)
if [[ $engine != vllm-on ]];then
  "${cmd[@]}" --out "$root/engine-$client" --levels 1 4 8 --input 192 --output 96
fi
if [[ $client == vllm ]];then
  for reuse in cache low;do
    args=()
    if [[ $reuse == cache ]];then args=(--shared); fi
    "${cmd[@]}" --out "$root/$reuse-${engine#vllm-}" --levels 1 4 --input 1024 --output 32 --unique-trials "${args[@]}"
  done
fi
