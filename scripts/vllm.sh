#!/usr/bin/env bash
set -euo pipefail
: "${WEIGHTS:?set WEIGHTS to the Q8_0 control GGUF}" "${TOKENIZER:?set TOKENIZER to local config and vocabulary files}"
case "${APC:-off}" in
  off) cache=--no-enable-prefix-caching ;;
  on)  cache=--enable-prefix-caching ;;
  *) exit 2 ;;
esac
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export VLLM_HOST_IP=127.0.0.1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
profile=()
if [[ -n "${TRACE_ROOT:-}" ]]; then
  # Never use the profiler when measuring latency or throughput.
  dir=$(realpath "$TRACE_ROOT")
  spec=$(python -c 'import json,sys; print(json.dumps(dict(profiler="torch",torch_profiler_dir=sys.argv[1],torch_profiler_with_stack=False,torch_profiler_dump_cuda_time_total=False,ignore_frontend=True)))' "$dir")
  profile=(--profiler-config "$spec")
fi
exec vllm serve "$WEIGHTS" --tokenizer "$TOKENIZER" --hf-config-path "$TOKENIZER" \
  --served-model-name control --host 127.0.0.1 --port 18641 \
  --quantization gguf --load-format gguf --dtype half --generation-config vllm \
  --max-model-len 2048 --max-num-seqs 8 --max-num-batched-tokens 2048 \
  --gpu-memory-utilization 0.80 --kv-cache-memory-bytes 1073741824 --enforce-eager --enable-prompt-tokens-details "$cache" "${profile[@]}"
