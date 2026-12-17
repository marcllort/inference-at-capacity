#!/usr/bin/env bash
set -euo pipefail
: "${WEIGHTS:?set WEIGHTS to the control artifact}" "${TOKENIZER:?set TOKENIZER to local config and vocabulary files}"
case "${APC:-off}" in
  off) cache=--no-enable-prefix-caching ;;
  on)  cache=--enable-prefix-caching ;;
  *) exit 2 ;;
esac
case "${FORMAT:-gguf}" in
  gguf) loader=(--quantization gguf --load-format gguf --hf-config-path "$TOKENIZER") ;;
  fp16) loader=(--load-format safetensors) ;;
  *) exit 2 ;;
esac
case "${EXECUTION:-eager}" in
  eager) mode=(--enforce-eager) ;;
  no-graph) mode=(--compilation-config '{"mode":0,"cudagraph_mode":"NONE","cudagraph_capture_sizes":[1,2,4,8]}') ;;
  graph) mode=(--compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8]}') ;;
  *) exit 2 ;;
esac
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export VLLM_HOST_IP=127.0.0.1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
[[ "${KV_BYTES:-1073741824}" =~ ^(268435456|1073741824)$ ]] || exit 2
scheduler=()
if [[ -n "${MIXED_BUDGET:-}" ]];then
  [[ "$MIXED_BUDGET" == 2048 || "$MIXED_BUDGET" == 256 ]] || exit 2
  scheduler=(--enable-chunked-prefill)
fi
profile=()
if [[ -n "${TRACE_ROOT:-}" ]]; then
  # Never use the profiler when measuring latency or throughput.
  dir=$(realpath "$TRACE_ROOT")
  spec=$(python -c 'import json,sys; print(json.dumps(dict(profiler="torch",torch_profiler_dir=sys.argv[1],torch_profiler_with_stack=False,torch_profiler_dump_cuda_time_total=False,ignore_frontend=True)))' "$dir")
  profile=(--profiler-config "$spec")
fi
exec vllm serve "$WEIGHTS" --tokenizer "$TOKENIZER" "${loader[@]}" \
  --served-model-name control --host 127.0.0.1 --port 18641 \
  --dtype half --generation-config vllm \
  --max-model-len 2048 --max-num-seqs 8 --max-num-batched-tokens "${MIXED_BUDGET:-2048}" "${scheduler[@]}" \
  --gpu-memory-utilization 0.80 --kv-cache-memory-bytes "${KV_BYTES:-1073741824}" "${mode[@]}" --enable-prompt-tokens-details "$cache" "${profile[@]}"
