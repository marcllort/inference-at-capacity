# Repeat the engine controls

For analysis on a laptop, use [the offline checks](../README.md#reproduce). The following capture path needs a Linux NVIDIA host and an authorized local copy of the exact control. Raw traces and server logs can contain system details. Keep them outside version control.

## Identify the weights first

The local file called `VibeThinker-3B-Q8_0.gguf` is 3,285,475,520 bytes. Its architecture is Qwen2. I could verify the original [metadata revision](https://huggingface.co/WeiboAI/VibeThinker-3B/tree/51e5928c3cc79ad954fc7a66cc17aa91be7581d7) and the [local file digest](../scripts/verify_artifact.py). I could not verify a public download with this exact Q8_0 digest. A different conversion is a new replication. Record its identity, check the architecture, tensor mapping and tokenizer, and keep it separate from these results. Never bypass a failed verification.

### Different packaging

A conversion can have different file bytes because of metadata such as its display name. [The payload verifier](../scripts/payload.py) hashes the serialized quantized tensors with names, types and shapes and independently checks the tokenizer, architecture, Qwen2 fields, quantization version and file type. It ignores container offsets and descriptive fields. The [reference](../compatibility/control-payload.json) is derived only from the verified original file. Matching these fields is stronger than seeing the same filename. It still cannot guarantee identical server behavior or provenance.

For a trusted candidate in different packaging, install the vLLM dependencies below, then run `python scripts/payload.py "$WEIGHTS"`. If and only if that check succeeds, the converter accepts `--matching-payload` instead of exact container identity. Record the new input SHA-256 and compare the canonical tensor digest separately. Never report a container hash match for this alternative path. Keep the behavioral and prompt-ID checks in either case.

### Environments

The two Python stacks were separate Python 3.12 environments. The package lists record installed versions on Linux x86-64. They do not pin wheel contents. Use a compatible driver and CUDA toolkit. The measurements used the [same machine and power cap as Qwen4](models.md). Build the environments outside any system Python. One possible setup with uv is below.

```bash
export WEIGHTS=/path/to/VibeThinker-3B-Q8_0.gguf
export TOKENIZER="$PWD/tokenizer"
export LLAMA=/path/to/llama-server
python3 scripts/verify_artifact.py control "$WEIGHTS" --binary "$LLAMA"
python3 scripts/metadata.py  # Downloads only the hash-checked vocabulary and config files

uv venv --python 3.12 .venv-vllm
uv pip sync --python .venv-vllm/bin/python environments/vllm.txt
uv venv --python 3.12 .venv-sglang
uv pip sync --python .venv-sglang/bin/python environments/sglang.txt
.venv-vllm/bin/python scripts/tied_head.py
.venv-vllm/bin/python scripts/tied_head.py --apply
```

The [local patch](../scripts/tied_head.py) checks the source digest, version and virtual environment before atomically replacing one Python file in the vLLM GGUF plugin. It represents the missing bias of this tied, bias-free output head as a registered `None` parameter. It aborts on a real bias. See [the recorded error and both hashes](../compatibility/tied-head.json). Restore with `--undo` after the experiment. No model file is modified. Review this workaround before using it anywhere else.

A separate [vLLM startup attempt](../compatibility/vllm-startup.json) failed when the default 92% memory target exceeded CUDA free memory. The successful launches use 80%, with 1 GiB explicitly reserved for KV. That percentage participates in startup validation. Multiplying it by board capacity does not predict actual buffer allocation for these runs.

## Run one server at a time

All clients use `127.0.0.1:18641`. Activate the vLLM environment for the client and the appropriate environment for the server. Use dedicated terminals with the same exported paths. Stop each server after its client finishes. Avoid sharing the board with any other inference process.

| Server in terminal A | Client choice | Behavior check |
| --- | --- | --- |
| `ALIAS=control bash scripts/llama.sh` | `llama` | Full pair on llama |
| `APC=off bash scripts/vllm.sh` | `vllm-off` | Full pair on vllm |
| `APC=on bash scripts/vllm.sh` | `vllm-on` | Chat only on vllm |
| `bash scripts/sglang.sh` | `sglang` | Chat only on sglang |

For SGLang, put a symlink to the GGUF alongside a copy of the verified metadata files in a clean local directory. Set `WEIGHTS` to that symlink. Keep `TOKENIZER` pointed at the metadata directory. Confirm all model and tokenizer files are local before serving. The measured servers disable network-based model retrieval.

Example for vLLM with prefix caching disabled, from terminal B, after `/health` responds successfully.

```bash
source .venv-vllm/bin/activate
python bench.py --engine vllm --alias control --control-template --minimum-mib 2500 \
  --warm 2 --count 4 --blocks 1 --levels 1 4 --output 32 --out scratch/smoke-vllm-off
python scripts/chat_check.py --engine vllm --out scratch/checks/format-vllm-off.jsonl
python scripts/chat_check.py --verify scratch/checks/format-*.jsonl
bash scripts/run-control.sh vllm-off scratch/replay
```

Use the engine name (`llama`, `vllm`, `sglang`) for the check and the table's client choice for the [timed suite](../scripts/run-control.sh). Repeat the smoke request with the corresponding engine and a fresh destination before checking each of the four launches. This small smoke case can warm part of the prefix cache. Use unique check file names and add `--chat-only` for the two indicated launches. File creation is exclusive. A failed gate needs investigation before measurement.

## Change the execution path within vLLM

Reconstruct the Q8_0 values as half precision in a fresh directory. Allow at least 7 GB free. The [converter](../scripts/materialize.py) only accepts the pinned artifact and config, checks shapes and finite values and round-trips every tensor through safetensors. It neither recovers the original high-precision checkpoint nor isolates pure quantization error.

```bash
source .venv-vllm/bin/activate
mkdir -p scratch
python scripts/materialize.py "$WEIGHTS" "$TOKENIZER" scratch/fp16 --manifest scratch/reconstruction.json
cmp scratch/reconstruction.json compatibility/reconstruction.json
export WEIGHTS="$PWD/scratch/fp16" FORMAT=fp16 APC=off
EXECUTION=eager bash scripts/vllm.sh
```

Repeat with `EXECUTION=no-graph` and `EXECUTION=graph`. In terminal B set `mode` to the corresponding label for each process. The two graph experiment arms explicitly set compilation mode to zero, with the same capture sizes and different CUDA graph modes. The separate `eager` launch uses `--enforce-eager` for the format comparison.

```bash
mode=eager
python scripts/chat_check.py --engine vllm --chat-only --out "scratch/checks/format-vllm-$mode.jsonl"
python scripts/chat_check.py --verify scratch/checks/format-*.jsonl
python bench.py --engine vllm --alias control --control-template --minimum-mib 2500 \
  --count 32 --warm 8 --blocks 3 --out "scratch/replay/float-$mode" \
  --levels 1 4 8 --input 192 --output 96
```

## Cross-check the reconstructed tensors in SGLang

In terminal A switch to the SGLang environment, retaining the pinned metadata path. Its FP16 launch uses the same safetensors directory, disables radix reuse and both graph modes, and uses Triton attention. It has a 16,384-token pool. This is a comparison of launchable serving configurations. The backend and allocation policies are specific to each engine.

```bash
source .venv-sglang/bin/activate
FORMAT=fp16 WEIGHTS="$PWD/scratch/fp16" bash scripts/sglang.sh
```

In terminal B, keep the same Python environment as the other clients.

```bash
python bench.py --engine sglang --alias control --control-template --minimum-mib 2500 \
  --warm 2 --count 4 --blocks 1 --levels 1 4 --output 32 --out scratch/smoke-fp16
python scripts/chat_check.py --engine sglang --chat-only --out scratch/checks/format-sglang-fp16.jsonl
python scripts/chat_check.py --verify scratch/checks/format-*.jsonl
python bench.py --engine sglang --alias control --control-template --minimum-mib 2500 \
  --count 32 --warm 8 --blocks 3 --out scratch/replay/float-sglang \
  --levels 1 4 8 --input 192 --output 96
```

Stop that server. To enable SGLang decode replay for the matched comparison, run `EXECUTION=graph FORMAT=fp16 WEIGHTS="$PWD/scratch/fp16" bash scripts/sglang.sh`. Keep the same tokenizer. Repeat the smoke, chat check and full timing commands above, changing the three destinations to `scratch/smoke-fp16-graph`, `scratch/checks/format-sglang-graph.jsonl` and `scratch/replay/float-sg-graph`. Configure decode capture sizes 1, 2, 4 and 8. The launcher leaves prefill graphs off. Run `python scripts/sg_graphs.py "$LOG" --out scratch/decode-variant.json` on each dedicated log to count sampled decoder status lines. These are diagnostic reports, not a census of all forward passes.

To audit backend selection from a single vLLM startup log, run `python scripts/backend.py "$LOG" --out scratch/backend-variant.json` with a fresh destination. The extractor rejects unexpected module types. Keep full logs private.

After the launches, run the checks below. See [scheduler experiments](scheduling.md) and [profiling](profiling.md) for additional runs kept separate from these timing windows.

```bash
python analyze.py --root scratch/replay --dest scratch/summary
python controls.py --root scratch/replay --checks scratch/checks --dest scratch/summary
```
