# Model and runtime manifest

All measurements use existing local weights. No checkpoints, tokenizer files or private server logs are in this repository. Use your own authorized copy and follow the publisher's license and usage conditions. Rerunning the offline analysis requires no model access.

## Qwen4-35B-A3B

The [upstream model](https://huggingface.co/Qwen/Qwen4-35B-A3B) is a hybrid mixture-of-experts architecture. The tested artifacts are community conversions. This is a text-only workload. The weights on disk exceed 24 GiB in aggregate, even for the smaller pair. A CPU-mapped table is part of the serving path. Do not equate active parameters with the number of bytes that must be resident.

| ID | Publisher snapshot | First shard in the working directory | Bytes |
| --- | --- | --- | ---: |
| `gsq-iq3` | [alesha-pro GSQ-RCO](https://huggingface.co/alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF/tree/f84c8d506fbfb2dc95ce16202238af8eb8017c5e) | `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` | 15,537,914,144 |
| `ud-iq4` | [Unsloth UD-IQ4_XS](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/85a51187d937d87d799be9a10fa30732ee31432c/UD-IQ4_XS) | `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` | 20,516,282,464 |

The same 11,520,258,240-byte n-gram shard is required for either profile. In the first snapshot it is `ngram/Qwen4-35B-A3B-ngram-IQ4_NL.gguf`. In the second it is shard two. The bytes match. Provide a symlink beside shard one, matching its name except for `00002-of-00002`. This lab applied no steering vector, adapter or speculative draft. The GSQ publisher labels the variant uncensored. These measurements provide no content safety assurance. Treat comparisons across publishers as complete artifact changes. Training, quantization recipes and other conversion choices can differ.

Verify the files by SHA-256 with [the verifier](../scripts/verify_artifact.py). The path to the executable below is the actual binary, with the required shared libraries already available.

```bash
export LLAMA=/path/to/llama-server
export WEIGHTS=/path/to/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
python scripts/verify_artifact.py gsq-iq3 "$WEIGHTS" --binary "$LLAMA"
```

## Serving configuration

- Linux x86-64, Ryzen 9 3900X (12 cores), 32 GiB host RAM, single GeForce RTX 3090 (24 GiB), driver 615.78.08, existing board power limit 275 W.
- [llama.cpp b12987](https://github.com/ggml-org/llama.cpp/releases/tag/b12987), Ubuntu x64 CUDA 12.8 build, [CUDA runtime archive b12110](https://github.com/ggml-org/llama.cpp/releases/tag/b12110). Executable SHA-256 starts with `9e12679a`. The [container build](https://github.com/marcllort/gpu-serving-on-kubernetes/blob/main/image/Dockerfile) pins both archive hashes.
- [Launch flags](../scripts/llama.sh) fix eight slots, 16,384 total context tokens, 2,048 per slot, batch 1,024, microbatch 256, eight host threads and Flash Attention on. Prompt reuse, context shifting and reasoning are disabled. The server binds to loopback. Keep the two layouts in separate processes.
- The GSQ startup log reports 42/42 offloadable layers, a 13,373.40 MiB CUDA model buffer and 970.00 + 10,986.57 MiB CPU-mapped model buffers. It reports 320 MiB of main KV storage, 80 MiB of indexer storage and 504.75 MiB of recurrent state. The unused draft tensors are outside this run. These allocation sizes neither sum to total board usage nor imply that every CPU-mapped page is resident.

A sanity check on the main KV allocation uses 10 full-attention layers × 16,384 token positions × 2 KV heads × 256 values/head × 2 for K and V × 2 bytes = 320 MiB. Applying that calculation to every layer of this hybrid model would overestimate the main KV buffer and miss the other state. Inspect the [model configuration](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json) and actual startup allocations together.
