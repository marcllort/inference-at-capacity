"""Reconstruct the same Q8_0 control weights into a local FP16 serving artifact.

Specific to the checked Qwen2 checkpoint. There is no model download here.
All reconstructed parameters are rounded to FP16, including biases and norms.
The input GGUF remains untouched. Never commit the output model.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_artifact import EXPECTED, verify
from metadata import FILES, REVISION


def mapping():
    # Qwen2 GGUF uses the regular Qwen2 Q/K order. Weight data are already
    # row-major in GGUFReader. Keep the token embedding tied at inference.
    result = {
        "token_embd.weight": ("model.embed_tokens.weight", (151936, 2048)),
        "output_norm.weight": ("model.norm.weight", (2048,)),
    }
    for layer in range(36):
        for short, full, shape in [
            ("attn_norm", "input_layernorm", (2048,)),
            ("ffn_norm", "post_attention_layernorm", (2048,)),
            ("attn_q", "self_attn.q_proj", (2048, 2048)),
            ("attn_k", "self_attn.k_proj", (256, 2048)),
            ("attn_v", "self_attn.v_proj", (256, 2048)),
            ("attn_output", "self_attn.o_proj", (2048, 2048)),
            ("ffn_gate", "mlp.gate_proj", (11008, 2048)),
            ("ffn_up", "mlp.up_proj", (11008, 2048)),
            ("ffn_down", "mlp.down_proj", (2048, 11008)),
        ]:
            prefix = f"blk.{layer}.{short}"
            target = f"model.layers.{layer}.{full}"
            result[prefix + ".weight"] = (target + ".weight", shape)
            if short in ("attn_q", "attn_k", "attn_v"):
                result[prefix + ".bias"] = (target + ".bias", (shape[0],))
    return result


def reconstruct(tensor, shape):
    import numpy as np
    import gguf

    target = np.empty(shape, dtype=np.float16)
    if tuple(reversed(tensor.shape)) != shape:
        raise ValueError(f"shape mismatch {tensor.name}")
    if tensor.tensor_type == gguf.GGMLQuantizationType.F32:
        target[:] = tensor.data
    elif tensor.tensor_type == gguf.GGMLQuantizationType.Q8_0:
        for i in range(0, len(target), 2048):
            target[i : i + 2048] = gguf.quants.dequantize(
                tensor.data[i : i + 2048], tensor.tensor_type
            )
    else:
        raise ValueError("unexpected tensor type")
    for start in range(0, len(target), 2048):
        if not np.isfinite(target[start : start + 2048]).all():
            raise ValueError("nonfinite reconstructed parameter")
    return target


def build(gguf_path, tokenizer, out, manifest, check_payload=False):
    import gguf
    from safetensors.numpy import save_file
    from safetensors import safe_open

    if check_payload:
        from payload import verify_payload

        source_sha256 = verify_payload(gguf_path)
    else:
        verify(gguf_path, EXPECTED["control"][1])
        source_sha256 = EXPECTED["control"][1][1]
    out.mkdir(exist_ok=False, parents=True)
    for name, digest in FILES.items():
        src = tokenizer / name
        if hashlib.sha256(src.read_bytes()).hexdigest() != digest:
            raise ValueError(f"metadata mismatch {name}")
        shutil.copyfile(src, out / name)
    reader = gguf.GGUFReader(gguf_path)
    if reader.fields["general.architecture"].contents() != "qwen2":
        raise ValueError("not a supported artifact")
    names = mapping()
    if Counter(t.name for t in reader.tensors) != Counter(names.keys()):
        raise ValueError("missing, duplicated or unknown tensors")
    index = {}
    hashes = {}
    tensors = {}
    count = 0
    size = 0
    family = Counter()

    def flush():
        nonlocal count
        if not tensors:
            return
        count += 1
        shard = f"weights-{count:04d}.safetensors"
        save_file(tensors, str(out / shard), metadata={"format": "pt"})
        for key in tensors:
            index[key] = shard
        with safe_open(out / shard, framework="numpy") as f:
            for k, v in tensors.items():
                if hashlib.sha256(f.get_tensor(k)).hexdigest() != hashes[k]:
                    raise ValueError("round-trip tensor mismatch")
        tensors.clear()

    for t in reader.tensors:
        key, shape = names[t.name]
        matrix = reconstruct(t, shape)
        family[t.tensor_type.name] += 1
        hashes[key] = hashlib.sha256(matrix).hexdigest()
        size += matrix.nbytes
        tensors[key] = matrix
        if sum(v.nbytes for v in tensors.values()) >= 384 * 2**20:
            flush()
    flush()
    payload = dict(metadata={"total_size": size}, weight_map=index)
    (out / "model.safetensors.index.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n"
    )
    digest = hashlib.sha256(
        json.dumps(hashes, separators=(",", ":"), sort_keys=True).encode()
    ).hexdigest()
    info = dict(
        source_sha256=source_sha256,
        metadata_revision=REVISION,
        input_types=dict(family),
        reconstructed_type="FP16",
        parameters=size // 2,
        source_tensors=len(names),
        round_trip_verified=len(index),
        tensor_bytes=size,
        canonical_tensor_digest=digest,
    )
    with manifest.open("x") as f:
        print(json.dumps(info, indent=2), file=f)
    print(
        "verified",
        len(index),
        "parameters and buffers,",
        size,
        "bytes",
        digest,
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("file", type=Path)
    p.add_argument("tokenizer", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument(
        "--matching-payload",
        action="store_true",
        help="require matching raw tensors, tokenizer and model fields if the container differs",
    )
    a = p.parse_args()
    build(a.file, a.tokenizer, a.out, a.manifest, a.matching_payload)
