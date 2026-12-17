"""Check control tensors and inference metadata independent of GGUF packaging.

For local files only. A matching payload does not imply matching file bytes,
a trusted publisher, legal permission to distribute or identical engine behavior.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_artifact import EXPECTED, verify

REFERENCE = Path(__file__).resolve().parents[1] / "compatibility/control-payload.json"


def object_hash(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def field_hash(parts):
    # ReaderField.parts are the serialized pieces of one GGUF field including
    # its name, type, lengths and data. Skip offsets outside that field.
    h = hashlib.sha256()
    for part in parts:
        if part.size:
            h.update(memoryview(part).cast("B"))
    return h.hexdigest()


def fingerprint(reader):
    fields = {
        name: field_hash(field.parts)
        for name, field in reader.fields.items()
        if name.startswith(("qwen2.", "tokenizer."))
        or name
        in {"general.architecture", "general.quantization_version", "general.file_type"}
    }
    tensors = {}
    for t in reader.tensors:
        if t.name in tensors:
            raise ValueError("duplicate tensor name")
        tensors[t.name] = [
            t.tensor_type.name,
            [int(i) for i in t.shape],
            hashlib.sha256(memoryview(t.data).cast("B")).hexdigest(),
        ]
    if not fields or not tensors:
        raise ValueError("missing inference payload")
    return dict(
        control_sha256=EXPECTED["control"][1][1],
        tensor_count=len(tensors),
        tensor_manifest_sha256=object_hash(tensors),
        metadata_fields=len(fields),
        metadata_manifest_sha256=object_hash(fields),
        field_groups={
            "vocabulary_sha256": object_hash(
                {k: v for k, v in fields.items() if k.startswith("tokenizer.")}
            ),
            "model_sha256": object_hash(
                {k: v for k, v in fields.items() if not k.startswith("tokenizer.")}
            ),
        },
    )


def verify_payload(source):
    import gguf

    expected = json.loads(REFERENCE.read_text())
    actual = fingerprint(gguf.GGUFReader(source))
    if actual != expected:
        raise ValueError("different tensor or inference metadata payload")
    with source.open("rb") as f:
        identity = hashlib.file_digest(f, "sha256").hexdigest()
    print("Matching tensor payload and selected metadata. Input SHA-256", identity)
    return identity


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("file", type=Path)
    p.add_argument(
        "--record",
        type=Path,
        help="create a reference only from the verified original file",
    )
    a = p.parse_args()
    if a.record:
        import gguf

        verify(a.file, EXPECTED["control"][1])
        result = fingerprint(gguf.GGUFReader(a.file))
        with a.record.open("x") as f:
            print(json.dumps(result, indent=2, sort_keys=True), file=f)
    else:
        verify_payload(a.file)
