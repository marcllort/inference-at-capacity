"""Verify local model and engine files. Never download weights or modify the source."""

import argparse
import hashlib
from pathlib import Path

GSQ = "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS"
UD = "Qwen4-35B-A3B-UD-IQ4_XS"
AUX = (11520258240, "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4")
EXPECTED = {
    "gsq-iq3": (
        GSQ,
        (
            15537914144,
            "187f5736fdbb6e5a9446ac3b84f3f161a5c031fb29ebd0d413d62b7ed3d5457d",
        ),
    ),
    "ud-iq4": (
        UD,
        (
            20516282464,
            "513d029c8c267ee07c9d6742dd9958629bb73d4046604524ce3a6734b813120c",
        ),
    ),
    "control": (
        None,
        (
            3285475520,
            "d911fc3d6a5fef1cb845866072c0e71ad29960b76a67d0f9c3f664f4f9e49e65",
        ),
    ),
}
SERVER = "9e12679aa9896a59b2b80246ed50c7b6ff9158bad1573c1bd5a10caef520256c"


def verify(path, expected):
    size, digest = expected
    if not path.is_file() or (size and path.stat().st_size != size):
        raise SystemExit("Missing file or different size")
    with path.open("rb") as f:
        actual = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != actual:
        raise SystemExit("Unexpected SHA-256")
    print("verified", actual)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("profile", choices=EXPECTED)
    p.add_argument("first", type=Path)
    p.add_argument("--binary", type=Path)
    a = p.parse_args()
    prefix, meta = EXPECTED[a.profile]
    if prefix and a.first.name != prefix + "-00001-of-00002.gguf":
        p.error("Use canonical shard names as shown in the model notes")
    verify(a.first, meta)
    if prefix:
        verify(a.first.with_name(prefix + "-00002-of-00002.gguf"), AUX)
    if a.binary:
        verify(a.binary, (None, SERVER))
