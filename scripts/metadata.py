"""Fetch the original control model's configuration and vocabulary only."""

import hashlib
from pathlib import Path
import urllib.request

REVISION = "51e5928c3cc79ad954fc7a66cc17aa91be7581d7"
FILES = {
    name: digest
    for digest, name in (
        r.split()
        for r in Path(__file__).with_name("tokenizer.sha256").read_text().splitlines()
    )
}
if __name__ == "__main__":
    root = Path("tokenizer")
    root.mkdir(exist_ok=True)
    for name, expected in FILES.items():
        url = f"https://huggingface.co/WeiboAI/VibeThinker-3B/resolve/{REVISION}/{name}"
        path = root / name
        if path.exists():
            data = path.read_bytes()
        else:
            with urllib.request.urlopen(url, timeout=60) as f:
                data = f.read()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Hash mismatch for {name}")
        if not path.exists():
            path.write_bytes(data)
        print(name, "OK")
