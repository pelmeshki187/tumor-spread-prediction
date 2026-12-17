"""Common location for private data and reproducible local outputs."""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("TUMOR_DATA_ROOT") or ROOT / "data").expanduser().resolve()


def save_json(path, obj):
    content = json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


if __name__ == "__main__":
    for directory in ("raw", "derived", "manifests", "models", "runs", "cache", "splits"):
        (DATA / directory).mkdir(parents=True, exist_ok=True)
    print(DATA)
