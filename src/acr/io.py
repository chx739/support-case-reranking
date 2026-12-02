"""Content-addressed, immutable experiment files."""

import hashlib
import json
import os
import tempfile
from pathlib import Path


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def file_hash(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def freeze_bytes(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("wb", dir=path.parent, delete=False) as handle:
        handle.write(value)
    try:
        os.link(handle.name, path)
    except FileExistsError:
        if path.read_bytes() != value:
            raise ValueError(f"Frozen artifact changed: {path}. Use a distinct run directory.")
    finally:
        os.unlink(handle.name)


def freeze_text(path, value):
    freeze_bytes(path, value.encode("utf-8"))


def freeze_json(path, value):
    freeze_text(path, json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n")


def freeze_jsonl(path, rows):
    freeze_text(path, "".join(canonical(row) + "\n" for row in rows))
