"""Independently authenticated archive imports and crash-safe response objects."""

from functools import lru_cache
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re

from ..io import digest, freeze_bytes, freeze_json, read_json
from ..support_fit.runner import ProfiledEngine
from .data import INFERENCE_SHA


INVENTORY_SHA = "61758cff48dc85c1d4112cb913acce2a16e5586e108594cb67c4607f59140159"


def _bytes(path, expected):
    body = path.read_bytes()
    if sha256(body).hexdigest() != expected:
        raise ValueError(f"Response or manifest checksum mismatch: {path}")
    return body


def _check_key(key):
    if not isinstance(key, str) or not re.fullmatch(r"[0-9a-f]{64}", key):
        raise ValueError("Invalid cache digest")


@lru_cache(maxsize=2)
def _manifests(experiments):
    profile = experiments / "support-profile-rerank-v1"
    inference = json.loads(_bytes(profile / "runs/full/inference-manifest.json", INFERENCE_SHA))
    inventory = json.loads(_bytes(profile / "verification/frozen-input-inventory.json", INVENTORY_SHA))
    return inference["cache_sha256"], inventory


def archive_sources(experiments, key):
    """Unknown responses have no import path, even if a legacy cache file exists."""
    _check_key(key)
    profile, inventory = _manifests(experiments)
    relative = f"inference/cache/{key[:2]}/{key}.json"
    if key in profile:
        yield experiments / "support-profile-rerank-v1/real" / relative, profile[key]
    for name in ("support-fit-standard-eval-v1", "support-fit-pilot-v1"):
        if relative in inventory[name]:
            yield experiments / name / relative, inventory[name][relative]


def validate(row, key, request=None, input_tokens=None):
    actual = row["request"]
    if (row["cache_key"] != key or digest(actual) != key
            or (request is not None and actual != request)):
        raise ValueError("Response request identity differs from planned input")
    for field in ("input_tokens", "output_tokens", "batch_size", "peak_allocated_bytes", "peak_reserved_bytes"):
        if type(row[field]) != int or row[field] < 0:
            raise ValueError(f"Invalid response {field}")
    wall = row["batch_wall_s"]
    _check_key(row["batch_key"])
    if (not isinstance(row["raw"], str) or row["status"] != ("ok" if row["raw"].strip() else "empty")
            or not 0 < row["input_tokens"] or (input_tokens is not None and row["input_tokens"] != input_tokens)
            or not 0 < row["batch_size"] <= actual["batch"]
            or row["output_tokens"] > actual["max_new_tokens"]
            or (row["status"] == "ok" and row["output_tokens"] == 0)
            or row["truncated"] is not (row["output_tokens"] == actual["max_new_tokens"])
            or type(wall) not in (int, float) or not math.isfinite(wall) or wall < 0
            or row["peak_reserved_bytes"] < row["peak_allocated_bytes"]):
        raise ValueError("Inconsistent response metadata")
    return row


class ResponseCache:
    """Commit by immutable request→response SHA, then link the normal Engine cache path."""

    def __init__(self, root):
        self.root = Path(root)

    def _paths(self, key):
        _check_key(key)
        name = Path(key[:2]) / (key + ".json")
        return self.root / "response-receipts" / name, self.root / "cache" / name

    def _object(self, checksum):
        _check_key(checksum)
        return self.root / "response-objects" / checksum[:2] / (checksum + ".json")

    def get(self, key, request=None, input_tokens=None):
        receipt, target = self._paths(key)
        if not receipt.exists():
            if target.exists():
                raise ValueError(f"Local cache entry without a committed response digest: {key}")
            return None
        checksum = read_json(receipt)["sha256"]
        obj = self._object(checksum)
        if not target.exists():
            # A stop between receipt publication and link creation is recoverable.
            _bytes(obj, checksum)
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(obj, target)
            except FileExistsError:
                pass
        return validate(json.loads(_bytes(target, checksum)), key, request, input_tokens)

    def publish(self, key, body):
        checksum = sha256(body).hexdigest()
        receipt, _ = self._paths(key)
        validate(json.loads(body), key)
        freeze_bytes(self._object(checksum), body)
        freeze_json(receipt, {"sha256": checksum})
        return self.get(key)

    def import_archive(self, sources, key, request, input_tokens):
        for path, checksum in sources:
            if not path.is_file():
                continue
            body = _bytes(path, checksum)
            row = validate(json.loads(body), key, request, input_tokens)
            if row["status"] == "ok":
                self.publish(key, body)
                return True
        return False


class ResponseEngine(ProfiledEngine):
    """Seal each completed response before returning it to Engine's normal cache reader."""

    def _execute(self, role, tokenizer, chunk):
        for key, row in super()._execute(role, tokenizer, chunk):
            # Match freeze_json's serialization, allowing Engine to verify its usual artifact.
            body = (json.dumps(row, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode()
            ResponseCache(self.root).publish(key, body)
            yield key, row
