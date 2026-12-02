from hashlib import sha256
import json
from pathlib import Path

import pytest

from acr.io import digest, freeze_json
from acr.optimal.cache import ResponseCache, ResponseEngine, archive_sources
from acr.support_fit.runner import ProfiledEngine


def record():
    request = {"messages": [], "batch": 2, "max_new_tokens": 20}
    key = digest(request)
    return key, request, {
        "cache_key": key, "request": request, "raw": "Support", "status": "ok", "input_tokens": 12,
        "output_tokens": 2, "batch_size": 1, "batch_key": digest([key]), "batch_wall_s": 1.0,
        "truncated": False, "peak_allocated_bytes": 5, "peak_reserved_bytes": 8, "context_window_tokens": 32,
    }


def test_historical_tampering_and_response_metadata_rejected(tmp_path):
    key, request, original = record()
    cache = ResponseCache(tmp_path / "inference")
    path = tmp_path / "archived.json"
    freeze_json(path, original)
    signed = sha256(path.read_bytes()).hexdigest()
    assert cache.import_archive([], key, request, 12) is False
    path.write_text(json.dumps({**original, "raw": "Altered response"}))
    with pytest.raises(ValueError, match="checksum"):
        cache.import_archive([(path, signed)], key, request, 12)
    path.write_text(json.dumps({**original, "output_tokens": -1}))
    with pytest.raises(ValueError, match="output_tokens"):
        cache.import_archive([(path, sha256(path.read_bytes()).hexdigest())], key, request, 12)
    path.write_text(json.dumps(original))
    checksum = sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="metadata"):
        cache.import_archive([(path, checksum)], key, request, 13)
    assert cache.import_archive([(path, checksum)], key, request, 12)
    target = cache.root / "cache" / key[:2] / (key + ".json")
    target.write_text(json.dumps({**original, "raw": "Altered locally"}))
    with pytest.raises(ValueError, match="checksum"):
        cache.get(key, request, 12)


def test_interrupted_publication_and_unverified_legacy_file(tmp_path):
    key, request, row = record()
    cache = ResponseCache(tmp_path / "inference")
    receipt, target = cache._paths(key)
    body = json.dumps(row).encode()
    checksum = sha256(body).hexdigest()
    obj = cache._object(checksum)
    obj.parent.mkdir(parents=True)
    obj.write_bytes(body)
    # A payload without its commit marker is not yet a cached observation.
    assert cache.get(key, request, 12) is None
    freeze_json(receipt, {"sha256": checksum})
    assert not target.exists()
    assert cache.get(key, request, 12) == row
    assert target.samefile(obj)
    receipt.unlink()
    with pytest.raises(ValueError, match="without a committed response digest"):
        cache.get(key, request, 12)


def test_engine_seals_the_actual_bytes_before_exposing_a_finished_batch(tmp_path, monkeypatch):
    key, _, row = record()
    monkeypatch.setattr(ProfiledEngine, "_execute", lambda *a: iter([(key, row)]))
    engine = ResponseEngine.__new__(ResponseEngine)
    engine.root = tmp_path / "inference"
    result, = engine._execute(None, None, [])
    assert result == (key, row)
    cache = ResponseCache(engine.root)
    assert cache.get(key) == row
    # The original Engine writes with freeze_json subsequently; an exact byte match is required.
    freeze_json(cache._paths(key)[1], row)


def test_archive_lookup_uses_pinned_historical_checksums():
    experiments = Path(__file__).resolve().parents[1] / "experiments"
    manifest = experiments / "support-profile-rerank-v1/runs/full/inference-manifest.json"
    if not manifest.is_file():
        pytest.skip("Requires local pinned experiment archives")
    key = next(iter(json.loads(manifest.read_text())["cache_sha256"]))
    path, expected = next(archive_sources(experiments, key))
    assert sha256(path.read_bytes()).hexdigest() == expected
