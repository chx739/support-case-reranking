"""Whole-library retrieval with budget-matched support and summary projections."""
import hashlib
import json
from importlib.metadata import version
import os
import tempfile
from pathlib import Path

import numpy as np

from ..io import digest, file_hash, freeze_json, freeze_jsonl, read_json, read_jsonl
from ..retrieval import QUERY_INSTRUCTION, example_text
from ..runtime import model_fingerprint, render_turns
from .projections import EXTERNAL_VIEWS, PROJECTION_VERSION, VIEWS, check_pool, project

METHODS = ("semantic", "support", "generic_hybrid", "support_hybrid", "refusal", "prerequisite")
DEPTH = 20
CHUNK = 64
OK = {"ok", "repaired"}


def interleave(first, second, depth=DEPTH):
    """Round robin by route; consume duplicates on a route until it contributes a new case."""
    streams = (iter(first), iter(second))
    active = [True, True]
    seen, ordered = set(), []
    while any(active) and len(ordered) < depth:
        for i, stream in enumerate(streams):
            if not active[i]:
                continue
            for item in stream:
                if item not in seen:
                    ordered.append(item)
                    seen.add(item)
                    break
            else:
                active[i] = False
            if len(ordered) == depth:
                break
    if len(ordered) != depth:
        raise ValueError("Insufficient distinct eligible cases for the retrieval budget")
    return ordered


def apply_checks(ordered_ids, checks, include_prerequisites):
    if set(checks) != set(ordered_ids) or len(checks) != len(ordered_ids):
        raise ValueError("Compatibility checks must cover the original pool exactly once")
    return sorted(ordered_ids, key=lambda key: checks[key]["refusal"] or (
        include_prerequisites and checks[key]["prerequisite"]))


def _validate_examples(examples):
    rows = sorted(examples, key=lambda row: row["id"])
    if (not rows or any(row["split"] != "train" for row in rows)
            or len({row["id"] for row in rows}) != len(rows)):
        raise ValueError("Expected unique training examples")
    return rows


def _encoder_signature(embedder):
    if hasattr(embedder, "cache_signature"):
        return {"encoder": embedder.cache_signature}
    torch = embedder.torch
    device = str(embedder.device)
    if device.startswith("cuda"):
        props = torch.cuda.get_device_properties(embedder.device)
        # The document vectors themselves are sealed by SHA. Identical cards
        # can issue queries against that same bank regardless of their ordinal.
        hardware = {"type": "cuda", "name": props.name, "memory": props.total_memory,
                    "capability": [props.major, props.minor], "cuda": torch.version.cuda}
    else:
        import platform
        hardware = {"type": device, "architecture": platform.machine(), "threads": torch.get_num_threads()}
    return {"checkpoint": model_fingerprint(embedder.model_path)["sha256"], "hardware": hardware,
            "runtime": {k: version(k) for k in ("torch", "transformers", "tokenizers")},
            "dtype": str(embedder.dtype), "batch_size": embedder.batch_size, "instruction": QUERY_INSTRUCTION,
            "pooling": "bge-cls-l2-suffix-512-v1"}


def _vectors_sha(vectors):
    return hashlib.sha256(np.ascontiguousarray(vectors).view(np.uint8)).hexdigest()


def _valid_vectors(vectors, count):
    if (vectors.ndim != 2 or vectors.shape[0] != count or vectors.shape[1] == 0
            or vectors.dtype != np.float32 or not np.isfinite(vectors).all()
            or not np.allclose(np.linalg.norm(vectors, axis=1), 1., atol=1e-5)):
        raise ValueError("Expected aligned, finite, unit-length float32 BGE vectors")


def _metadata(view, corpus, texts, embedder):
    return {"version": 2, "view": view, "corpus_sha256": corpus, "texts_sha256": digest(texts),
            "encoder": _encoder_signature(embedder)}


def _read_vectors(path, metadata, count):
    with np.load(path, allow_pickle=False) as archive:
        vectors = archive["vectors"]
        if (json.loads(archive["metadata"].item()) != metadata
                or _vectors_sha(vectors) != archive["vectors_sha256"].item()):
            raise ValueError(f"Invalid projection index: {path}")
    _valid_vectors(vectors, count)
    return vectors


def _index(run, view, corpus, texts, embedder):
    metadata = _metadata(view, corpus, texts, embedder)
    path = Path(run).resolve() / "indexes" / view / (digest(metadata) + ".npz")
    if not path.is_file():
        vectors, _ = embedder.encode(texts)
        _valid_vectors(vectors, len(texts))
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent) as fh:
            np.savez(fh, metadata=json.dumps(metadata, sort_keys=True), vectors_sha256=_vectors_sha(vectors),
                     vectors=vectors)
            fh.flush()
            try:
                os.link(fh.name, path)
            except FileExistsError:
                pass
    vectors = _read_vectors(path, metadata, len(texts))
    return vectors, {"path": str(path), "index_file_sha256": file_hash(path), **metadata}


def _corpus_digest(examples):
    return digest([(e["id"], e["source_dialogue_id"], e["turns"], e["reply"]) for e in examples])


def _document_indexes(examples, engine, embedder, run, views):
    run = Path(run).resolve()
    corpus = _corpus_digest(examples)
    indexes, manifests, projections = {}, {}, {}
    for view in views:
        projected = {}
        for start in range(0, len(examples), CHUNK):
            projected.update(project(examples[start:start+CHUNK], "document", view, engine))
        audit = [{"id": e["id"], **projected[e["id"]]} for e in examples]
        projection_digest = digest(audit)
        audit_path = Path(run) / "projections" / view / (projection_digest + ".jsonl")
        freeze_jsonl(audit_path, audit)
        texts = [row["text"] for row in audit]
        vectors, manifest = _index(run, view, corpus, texts, embedder)
        receipt = {**manifest, "projection_version": PROJECTION_VERSION,
                   "projections": str(audit_path), "projection_sha256": projection_digest,
                   "projection_file_sha256": file_hash(audit_path),
                   "ordered_ids_sha256": digest([e["id"] for e in examples]), "count": len(examples),
                   "fallbacks": sum(row["status"] not in OK for row in audit),
                   "truncated": sum(row["truncated"] for row in audit)}
        manifest_path = run / "indexes" / view / (digest(receipt) + ".json")
        freeze_json(manifest_path, receipt)
        manifests[view] = {**receipt, "manifest_path": str(manifest_path),
                           "manifest_sha256": file_hash(manifest_path)}
        indexes[view] = vectors
        if view == "support":
            # Use the serialized records for both cohorts; nested action key order enters the model prompt.
            projections = {row["id"]: row for row in read_jsonl(audit_path)}
    return corpus, indexes, manifests, projections


def verify_bank_files(frozen_indexes):
    """Verify lock pointers and both on-disk artifacts before opening test data or loading a model."""
    if not isinstance(frozen_indexes, dict) or not set(VIEWS).issubset(frozen_indexes):
        raise ValueError("Locked document banks are missing required views")
    for view, lock in frozen_indexes.items():
        receipt = {k: v for k, v in lock.items() if k not in {"manifest_path", "manifest_sha256"}}
        manifest_path = Path(lock["manifest_path"])
        if (receipt.get("view") != view or receipt.get("version") != 2
                or file_hash(manifest_path) != lock["manifest_sha256"] or read_json(manifest_path) != receipt
                or digest(receipt) + ".json" != manifest_path.name):
            raise ValueError(f"Manifest differs from the sealed {view} document bank")
        if (file_hash(receipt["path"]) != receipt["index_file_sha256"]
                or file_hash(receipt["projections"]) != receipt["projection_file_sha256"]):
            raise ValueError(f"Locked {view} artifact file checksum mismatch")


def _locked_document_indexes(examples, embedder, views, frozen):
    """Restore exact audited case representations and vectors from the locked validation run."""
    ids = [e["id"] for e in examples]
    corpus = _corpus_digest(examples)
    if not isinstance(frozen, dict) or not set(views).issubset(frozen):
        raise ValueError("Missing a locked document view")
    verify_bank_files(frozen)
    indexes, manifests, docs = {}, {}, {}
    for view in views:
        receipt = frozen[view]
        if receipt.get("projection_version") != PROJECTION_VERSION:
            raise ValueError(f"Incompatible projection version in the locked {view} bank; rebuild it for this run")
        index_path, audit_path = Path(receipt["path"]), Path(receipt["projections"])
        if (receipt["version"] != 2 or receipt["view"] != view or receipt["corpus_sha256"] != corpus
                or receipt["count"] != len(ids) or receipt["ordered_ids_sha256"] != digest(ids)
                or receipt["encoder"] != _encoder_signature(embedder)):
            raise ValueError(f"Corpus, case ID order or encoder runtime differs from the locked {view} bank")
        audit = read_jsonl(audit_path)
        if [row["id"] for row in audit] != ids or digest(audit) != receipt["projection_sha256"]:
            raise ValueError(f"Invalid order or content of {view} projection records")
        if view == "support" and any("candidate_verification" not in row for row in audit):
            raise ValueError("Locked support documents lack candidate-only prerequisite verification")
        metadata = _metadata(view, corpus, [row["text"] for row in audit], embedder)
        if any(receipt[k] != value for k, value in metadata.items()):
            raise ValueError(f"Locked {view} index and projection metadata disagree")
        indexes[view] = _read_vectors(index_path, metadata, len(ids))
        manifests[view] = receipt
        if view == "support":
            docs = {r["id"]: r for r in audit}
    return corpus, indexes, manifests, docs


def calibrate_documents(examples, engine, embedder, run, *, external=False):
    """Time the 128-example building stage separately, without substituting that bank during evaluation."""
    examples = _validate_examples(examples)
    return _document_indexes(examples, engine, embedder, run, VIEWS + (EXTERNAL_VIEWS if external else ()))[2]


def _rank(scores, ids, allowed):
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite retrieval score")
    # IDs are sorted by construction; stable ties have a deterministic ID order.
    eligible = np.flatnonzero(allowed)
    if len(eligible) < DEPTH:
        raise ValueError("Fewer than 20 eligible training cases after exclusions")
    chosen = eligible[np.argsort(-scores[eligible], kind="stable")[:DEPTH]]
    return [ids[i] for i in chosen]


def _original_pool(raw, case, ids, positions, allowed):
    if isinstance(raw, dict):
        if raw.get("history_sha256", digest(case["turns"])) != digest(case["turns"]):
            raise ValueError("Original semantic pool differs from visible history")
        raw = raw["top20"]
    pool = [item["id"] if isinstance(item, dict) else item for item in raw]
    if len(pool) != DEPTH or len(set(pool)) != DEPTH or any(
            key not in positions or not allowed[positions[key]] for key in pool):
        raise ValueError("Original BGE pool includes invalid/blocked cases or wrong depth")
    return pool


def run_retrieval(cases, examples, raw_pools, engine, embedder, run, *, external=False, calibration_ids=None,
                  raw_vectors=None, frozen_indexes=None, query_chunk_size=CHUNK):
    """Yield a trace per query. raw_vectors, if provided, must follow lexically sorted training IDs.

    calibration_ids selects the declared *offline timing sample*. Actual retrieval always uses the entire
    examples argument. Synthetic fixtures or timing-only small-bank benchmarks must supply their own
    compliant original pools and identify that bank separately from valid/test.
    """
    cases = list(cases)
    if type(query_chunk_size) is not int or not 1 <= query_chunk_size <= CHUNK:
        raise ValueError("Invalid query batch size")
    examples = _validate_examples(examples)
    ids = [e["id"] for e in examples]
    positions = {key: i for i, key in enumerate(ids)}
    sources = np.asarray([e["source_dialogue_id"] for e in examples])
    if len(set(c["id"] for c in cases)) != len(cases):
        raise ValueError("Duplicate query IDs")
    if any(c.get("split") == "test" for c in cases) and frozen_indexes is None:
        raise ValueError("Official test retrieval requires locked validation document banks")
    if calibration_ids is not None:
        if frozen_indexes is not None:
            raise ValueError("Calibration cannot re-extract locked document views")
        sample = list(calibration_ids)
        if len(set(sample)) != len(sample) or not set(sample).issubset(positions):
            raise ValueError("Invalid document calibration IDs")
        calibrate_documents([examples[positions[k]] for k in sample], engine, embedder, run, external=external)
    views = VIEWS + (EXTERNAL_VIEWS if external else ())
    if frozen_indexes is None:
        corpus, indexes, manifests, docs = _document_indexes(examples, engine, embedder, run, views)
    else:
        if external and raw_vectors is None:
            raise ValueError("Provide the pinned original semantic vectors for locked external evaluation")
        corpus, indexes, manifests, docs = _locked_document_indexes(examples, embedder, views, frozen_indexes)
    if external and raw_vectors is None:
        raw_vectors, _ = _index(run, "semantic", corpus, [example_text(e) for e in examples], embedder)
    if external:
        _valid_vectors(raw_vectors, len(ids))
    index_ids = {k: v["projection_sha256"] for k, v in manifests.items()}
    for start in range(0, len(cases), query_chunk_size):
        batch = cases[start:start+query_chunk_size]
        batch_raw = raw_pools(batch) if callable(raw_pools) else raw_pools
        projected = {view: project(batch, "query", view, engine) for view in views}
        # Encode a harmless placeholder for empty queries; failed/inactive views never consume these scores.
        scores = {}
        for view in views:
            texts = [projected[view][c["id"]]["text"] or "unknown" for c in batch]
            qvecs, _ = embedder.encode(texts, query=True)
            _valid_vectors(qvecs, len(batch))
            scores[view] = qvecs @ indexes[view].T
        if external:
            qvecs, _ = embedder.encode([render_turns(c["turns"], ids=False) for c in batch], query=True)
            _valid_vectors(qvecs, len(batch))
            scores["semantic"] = qvecs @ raw_vectors.T
        for i, case in enumerate(batch):
            key = case["id"]
            blocked = {case["source_dialogue_id"], *case["excluded_candidate_source_ids"]}
            allowed = ~np.isin(sources, list(blocked))
            original = _original_pool(batch_raw[key], case, ids, positions, allowed)
            query = {view: projected[view][key] for view in views}
            gate = bool(query["support"]["request"] or query["support"]["concern"])
            routes = {"semantic": original}
            for view in views:
                # A schema failure is distinct from a valid extraction with no evidence.
                routes[view] = _rank(scores[view][i], ids, allowed) if query[view]["text"] and query[view]["status"] in OK else []
            source_failure = query["support"]["status"] not in OK
            support_reason = "support_parse_failure" if source_failure else (None if gate else "no_grounded_query")
            generic_reason = support_reason if not gate else ("generic_parse_failure" if not routes["generic"] else None)
            routes["generic_hybrid_unrestricted"] = interleave(original, routes["generic"]) if routes["generic"] else list(original)
            support_pool = interleave(original, routes["support"]) if gate else list(original)
            pools = {"semantic": original, "support": routes["support"] if gate else list(original),
                     "generic_hybrid": routes["generic_hybrid_unrestricted"] if generic_reason is None else list(original),
                     "support_hybrid": support_pool}
            checks = check_pool(case, [examples[positions[k]] for k in support_pool], docs, engine)
            pools["refusal"] = apply_checks(support_pool, checks, False)
            pools["prerequisite"] = apply_checks(support_pool, checks, True)
            fallbacks = {method: support_reason for method in ("support", "support_hybrid", "refusal", "prerequisite")}
            fallbacks.update(semantic=None, generic_hybrid=generic_reason)
            if external:
                if all(routes[view] for view in EXTERNAL_VIEWS):
                    combined = .5 * scores["semantic"][i] + .3 * scores["appraisal"][i] + .2 * scores["cbt"][i]
                    pools["cograg"] = _rank(combined, ids, allowed)
                    fallbacks["cograg"] = None
                else:
                    pools["cograg"] = list(original)
                    fallbacks["cograg"] = "projection_parse_failure"
            yield {"id": key, "source_dialogue_id": case["source_dialogue_id"], "top20_by_method": pools,
                   "routes": routes, "query_projections": query, "gate_open": gate, "fallback_by_method": fallbacks,
                   "checks": checks, "source_ids": {k: examples[positions[k]]["source_dialogue_id"]
                                                   for k in sorted({k for pool in [*pools.values(), *routes.values()] for k in pool})},
                   "corpus_sha256": corpus, "index_projection_sha256": index_ids, "frozen_indexes": manifests}
