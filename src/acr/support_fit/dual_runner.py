"""Independent, resumable Qwen baselines for author-compatible utterance targets.

Only visible query histories enter retrieval and generation. The old standard run
is a read-only source of configuration, train index, and exact request cache hits.
"""

import argparse
from collections import Counter
from datetime import datetime, timezone
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .. import retrieval
from ..io import digest, file_hash, freeze_bytes, freeze_json, freeze_jsonl, read_json, read_jsonl
from ..pipeline import generation_request
from ..run import DEFAULT_MODEL_ROOT
from ..runtime import local_tokenizer, model_fingerprint
from .runner import ProfiledEngine

STANDARD = Path("experiments/support-fit-standard-eval-v1")
PARENT = Path("experiments/support-fit-pilot-v1")
ROOT = Path("experiments/esconv-dual-valid-v1/utterance2621")
METHODS = ("N0", "B")
NAMESPACE = "support-fit-v1/generation"
PACKAGES = ("torch", "transformers", "tokenizers", "accelerate", "safetensors", "numpy")
SOURCE_FILES = (
    "src/acr/support_fit/dual_runner.py", "src/acr/support_fit/runner.py",
    "src/acr/pipeline.py", "src/acr/retrieval.py", "src/acr/runtime.py", "src/acr/io.py",
)


def _now():
    return datetime.now(timezone.utc).isoformat()


def configuration(standard=STANDARD, parent=PARENT):
    from .standard_benchmark import _configuration

    protocol, frozen, _ = _configuration(standard, parent)
    if (protocol["inference"]["batch"], protocol["inference"]["reply_tokens"],
            protocol["inference"]["precision"], protocol["inference"]["decoding"]) != (
                2, 256, "bfloat16", "greedy/sdpa/left"):
        raise ValueError("Unexpected frozen Qwen generation configuration")
    return {"inference": protocol["inference"], "retrieval": protocol["retrieval"],
            "seed": protocol["seed"]}, frozen


def cases(root):
    rows = read_jsonl(root / "queries.jsonl")
    if len(rows) != 2621 or len({row["id"] for row in rows}) != 2621:
        raise ValueError("Expected exactly 2,621 distinct utterance targets")
    if len({row["source_dialogue_id"] for row in rows}) != 195:
        raise ValueError("Expected exactly 195 validation sources")
    for row in rows:
        if row.get("cohort", row.get("split")) != "valid" or not row["turns"]:
            raise ValueError("Only nonempty visible validation histories are permitted")
        if row["history_sha256"] != digest(row["turns"]):
            raise ValueError("Visible history digest mismatch")
        if any(turn["speaker"] not in {"user", "supporter"} for turn in row["turns"]):
            raise ValueError("Unrecognized original speaker")
    return rows


def _freeze_inputs(root, models, standard, parent, *, verify_only=False):
    protocol, frozen = configuration(standard, parent)
    source = read_json(standard / "source_manifest.json")
    for key in ("train_library", "fixed_index"):
        if file_hash(source[key]["path"]) != source[key]["sha256"]:
            raise ValueError(f"Frozen train retrieval input changed: {key}")
    checkpoints = {role: model_fingerprint(models / protocol["inference"][role])
                   for role in ("generator", "retriever")}
    if any(checkpoints[role] != frozen["model_checkpoints"][role] for role in checkpoints):
        raise ValueError("Model checkpoint differs from the frozen baseline")
    manifest = {
        "schema": "esconv-author-compatible-utterance2621-qwen-baselines-v1",
        "queries_sha256": file_hash(root / "queries.jsonl"),
        "standard_source_manifest": {"path": str((standard / "source_manifest.json").resolve()),
                                     "sha256": file_hash(standard / "source_manifest.json")},
        "standard_protocol_sha256": file_hash(standard / "protocol.json"),
        "frozen_parent_behavior_sha256": digest(frozen),
        "train_library": source["train_library"], "fixed_index": source["fixed_index"],
        "protocol": protocol, "cache_namespace": NAMESPACE, "neutral_generation_route": "B",
        "checkpoints": checkpoints,
        "runtime": {name: version(name) for name in PACKAGES},
        "python": sys.version, "python_executable": sys.executable,
        "source_sha256": {name: file_hash(name) for name in SOURCE_FILES},
        "reference_access": "Neither retrieval nor inference loads references.jsonl",
    }
    path = root / "inference-manifest.json"
    if verify_only:
        if read_json(path) != manifest:
            raise ValueError("Frozen inference source, inputs, checkpoint, or runtime changed")
    else:
        freeze_json(path, manifest)
    return protocol, source


def _check_inputs(root, models, standard, parent):
    # Recompute and compare without changing existing frozen bytes.
    return _freeze_inputs(root, models, standard, parent, verify_only=True)


def build_pools(root, models, device, standard=STANDARD, parent=PARENT):
    rows = cases(root)
    protocol, source = _freeze_inputs(root, models, standard, parent)
    if (root / "pools/manifest.json").exists():
        return retrieval.load_frozen_pools(root, rows, protocol)
    started = time.perf_counter()
    pools = retrieval.freeze_pools(
        root, rows, library=source["train_library"]["path"],
        library_hash=source["train_library"]["sha256"],
        prior_index=source["fixed_index"]["path"], model_root=models,
        protocol=protocol, device=device,
    )
    freeze_json(root / "runtime/retrieval.json", {
        "queries": len(rows), "wall_seconds": time.perf_counter() - started,
        "device": device, "physical_cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "bge_query_window_truncated": sum(row["bge_query_window_truncated"] for row in pools),
        "top8_display_truncated": sum(item["display_truncated"] for row in pools for item in row["candidates"]),
        "finished_at_utc": _now(),
    })
    return {row["id"]: row for row in pools}


def request_identity(engine, messages, tokenizer, checkpoint, max_tokens):
    """Reconstruct Engine.infer's complete request; actual infer is checked against it."""
    ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
    request = {
        "format": 1, "checkpoint": checkpoint["sha256"], "messages": messages,
        "chat_ids_sha256": digest(ids), "max_new_tokens": max_tokens, "batch": engine.batch_size,
        "precision": "bfloat16", "decoding": "greedy/sdpa/left", "hardware": engine._hardware(),
        "runtime": engine.runtime,
        "generation_config_sha256": checkpoint["files"].get("generation_config.json"),
        "cache_namespace": NAMESPACE,
    }
    return digest(request), request, len(ids)


def group_slots(keys, count):
    if count < 1:
        raise ValueError("Worker count must be positive")
    return {key: i % count for i, key in enumerate(sorted(set(keys)))}


def _cache_path(root, key):
    return root / "inference/cache" / key[:2] / (key + ".json")


def validated_cache(path, key, expected_request=None):
    row = read_json(path)
    if row["cache_key"] != key or digest(row["request"]) != key:
        raise ValueError(f"Invalid complete-message cache key: {path}")
    if expected_request is not None and row["request"] != expected_request:
        raise ValueError(f"Cache request differs from the actual planned messages: {path}")
    if row["status"] != "ok" or not isinstance(row["raw"], str) or not row["raw"].strip():
        raise ValueError(f"Explicit failed/empty generation cache: {path}")
    return row


def seed_exact_cache(root, standard, requests):
    """Import only an exact full request hash; target/source IDs are never consulted."""
    seeds = []
    for key, request in requests.items():
        path = _cache_path(standard, key)
        if not path.exists():
            continue
        validated_cache(path, key, request)
        freeze_bytes(_cache_path(root, key), path.read_bytes())
        seeds.append({"cache_key": key, "source": str(path.resolve()), "sha256": file_hash(path)})
    return seeds


def make_plan(root, models, device, workers, standard=STANDARD, parent=PARENT):
    rows = cases(root)
    protocol, _ = _check_inputs(root, models, standard, parent)
    pools = retrieval.load_frozen_pools(root, rows, protocol)
    config = protocol["inference"]
    engine = ProfiledEngine(root / "inference", models, config, device)
    tokenizer = local_tokenizer(models / config["generator"])
    checkpoint = model_fingerprint(models / config["generator"])
    entries, requests = [], {}
    # Stable method-major order also defines which logical cell owns a shared request.
    for method in METHODS:
        for case in rows:
            selected = pools[case["id"]]["candidates"][:3] if method == "B" else []
            messages, metadata = generation_request(case, selected, "B", tokenizer, config)
            key, request, input_tokens = request_identity(engine, messages, tokenizer, checkpoint, config["reply_tokens"])
            requests.setdefault(key, request)
            entries.append({
                "id": case["id"], "query_id": case["id"], "method": method,
                "source_dialogue_id": case["source_dialogue_id"],
                "label": case["id"] + "::" + method, "cache_key": key, "input_tokens": input_tokens,
                "request": request, "selected_ids": [row["id"] for row in selected],
                "ordered_display_sha256": digest([row["display"] for row in selected]),
                "candidate_source_ids": [row["source_dialogue_id"] for row in selected],
                "selected_display_truncated": [row["display_truncated"] for row in selected],
                **metadata,
            })
    assigned = group_slots(requests, workers)
    for entry in entries:
        entry["worker"] = assigned[entry["cache_key"]]
    seeds = seed_exact_cache(root, standard, requests)
    freeze_jsonl(root / "generation-plan.jsonl", entries)
    freeze_json(root / "cache-seed.json", {"policy": "Exact full Engine.infer request including namespace only",
                "old_request_hits": len(seeds), "records": seeds})
    freeze_json(root / "generation-plan.json", {
        "workers": workers, "logical_requests": len(entries), "unique_requests": len(requests),
        "plan_sha256": file_hash(root / "generation-plan.jsonl"),
        "inference_manifest_sha256": file_hash(root / "inference-manifest.json"),
        "deduplication": "Full request digest; each digest assigned to exactly one worker",
    })
    return entries


def smoke_ids(rows):
    criteria = {
        "supporter_ending": lambda row: row["turns"][-1]["speaker"] == "supporter",
        "all_supporter_history": lambda row: all(turn["speaker"] == "supporter" for turn in row["turns"]),
        "author_history_truncated": lambda row: row["history_truncation"]["truncated"],
        "author_history_untruncated": lambda row: not row["history_truncation"]["truncated"],
    }
    chosen, coverage = [], {}
    for name, predicate in criteria.items():
        eligible = [row for row in rows if predicate(row)]
        found = (max(eligible, key=lambda row: row.get("original_history_tokens", 0))
                 if name == "author_history_truncated" and eligible else next(iter(eligible), None))
        if found is None:
            raise ValueError(f"No real smoke target for {name}")
        coverage[name] = found["id"]
        if found["id"] not in chosen:
            chosen.append(found["id"])
    return chosen, coverage


def execute_entries(root, models, device, entries, phase, slot):
    config = read_json(root / "inference-manifest.json")["protocol"]["inference"]
    engine = ProfiledEngine(root / "inference", models, config, device, warmup=False)
    hardware = engine._hardware()
    if any(row["request"]["hardware"] != hardware or row["request"]["runtime"] != engine.runtime
           for row in entries):
        raise ValueError("Worker hardware/runtime differs from the actual frozen request")
    attempt = f"{time.time_ns()}-{os.getpid()}"
    started = time.perf_counter()
    keys = {row["cache_key"] for row in entries}
    before = {key for key in keys if _cache_path(root, key).exists()}
    ledger = root / "runtime/attempts" / phase / f"part-{slot}-{attempt}"
    freeze_json(ledger / "started.json", {
        "started_at_utc": _now(), "logical_requests": len(entries), "unique_requests": len(keys),
        "cache_before": sorted(before), "missing_before": sorted(keys - before),
        "physical_cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "warmup_generation_calls": 0,
    })
    try:
        output = engine.infer(
            phase + f"/part-{slot}", {row["label"]: row["request"]["messages"] for row in entries},
            max_tokens=config["reply_tokens"], cache_namespace=NAMESPACE,
        )
        results = []
        for entry in entries:
            row = output[entry["label"]]
            if row["cache_key"] != entry["cache_key"] or row["request"] != entry["request"]:
                raise ValueError("Actual Engine.infer request differs from the frozen generation plan")
            validated_cache(_cache_path(root, entry["cache_key"]), entry["cache_key"], entry["request"])
            results.append({
                **{key: value for key, value in entry.items() if key not in {"request", "label", "worker"}},
                "split": "valid", "reply": row["raw"], "status": row["status"],
                "truncated": row["truncated"], "output_tokens": row["output_tokens"],
            })
        freeze_jsonl(root / "replies/shards" / phase / f"part-{slot}.jsonl", results)
        batches = {output[row["label"]]["batch_key"]: output[row["label"]]["batch_wall_s"]
                   for row in entries if row["cache_key"] not in before}
        freeze_json(ledger / "finished.json", {
            "finished_at_utc": _now(), "new_requests": len(keys - before),
            "cache_hits": len(before), "failures": 0, "wall_seconds": time.perf_counter() - started,
            "batch_wall_seconds": sum(batches.values()),
            "truncated_logical_outputs": sum(row["truncated"] for row in results),
        })
        return results
    except BaseException as exc:
        after = {key for key in keys if _cache_path(root, key).exists()}
        freeze_json(ledger / "failed.json", {
            "finished_at_utc": _now(), "error_type": type(exc).__name__, "error": str(exc),
            "completed_new_requests": sorted(after - before), "remaining": sorted(keys - after),
            "wall_seconds": time.perf_counter() - started,
        })
        raise
    finally:
        engine.release()


def _load_plan(root):
    manifest = read_json(root / "generation-plan.json")
    path = root / "generation-plan.jsonl"
    if file_hash(path) != manifest["plan_sha256"]:
        raise ValueError("Frozen generation plan changed")
    if file_hash(root / "inference-manifest.json") != manifest["inference_manifest_sha256"]:
        raise ValueError("Frozen inference manifest changed")
    return read_jsonl(path), manifest


def join(root, phase, workers):
    entries, _ = _load_plan(root)
    if phase == "smoke":
        wanted = set(read_json(root / "smoke/selection.json")["ids"])
        entries = [row for row in entries if row["id"] in wanted]
    expected = {(row["method"], row["id"]): row for row in entries}
    results = [row for slot in range(workers)
               for row in read_jsonl(root / "replies/shards" / phase / f"part-{slot}.jsonl")]
    actual = {(row["method"], row["id"]): row for row in results}
    if len(actual) != len(results) or set(actual) != set(expected):
        raise ValueError("Incomplete or duplicated two-baseline target matrix")
    ordered = [actual[row["method"], row["id"]] for row in entries]
    freeze_jsonl(root / ("replies.jsonl" if phase == "valid" else "smoke/replies.jsonl"), ordered)
    return ordered


def _attempt_summary(root):
    starts = sorted((root / "runtime/attempts").glob("*/*/started.json"))
    attempts = []
    for path in starts:
        start = read_json(path)
        finish = path.with_name("finished.json")
        failure = path.with_name("failed.json")
        attempts.append({"path": str(path.parent.relative_to(root)),
                         "phase": path.parent.parent.name,
                         "missing_before": len(start["missing_before"]),
                         "finished": read_json(finish) if finish.exists() else None,
                         "failed": read_json(failure) if failure.exists() else None})
    return attempts


def verify(root, models, standard=STANDARD, parent=PARENT, *, save=False):
    protocol, _ = _check_inputs(root, models, standard, parent)
    rows = cases(root)
    pools = retrieval.load_frozen_pools(root, rows, protocol)
    entries, plan = _load_plan(root)
    output = read_jsonl(root / "replies.jsonl")
    indexed = {(row["method"], row["id"]): row for row in output}
    if len(output) != 5242 or len(indexed) != 5242:
        raise ValueError("Expected 5,242 distinct successful baseline-by-target outputs")
    tokenizer = local_tokenizer(models / protocol["inference"]["generator"])
    checkpoint = read_json(root / "inference-manifest.json")["checkpoints"]["generator"]
    case_map = {row["id"]: row for row in rows}
    old_keys = {row["cache_key"] for row in read_json(root / "cache-seed.json")["records"]}
    checked, seen, counts = set(), set(), {method: Counter() for method in METHODS}
    for entry in entries:
        method, identifier = entry["method"], entry["id"]
        case = case_map[identifier]
        selected = pools[identifier]["candidates"][:3] if method == "B" else []
        messages, metadata = generation_request(case, selected, "B", tokenizer, protocol["inference"])
        request = entry["request"]
        expected_fields = {
            "format": 1, "checkpoint": checkpoint["sha256"], "messages": messages,
            "max_new_tokens": 256, "batch": 2, "precision": "bfloat16", "decoding": "greedy/sdpa/left",
            "runtime": {key: version(key) for key in PACKAGES if key != "numpy"},
            "generation_config_sha256": checkpoint["files"].get("generation_config.json"),
            "cache_namespace": NAMESPACE,
        }
        if any(request.get(key) != value for key, value in expected_fields.items()):
            raise ValueError("Recorded request differs from neutral frozen baseline construction")
        key = entry["cache_key"]
        if key not in checked:
            token_ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
            if request["chat_ids_sha256"] != digest(token_ids) or entry["input_tokens"] != len(token_ids):
                raise ValueError("Actual Qwen chat tokenization differs")
            checked.add(key)
        cache = validated_cache(_cache_path(root, key), key, request)
        result = indexed[method, identifier]
        if (result["reply"] != cache["raw"] or result["truncated"] != cache["truncated"]
                or result["source_dialogue_id"] != case["source_dialogue_id"]
                or any(result[k] != value for k, value in metadata.items())
                or result["selected_ids"] != [row["id"] for row in selected]
                or entry["ordered_display_sha256"] != digest([row["display"] for row in selected])):
            raise ValueError("Prediction, visible history, or ordered examples mismatch")
        origin = "shared_this_run" if key in seen else ("old_cache_hit" if key in old_keys else "new_request")
        counts[method][origin] += 1
        counts[method]["success"] += 1
        counts[method]["output_truncated"] += bool(cache["truncated"])
        counts[method]["author_history_truncated"] += bool(case["history_truncation"]["truncated"])
        seen.add(key)
    for seed in read_json(root / "cache-seed.json")["records"]:
        if file_hash(seed["source"]) != seed["sha256"]:
            raise ValueError("Old cache source changed")
    attempts = _attempt_summary(root)
    result = {
        "protocol": "Author-expanded utterance targets/references/window; project Qwen dual baselines",
        "sources": 195, "targets": 2621, "method_target_outputs": len(output),
        "unique_generation_requests": len(checked), "old_cache_requests": len(old_keys),
        "new_unique_generation_requests": len(checked - old_keys),
        "shared_logical_requests": len(output) - len(checked),
        "methods": {key: {name: value[name] for name in (
            "success", "old_cache_hit", "new_request", "shared_this_run", "output_truncated",
            "author_history_truncated")} for key, value in counts.items()},
        "failures": sum(bool(row["failed"]) for row in attempts),
        "retries": sum(bool(row["failed"]) for row in attempts),
        "attempts": attempts, "workers": plan["workers"],
        "all_success_nonempty": True, "actual_messages_and_chat_token_hashes_checked": len(checked),
        "inference_manifest_sha256": file_hash(root / "inference-manifest.json"),
        "generation_plan_sha256": file_hash(root / "generation-plan.jsonl"),
        "replies_sha256": file_hash(root / "replies.jsonl"),
    }
    if save:
        # Every audit is immutable; resume creates its own later audit.
        freeze_json(root / "verification" / f"generation-{time.time_ns()}.json", result)
    return result


def run(root, models, device, devices, phase, standard=STANDARD, parent=PARENT):
    workers = len(devices)
    entries = make_plan(root, models, device, workers, standard, parent)
    if phase == "smoke":
        selected, coverage = smoke_ids(cases(root))
        freeze_json(root / "smoke/selection.json", {"ids": selected, "coverage": coverage})
        entries = [row for row in entries if row["id"] in set(selected)]
        execute_entries(root, models, device, entries, "smoke", 0)
        return join(root, "smoke", 1)
    if not (root / "smoke/replies.jsonl").is_file():
        raise ValueError("Complete the real edge-case smoke before full generation")
    processes = []
    for slot, gpu in enumerate(devices):
        log_path = root / "runtime" / f"valid-part-{slot}-{time.time_ns()}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        stream = log_path.open("w", encoding="utf-8")
        command = [sys.executable, "-m", "acr.support_fit.dual_runner", "--run", str(root), "--models", str(models),
                   "--standard", str(standard), "--parent", str(parent), "--device", "cuda:0",
                   "worker", "--slot", str(slot)]
        environment = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}
        processes.append((slot, subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT, env=environment), stream, log_path))
    failures = []
    for slot, process, stream, path in processes:
        code = process.wait()
        stream.close()
        if code:
            failures.append({"slot": slot, "returncode": code, "log": str(path)})
    if failures:
        raise RuntimeError(f"Explicit generation worker failures: {failures}")
    join(root, "valid", workers)
    return verify(root, models, standard, parent, save=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, default=ROOT)
    cli.add_argument("--models", type=Path, default=DEFAULT_MODEL_ROOT)
    cli.add_argument("--standard", type=Path, default=STANDARD)
    cli.add_argument("--parent", type=Path, default=PARENT)
    cli.add_argument("--device", default="cuda:0")
    cli.add_argument("--devices", default="0,1,2,3", help="Physical GPUs; one cache writer per full request")
    commands = cli.add_subparsers(dest="command", required=True)
    for name in ("pools", "smoke", "run", "verify"):
        commands.add_parser(name)
    worker = commands.add_parser("worker")
    worker.add_argument("--slot", type=int, required=True)
    args = cli.parse_args()
    if args.command == "pools":
        result = {"pools": len(build_pools(args.run, args.models, args.device, args.standard, args.parent))}
    elif args.command in {"smoke", "run"}:
        devices = [part.strip() for part in args.devices.split(",") if part.strip()]
        if not devices or len(set(devices)) != len(devices):
            raise ValueError("Distinct physical GPUs are required")
        result = run(args.run, args.models, args.device, devices,
                     "smoke" if args.command == "smoke" else "valid", args.standard, args.parent)
        if isinstance(result, list):
            result = {"smoke_outputs": len(result), "status": "all successful nonempty"}
    elif args.command == "worker":
        _check_inputs(args.run, args.models, args.standard, args.parent)
        plan, manifest = _load_plan(args.run)
        if not 0 <= args.slot < manifest["workers"]:
            raise ValueError("Worker slot outside frozen plan")
        result = execute_entries(args.run, args.models, args.device,
                                 [row for row in plan if row["worker"] == args.slot], "valid", args.slot)
        result = {"outputs": len(result), "slot": args.slot}
    else:
        result = verify(args.run, args.models, args.standard, args.parent, save=False)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
