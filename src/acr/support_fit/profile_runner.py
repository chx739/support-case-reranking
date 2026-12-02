"""Run and replay the five user-information arms on the fixed ESConv case pools."""

import argparse
from collections import Counter
from contextlib import contextmanager
import fcntl
from functools import partial
from importlib.metadata import version as package_version
import json
import os
from pathlib import Path
import subprocess
import time

from ..io import digest, file_hash, freeze_json, freeze_jsonl, read_json, read_jsonl
from ..pipeline import generation_request
from ..run import DEFAULT_MODEL_ROOT
from ..runtime import local_tokenizer, model_fingerprint
from . import profile_data, profile_prompts
from .dual_runner import NAMESPACE as GENERATION, request_identity, seed_exact_cache, validated_cache
from .methods import rank_prompt
from .ranking_v2 import finish_rank, parse_rank, rank_batch, repair_context
from .runner import ProfiledEngine, _rank_payload
from .standard_benchmark import _request

ROOT = Path("experiments/support-profile-rerank-v1")
STANDARD = Path("experiments/support-fit-standard-eval-v1")
RANK = "support-fit-v1/P/ranking"
VERSION = "support-profile-rerank-v1"
METHODS = ("baseline", "pal", "spin", "care", "ag_ctr2")
OUTPUTS = ("representations.jsonl", "rankings.jsonl", "generation-plan.jsonl", "replies.jsonl")
SOURCES = ("profile_data.py", "profile_prompts.py", "profile_runner.py", "profile_metrics.py",
           "dual_runner.py", "ranking_v2.py", "methods.py", "runner.py")


def protected(root):
    root = root.resolve()
    original = ("support-fit-standard-eval-v1", "support-fit-pilot-v1", "support-fit-v2",
                "esconv-dual-valid-v1", "ambivalence-pilot-20261117", "support-fit-care-kernel-audit-v1")
    frozen = [(STANDARD.parent / name).resolve() for name in original]
    def overlaps(path):
        return any(path.is_relative_to(old) or old.is_relative_to(path) for old in frozen)

    if overlaps(root) or any(overlaps(p.resolve()) for p in root.rglob("*") if p.is_symlink()):
        raise ValueError("Choose an independent output directory outside the original experiments.")


def require_reviewed_commit(commit):
    current = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    paths = [f"src/acr/support_fit/{name}" for name in SOURCES if name.startswith("profile_")]
    paths.extend(str(ROOT / name) for name in ("protocol.json", "verification/stage-one-acceptance.json",
                                                "verification/frozen-input-fingerprints.json"))
    execution_paths = ["src", "pyproject.toml", "requirements-standard-metrics.lock", *paths]
    changes = subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=all", "--", *execution_paths], text=True)
    if commit != current or changes:
        raise ValueError("The approved commit and its execution code and configuration must match the working tree.")
    committed = subprocess.check_output(["git", "ls-tree", "--name-only", current, "--", *paths], text=True)
    if set(committed.splitlines()) != set(paths):
        raise ValueError("The approved commit does not contain all five-arm implementation files.")
    return current


def source_hashes():
    package = Path(__file__).parent
    files = [*(package / name for name in SOURCES), package.parent / "pipeline.py", package.parent / "runtime.py",
             package.parent / "state.py", package.parent / "io.py"]
    return {path.name: file_hash(path) for path in files}


def dry_run_directory(root):
    return Path(root) / "review-dry-runs" / digest(source_hashes())


def identity(engine, messages, tokenizer, checkpoint, budget, namespace):
    _, request, tokens = request_identity(engine, messages, tokenizer, checkpoint, budget)
    request["cache_namespace"] = namespace
    return digest(request), request, tokens


def _cache(root, key):
    return root / "inference/cache" / key[:2] / f"{key}.json"


class Execution:
    """Bind exact request plans and measure actual cache writes for each phase attempt."""

    def __init__(self, root, directory, engine, tokenizer, checkpoint, historical=None):
        self.root, self.directory, self.engine = root, directory, engine
        self.tokenizer, self.checkpoint = tokenizer, checkpoint
        self.historical = historical

    def infer(self, phase, inputs, *, max_tokens, cache_namespace):
        if not inputs:
            return {}
        requests, mapping = {}, {}
        for label, messages in inputs.items():
            key, request, tokens = identity(self.engine, messages, self.tokenizer, self.checkpoint,
                                            max_tokens, cache_namespace)
            requests.setdefault(key, request)
            mapping[label] = {"cache_key": key, "input_tokens": tokens}
        directory = self.directory / "requests" / phase
        freeze_jsonl(directory / "plan.jsonl", [{"label": label, **entry} for label, entry in mapping.items()])
        freeze_jsonl(directory / "request-inputs.jsonl", [
            {"cache_key": key, "request": request} for key, request in requests.items()
        ])
        freeze_json(directory / "request-policy.json", {"max_new_tokens": max_tokens, "namespace": cache_namespace})
        before = {key for key in requests if _cache(self.root, key).is_file()}
        eligible = {}
        if self.historical is not None and (cache_namespace == GENERATION or cache_namespace.startswith(RANK)):
            for key, request in requests.items():
                path = _cache(self.historical, key)
                if not path.is_file():
                    continue
                old = _request(self.historical, key)
                if old["request"] != request:
                    raise ValueError("Old cache key has different complete request data.")
                if old["status"] == "ok" and old["raw"].strip():
                    eligible[key] = request
        imports = seed_exact_cache(self.root, self.historical, eligible) if eligible else []
        freeze_json(directory / "historical-imports.json", imports)
        old_keys = set(eligible)
        missing = set(requests) - before - old_keys
        attempt = directory / "attempts" / str(time.time_ns())
        started = time.perf_counter()
        freeze_json(attempt / "started.json", {"missing_before": sorted(missing),
                                               "old_cache_introduced": sorted(old_keys - before)})
        try:
            output = self.engine.infer(f"{VERSION}/{self.directory.name}/{phase}", inputs,
                                       max_tokens=max_tokens, cache_namespace=cache_namespace)
            if output.keys() != inputs.keys():
                raise ValueError("Inference did not return the full request matrix.")
            for label, row in output.items():
                key = mapping[label]["cache_key"]
                if (row["cache_key"] != key or row["request"] != requests[key]
                        or row["input_tokens"] != mapping[label]["input_tokens"]):
                    raise ValueError("Engine record differs from the complete planned request.")
            state = {"status": "complete"}
        except BaseException as exc:
            state = {"status": "failed", "error": type(exc).__name__}
            raise
        finally:
            state.update(new_request_keys=sorted(key for key in missing if _cache(self.root, key).is_file()),
                         wall_seconds=time.perf_counter() - started)
            freeze_json(attempt / "finished.json", state)
        return output


class Replay:
    """Rebuild every stage from saved responses, without constructing an inference engine."""

    def __init__(self, cache_root, directory, tokenizer, checkpoint, config, signature):
        self.cache_root, self.directory = cache_root, directory
        self.tokenizer, self.checkpoint, self.config = tokenizer, checkpoint, config
        self.signature = signature

    def infer(self, phase, inputs, *, max_tokens, cache_namespace):
        file = self.directory / "requests" / phase / "plan.jsonl"
        if not inputs:
            if file.exists():
                raise ValueError(f"Unexpected additional phase {phase}.")
            return {}
        plan = read_jsonl(file)
        if list(inputs) != [row["label"] for row in plan]:
            raise ValueError(f"Replayed request labels changed for {phase}.")
        policy = read_json(file.with_name("request-policy.json"))
        if policy != {"max_new_tokens": max_tokens, "namespace": cache_namespace}:
            raise ValueError(f"Replayed budget or namespace changed for {phase}.")
        for item in read_json(file.with_name("historical-imports.json")):
            if (file_hash(item["source"]) != item["sha256"]
                    or file_hash(_cache(self.cache_root, item["cache_key"])) != item["sha256"]):
                raise ValueError(f"Historical cache bytes changed for {phase}.")
        output = {}
        records = read_jsonl(file.with_name("request-inputs.jsonl"))
        unique = {row["cache_key"]: row["request"] for row in records}
        if len(unique) != len(records) or unique.keys() != {row["cache_key"] for row in plan}:
            raise ValueError(f"Recorded unique requests differ for {phase}.")
        for entry in plan:
            label, key = entry["label"], entry["cache_key"]
            path = _cache(self.cache_root, key)
            row = validated_cache(path, key) if cache_namespace == GENERATION else read_json(path)
            ids = self.tokenizer.apply_chat_template(inputs[label], tokenize=True, add_generation_prompt=True)
            request = row["request"]
            expected = {"format": 1, "messages": inputs[label], "chat_ids_sha256": digest(ids),
                        "max_new_tokens": max_tokens, "cache_namespace": cache_namespace,
                        "checkpoint": self.checkpoint["sha256"],
                        "generation_config_sha256": self.checkpoint["files"].get("generation_config.json"),
                        "batch": self.config["batch"], "precision": self.config["precision"],
                        "decoding": self.config["decoding"], **self.signature}
            if (row["cache_key"] != key or digest(request) != key or row["input_tokens"] != len(ids)
                    or entry["input_tokens"] != len(ids) or request != expected or unique[key] != request):
                raise ValueError(f"Replayed request differs for {phase}/{label}.")
            output[label] = row
        return output


def representations(inference, transport, tokenizer):
    def extract(stage, inputs):
        spec = profile_prompts.EXTRACTION_STAGES[stage]
        outputs = transport.infer("extract/" + stage, inputs, max_tokens=spec.max_tokens,
                                  cache_namespace=f"{VERSION}/extract/{stage}/{spec.version}")
        return {case_id: {"request_key": row["cache_key"], "truncated": row["truncated"],
                          **profile_prompts.parse_extraction(stage, row["raw"], messages=inputs[case_id])}
                for case_id, row in outputs.items()}

    cores = extract("spin_core", {
        row["case"]["id"]: profile_prompts.extraction_prompt("spin_core", pal_text=row["pal"]["text"])
        for row in inference if row["pal"]["text"] is not None
    })
    stages = {}
    for stage in ("spin_state", "care", "ag"):
        inputs = {}
        for row in inference:
            case = row["case"]
            kwargs = {"turns": row["visible_history"],
                      "current_user_block_turn_ids": case["current_user_block_turn_ids"]}
            if stage == "spin_state":
                kwargs["core"] = cores.get(case["id"], {}).get("value")
            inputs[case["id"]] = profile_prompts.extraction_prompt(stage, **kwargs)
        stages[stage] = extract(stage, inputs)
    seen = []
    for method in METHODS:
        for row in inference:
            case_id = row["case"]["id"]
            if method == "baseline":
                value, detail = None, {"status": "not_applicable"}
            elif method == "pal":
                value = row["pal"]["text"]
                detail = {"status": "present" if value is not None else "missing_history",
                          "missing_reason": row["pal"]["missing_reason"]}
            else:
                stage = {"spin": "spin_state", "care": "care", "ag_ctr2": "ag"}[method]
                detail = dict(stages[stage][case_id])
                value = detail["value"]
                if method == "spin":
                    detail["core"] = cores.get(case_id, {"status": "skipped_missing_pal",
                                                          "missing_reason": row["pal"]["missing_reason"]})
            seen.append({"id": case_id, "method": method, "in_pal_subset": row["in_pal_subset"],
                         "extraction": detail, **profile_prompts.render_representation(value, tokenizer)})
    return seen


def rank_cases(inference_by_id, reps, transport, config):
    prompts = {}
    for rep in reps:
        case = inference_by_id[rep["id"]]
        label = (rep["method"], rep["id"])
        prompts[label] = partial(profile_prompts.profile_rank_prompt, case["case"]["turns"],
                                 _rank_payload(case["pool"]), user_information=rep["user_information"])
    # Engine mappings must be serializable and collision-free across method/target cells.
    labels = {f"{method}/{case_id}": (method, case_id) for method, case_id in prompts}
    ranks = rank_batch(transport, "ranking", RANK, {label: prompts[cell] for label, cell in labels.items()},
                       config["rank_tokens"])
    rows = []
    for label, rank in ranks.items():
        method, case_id = labels[label]
        pool = inference_by_id[case_id]["pool"]
        slots = {entry["slot"]: entry["candidate_id"] for entry in pool["presentation"]}
        ordered = ([slots[slot] for slot in rank["final"]["ranking"]] if not rank["fallback"] else
                   [row["id"] for row in pool["candidates"]])
        if len(ordered) != 8 or set(ordered) != set(slots.values()):
            raise ValueError("Ranking is not a permutation of the frozen eight cases.")
        rows.append({"id": case_id, "method": method, "ranking": ordered, "top3": ordered[:3],
                     "slot_to_candidate": slots, **rank})
    return rows


def generation_inputs(inference_by_id, rankings, tokenizer, config):
    inputs, plan = {}, []
    for rank in rankings:
        row = inference_by_id[rank["id"]]
        case = row["case"]
        candidates = {item["id"]: item for item in row["pool"]["candidates"]}
        selected = [candidates[key] for key in rank["top3"]]
        label = f"{rank['method']}/{rank['id']}"
        messages, metadata = generation_request(case, selected, "B", tokenizer, config)
        if metadata["extra_state_tokens"] != 0:
            raise ValueError("Generation must have a neutral input without additional state.")
        inputs[label] = messages
        plan.append({"label": label, "id": case["id"], "method": rank["method"],
                     "source_dialogue_id": case["source_dialogue_id"], "in_pal_subset": row["in_pal_subset"],
                     "selected_ids": rank["top3"], "ordered_display_sha256": digest([r["display"] for r in selected]),
                     "messages_sha256": digest(messages), **metadata})
    return inputs, plan


def generate(inference_by_id, rankings, transport, tokenizer, config, directory, *, replay=False):
    inputs, plan = generation_inputs(inference_by_id, rankings, tokenizer, config)
    # Write the logical generation plan before submitting any generation requests.
    write_rows(directory / "generation-plan.jsonl", plan, replay)
    outputs = transport.infer("generation", inputs, max_tokens=config["reply_tokens"], cache_namespace=GENERATION)
    replies = []
    for row in plan:
        record = outputs[row["label"]]
        if record["status"] != "ok" or not record["raw"].strip():
            raise ValueError(f"Explicit empty or failed generation for {row['label']}; see request cache.")
        replies.append({**row, "cache_key": record["cache_key"], "reply": record["raw"], "status": "ok",
                        "truncated": record["truncated"], "output_tokens": record["output_tokens"]})
    return replies


def write_rows(path, rows, replay):
    if replay:
        if read_jsonl(path) != rows:
            raise ValueError(f"Saved outputs differ from pure request replay: {path}.")
    else:
        freeze_jsonl(path, rows)


def execute(inference, transport, tokenizer, config, directory, *, replay=False):
    by_id = {row["case"]["id"]: row for row in inference}
    if len(by_id) != len(inference) or not by_id:
        raise ValueError("Expected unique, nonempty inference queries.")
    reps = representations(inference, transport, tokenizer)
    write_rows(directory / OUTPUTS[0], reps, replay)
    rankings = rank_cases(by_id, reps, transport, config)
    write_rows(directory / OUTPUTS[1], rankings, replay)
    replies = generate(by_id, rankings, transport, tokenizer, config, directory, replay=replay)
    index = {(row["method"], row["id"]): row for row in replies}
    indexed_rank = {(row["method"], row["id"]): row for row in rankings}
    if len(index) != len(replies) or set(index) != {(m, case_id) for m in METHODS for case_id in by_id}:
        raise ValueError("Missing or duplicate method-target output.")
    for case_id, case in by_id.items():
        if not case["in_pal_subset"]:
            base, pal = (index[method, case_id] for method in ("baseline", "pal"))
            a, b = (indexed_rank[method, case_id] for method in ("baseline", "pal"))
            if any(base[key] != pal[key] for key in ("selected_ids", "cache_key", "reply", "messages_sha256")):
                raise ValueError("Missing PAL must share exact baseline generation.")
            if any(a[key] != b[key] for key in ("first_request", "repair_request", "ranking")):
                raise ValueError("Missing PAL must share exact baseline ranking.")
    write_rows(directory / OUTPUTS[3], replies, replay)
    return replies


def stage_rows(root, stage):
    rows = profile_data.load_inference(root)
    if stage == "full":
        return rows
    selection = profile_data.load_smoke_ids(root)
    mapped = {row["case"]["id"]: row for row in rows}
    if len(selection) != len(set(selection)) or not selection:
        raise ValueError("Invalid fixed smoke membership.")
    return [mapped[key] for key in selection]


def verify_data_binding(root):
    """The initial receipt binds the data and protocol. Stage execution binds the reviewed code."""
    receipt = read_json(root / "verification/stage-one-acceptance.json")
    if (receipt["status"] != "READY_FOR_REVIEW"
            or receipt["data_manifest_sha256"] != file_hash(root / "data/manifest.json")
            or receipt["protocol_sha256"] != file_hash(root / "protocol.json")):
        raise ValueError("The execution protocol or frozen data differs from the stage-one review record.")


def config():
    return read_json(STANDARD / "protocol.json")["inference"]


def files_in_stage(directory, cache_root):
    outputs = {name: file_hash(directory / name) for name in OUTPUTS}
    plans, cache_keys = {}, set()
    for path in sorted((directory / "requests").rglob("plan.jsonl")):
        for name in ("plan.jsonl", "request-inputs.jsonl", "request-policy.json", "historical-imports.json"):
            other = path.with_name(name)
            plans[str(other.relative_to(directory))] = file_hash(other)
        cache_keys.update(row["cache_key"] for row in read_jsonl(path))
    return {"outputs_sha256": outputs, "request_plans_sha256": plans,
            "cache_sha256": {key: file_hash(_cache(cache_root, key)) for key in sorted(cache_keys)}}


def execution_spec(root, stage, reviewed_commit, checkpoint, signature):
    return {"version": VERSION, "stage": stage, "reviewed_commit": reviewed_commit,
            "data_manifest_sha256": file_hash(root / "data/manifest.json"),
            "protocol_sha256": file_hash(root / "protocol.json"), "source_sha256": source_hashes(),
            "checkpoint": checkpoint, "request_signature": signature}


def verify_execution_lock(directory, manifest, approved):
    path = directory / "execution-lock.json"
    if not path.is_file():
        raise ValueError("Real stage is missing its execution lock.")
    recorded = read_json(path)
    fields = ("version", "stage", "reviewed_commit", "data_manifest_sha256", "protocol_sha256",
              "source_sha256", "checkpoint", "request_signature")
    if (manifest["reviewed_commit"] != approved or not approved
            or recorded != {field: manifest[field] for field in fields}):
        raise ValueError("Real stage provenance differs from its starting execution lock or reviewed commit.")


def fresh_checkpoint(path):
    # The model may be replaced on disk during a long run; do not use the pre-run fingerprint.
    model_fingerprint.cache_clear()
    return model_fingerprint(path)


def stage_manifest(root, directory, cache_root, checkpoint, rows, stage, *, simulated, reviewed_commit, signature):
    return {
        "status": "complete", "simulated": simulated, "methods": list(METHODS),
        "query_ids": [row["case"]["id"] for row in rows],
        "reply_sha256": file_hash(directory / "replies.jsonl"),
        "rankings_sha256": file_hash(directory / "rankings.jsonl"),
        "representations_sha256": file_hash(directory / "representations.jsonl"),
        "plan_sha256": file_hash(directory / "generation-plan.jsonl"),
        **files_in_stage(directory, cache_root),
        **execution_spec(root, stage, reviewed_commit, checkpoint, signature),
    }


def cost(directory, cache_root):
    phases = {}
    for plan in sorted((directory / "requests").rglob("plan.jsonl")):
        phase = str(plan.parent.relative_to(directory / "requests"))
        mapping = read_jsonl(plan)
        keys = Counter(row["cache_key"] for row in mapping)
        old = {row["cache_key"] for row in read_json(plan.with_name("historical-imports.json"))}
        attempts = []
        wrote = Counter()
        starts = sorted(plan.parent.glob("attempts/*/started.json"))
        later_missing = set()
        for started in reversed(starts):
            missing = set(read_json(started)["missing_before"])
            finished = started.with_name("finished.json")
            if not finished.exists():
                persisted = sorted(key for key in missing - later_missing if _cache(cache_root, key).is_file())
                row = {"status": "interrupted_before_receipt", "new_request_keys": persisted,
                       "observed_only_from_cache": True}
            else:
                row = read_json(finished)
            attempts.append({"attempt": started.parent.name, **row})
            wrote.update(row["new_request_keys"])
            later_missing.update(missing)
        attempts.reverse()
        if any(key not in keys or count != 1 for key, count in wrote.items()):
            raise ValueError(f"Duplicated or foreign completed request writes for {phase}.")
        # The full stage shares the smoke cache. These requests incurred their
        # model cost during smoke, so include them once as existing cache hits.
        previous = set(keys) - old - wrote.keys()
        if any(not _cache(cache_root, key).is_file() for key in previous):
            raise ValueError(f"Missing prior-stage cache record for {phase}.")
        records = [read_json(_cache(cache_root, key)) for key in wrote]
        batches = {row["batch_key"]: row["batch_wall_s"] for row in records}
        phases[phase] = {
            "logical": len(mapping), "unique": len(keys),
            "historical_eligible_unique": len(old), "historical_eligible_logical": sum(keys[k] for k in old),
            "prior_stage_unique": len(previous), "prior_stage_logical": sum(keys[k] for k in previous),
            "shared_logical": len(mapping) - len(keys), "new_unique_recorded": len(wrote),
            "failed_attempts": sum(row["status"] != "complete" for row in attempts),
            "interrupted_persisted_unique": sum(len(row["new_request_keys"]) for row in attempts
                                               if row.get("observed_only_from_cache")),
            "cache_only_attempts": sum(row["status"] == "complete" and not row["new_request_keys"] for row in attempts),
            "new_input_tokens": sum(row["input_tokens"] for row in records),
            "new_output_tokens": sum(row["output_tokens"] for row in records),
            "new_batch_seconds": sum(batches.values()), "attempts": attempts,
        }
    return phases


@contextmanager
def exclusive(cache_root):
    cache_root.mkdir(parents=True, exist_ok=True)
    with (cache_root / "writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def real_run(root, stage, models, device, approved):
    approved = require_reviewed_commit(approved)
    protected(root)
    verify_data_binding(root)
    preserved(root)
    inputs = stage_rows(root, stage)
    directory = root / "runs" / stage
    cache_root = root / "real"
    if stage == "full":
        verify_stage(root, "smoke", models, reviewed_commit=approved)
    from .standard_benchmark import _check_gpu

    _check_gpu()
    options = config()
    expected = read_json(STANDARD / "model-manifest.json")["generator"]
    model_path = models / options["generator"]
    checkpoint = fresh_checkpoint(model_path)
    if checkpoint != expected:
        raise ValueError("The generator checkpoint differs from the original frozen model.")
    pinned = read_json(STANDARD / "environment-manifest.json")["packages"]
    engine = ProfiledEngine(cache_root / "inference", models, options, device, warmup=False)
    if any(engine.runtime[key] != pinned[key] for key in engine.runtime):
        raise ValueError("Use the frozen inference runtime.")
    signature = {"runtime": engine.runtime, "hardware": engine._hardware()}
    tokenizer = local_tokenizer(model_path)
    with exclusive(cache_root):
        require_reviewed_commit(approved)
        verify_data_binding(root)
        spec = execution_spec(root, stage, approved, checkpoint, signature)
        freeze_json(directory / "execution-lock.json", spec)
        marker = directory / "inference-manifest.json"
        before = read_json(marker) if marker.exists() else None
        if before is not None:
            verify_stage(root, stage, models, reviewed_commit=approved)
        transport = Execution(cache_root, directory, engine, tokenizer, checkpoint, STANDARD)
        try:
            outputs = execute(inputs, transport, tokenizer, options, directory)
        finally:
            engine.release()
        phases = cost(directory, cache_root)
        verify_data_binding(root)
        profile_data._artifact(root, "inference.jsonl")
        if stage == "smoke":
            profile_data._artifact(root, "smoke.json")
        end_signature = {"runtime": {name: package_version(name) for name in engine.runtime},
                         "hardware": engine._hardware()}
        current = stage_manifest(root, directory, cache_root, fresh_checkpoint(model_path), inputs, stage,
                                 simulated=False, reviewed_commit=approved, signature=end_signature)
        require_reviewed_commit(approved)
        verify_execution_lock(directory, current, approved)
        if any(current[field] != value for field, value in spec.items()):
            raise ValueError("Real stage inputs or environment changed during inference.")
        receipt = {"status": "complete", "logical_replies": len(outputs), "phases": phases}
        if before is not None:
            latest = [phase["attempts"][-1] for phase in phases.values()]
            if before != current or any(row["status"] != "complete" or row["new_request_keys"] for row in latest):
                raise ValueError("Completed inference recovery changed frozen outputs or launched new model requests.")
            receipt["recovery_new_model_calls"] = 0
        elif not (directory / "cost.json").exists():
            freeze_json(directory / "cost.json", receipt)
        freeze_json(marker, current)
        freeze_json(directory / "runs" / f"{time.time_ns()}.json", receipt)
    return {key: value for key, value in receipt.items() if key != "phases"}


def verify_stage(root, stage, models, *, reviewed_commit=None):
    verify_data_binding(root)
    directory = root / "runs" / stage
    cache_root = root / "real"
    manifest = read_json(directory / "inference-manifest.json")
    approved = require_reviewed_commit(manifest["reviewed_commit"] if reviewed_commit is None else reviewed_commit)
    verify_execution_lock(directory, manifest, approved)
    rows = stage_rows(root, stage)
    options = config()
    checkpoint = fresh_checkpoint(models / options["generator"])
    current = stage_manifest(root, directory, cache_root, checkpoint, rows, stage, simulated=False,
                             reviewed_commit=manifest["reviewed_commit"], signature=manifest["request_signature"])
    if current != manifest:
        raise ValueError("Frozen experiment inputs, code, outputs, or request provenance changed.")
    tokenizer = local_tokenizer(models / options["generator"])
    replay = Replay(cache_root, directory, tokenizer, checkpoint, options, manifest["request_signature"])
    execute(rows, replay, tokenizer, options, directory, replay=True)
    return manifest


def archive_audit(output_dir, inputs, inventory):
    """Check message identity and independently reconstruct archived v2 ranks."""
    v2 = STANDARD.parent / "support-fit-v2"
    source = v2 / "ranking-replay.jsonl"
    frozen = read_json(v2 / "ranking-replay-summary.json")
    if frozen["replay_sha256"] != file_hash(source):
        raise ValueError("The prior ranking replay no longer matches its manifest.")
    archived = {row["id"]: row for row in read_jsonl(source) if row["method"] == "P"}
    origins = {row["id"]: row for row in read_jsonl(STANDARD / "rankings/valid/P.jsonl")}
    if set(archived) != set(origins) or set(origins) != {r["case"]["id"] for r in inputs}:
        raise ValueError("Historical rank coverage differs from the frozen experiment.")
    checked_cache = {}

    def record(key):
        if key not in checked_cache:
            rel = str(_cache(Path("."), key))
            actual = file_hash(_cache(STANDARD, key))
            if inventory[STANDARD.name].get(rel) != actual:
                raise ValueError(f"Historical rank request bytes changed: {key}.")
            checked_cache[key] = _request(STANDARD, key)
        return checked_cache[key]

    counts = Counter()
    details = []
    for item in inputs:
        case, pool = item["case"], item["pool"]
        key = case["id"]
        old = origins[key]
        first = record(old["first_request"])
        repair = record(old["repair_request"]) if old["repair_request"] else None
        cards = _rank_payload(pool)
        initial = profile_prompts.profile_rank_prompt(case["turns"], cards)
        if initial != rank_prompt("P", case["turns"], cards) or initial != first["request"]["messages"]:
            raise ValueError(f"Initial baseline prompt differs from the archived P messages: {key}.")
        counts["first_message_matches"] += 1
        parsed = parse_rank(first["raw"])
        matching = None
        new_hash = None
        if not parsed["ranking_valid"]:
            counts["repair_needed"] += 1
            new = profile_prompts.profile_rank_prompt(case["turns"], cards, repair=repair_context(first, parsed))
            matching = repair is not None and new == repair["request"]["messages"]
            new_hash = digest(new)
            counts["repair_message_matches" if matching else "repair_message_differences"] += 1
        archived_rank = finish_rank(first, repair, archival=True)
        slots = {row["slot"]: row["candidate_id"] for row in pool["presentation"]}
        ranking = ([slots[s] for s in archived_rank["final"]["ranking"]] if not archived_rank["fallback"]
                   else [row["id"] for row in pool["candidates"]])
        if (ranking[:3] != archived[key]["v2_top3"] or archived_rank["fallback"] != archived[key]["fallback"]
                or old["ranking"][:3] != archived[key]["v1_top3"]):
            raise ValueError(f"Historical v2 replay differs at {key}.")
        counts["v1_fallback"] += old["fallback"]
        counts["archived_v2_fallback"] += archived_rank["fallback"]
        counts["archived_ordered_top3_changes"] += ranking[:3] != old["ranking"][:3]
        details.append({"id": key, "first_key": first["cache_key"], "first_messages_sha256": digest(initial),
                        "archived_repair_key": old["repair_request"], "new_repair_messages_sha256": new_hash,
                        "repair_needed": not parsed["ranking_valid"], "matching_repair_messages": matching})
    expected = {"first_message_matches": 2156, "repair_needed": 39, "repair_message_matches": 33,
                "repair_message_differences": 6, "v1_fallback": 122, "archived_v2_fallback": 34,
                "archived_ordered_top3_changes": 92}
    if counts != expected:
        raise ValueError(f"Frozen historical message audit differs from the expected counts: {counts}.")
    freeze_jsonl(output_dir / "archived-rank-audit.jsonl", details)
    return dict(counts)


class SimulatedEngine(ProfiledEngine):
    """Exercise the real planning, cache and response path without a model or CUDA."""

    def _hardware(self):
        return {"simulated": True}

    def _load(self, role):
        return None

    def _execute(self, role, tokenizer, chunk):
        for key, request, ids in chunk:
            namespace = request["cache_namespace"]
            if namespace.startswith(VERSION + "/extract/"):
                stage = namespace.split("/")[2]
                raw = profile_prompts.simulated_extraction(stage, request["messages"])
            elif namespace.startswith(RANK):
                payload = json.loads(request["messages"][-1]["content"])
                slots = [item["id"] for item in payload["candidates"]]
                raw = json.dumps({"ranking": slots[::-1] if "user_information" in payload else slots, "reasons": []})
            elif namespace == GENERATION:
                raw = "SIMULATED reply " + key[:16]
            else:
                raise ValueError(f"Unexpected simulated request namespace: {namespace}.")
            yield key, {"cache_key": key, "request": request, "raw": raw, "status": "ok",
                        "truncated": False, "input_tokens": len(ids),
                        "output_tokens": len(tokenizer.encode(raw, add_special_tokens=False)),
                        "batch_key": digest([row[0] for row in chunk]), "batch_size": len(chunk),
                        "batch_wall_s": 1.0}


def _inventory_fingerprints(inventory):
    return {name: {"files": len(entries), "content_sha256": digest(entries)}
            for name, entries in inventory.items()}


def _inventory(folder):
    return {str(path.relative_to(folder)): file_hash(path) for path in sorted(folder.rglob("*")) if path.is_file()}


def snapshot(root):
    """Recreate the local inventory from the original directories and committed aggregate digests."""
    protected(root)
    expected = read_json(root / "verification/frozen-input-fingerprints.json")
    inventory = {name: _inventory(STANDARD.parent / name) for name in expected}
    if _inventory_fingerprints(inventory) != expected:
        raise ValueError("The available historical archives differ from the stage-one inventory.")
    freeze_json(root / "verification/frozen-input-inventory.json", inventory)
    return {name: len(entries) for name, entries in inventory.items()}


def preserved(root):
    source = root / "verification/frozen-input-inventory.json"
    inventory = read_json(source)
    if _inventory_fingerprints(inventory) != read_json(root / "verification/frozen-input-fingerprints.json"):
        raise ValueError("The local historical inventory differs from the committed fingerprints.")
    for name, expected in inventory.items():
        folder = STANDARD.parent / name
        actual = _inventory(folder)
        if actual != expected:
            differences = sorted(set(expected) ^ set(actual) |
                                 {k for k in expected.keys() & actual.keys() if expected[k] != actual[k]})
            raise ValueError(f"Previously frozen input changed in {folder}: {differences[:8]}")
    return inventory


def dry_run(root, model_root):
    protected(root)
    review = dry_run_directory(root)
    inputs = profile_data.load_inference(root)
    inventory = preserved(root)
    historical = archive_audit(review, inputs, inventory)
    selection = stage_rows(root, "smoke")
    directory = review / "simulation"
    cache_root = directory
    options = config()
    model_path = model_root / options["generator"]
    checkpoint = read_json(STANDARD / "model-manifest.json")["generator"]
    tokenizer = local_tokenizer(model_path)
    core_keys = set()
    pal_lengths = []
    for row in inputs:
        profile = row["pal"]["text"]
        rendered = profile_prompts.render_representation(profile, tokenizer)
        if profile is None:
            if rendered["user_information"] is not None:
                raise ValueError("The PAL renderer inserted information for a missing profile.")
            continue
        core = profile_prompts.extraction_prompt("spin_core", pal_text=profile)
        if json.loads(core[-1]["content"]) != {"historical_profile": profile}:
            raise ValueError("SPIN stable-layer input escaped the historical PAL profile boundary.")
        core_keys.add(digest(core))
        pal_lengths.append(rendered["actual_tokens"])
    # Engine.infer hashes weights for request provenance. Its mock subclass never loads them.
    engine = SimulatedEngine(directory / "inference", model_root, options, "cpu")
    transport = Execution(cache_root, directory, engine, tokenizer, checkpoint)
    replies = execute(selection, transport, tokenizer, options, directory)
    signature = {"runtime": engine.runtime, "hardware": engine._hardware()}
    snapshot = files_in_stage(directory, cache_root)
    replay = Replay(cache_root, directory, tokenizer, checkpoint, options, signature)
    execute(selection, replay, tokenizer, options, directory, replay=True)
    execute(selection, transport, tokenizer, options, directory)
    phases = cost(directory, cache_root)
    if snapshot != files_in_stage(directory, cache_root) or any(
            phase["attempts"][-1]["new_request_keys"] for phase in phases.values()):
        raise ValueError("Simulated recovery must reuse the complete request cache.")
    freeze_json(directory / "inference-manifest.json",
                stage_manifest(root, directory, cache_root, checkpoint, selection, "smoke",
                               simulated=True, reviewed_commit=None, signature=signature))
    selected = next(row for row in selection if row["in_pal_subset"])
    example_id = selected["case"]["id"]
    reps = {(row["method"], row["id"]): row for row in read_jsonl(directory / OUTPUTS[0])}
    request_plan = {row["label"]: row["cache_key"] for row in read_jsonl(directory / "requests/ranking/plan.jsonl")}
    examples = []
    for method in METHODS:
        key = request_plan[f"{method}/{example_id}"]
        request = read_json(_cache(cache_root, key))["request"]
        examples.append({"method": method, "method_name": profile_prompts.METHOD_NAMES[method],
                         "query_id": example_id, "simulated_user_information": method in ("spin", "care", "ag_ctr2"),
                         "representation": reps[method, example_id]["user_information"],
                         "representation_tokens": reps[method, example_id]["actual_tokens"],
                         "chat_tokens": len(tokenizer.apply_chat_template(request["messages"], tokenize=True,
                                                                         add_generation_prompt=True)),
                         "request": request})
    freeze_json(review / "five-ranking-requests.json", examples)
    if (examples[0]["representation"] is not None or any(not row["representation"] for row in examples[1:])
            or any(row["representation_tokens"] > profile_prompts.PROFILE_TOKENS for row in examples)):
        raise ValueError("The five example requests do not demonstrate their planned representation boundaries.")
    extraction_examples = {}
    for path in (directory / "requests/extract").rglob("plan.jsonl"):
        for row in read_jsonl(path):
            if row["label"] == example_id:
                record = read_json(_cache(cache_root, row["cache_key"]))
                extraction_examples[path.parent.name] = {"request": record["request"], "simulated_output": record["raw"]}
    freeze_json(review / "extraction-requests.json", {"query_id": example_id, "stages": extraction_examples})
    freeze_json(review / "summary.json", {
        "status": "verified", "models_executed": 0, "source_sha256": source_hashes(),
        "data_manifest_sha256": file_hash(root / "data/manifest.json"),
        "previous_file_counts": {name: len(files) for name, files in inventory.items()}, "archived_checks": historical,
        "full_logical_targets": 5 * len(inputs), "pal_subset_logical_targets": 5 * sum(r["in_pal_subset"] for r in inputs),
        "missing_pal_omits_user_information": len(inputs) - len(pal_lengths),
        "spin_core_historical_only_prompts": len(pal_lengths), "spin_core_distinct_message_lists": len(core_keys),
        "max_pal_representation_tokens": max(pal_lengths),
        "simulated_logical_replies": len(replies), "simulated_queries": len(selection), "simulated_resume_new_requests": 0,
        "model_checkpoint_weights_loaded": 0,
    })
    return read_json(review / "summary.json")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", default=ROOT, type=Path)
    cli.add_argument("--models", default=DEFAULT_MODEL_ROOT, type=Path)
    commands = cli.add_subparsers(dest="action", required=True)
    commands.add_parser("dry-run")
    commands.add_parser("snapshot")
    commands.add_parser("preserve")
    plan = commands.add_parser("plan")
    plan.add_argument("--stage", choices=("smoke", "full", "simulation"), required=True)
    for action in ("run", "verify"):
        command = commands.add_parser(action)
        command.add_argument("--stage", choices=("smoke", "full"), required=True)
        command.add_argument("--reviewed-commit", required=action == "run")
        if action == "run":
            command.add_argument("--device", default="cuda:0")
    args = cli.parse_args()
    if args.action == "dry-run":
        result = dry_run(args.run, args.models)
    elif args.action == "snapshot":
        result = snapshot(args.run)
    elif args.action == "plan":
        simulated = args.stage == "simulation"
        directory = dry_run_directory(args.run) / "simulation" if simulated else args.run / "runs" / args.stage
        rows = stage_rows(args.run, "smoke" if simulated else args.stage)
        options = config()
        tokenizer = local_tokenizer(args.models / options["generator"])
        _, logical = generation_inputs({r["case"]["id"]: r for r in rows},
                                       read_jsonl(directory / "rankings.jsonl"), tokenizer, options)
        write_rows(directory / "generation-plan.jsonl", logical, replay=True)
        result = {"logical_requests": len(logical), "plan_sha256": file_hash(directory / "generation-plan.jsonl"),
                  "real_model_calls": 0}
    elif args.action == "preserve":
        result = {name: len(hashes) for name, hashes in preserved(args.run).items()}
    elif args.action == "verify":
        verified = verify_stage(args.run, args.stage, args.models, reviewed_commit=args.reviewed_commit)
        result = {"status": "verified", "scope": args.stage, "logical_replies": len(verified["query_ids"]) * len(METHODS)}
    else:
        result = real_run(args.run, args.stage, args.models, args.device, args.reviewed_commit)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
