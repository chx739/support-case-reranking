"""Resume the frozen support-fit methods on all official validation rounds."""

import argparse
import os
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from .. import retrieval
from ..io import digest, file_hash, freeze_bytes, freeze_json, freeze_jsonl, read_json, read_jsonl
from ..pipeline import generation_request
from ..run import DEFAULT_MODEL_ROOT
from ..runtime import local_tokenizer, model_fingerprint
from . import runner
from .data import load_pools, presentation
from .methods import analysis_prompt, merge_analysis, parse_analysis, parse_rank, rank_prompt
from .reporting import _csv, _method_cost, _phase_cost, verify_design
from .standard_replay import replay_parsed

ROOT = Path("experiments/support-fit-standard-eval-v1")
PARENT = Path("experiments/support-fit-pilot-v1")
STAGED = ("G", "M")
BENCHMARK_CODE = (
    "src/acr/support_fit/standard_benchmark.py",
    "src/acr/support_fit/standard_data.py",
    "src/acr/support_fit/standard_schedule.py",
    "src/acr/support_fit/standard_replay.py",
)
PARENT_FILES = (
    "README.md", "report.md", "protocol.json", "frozen-methods.json", "prompts-schema.json",
    "design-lock.json", "source_manifest.json", "queries.jsonl", "evaluation-manifest.json",
    "metrics.csv", "paired_comparisons.csv", "cost_per_method.csv", "cost.csv",
)
PARENT_DIRECTORIES = ("pools", "analyses", "rankings", "replies", "inference", "evaluation", "agent-reviews")


def parent_inventory(parent):
    paths = [parent / name for name in PARENT_FILES]
    for name in PARENT_DIRECTORIES:
        paths.extend(sorted(path for path in (parent / name).rglob("*") if path.is_file()))
    return {str(path.relative_to(parent)): file_hash(path) for path in paths}


def _configuration(root, parent):
    protocol = read_json(root / "protocol.json")
    source_protocol = read_json(parent / "protocol.json")
    frozen = read_json(parent / "frozen-methods.json")["behavior"]
    if protocol["parent_protocol_sha256"] != frozen["protocol_sha256"] or (
        file_hash(parent / "protocol.json") != frozen["protocol_sha256"]
    ):
        raise ValueError("The standard-evaluation protocol names a different parent freeze.")
    for field in ("inference", "retrieval", "methods", "seed"):
        if protocol[field] != source_protocol[field]:
            raise ValueError(f"Frozen parent {field} was changed.")
    code = {path: file_hash(path) for path in runner.BEHAVIOR_FILES}
    if code != frozen["code_sha256"]:
        raise ValueError("The current method source differs from the parent's frozen bytes.")
    runtime = {pkg: version(pkg) for pkg in frozen["runtime"]}
    if runtime != frozen["runtime"]:
        raise ValueError("Use the parent's frozen inference environment.")
    return protocol, frozen, runtime


def _fingerprints(root):
    return {
        "protocol_sha256": file_hash(root / "protocol.json"),
        "source_manifest_sha256": file_hash(root / "source_manifest.json"),
        "queries_sha256": file_hash(root / "queries.jsonl"),
        "benchmark_code_sha256": {path: file_hash(path) for path in BENCHMARK_CODE},
    }


def prepare(root, parent, models):
    protocol, parent_behavior, runtime = _configuration(root, parent)
    verify_design(parent)
    parent_source = read_json(parent / "source_manifest.json")
    source = read_json(root / "source_manifest.json")
    for key in ("train_library", "fixed_index"):
        if source[key]["sha256"] != parent_source[key]["sha256"] or file_hash(source[key]["path"]) != source[key]["sha256"]:
            raise ValueError(f"Existing train retrieval input mismatch: {key}")
    inventory = parent_inventory(parent)
    for key, expected in (("queries.jsonl", "query_sha256"), ("source_manifest.json", "source_manifest_sha256")):
        if inventory[key] != parent_behavior[expected]:
            raise ValueError(f"Parent artifact no longer matches the inference freeze: {key}")
    freeze_json(root / "parent-manifest.json", {"root": str(parent.resolve()), "files": inventory})
    checkpoints = {role: model_fingerprint(models / protocol["inference"][role]) for role in ("generator", "retriever")}
    if any(item != parent_behavior["model_checkpoints"][role] for role, item in checkpoints.items()):
        raise ValueError("Local model fingerprints differ from the frozen parent models.")
    freeze_json(root / "model-manifest.json", checkpoints)
    freeze_json(root / "environment-manifest.json", {
        "python": sys.version.split()[0],
        "packages": {**runtime, "safetensors": version("safetensors")},
    })
    fingerprints = _fingerprints(root)
    lock_path = root / "code-manifest.json"
    if lock_path.exists():
        old = read_json(lock_path)
        if any(old[key] != value for key, value in fingerprints.items()):
            raise ValueError("New benchmark code or inputs changed after preparation.")
    else:
        freeze_json(lock_path, {
            **fingerprints, "parent_behavior_sha256": digest(parent_behavior),
            "parent_frozen_git_commit": read_json(parent / "frozen-methods.json")["git_commit"],
            "git_head_at_preparation": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        })
    # Copy previously recorded requests to the independent cache. Engine.infer accepts only
    # actual key matches, including checkpoint, messages, runtime, decoding, and namespace.
    for name, expected_hash in inventory.items():
        if not name.startswith("inference/cache/"):
            continue
        source_path = parent / name
        row = read_json(source_path)
        key = source_path.stem
        if row["cache_key"] != key or digest(row["request"]) != key or file_hash(source_path) != expected_hash:
            raise ValueError(f"Invalid parent cache record {source_path}")
        dest = root / name
        if not dest.exists():
            freeze_bytes(dest, source_path.read_bytes())
        elif file_hash(dest) != expected_hash:
            raise ValueError(f"Seeded cache bytes differ: {dest}")
    freeze_json(root / "cache-seed.json", {
        "parent_files": sum(path.startswith("inference/cache/") for path in inventory),
        "policy": "Copied by verified content key; no shared writable parent artifacts.",
    })


def _verify_configuration(root, parent, models):
    protocol, _, _ = _configuration(root, parent)
    frozen = read_json(root / "code-manifest.json")
    if any(frozen[key] != value for key, value in _fingerprints(root).items()):
        raise ValueError("Source, protocol or orchestration changed after preparation.")
    for role, record in read_json(root / "model-manifest.json").items():
        if str((models / protocol["inference"][role]).resolve()) != record["path"]:
            raise ValueError("The selected checkpoint path differs from the model manifest.")
    return protocol


class WorkerEngine(runner.ProfiledEngine):
    def __init__(self, root, models, config, phase, stage, slot, *, partition_requests=False):
        super().__init__(root / "inference", models, config, "cuda:0")
        self.job = root / "runtime" / phase / stage / f"part-{slot}"
        self.suffix = f"/part-{slot}" if partition_requests else ""
        self.expected_model = read_json(root / "model-manifest.json")["generator"]

    def _load(self, role):
        if self.loaded_role == role:
            return
        import torch

        started = time.perf_counter()
        super()._load(role)
        torch.cuda.synchronize(self.device)
        freeze_json(self.job / f"load-{time.time_ns()}.json", {
            "role": role, "load_seconds": time.perf_counter() - started,
            "device": os.environ["CUDA_VISIBLE_DEVICES"],
            "allocated_bytes": torch.cuda.memory_allocated(self.device),
        })

    def infer(self, phase, inputs, *args, **kwargs):
        if inputs and model_fingerprint(self.paths["generator"]) != self.expected_model:
            raise ValueError("The Qwen checkpoint files changed after preparation.")
        return super().infer(phase + self.suffix, inputs, *args, **kwargs)


def _check_gpu():
    import torch

    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not visible or "," in visible or torch.cuda.device_count() != 1:
        raise ValueError("Give each GPU worker exactly one CUDA_VISIBLE_DEVICES device.")
    torch.cuda.init()


def _cases(root, phase):
    from .standard_data import load_cases

    cases = load_cases(root)
    return cases if phase == "valid" else [row for row in cases if row["smoke"]]


def build_pools(root, cases, models, protocol):
    import torch

    target = root / "pools" / "valid"
    if (target / "manifest.json").exists():
        return load_pools(root, cases, "valid")
    source = read_json(root / "source_manifest.json")
    library = source["train_library"]
    index = source["fixed_index"]
    if file_hash(index["path"]) != index["sha256"]:
        raise ValueError("Fixed retrieval index has changed.")
    timing = {}
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats("cuda:0")

    class TimedBGE(retrieval.BGE):
        def __init__(self, *args, **kwargs):
            start = time.perf_counter()
            super().__init__(*args, **kwargs)
            torch.cuda.synchronize(self.device)
            timing["model_load_seconds"] = time.perf_counter() - start

        def encode(self, *args, **kwargs):
            start = time.perf_counter()
            result = super().encode(*args, **kwargs)
            torch.cuda.synchronize(self.device)
            timing["query_encode_seconds"] = time.perf_counter() - start
            return result

    config = {"inference": {key: protocol["inference"][key] for key in ("generator", "retriever", "example_tokens")},
              "retrieval": protocol["retrieval"]}
    with TemporaryDirectory(dir=root) as scratch, patch.object(retrieval, "BGE", TimedBGE):
        rows = retrieval.freeze_pools(scratch, cases, library=library["path"], library_hash=library["sha256"],
                                      prior_index=index["path"], model_root=models, protocol=config, device="cuda:0")
        manifest = read_json(Path(scratch) / "pools/manifest.json")
    for row in rows:
        row["presentation"] = presentation(source["seed"], row["id"], row["candidates"])
    freeze_jsonl(target / "fixed-pools.jsonl", rows)
    freeze_json(root / "runtime" / "retrieval.json", {
        **timing, "wall_seconds": time.perf_counter() - started, "queries": len(cases),
        "device": os.environ["CUDA_VISIBLE_DEVICES"],
        "peak_allocated_bytes": torch.cuda.max_memory_allocated("cuda:0"),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved("cuda:0"),
    })
    freeze_json(target / "manifest.json", {
        **manifest, "cohort": "valid", "pools_sha256": digest(rows),
        "source_manifest_sha256": file_hash(root / "source_manifest.json"),
        "bge_query_window_truncated": sum(row["bge_query_window_truncated"] for row in rows),
        "top8_display_truncated": sum(item["display_truncated"] for row in rows for item in row["candidates"]),
        "blocked_train_sources_by_query": sum(len(case["excluded_candidate_source_ids"]) for case in cases),
    })
    return load_pools(root, cases, "valid")


def group_slots(signatures, count):
    """Schedule each indistinguishable prompt group to one cache writer."""
    groups = {value: i % count for i, value in enumerate(sorted(set(signatures.values())))}
    return {key: groups[value] for key, value in signatures.items()}


def _displays(cases, pools):
    return {digest(row["display"]): row["display"] for case in cases for row in pools[case["id"]]["candidates"]}


def precache(root, phase, cases, pools, config, count, slot, engine):
    displays = _displays(cases, pools)
    for method in STAGED:
        assigned = group_slots({key: digest(analysis_prompt(method, "B", text)) for key, text in displays.items()}, count)
        selected = {key: value for key, value in displays.items() if assigned[key] == slot}
        rows = runner._parse_phase(
            engine, f"{phase}/{method}/B-precompute", f"{runner.SCHEMA}/{method}/B", selected,
            lambda value, **kwargs: analysis_prompt(method, "B", value, **kwargs),
            lambda raw, value: parse_analysis(method, "B", raw, value),
            config["candidate_analysis_tokens"], merge=merge_analysis,
        )
        freeze_jsonl(root / "candidate-precache" / phase / f"{method}-{slot}.jsonl",
                     ({"display_sha256": key, **row} for key, row in rows.items()))


def _merge_rows(paths, key, order):
    indexed = {}
    for path in paths:
        for row in read_jsonl(path):
            value = row[key]
            if value in indexed:
                raise ValueError(f"Duplicate execution record for {value}.")
            indexed[value] = row
    if set(indexed) != set(order):
        raise ValueError(f"Unexpected execution coverage for {key}.")
    return [indexed[value] for value in order]


def _rank_worker(root, phase, slot):
    return root / "rank-parts" / phase / f"part-{slot}"


def _check_precache(root, phase, cases, pools, count):
    displays = _displays(cases, pools)
    for method in STAGED:
        _merge_rows([root / "candidate-precache" / phase / f"{method}-{i}.jsonl" for i in range(count)],
                    "display_sha256", displays)


def rank(root, phase, cases, pools, config, count, slot, engine):
    _check_precache(root, phase, cases, pools, count)
    signatures = {case["id"]: digest(analysis_prompt("G", "A", case["turns"])) for case in cases}
    assignments = group_slots(signatures, count)
    subset = [case for case in cases if assignments[case["id"]] == slot]
    args = SimpleNamespace(run=_rank_worker(root, phase, slot), cohort=phase, device=os.environ["CUDA_VISIBLE_DEVICES"])
    for method in runner.METHODS:
        runner.run_ranker(args, config, subset, pools, method, engine)


def join_ranks(root, phase, cases, pools, count):
    case_ids = [case["id"] for case in cases]
    workers = [_rank_worker(root, phase, i) for i in range(count)]
    ranks = root / "rankings" / phase
    analyses = root / "analyses" / phase
    for method in runner.METHODS:
        freeze_jsonl(ranks / f"{method}.jsonl", _merge_rows(
            [worker / "rankings" / phase / f"{method}.jsonl" for worker in workers], "id", case_ids,
        ))
        if method in STAGED:
            freeze_jsonl(analyses / f"{method}-A.jsonl", _merge_rows(
                [worker / "analyses" / phase / f"{method}-A.jsonl" for worker in workers], "id", case_ids,
            ))
            freeze_jsonl(analyses / f"{method}-B.jsonl", _merge_rows(
                [root / "candidate-precache" / phase / f"{method}-{i}.jsonl" for i in range(count)],
                "display_sha256", _displays(cases, pools),
            ))


def _request(root, key):
    item = read_json(root / "inference" / "cache" / key[:2] / f"{key}.json")
    if item["cache_key"] != key or digest(item["request"]) != key:
        raise ValueError(f"Invalid recorded request {key}")
    return item


def verify(root, phase, cases, pools, config, models):
    case_map = {row["id"]: row for row in cases}
    result = read_jsonl(root / "replies" / f"{phase}.jsonl")
    runner._check_matrix(cases, result)
    lookup = {(row["method"], row["id"]): row for row in result}
    tokenizer = local_tokenizer(models / config["generator"])
    model = read_json(root / "model-manifest.json")["generator"]
    if model_fingerprint(models / config["generator"]) != model:
        raise ValueError("The Qwen checkpoint files changed after preparation.")
    runtime = read_json(root / "environment-manifest.json")["packages"]
    expected_runtime = {key: runtime[key] for key in ("torch", "transformers", "tokenizers", "accelerate", "safetensors")}
    counts = {"queries": len(cases), "replies": len(result), "unique_generation_requests": len({r["cache_key"] for r in result}),
              "rank_requests_checked": 0, "analysis_requests_checked": 0, "fallbacks": {}, "empty": {}, "truncated": {}}

    def load(key):
        return _request(root, key)

    validated_tokenizations = set()

    def check_request(item, messages, namespace, budget):
        request = item["request"]
        expected = {"messages": messages, "cache_namespace": namespace, "max_new_tokens": budget,
                    "checkpoint": model["sha256"], "generation_config_sha256": model["files"].get("generation_config.json"),
                    "batch": config["batch"], "precision": config["precision"], "decoding": config["decoding"],
                    "runtime": expected_runtime, "format": 1}
        if any(request[key] != value for key, value in expected.items()):
            raise ValueError(f"Recorded request differs from frozen {namespace} construction.")
        if item["cache_key"] not in validated_tokenizations:
            ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
            if request["chat_ids_sha256"] != digest(ids) or item["input_tokens"] != len(ids):
                raise ValueError(f"Recorded tokenization differs from frozen {namespace} construction.")
            validated_tokenizations.add(item["cache_key"])

    for method in runner.METHODS:
        user, examples = {}, {}
        counts["fallbacks"][method] = counts["empty"][method] = counts["truncated"][method] = 0
        if method in STAGED:
            displays = _displays(cases, pools)
            for stage, key, inputs, values, budget in (
                ("A", "id", {k: v["turns"] for k, v in case_map.items()}, user, config["query_analysis_tokens"]),
                ("B", "display_sha256", displays, examples, config["candidate_analysis_tokens"]),
            ):
                for row in _merge_rows([root / "analyses" / phase / f"{method}-{stage}.jsonl"], key, inputs):
                    value = inputs[row[key]]
                    extracted, requests = replay_parsed(
                        load, check_request, row, f"{runner.SCHEMA}/{method}/{stage}",
                        lambda **kw: analysis_prompt(method, stage, value, **kw),
                        lambda raw: parse_analysis(method, stage, raw, value), budget, merge=merge_analysis,
                    )
                    counts["analysis_requests_checked"] += requests
                    values[row[key]] = extracted["value"]
        ranks = _merge_rows([root / "rankings" / phase / f"{method}.jsonl"], "id", case_map)
        for row in ranks:
            case_id = row["id"]
            case = case_map[case_id]
            pool = pools[case_id]
            baseline = [item["id"] for item in pool["candidates"]]
            ranked = row["ranking"]
            if method == "N0":
                expected = []
            elif method == "B" or row["fallback"]:
                expected = baseline
            else:
                by_alias = {item["slot"]: item["candidate_id"] for item in pool["presentation"]}
                expected = [by_alias[slot] for slot in row["final"]["ranking"]]
            if ranked != expected or (method != "N0" and (len(ranked) != 8 or set(ranked) != set(baseline))):
                raise ValueError(f"Invalid frozen ranking {method}/{case_id}.")
            if method not in ("N0", "B"):
                payload = runner._rank_payload(pool)
                sidecars = {x["id"]: examples[digest(x["display"])] for x in payload} if method in STAGED else None
                _, requests = replay_parsed(
                    load, check_request, row, f"{runner.SCHEMA}/{method}/ranking",
                    lambda **kw: rank_prompt(method, case["turns"], payload, query_analysis=user.get(case_id),
                                             candidate_analyses=sidecars, **kw),
                    lambda raw: parse_rank(raw, [item["slot"] for item in pool["presentation"]]),
                    config["rank_tokens"],
                )
                counts["rank_requests_checked"] += requests
            reply = lookup[method, case_id]
            cache = _request(root, reply["cache_key"])
            by_id = {item["id"]: item for item in pool["candidates"]}
            selected = ranked[:3]
            messages, metadata = generation_request(case, [by_id[key] for key in selected], "B", tokenizer, config)
            if reply["ranking"] != ranked or reply["selected_ids"] != selected or any(reply[k] != v for k, v in metadata.items()):
                raise ValueError(f"Reply input mismatch {method}/{case_id}.")
            check_request(cache, messages, runner.SCHEMA + "/generation", config["reply_tokens"])
            if reply["reply"] != (cache["raw"] or None) or reply["truncated"] != cache["truncated"]:
                raise ValueError(f"Recorded generation mismatch {method}/{case_id}.")
            counts["fallbacks"][method] += row["fallback"]
            counts["empty"][method] += not bool(reply["reply"])
            counts["truncated"][method] += reply["truncated"]
    counts["reply_sha256"] = file_hash(root / "replies" / f"{phase}.jsonl")
    counts["unique_tokenizations_replayed"] = len(validated_tokenizations)
    if phase == "smoke24" and any(counts["empty"].values()):
        raise ValueError("Smoke requires all 144 actual replies. Inspect empty generation requests.")
    freeze_json(root / "verification" / f"{phase}.json", counts)
    return counts


def cost(root, *, save=True):
    phases = [_phase_cost(root, path) for path in sorted((root / "inference" / "requests").rglob("timing.json"))]
    for row in phases:
        stage = row["stage"]
        row["cache_projection"] = stage.startswith("B/")  # rank workers hydrate already prepared analyses
        if row["cache_projection"] and row["new_requests"]:
            raise ValueError("Rank workers unexpectedly recomputed candidate analysis.")
    methods = _method_cost(root, [row for row in phases if not row["cache_projection"]])
    if save:
        _csv(root / "cost.csv", phases)
        _csv(root / "cost_per_method.csv", methods)
        freeze_json(root / "cost_report.json", {
            "retrieval": read_json(root / "runtime/retrieval.json"),
            "load_attempts": [read_json(path) for path in sorted((root / "runtime").glob("*/*/part-*/load-*.json"))],
            "worker_attempts": [read_json(path) for path in sorted((root / "runtime").glob("*/*/part-*/attempt-*.json"))],
            "qwen_batch_seconds_exclude_checkpoint_loading": True,
            "candidate_cache_projection_excluded_from_method_cost": True,
        })
    return phases, methods


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT)
    parser.add_argument("--parent", type=Path, default=PARENT)
    parser.add_argument("--models", type=Path, default=DEFAULT_MODEL_ROOT)
    parser.add_argument("--phase", choices=("smoke24", "valid"), default="smoke24")
    parser.add_argument("--slot", type=int, default=0)
    parser.add_argument("command", choices=("prepare", "check-parent", "pools", "precache", "ranks", "join-ranks",
                                             "replies", "join-replies", "verify", "cost"))
    args = parser.parse_args()
    root, parent, models, phase, slot = args.run, args.parent, args.models, args.phase, args.slot
    if root.resolve() == parent.resolve() or parent.resolve() in root.resolve().parents:
        raise ValueError("Use an independent experiment directory.")
    if args.command == "prepare":
        return prepare(root, parent, models)
    if args.command == "check-parent":
        if parent_inventory(parent) != read_json(root / "parent-manifest.json")["files"]:
            raise ValueError("Parent experiment artifacts changed.")
        return
    protocol = _verify_configuration(root, parent, models)
    if args.command == "cost":
        if not (root / "verification" / "valid.json").is_file():
            raise ValueError("Finalize cost only after the full benchmark has been verified.")
        return cost(root)
    config = protocol["inference"]
    count = protocol["smoke" if phase == "smoke24" else "full"]["shards"]
    if slot not in range(count):
        raise ValueError("Worker slot outside the frozen shard plan.")
    if args.command == "pools":
        _check_gpu()
        return build_pools(root, _cases(root, "valid"), models, protocol)
    if phase == "valid" and not (root / "verification" / "smoke24.json").is_file():
        raise ValueError("Verify the 24-query smoke before full validation inference.")
    cases = _cases(root, phase)
    pools = load_pools(root, _cases(root, "valid"), "valid")
    if args.command == "join-ranks":
        return join_ranks(root, phase, cases, pools, count)
    stage = SimpleNamespace(run=root, cohort=phase, shard_count=count, shard_index=slot, models=models)
    if args.command == "join-replies":
        return runner.combine_replies(stage, cases)
    if args.command == "verify":
        print(verify(root, phase, cases, pools, config, models), flush=True)
        return
    _check_gpu()
    engine = WorkerEngine(root, models, config, phase, args.command, slot, partition_requests=args.command != "replies")
    start = time.perf_counter()
    ok = False
    try:
        if args.command == "precache":
            precache(root, phase, cases, pools, config, count, slot, engine)
        elif args.command == "ranks":
            rank(root, phase, cases, pools, config, count, slot, engine)
        else:
            runner.run_replies(stage, config, cases, pools, engine)
        ok = True
    finally:
        engine.release()
        freeze_json(engine.job / f"attempt-{time.time_ns()}.json", {
            "device": os.environ["CUDA_VISIBLE_DEVICES"], "phase": phase, "stage": args.command, "slot": slot,
            "wall_seconds": time.perf_counter() - start, "success": ok,
        })


if __name__ == "__main__":
    main()
