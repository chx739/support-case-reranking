"""Run from the repository with python -m acr.optimal."""

import argparse
from contextlib import contextmanager
import csv
import fcntl
from itertools import islice
import json
from pathlib import Path
import time

from ..io import digest, file_hash, freeze_json, freeze_jsonl, read_json, read_jsonl
from ..retrieval import BGE, load_index
from ..run import DEFAULT_MODEL_ROOT
from .runner import CORE, EXPERIMENTS, REPO, STANDARD, Transport, generate_chunk, options, raw_rankings

ROOT = EXPERIMENTS / "optimal-matching-retrieval-v1"
PROTOCOL = ROOT / "protocol.json"


def code_identity():
    code = sorted((REPO / "src/acr").rglob("*.py"))
    return {"sources": {str(path.relative_to(REPO)): file_hash(path) for path in code},
            "protocol": file_hash(PROTOCOL), "comparison_models": file_hash(STANDARD / "model-manifest.json"),
            "generation_configuration": digest(options())}


@contextmanager
def writer(run):
    run.mkdir(parents=True, exist_ok=True)
    with (run / ".writer.lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another writer is active in this experiment directory") from exc
        yield


def verified_outputs(directory):
    manifest = read_json(directory / "complete.json")
    for name, sha in manifest["files"].items():
        if file_hash(directory / name) != sha:
            raise ValueError(f"Output changed after completion: {name}")
    return manifest


def run_cells(directory, cases, examples, traces, engine, methods):
    """Commit logical results only after the entire expected grid has been produced."""
    directory = Path(directory)
    lookup = {row["id"]: row for row in examples}
    if len(lookup) != len(examples) or len({r["id"] for r in cases}) != len(cases) or not cases:
        raise ValueError("Cases and examples must have distinct IDs and cover at least one query")
    iterator = iter(traces)
    trace_rows, replies = [], []
    for start in range(0, len(cases), 16):
        group = cases[start:start + 16]
        chunk = list(islice(iterator, len(group)))
        result = generate_chunk(group, chunk, lookup, engine, engine.tokenizer, options(), methods,
                                f"downstream/{start:05d}")
        trace_rows.extend(chunk)
        replies.extend(result)
    if next(iterator, None) is not None or len(replies) != len(cases) * len(methods):
        raise ValueError("Output matrix does not match the requested queries and methods")
    freeze_jsonl(directory / "traces.jsonl", trace_rows)
    freeze_jsonl(directory / "replies.jsonl", replies)
    files = ["traces.jsonl", "replies.jsonl"]
    bank = trace_rows[0].get("frozen_indexes")
    if any(r.get("frozen_indexes") != bank for r in trace_rows):
        raise ValueError("Different document banks were used within one prediction grid")
    if bank is not None:
        freeze_json(directory / "document-bank.json", bank)
        files.append("document-bank.json")
    freeze_json(directory / "complete.json", {
        "methods": list(methods), "queries": len(cases), "logical_replies": len(replies),
        "files": {name: file_hash(directory / name) for name in files},
    })
    return trace_rows, replies


def make_engine(args, scope):
    engine = Transport(args.run, scope, args.models, args.device)
    embedder = BGE(args.models / options()["retriever"], args.device)
    return engine, embedder


def corpus_vectors(library, args):
    from . import data

    if file_hash(data.INDEX_PATH) != read_json(STANDARD / "source_manifest.json")["fixed_index"]["sha256"]:
        raise ValueError("Original BGE vectors differ from the frozen index")
    vectors, _ = load_index(data.INDEX_PATH, [x["id"] for x in library],
                            file_hash(data.LIBRARY_PATH), args.models / options()["retriever"], args.device)
    return vectors


def write_attempt(run, path, engine, start, success):
    freeze_json(run / "cost" / path / f"{time.time_ns()}.json", {
        "complete": success, "wall_seconds": time.monotonic() - start, "phases": engine.cost,
    })


def forecast(phases, n_queries, n_docs):
    """Cold-cache upper workload, scaled by measured effective batch throughput."""
    from .budget_cost import PREMISE_VERIFICATION

    totals = {}
    for row in phases:
        phase = row["phase"]
        if phase.startswith("project/"):
            name = "/".join(phase.split("/")[:3])
        elif phase.startswith(PREMISE_VERIFICATION + "/"):
            name = PREMISE_VERIFICATION
        elif phase.startswith("compatibility/"):
            name = "compatibility"
        elif phase.startswith("downstream/"):
            name = "ranking" if "/rank" in phase else "generation"
        else:
            continue
        group = totals.setdefault(name, {"new_requests": 0, "gpu_seconds": 0., "logical": 0})
        group["new_requests"] += row["executed"]
        group["gpu_seconds"] += row["batch_seconds"]
        group["logical"] += row["logical"]
    for name, group in totals.items():
        offline = name.startswith("project/document/") or name == PREMISE_VERIFICATION
        scale = 10150 / n_docs if offline else 2156 / n_queries
        group["projected_logical"] = round(group["logical"] * scale)
        group["projected_new_at_observed_cache_rate"] = round(group["new_requests"] * scale)
        speed = group["new_requests"] / group["gpu_seconds"] if group["gpu_seconds"] else None
        group["new_per_gpu_second"] = speed
        group["cold_gpu_hours_at_observed_rate"] = group["projected_logical"] / (3600 * speed) if speed else None
        group["estimated_gpu_hours_at_observed_cache_rate"] = (
            group["projected_new_at_observed_cache_rate"] / (3600 * speed) if speed else None)
    return {"stages": totals, "basis": "Calibration timings, before full-run cache deduplication; "
            "excludes embedding, scoring and disk time. Null means no new timed batch."}


def measured_phases(run, scope):
    """Union actual persisted requests across attempts for each logical work unit."""
    phases = {}
    for path in sorted((run / "cost/requests" / scope).rglob("allocation.json")):
        record = read_json(path)
        completed = read_json(path.with_name("finished.json"))
        unit = path.parent.parent
        row = phases.setdefault(unit, {"phase": record["phase"], "logical": record["logical"],
                                       "keys": set(), "batch_seconds": 0.})
        if (row["phase"], row["logical"]) != (record["phase"], record["logical"]):
            raise ValueError("Calibration retries disagree about the logical phase")
        if row["keys"].intersection(completed["persisted_keys"]):
            raise ValueError("A calibration work unit executed the same request twice")
        row["keys"].update(completed["persisted_keys"])
        row["batch_seconds"] += completed["batch_seconds"]
    return [{"phase": r["phase"], "logical": r["logical"], "executed": len(r["keys"]),
             "batch_seconds": r["batch_seconds"]} for r in phases.values()]


def natural(args):
    from . import data, retrieval

    split = "dev" if args.action == "calibrate" else args.split
    cases = data.load_cases(args.run, split)
    library = data.load_library()
    vectors = corpus_vectors(library, args)
    scope = f"{split}/{'external' if args.external else 'core'}"
    if args.action == "calibrate":
        path = args.run / "data/dev/calibration-ids.json"
        if file_hash(path) != read_json(path.parent / "manifest.json")["artifacts"][path.name]:
            raise ValueError("Calibration IDs differ from frozen sampling manifest")
        ids = set(read_json(path))
        indices = [i for i, example in enumerate(library) if example["id"] in ids]
        if len(indices) != 128:
            raise ValueError("Expected precisely 128 frozen timing examples")
        library = [library[i] for i in indices]
        vectors = vectors[indices]
        scope = "calibration/" + scope
    output = args.run / "runs" / scope
    engine, embedder = make_engine(args, scope)
    since = time.monotonic()
    success = False
    methods = (*CORE, "cograg") if args.external else CORE
    try:
        from .diagnostics import explicit_resource_patterns
        freeze_jsonl(output / "resource-subset.jsonl", [
            {"id": c["id"], "evidence": explicit_resource_patterns(c)} for c in cases])
        raw = data.load_valid_pools() if split == "valid" else raw_rankings(cases, library, vectors, embedder)
        frozen = read_json(args.run / "test-lock.json")["document_bank"] if split == "test" else None
        traces = retrieval.run_retrieval(cases, library, raw, engine, embedder, args.run,
                                         external=args.external, raw_vectors=vectors, frozen_indexes=frozen)
        run_cells(output, cases, library, traces, engine, methods)
        if args.action == "calibrate":
            freeze_json(output / "forecast.json", forecast(measured_phases(args.run, scope), len(cases), len(library)))
        success = True
    finally:
        write_attempt(args.run, scope, engine, since, success)
    return verified_outputs(output)


def controlled(args):
    from . import data, diagnostics, retrieval

    scope = f"diagnostics/{args.phase}/{'anchors' if args.anchors else 'fixed'}"
    output = args.run / "runs" / scope
    library = data.load_library() if args.anchors else []
    designs = (diagnostics.build_anchored_fixtures(library, args.phase) if args.anchors else
               diagnostics.build_fixtures(args.phase))
    if args.smoke:
        if args.phase != "dev" or args.anchors:
            raise ValueError("The smoke check uses a single fixed-pool development scenario")
        scope += "/smoke"
        output = args.run / "runs" / scope
        designs = [next(group for group in designs if group["kind"] == "condition")]
    freeze_json(output / "design.json", designs)
    engine, embedder = make_engine(args, scope)
    start = time.monotonic()
    success = False
    try:
        if args.anchors:
            cases = [case for group in designs for case in group["cases"]]
            vec = corpus_vectors(library, args)
            raw = raw_rankings(cases, library, vec, embedder)
            stream = retrieval.run_retrieval(cases, library, raw, engine, embedder, args.run, raw_vectors=vec)
            traces, replies = run_cells(output, cases, library, stream, engine, CORE)
            score = diagnostics.score_anchors(designs, traces, replies)
        else:
            traces, replies = [], []
            for group in designs:
                cases, examples = group["cases"], group["examples"]
                if group["kind"] == "need":
                    from ..retrieval import example_text
                    # The twenty texts remain fixed. BGE must get to respond to the changed query.
                    examples = sorted(examples, key=lambda ex: ex["id"])
                    vectors, _ = embedder.encode([example_text(ex) for ex in examples])
                    raw = raw_rankings(cases, examples, vectors, embedder)
                else:
                    # Condition variants share exactly the same starting order for the intervention.
                    raw = {c["id"]: {"top20": [{"id": ex["id"], "source_dialogue_id": ex["source_dialogue_id"]}
                                               for ex in examples]} for c in cases}
                examples = sorted(examples, key=lambda ex: ex["id"])
                stream = retrieval.run_retrieval(cases, examples, raw, engine, embedder, args.run)
                rows, outputs = run_cells(output / group["id"], cases, examples, stream, engine, CORE)
                traces.extend(rows)
                replies.extend(outputs)
            score = diagnostics.score_controlled(designs, traces, replies)
        freeze_json(output / "diagnostics.json", score)
        success = True
    finally:
        write_attempt(args.run, scope, engine, start, success)
    return {"directory": str(output), "scenarios": len(designs)}


def test_lock(run):
    directory = run / "runs/valid/external"
    implementation = read_json(run / "implementation.json")
    if implementation != code_identity():
        raise ValueError("Current implementation differs from the validated experiment")
    validation = verified_outputs(directory)
    if validation["methods"] != [*CORE, "cograg"] or "document-bank.json" not in validation["files"]:
        raise ValueError("A complete external-inclusive validation is required before test")
    bank = read_json(directory / "document-bank.json")
    if set(bank) != {"generic", "support", "appraisal", "cbt"}:
        raise ValueError("Validation must bind all four derived views")
    from .retrieval import verify_bank_files
    verify_bank_files(bank)
    receipt = read_json(directory / "scores/receipt.json")
    if receipt["inputs"] != read_json(directory / "complete.json") or not receipt["files"]:
        raise ValueError("Validation score receipt and full result matrix disagree")
    for name, sha in receipt["files"].items():
        if file_hash(directory / "scores" / name) != sha:
            raise ValueError("Validation scores changed after evaluation")
    return {"code": implementation, "document_bank": bank, "valid_receipt": file_hash(directory / "complete.json"),
            "valid_scores": file_hash(directory / "scores/receipt.json")}


def dispatch(args):
    from . import data

    if args.action == "lock-test":
        value = test_lock(args.run)
        freeze_json(args.run / "test-lock.json", value)
        return {"test_lock": digest(value)}
    if getattr(args, "split", None) == "test":
        if not (args.run / "test-lock.json").is_file() or read_json(args.run / "test-lock.json") != test_lock(args.run):
            raise ValueError("Freeze the validated protocol with lock-test before opening the official test")
        if hasattr(args, "external") and not args.external:
            raise ValueError("Independent confirmation includes the specified external comparison")
    if args.action == "prepare":
        return data.prepare(args.run, args.split)
    if args.action == "baseline":
        return data.audit_baseline(args.run)
    freeze_json(args.run / "implementation.json", code_identity())
    if args.action == "diagnose":
        return controlled(args)
    if args.action == "score":
        from . import evaluation

        directory = args.run / "runs" / args.split / ("external" if args.external else "core")
        receipt = verified_outputs(directory)
        refs = data.load_references(args.run, args.split)
        cases = data.load_cases(args.run, args.split)
        from .diagnostics import explicit_resource_patterns
        if read_jsonl(directory / "resource-subset.jsonl") != [
                {"id": c["id"], "evidence": explicit_resource_patterns(c)} for c in cases]:
            raise ValueError("Natural subgroup no longer matches the pre-retrieval freeze")
        evaluation.score_run(directory / "scores", refs, read_jsonl(directory / "replies.jsonl"),
                             read_jsonl(directory / "traces.jsonl"), split=args.split,
                             cases=cases, methods=receipt["methods"], model_path=args.models / "roberta-large",
                             device=args.score_device, cache=args.run / "bert-cache")
        scores_dir = directory / "scores"
        if args.split == "valid":
            background = EXPERIMENTS / "esconv-dual-valid-v1/block2156/metrics/generation_metrics.csv"
            if file_hash(background) != "e48ef427c0afed8254b52b05e2bf580341a519ff87bc5e017daff519beb77ffa":
                raise ValueError("Historical validation baselines changed")
            with background.open(encoding="utf-8", newline="") as handle:
                rows = [r for r in csv.DictReader(handle) if r["method"] in {"N0", "B", "D"}]
            freeze_json(scores_dir / "historical-baselines.json", {
                "source": str(background), "sha256": file_hash(background), "rows": rows})
        artifacts = {p.name: file_hash(p) for p in sorted(scores_dir.iterdir())
                     if p.is_file() and p.name != "receipt.json"}
        if not artifacts:
            raise ValueError("Scoring produced no output artifacts")
        freeze_json(scores_dir / "receipt.json", {"inputs": receipt, "files": artifacts})
        return {"score_directory": str(scores_dir)}
    return natural(args)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT)
    parser.add_argument("--models", type=Path, default=DEFAULT_MODEL_ROOT)
    parser.add_argument("--device", default="cuda:0")
    actions = parser.add_subparsers(dest="action", required=True)
    for name in ("prepare", "infer", "score"):
        cli = actions.add_parser(name)
        cli.add_argument("--split", choices=("dev", "valid", "test"), required=True)
        if name != "prepare":
            cli.add_argument("--external", action="store_true")
        if name == "score":
            cli.add_argument("--score-device", default="cpu")
    actions.add_parser("baseline")
    actions.add_parser("lock-test")
    actions.add_parser("calibrate").add_argument("--external", action="store_true")
    diag = actions.add_parser("diagnose")
    diag.add_argument("--phase", choices=("dev", "formal"), required=True)
    diag.add_argument("--anchors", action="store_true")
    diag.add_argument("--smoke", action="store_true", help="Exercise one development condition scenario on the real models")
    args = parser.parse_args(argv)
    args.run = args.run.resolve()
    # Avoid mixing the calibrated outputs with legacy experimental directories.
    if args.run == EXPERIMENTS or any(args.run.is_relative_to(d) for d in EXPERIMENTS.iterdir()
                                      if d.is_dir() and d != ROOT and (d / "protocol.json").exists()):
        parser.error("Choose a dedicated optimal-matching output directory")
    with writer(args.run):
        result = dispatch(args)
    print(json.dumps(result, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
