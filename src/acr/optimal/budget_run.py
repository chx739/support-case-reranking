"""Budgeted runner for the isolated six-arm ESConv validation pilot."""

import argparse
from collections import Counter
from itertools import islice
import json
import os
from pathlib import Path
import time

from ..io import digest, file_hash, freeze_json, freeze_jsonl, read_json, read_jsonl
from ..run import DEFAULT_MODEL_ROOT
from . import budget, budget_cost, data, retrieval
from .__main__ import ROOT as FORMAL, code_identity, corpus_vectors, make_engine, run_cells, verified_outputs, writer
from .cache import ResponseCache
from .diagnostics import explicit_resource_patterns
from .runner import CORE, raw_rankings


ROOT = FORMAL.with_name("optimal-matching-retrieval-10h-v1")


def clock(root, reserve=budget.RESERVE):
    record = read_json(root / "deadline.json")
    t0 = record["t0_epoch"]
    if record["deadline_epoch"] != t0 + 36000 or record["nominal_inference_stop_epoch"] != t0 + 31500:
        raise ValueError("The original deadline is invalid")
    return budget.Deadline(record["deadline_epoch"], record["nominal_inference_stop_epoch"], reserve)


def guard_engine(args, scope, deadline, slow=None):
    deadline.require("model startup", 150)
    started = time.monotonic()
    engine, embedder = make_engine(args, scope)
    engine.batch_measurements, engine.model_loads, embedder.measurements = [], [], []
    engine.boot_seconds = time.monotonic() - started
    execute, encode, load = engine.engine._execute, embedder.encode, engine.engine._load

    def timed_load(role):
        if engine.engine.loaded_role == role:
            return load(role)
        deadline.require("Qwen checkpoint load", 90)
        start = time.monotonic()
        result = load(role)
        engine.model_loads.append({"role": role, "wall_seconds": time.monotonic() - start})
        return result

    def timed_execute(role, tokenizer, chunk):
        stage = chunk[0][1]["cache_namespace"]
        deadline.require(stage, max(45, (slow or {}).get(stage, 0) * budget.MARGIN) + 30)
        start = time.monotonic()
        size = len(chunk)
        for key, row in execute(role, tokenizer, chunk):
            yield key, row
        engine.batch_measurements.append({"namespace": stage, "requests": size, "seconds": time.monotonic() - start,
                                          "max_input_tokens": max(len(row[2]) for row in chunk),
                                          "gpu_batch_seconds": row["batch_wall_s"]})

    def timed_encode(texts, *, query=False):
        deadline.require("BGE encoding", 75)
        start = time.monotonic()
        vectors, truncated = encode(texts, query=query, batch_guard=lambda: deadline.require("BGE batch", 45))
        embedder.measurements.append({"query": query, "texts": len(texts), "seconds": time.monotonic() - start,
                                      "truncated": sum(truncated)})
        return vectors, truncated

    engine.engine._execute = timed_execute
    engine.engine._load = timed_load
    embedder.encode = timed_encode
    freeze_json(args.run / "hardware.json", {
        "physical_gpu_uuid": os.environ["CUDA_VISIBLE_DEVICES"], "logical_device": args.device,
        "hardware": engine.engine._hardware(), "environment": engine.engine.runtime,
        "models": read_json(data.STANDARD_RUN / "model-manifest.json"),
    })
    return engine, embedder


def storage(root, label, record):
    path = root / "cost" / label / f"{time.time_ns()}.json"
    freeze_json(path, record)
    print(json.dumps({"event": label, "receipt": str(path), "wall_seconds": record["wall_seconds"]}), flush=True)


def timing(engine, embedder, start, **details):
    return {"wall_seconds": time.monotonic() - start, "initialization_seconds": engine.boot_seconds,
            "requests": engine.cost, "batches": engine.batch_measurements, "embeddings": embedder.measurements,
            "qwen_model_loads": engine.model_loads, **details}


def _checked_dev_docs():
    path = FORMAL / "data/dev/calibration-ids.json"
    manifest = read_json(path.parent / "manifest.json")
    if file_hash(path) != manifest["artifacts"][path.name]:
        raise ValueError("Frozen calibration library changed")
    ids = read_json(path)
    if len(set(ids)) != len(ids) or len(ids) != 128:
        raise ValueError("Expected 128 frozen calibration examples")
    return ids


def load_vectors(args, library, selected):
    started = time.monotonic()
    if file_hash(data.INDEX_PATH) != data.fit_data.INDEX_SHA256:
        raise ValueError("Original index does not match the independently pinned seal")
    complete = corpus_vectors(library, args)
    rows = sorted(row["original_index_row"] for row in selected)
    if (len(set(rows)) != len(rows)
            or any(type(i) is not int or not 0 <= i < len(library) for i in rows)
            or any(library[r["original_index_row"]]["id"] != r["id"]
                   or ("source_dialogue_id" in r and library[r["original_index_row"]]["source_dialogue_id"]
                       != r["source_dialogue_id"]) for r in selected)):
        raise ValueError("Selected IDs do not match certified matrix rows")
    return [library[i] for i in rows], complete[rows], time.monotonic() - started


def process_block(engine, cases, examples, traces, directory):
    output, _ = run_cells(directory, cases, examples, traces, engine, CORE)
    if len(output) != len(cases):
        raise ValueError("Incomplete block")


def calibrate(args):
    from .budget_report import timed_score

    start = time.monotonic()
    protocol = read_json(args.run / "protocol.json")
    deadline = clock(args.run)
    cases = budget.calibration_order(data.load_cases(FORMAL, "dev"))[:args.queries]
    refs = {r["query_id"]: r for r in data.load_references(FORMAL, "dev")}
    library = data.load_library()
    selected = set(_checked_dev_docs())
    samples = [{"id": row["id"], "original_index_row": i}
               for i, row in enumerate(library) if row["id"] in selected]
    examples, vectors, index_seconds = load_vectors(args, library, samples)
    output = args.run / "calibration" / str(args.queries)
    freeze_json(output / "design.json", {
        "query_ids": [r["id"] for r in cases], "query_history_tokens": [r["history_tokens"] for r in cases],
        "document_ids": sorted(selected), "protocol_sha256": digest(protocol),
        "frozen_dev_manifest_sha256": file_hash(FORMAL / "data/dev/manifest.json"),
    })
    transport, embedder = guard_engine(args, f"calibration/{args.queries}", deadline)
    bank_start = time.monotonic()
    bank_path = args.run / "calibration/document-bank.json"
    if bank_path.exists():
        bank = read_json(bank_path)
        retrieval.verify_bank_files(bank)
        for view in retrieval.VIEWS:
            embedder.encode([row["text"] for row in read_jsonl(bank[view]["projections"])])
    else:
        bank = retrieval.calibrate_documents(examples, transport, embedder, args.run)
        freeze_json(bank_path, bank)
    bank_seconds = time.monotonic() - bank_start
    raw = raw_rankings(cases, examples, vectors, embedder)
    traces = retrieval.run_retrieval(cases, examples, raw, transport, embedder, args.run,
                                     frozen_indexes=bank, query_chunk_size=budget.BLOCK)
    process_block(transport, cases, examples, traces, output)
    model_seconds = time.monotonic() - start
    transport.engine.release()
    del embedder.model
    score_start = time.monotonic()
    _, score_timing = timed_score(output / "scores", [refs[r["id"]] for r in cases],
                                  read_jsonl(output / "replies.jsonl"), read_jsonl(output / "traces.jsonl"),
                                  cases, args.device, split="dev", cache=args.run / "calibration/bert-cache")
    result = timing(transport, embedder, start, queries=len(cases), documents=len(examples),
                    projection_version=budget_cost.PROJECTION_VERSION,
                    index_load_seconds=index_seconds, bank_seconds=bank_seconds, model_seconds=model_seconds,
                    scoring_wall_seconds=time.monotonic() - score_start, scoring=score_timing)
    storage(args.run, f"calibration/{args.queries}", result)
    return result


def protocol_identity(root):
    return {"code": code_identity(), "budget_protocol_sha256": file_hash(root / "protocol.json"),
            "deadline_sha256": file_hash(root / "deadline.json"), "hardware_sha256": file_hash(root / "hardware.json"),
            "operator": {name: file_hash(root / name) for name in ("run-budget.sh", "watchdog.py")}}


def plan_run(args):
    decision = args.run / "design" / "tier-decision.json"
    if (decision.parent / "selection.json").exists():
        selection(args.run)
        return
    if decision.exists():
        frozen_decision = read_json(decision)
        forecast = frozen_decision["forecast"]
        if frozen_decision["identity"] != protocol_identity(args.run):
            raise ValueError("Implementation changed after choosing the fixed tier")
    else:
        from .budget_report import engineering_report
        trials = budget_cost.calibrations(args.run)
        costs = budget_cost.measured_requests(args.run)
        extended = budget_cost.extension_needed(trials, costs)
        if extended is not None:
            freeze_json(args.run / "cost/calibration-expansions" / f"{extended}.json", {
                "queries": extended, "stages": costs, "reason": "Natural batch coverage or timing variation",
            })
            print(json.dumps({"event": "expand_calibration", "queries": extended}), flush=True)
            return
        missing = set((*budget_cost.DOC, *budget_cost.QUERY)) - costs.keys()
        if missing:
            engineering_report(args.run, "没有足够实测批次为阶段 " + ", ".join(sorted(missing)) + " 估价")
            return
        forecast = budget_cost.forecast(args.run, trials, costs, clock(args.run))
        if forecast["selected"] is None:
            engineering_report(args.run, "最小档也未通过保守墙钟上界", forecast)
            return
        freeze_json(decision, {"identity": protocol_identity(args.run), "forecast": forecast})
    docs, queries = forecast["selected"]
    library = data.load_library()
    library_order, bounds = budget.library_order(library)
    valid = data.load_cases(FORMAL, "valid")
    cases, order = budget.validation_order(valid)
    if (len(valid), len(cases), len({r["source_dialogue_id"] for r in valid})) != (2156, 390, 195):
        raise ValueError("Validation corpus differs from the complete block-2156 manifest")
    root = args.run / "design"
    freeze_jsonl(root / "train-order.jsonl", library_order)
    freeze_jsonl(root / "valid-order.jsonl", order)
    selected = library_order[:docs]
    selected_cases = cases[:queries]
    freeze_jsonl(root / "queries.jsonl", selected_cases)
    freeze_jsonl(root / "library.jsonl", selected)
    freeze_jsonl(root / "explicit-constraint-ids.jsonl", [
        {"id": c["id"], "evidence": evidence} for c in selected_cases
        if (evidence := explicit_resource_patterns(c))
    ])
    bank_sources = Counter(r["source_dialogue_id"] for r in selected)
    excluded_size = {row["id"]: docs - sum(bank_sources[source]
                     for source in {row["source_dialogue_id"], *row["excluded_candidate_source_ids"]})
                     for row in selected_cases}
    if min(excluded_size.values()) < retrieval.DEPTH:
        raise ValueError("The selected bank is too small after source exclusion")
    freeze_json(root / "selection.json", {
        "protocol_identity": protocol_identity(args.run), "target": forecast["selected"],
        "forecast": forecast, "library_hash": data.legacy.LIBRARY_HASH, "original_index_sha256": file_hash(data.INDEX_PATH),
        "train": budget.cohort_summary(selected), "valid": budget.cohort_summary(order[:queries]),
        "bank_length_quartile_bounds_chars": bounds, "eligible_bank_size_by_query": excluded_size,
        "valid_mother_target_counts": dict(Counter(row["source_dialogue_id"] for row in valid)),
        "artifacts": {path.name: file_hash(path) for path in [decision, *root.glob("*.jsonl")]},
        "formal_valid_manifest_sha256": file_hash(FORMAL / "data/valid/manifest.json"),
    })
    print(json.dumps({"event": "frozen_selection", "target": forecast["selected"], "reserve": forecast["reserve_seconds"]}),
          flush=True)


def selection(root):
    directory = root / "design"
    plan = read_json(directory / "selection.json")
    if (plan["protocol_identity"] != protocol_identity(root)
            or plan["formal_valid_manifest_sha256"] != file_hash(FORMAL / "data/valid/manifest.json")
            or plan["original_index_sha256"] != data.fit_data.INDEX_SHA256):
        raise ValueError("The frozen run identity changed")
    if any(file_hash(directory / name) != sha for name, sha in plan["artifacts"].items()):
        raise ValueError("Frozen validation or bank membership changed")
    return plan, read_jsonl(directory / "queries.jsonl"), read_jsonl(directory / "library.jsonl")


def verify_block(directory, cases, allowed_ids, cache=None):
    marker = verified_outputs(directory)
    n = len(cases)
    if n != budget.BLOCK or marker["methods"] != list(CORE) or marker["queries"] != n or marker["logical_replies"] != n * len(CORE):
        raise ValueError("Incomplete paired dialogue block")
    traces = read_jsonl(directory / "traces.jsonl")
    replies = read_jsonl(directory / "replies.jsonl")
    if ([t["id"] for t in traces] != [c["id"] for c in cases]
            or [(r["id"], r["method"]) for r in replies] != [(c["id"], m) for c in cases for m in CORE]):
        raise ValueError("Output ordering differs from the frozen paired block")
    for case, trace in zip(cases, traces, strict=True):
        blocked = {case["source_dialogue_id"], *case["excluded_candidate_source_ids"]}
        pools, check = trace["top20_by_method"], trace["checks"]
        expected = pools["support_hybrid"]
        ids = {identifier for pool in (*pools.values(), *trace["routes"].values()) for identifier in pool}
        if (trace["source_dialogue_id"] != case["source_dialogue_id"] or set(pools) != set(CORE)
                or len(expected) != 20 or set(expected) != set(check)
                or any(len(pool) != 20 or len(set(pool)) != 20 for pool in pools.values())
                or any(allowed_ids[i] in blocked or trace["source_ids"][i] != allowed_ids[i] for i in ids)
                or pools["refusal"] != retrieval.apply_checks(expected, check, False)
                or pools["prerequisite"] != retrieval.apply_checks(expected, check, True)):
            raise ValueError(f"Blocked case, order drift, or incomplete check for {case['id']}")
    if cache:
        for reply in replies:
            record = cache.get(reply["request_key"])
            if (record is None or digest(record["request"]["messages"]) != reply["messages_sha256"]
                    or record["raw"] != reply["reply"] or reply["extra_state_tokens"] != 0):
                raise ValueError("Generated reply does not match its exact neutral request")
    return traces, replies


def block_inputs(root, cases, allowed_ids, cache=None):
    traces, replies = [], []
    for index, start in enumerate(range(0, len(cases), budget.BLOCK)):
        directory = root / "blocks" / f"{index:03d}"
        if not directory.is_dir():
            if any(p.name > directory.name for p in directory.parent.glob("[0-9][0-9][0-9]")):
                raise ValueError("Completed blocks must form the frozen prefix")
            break
        t, r = verify_block(directory, cases[start:start + budget.BLOCK], allowed_ids, cache)
        traces.extend(t)
        replies.extend(r)
    return traces, replies


def promote_completed(root, cases, allowed_ids):
    """Reconcile an already generated staged block without issuing a new request."""
    committed, _ = block_inputs(root, cases, allowed_ids)
    cache = ResponseCache(root / "inference")
    for start in range(len(committed), len(cases), budget.BLOCK):
        index = start // budget.BLOCK
        name = f"{index:03d}"
        staged = root / "partial" / name
        if not (staged / "complete.json").exists():
            break
        bank = read_json(root / "bank/document-bank.json")
        retrieval.verify_bank_files(bank)
        traces, _ = verify_block(staged, cases[start:start + budget.BLOCK], allowed_ids, cache)
        if any(t["frozen_indexes"] != bank for t in traces):
            raise ValueError("Staged block used a different document bank")
        final = root / "blocks" / name
        final.parent.mkdir(parents=True, exist_ok=True)
        os.rename(staged, final)
        print(json.dumps({"event": "complete_preexisting_block", "index": index, "queries": start + budget.BLOCK}),
              flush=True)


def validate(args):
    plan, cases, selected = selection(args.run)
    if any((args.run / name).exists() for name in ("scoring-prefix.json", "completion.json", "report.md")):
        return None
    deadline = clock(args.run, plan["forecast"]["reserve_seconds"])
    tier = plan["forecast"]["tiers"]["x".join(map(str, plan["target"]))]
    stages = tier["details"]
    allowed_ids = {row["id"]: row["source_dialogue_id"] for row in selected}
    promote_completed(args.run, cases, allowed_ids)
    committed, _ = block_inputs(args.run, cases, allowed_ids)
    if len(committed) == len(cases):
        return None
    documents_seconds = budget.MARGIN * sum(v["cold_seconds"] for k, v in stages.items()
                                           if budget_cost.is_document_stage(k))
    block_bound = budget.MARGIN * sum(v["cold_seconds"] for k, v in stages.items()
                                      if not budget_cost.is_document_stage(k))
    block_bound = block_bound * budget.BLOCK / len(cases) + 90
    for previous in (args.run / "blocks").glob("*/block-timing.json"):
        block_bound = max(block_bound, read_json(previous)["conservative_next_block_seconds"])
    start = time.monotonic()
    measured = plan["forecast"]["measured"]
    slow = {ns: r["slow_batch_seconds"] for r in measured.values() for ns in r["namespaces"]}
    engine, embedder = guard_engine(args, "valid", deadline, slow)
    stop_reason = None
    try:
        library = data.load_library()
        examples, vectors, index_seconds = load_vectors(args, library, selected)
        bank_path = args.run / "bank" / "document-bank.json"
        if not bank_path.exists():
            deadline.require("selected bank", documents_seconds + block_bound)
            bank = retrieval.calibrate_documents(examples, engine, embedder, args.run)
            freeze_json(bank_path, bank)
        else:
            bank = read_json(bank_path)
        pending = cases[len(committed):]
        deadline.require("opening validation index", block_bound)
        if len(examples) == 10150:
            raw = data.load_valid_pools()
        else:
            def raw(batch):
                return raw_rankings(batch, examples, vectors, embedder)
        traces = retrieval.run_retrieval(pending, examples, raw, engine, embedder, args.run,
                                         frozen_indexes=bank, query_chunk_size=budget.BLOCK)
        for start_index in range(len(committed), len(cases), budget.BLOCK):
            index = start_index // budget.BLOCK
            deadline.require(f"validation block {index}", block_bound)
            block_start = time.monotonic()
            case_block = cases[start_index:start_index + budget.BLOCK]
            partial = args.run / "partial" / f"{index:03d}"
            final = args.run / "blocks" / f"{index:03d}"
            trace_block = list(islice(traces, budget.BLOCK))
            process_block(engine, case_block, examples, trace_block, partial)
            verify_block(partial, case_block, allowed_ids)
            elapsed = time.monotonic() - block_start
            timer = partial / "block-timing.json"
            if not timer.exists():
                block_bound = max(block_bound, budget.MARGIN * elapsed)
                freeze_json(timer, {"wall_seconds": elapsed, "block_index": index,
                            "logical_replies": budget.BLOCK * len(CORE), "queries_complete": start_index + budget.BLOCK,
                            "conservative_next_block_seconds": block_bound, "inference_seconds_remaining": deadline.remaining(),
                            "index_load_seconds": index_seconds})
            else:
                block_bound = max(block_bound, read_json(timer)["conservative_next_block_seconds"])
            final.parent.mkdir(parents=True, exist_ok=True)
            os.rename(partial, final)
            print(json.dumps({"event": "complete_block", "index": index, "queries": start_index + budget.BLOCK,
                              "seconds": elapsed, "next_bound": block_bound}), flush=True)
    except budget.BudgetStop as exc:
        stop_reason = str(exc)
        print(json.dumps({"event": "budget_stop", "reason": stop_reason}), flush=True)
    finally:
        engine.engine.release()
        del embedder.model
        storage(args.run, "validation", timing(engine, embedder, start, stop_reason=stop_reason))
    return stop_reason


def cli(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT)
    parser.add_argument("--models", type=Path, default=DEFAULT_MODEL_ROOT)
    parser.add_argument("--device", default="cuda:0", choices=("cuda:0",))
    commands = parser.add_subparsers(dest="command", required=True)
    trial = commands.add_parser("calibrate")
    trial.add_argument("--queries", type=int, choices=(16, 32, 64), default=16)
    commands.add_parser("choose")
    commands.add_parser("validate")
    closing = commands.add_parser("score")
    closing.add_argument("--reason", default=None)
    args = parser.parse_args(argv)
    if args.run.resolve() != ROOT.resolve():
        raise ValueError("Use the isolated budget experiment root")
    if args.command != "choose" and "ACR_BUDGET_WATCHDOG" not in os.environ:
        raise ValueError("Start through the independent deadline watchdog")
    with writer(args.run):
        if args.command == "calibrate":
            calibrate(args)
        elif args.command == "choose":
            plan_run(args)
        else:
            from .budget_report import closeout
            try:
                reason = validate(args) if args.command == "validate" else args.reason
            except budget.BudgetStop as error:
                reason = str(error)
            closeout(args, reason)


if __name__ == "__main__":
    cli()
