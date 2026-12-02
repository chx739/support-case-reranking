"""Experiment design receipts, blind review exports, and observed inference costs."""

from collections import Counter
import csv
import io
from pathlib import Path

from ..io import digest, file_hash, freeze_json, freeze_text, read_json, read_jsonl


def _csv(path, rows):
    stream = io.StringIO(newline="")
    if rows:
        output = csv.DictWriter(stream, fieldnames=list(rows[0]))
        output.writeheader()
        output.writerows(rows)
    freeze_text(path, stream.getvalue())


def _cache(root, key):
    return read_json(root / "inference" / "cache" / key[:2] / f"{key}.json")


def _phase_cost(root, file):
    directory = file.parent
    timing = read_json(file)
    mapping = read_jsonl(directory / "mapping.jsonl")
    logical = Counter(item["cache_key"] for item in mapping)
    executed = set(read_json(directory / "allocation.json")["misses"])
    records = {key: _cache(root, key) for key in logical}
    relative = directory.relative_to(root / "inference" / "requests")
    pieces = relative.parts
    stage = "/".join(pieces[2:]) if pieces[1] in {"G", "M", "P", "D"} else "/".join(pieces[1:])
    return {
        "cohort": pieces[0], "method": pieces[1] if pieces[1] in {"G", "M", "P", "D"} else "shared",
        "stage": stage, "cost_scope": "candidate_offline" if stage.startswith("B") else "online",
        "logical_requests": len(mapping), "distinct_requests": len(logical),
        "new_requests": len(executed), "cached_distinct": len(logical) - len(executed),
        "same_phase_duplicate": len(mapping) - len(logical),
        "logical_input_tokens": sum(records[key]["input_tokens"] * n for key, n in logical.items()),
        "logical_output_tokens": sum(records[key]["output_tokens"] * n for key, n in logical.items()),
        "new_input_tokens": timing["input_tokens"], "new_output_tokens": timing["output_tokens"],
        "new_batch_wall_seconds": timing["batch_wall_s"],
        "max_input_tokens": max(item["input_tokens"] for item in records.values()),
        "context_window_tokens": max(item.get("context_window_tokens", 0) for item in records.values()),
        "truncated_logical": sum(records[key]["truncated"] * n for key, n in logical.items()),
        "empty_logical": sum((records[key]["status"] == "empty") * n for key, n in logical.items()),
        "max_peak_allocated_bytes": max(item.get("peak_allocated_bytes", 0) for item in records.values()),
        "max_peak_reserved_bytes": max(item.get("peak_reserved_bytes", 0) for item in records.values()),
        "max_new_peak_allocated_bytes": max((records[key].get("peak_allocated_bytes", 0) for key in executed), default=None),
    }


def _method_cost(root, phases):
    from .runner import METHODS

    outputs = []
    for file in sorted((root / "replies").glob("*.jsonl")):
        cohort = file.stem
        replies = read_jsonl(file)
        folder = root / "inference" / "requests" / cohort
        allocated = {key for path in sorted(folder.glob("generation*/allocation.json"))
                     for key in read_json(path)["misses"]}
        records = {key: _cache(root, key) for key in {row["cache_key"] for row in replies}}
        shared_counts = Counter(row["cache_key"] for row in replies)
        for method in METHODS:
            arms = [row for row in replies if row["method"] == method]
            if not arms:
                continue
            traces = [p for p in phases if p["cohort"] == cohort and p["method"] == method]
            online = [p for p in traces if p["cost_scope"] == "online"]
            offline = [p for p in traces if p["cost_scope"] == "candidate_offline"]
            n = len(arms)
            output = {
                "cohort": cohort, "method": method, "queries": n,
                "online_logical_calls_per_query": (n + sum(p["logical_requests"] for p in online)) / n,
                "offline_unique_candidate_calls": sum(p["distinct_requests"] for p in offline),
                "offline_new_candidate_calls": sum(p["new_requests"] for p in offline),
                "offline_new_calls_amortized_per_query": sum(p["new_requests"] for p in offline) / n,
                "offline_build_batch_seconds": sum(p["new_batch_wall_seconds"] for p in offline),
                "offline_build_seconds_amortized_per_query": sum(p["new_batch_wall_seconds"] for p in offline) / n,
                "allocated_generation_new_requests": sum(
                    1 / shared_counts[row["cache_key"]] for row in arms if row["cache_key"] in allocated
                ),
                "online_logical_input_tokens_per_query": (
                    sum(records[row["cache_key"]]["input_tokens"] for row in arms)
                    + sum(p["logical_input_tokens"] for p in online)
                ) / n,
                "online_logical_output_tokens_per_query": (
                    sum(records[row["cache_key"]]["output_tokens"] for row in arms)
                    + sum(p["logical_output_tokens"] for p in online)
                ) / n,
                "observed_online_new_batch_seconds_per_query": (
                    sum(p["new_batch_wall_seconds"] for p in online)
                    + sum(records[row["cache_key"]]["batch_wall_s"] / records[row["cache_key"]]["batch_size"]
                          / shared_counts[row["cache_key"]] for row in arms if row["cache_key"] in allocated)
                ) / n,
                "generation_reply_truncations": sum(row["truncated"] for row in arms),
                "ranking_initial_valid": sum(row["parse_status"] == "initial" for row in arms),
                "ranking_repair_valid": sum(row["parse_status"] == "repaired" for row in arms),
                "ranking_fallback": sum(row["fallback"] for row in arms),
                "max_peak_allocated_bytes": max(
                    [p["max_peak_allocated_bytes"] for p in traces]
                    + [records[row["cache_key"]].get("peak_allocated_bytes", 0) for row in arms]
                ),
            }
            outputs.append(output)
    return outputs


def cost_report(root, *, save=True):
    root = Path(root)
    phases = [_phase_cost(root, file) for file in sorted((root / "inference" / "requests").rglob("timing.json"))]
    methods = _method_cost(root, phases)
    if save:
        _csv(root / "cost.csv", phases)
        _csv(root / "cost_per_method.csv", methods)
    return phases, methods


def _review_inputs(root):
    from .data import load_pools

    cases = read_jsonl(root / "queries.jsonl")
    main = [case for case in cases if case["cohort"] in ("pilot", "extes")]
    pools = {}
    for cohort in ("pilot", "extes"):
        cases_here = [case for case in main if case["cohort"] == cohort]
        pools.update(load_pools(root, cases_here, cohort))
    return main, pools


def _design_paths(root):
    fixed = [
        root / "evaluation/selection.json", root / "pools/pilot/fixed-pools.jsonl",
        root / "pools/extes/fixed-pools.jsonl", root / "frozen-methods.json", root / "prompts-schema.json",
    ]
    return [*fixed, *sorted((root / "evaluation/ranking/initial").glob("*")),
            *sorted((root / "evaluation").glob("*semantic*selection*.json"))]


def verify_design(root):
    root = Path(root)
    frozen = read_json(root / "design-lock.json")
    current = {str(path.relative_to(root)): file_hash(path) for path in _design_paths(root) if path.is_file()}
    if frozen != current:
        raise ValueError("Blinded evaluation design or candidate bytes changed since freeze.")


def review_work(args, protocol):
    from . import evaluation
    from .runner import _check_matrix, _freeze_behavior

    root = args.run
    _freeze_behavior(args, protocol, verify=True)
    cases, pools = _review_inputs(root)
    if args.kind == "freeze-design":
        if (root / "design-lock.json").exists():
            verify_design(root)
            return
        if any((root / cohort / "running.json").exists() for cohort in ("pilot", "extes")):
            raise ValueError("Evaluation subset must be frozen before pilot or ExTES ranking outputs.")
        selection = evaluation.freeze_evaluation_selection(root, cases, protocol["seed"])
        evaluation.freeze_semantic_selection(root, cases, pools, selection)
        evaluation.export_ranking_packages(root, cases, pools, selection)
        from .methods import (ANALYSIS_PARSER_VERSION, ANALYSIS_PROMPT_VERSION, ANALYSIS_SCHEMAS,
                              ANALYSIS_SCHEMA_VERSION, M_QUERY_ANALYSIS_PROMPT_VERSION, PROMPT_VERSION,
                              RANK_SCHEMA, SCHEMA_VERSION)
        from ..pipeline import SUPPORT_SYSTEM

        freeze_json(root / "prompts-schema.json", {
            "model_prompt_version": PROMPT_VERSION, "wire_schema_version": SCHEMA_VERSION,
            "analysis_prompt_version": ANALYSIS_PROMPT_VERSION, "analysis_schema_version": ANALYSIS_SCHEMA_VERSION,
            "analysis_parser_version": ANALYSIS_PARSER_VERSION,
            "m_query_prompt_version": M_QUERY_ANALYSIS_PROMPT_VERSION,
            "analysis_fields": {f"{method}-{stage}": schema for (method, stage), schema in ANALYSIS_SCHEMAS.items()},
            "ranking": RANK_SCHEMA, "evaluation_version": evaluation.VERSION, "generation_system": SUPPORT_SYSTEM,
            "method_file_sha256": file_hash("src/acr/support_fit/methods.py"),
        })
        freeze_json(root / "design-lock.json",
                    {str(path.relative_to(root)): file_hash(path) for path in _design_paths(root) if path.is_file()})
        return
    verify_design(root)
    selection = read_json(root / "evaluation/selection.json")
    replies = [row for split in ("pilot", "extes") for row in read_jsonl(root / "replies" / f"{split}.jsonl")]
    _check_matrix(cases, replies)
    if args.kind == "export-replies":
        return evaluation.export_reply_packages(root, cases, replies, selection)
    if args.kind == "metrics":
        return evaluation.write_metrics(root, cases, pools, replies, selection, publish=True)
    if args.kind == "semantic":
        audit = read_json(root / "evaluation/semantic-selection.json")
        case_index = {case["id"]: case for case in cases}
        stored = {}
        analyses = []
        for example in audit["items"]:
            query = example["query_id"]
            stage, subject = example["stage"], example["subject_id"]
            split = case_index[query]["cohort"]
            field = "id" if stage == "A" else "display_sha256"
            key = subject if stage == "A" else digest(next(
                row["display"] for row in pools[query]["candidates"] if row["id"] == subject
            ))
            for method in audit["methods"]:
                path = root / "analyses" / split / f"{method}-{stage}.jsonl"
                if path not in stored:
                    stored[path] = {row[field]: row for row in read_jsonl(path)}
                row = stored[path][key]
                analyses.append({"stage": stage, "method": method, "subject_id": subject,
                                 "analysis": row["final"]["value"], "parse_status": row["parse_status"]})
        return evaluation.export_semantic_packages(root, cases, pools, selection, audit, analyses)
    raise ValueError(args.kind)
