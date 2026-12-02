"""Staged support-fit inference with frozen protocol and request provenance."""

import argparse
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
import subprocess
import time

from ..io import digest, file_hash, freeze_json, freeze_jsonl, read_json, read_jsonl
from ..pipeline import generation_request
from ..run import DEFAULT_MODEL_ROOT
from ..runtime import Engine, local_tokenizer, model_fingerprint, prompt_messages

ROOT = Path("experiments/support-fit-pilot-v1")
SCHEMA = "support-fit-v1"
METHODS = ("N0", "B", "D", "P", "G", "M")
BEHAVIOR_FILES = (
    "src/acr/support_fit/data.py",
    "src/acr/support_fit/methods.py",
    "src/acr/support_fit/runner.py",
    "src/acr/support_fit/evaluation.py",
    "src/acr/support_fit/reporting.py",
    "src/acr/support_fit/submissions.py",
    "src/acr/retrieval.py",
    "src/acr/data.py",
    "src/acr/pipeline.py",
    "src/acr/runtime.py",
    "src/acr/state.py",
    "src/acr/io.py",
)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


class ProfiledEngine(Engine):
    def _execute(self, role, tokenizer, chunk):
        import torch

        self._load(role)
        window = self.model.config.max_position_embeddings
        if any(len(ids) + request["max_new_tokens"] > window for _, request, ids in chunk):
            raise ValueError("Frozen request exceeds the actual checkpoint context window.")
        torch.cuda.reset_peak_memory_stats(self.device)
        for key, item in super()._execute(role, tokenizer, chunk):
            yield key, {
                **item,
                "context_window_tokens": window,
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(self.device),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(self.device),
            }


def inference(args, config):
    return ProfiledEngine(args.run / "inference", args.models, config, args.device, warmup=args.cohort == "smoke")


def _phase(args):
    return f"smoke-{args.revision}" if args.cohort == "smoke" else args.cohort


def _inputs(args):
    from .data import load_cases, load_pools

    cases = load_cases(args.run)
    pool_cohort = "calibration" if args.cohort == "smoke" else args.cohort
    cases = [x for x in cases if x["cohort"] == pool_cohort]
    pools = load_pools(args.run, cases, pool_cohort)
    if args.cohort == "smoke":
        cases = [row for row in cases if row["smoke"]]
    if not cases:
        raise ValueError("Requested cohort has no cases")
    return cases, pools


def _freeze_behavior(args, protocol, *, verify=False):
    config = protocol["inference"]
    current = {
        "schema_version": SCHEMA,
        "protocol_sha256": file_hash(args.protocol),
        "code_sha256": {path: file_hash(Path(path)) for path in BEHAVIOR_FILES},
        "query_sha256": file_hash(args.run / "queries.jsonl"),
        "source_manifest_sha256": file_hash(args.run / "source_manifest.json"),
        "model_checkpoints": {name: model_fingerprint(args.models / config[name])
                              for name in ("generator", "judge", "retriever")},
        "runtime": {pkg: version(pkg) for pkg in ("torch", "transformers", "accelerate", "tokenizers", "numpy")},
    }
    lock = args.run / "frozen-methods.json"
    if verify:
        if read_json(lock)["behavior"] != current:
            raise ValueError("Frozen support-fit behavior changed. Use a new experiment version for changes.")
        return
    phase = f"smoke-{args.revision}"
    audit = args.run / "replies" / f"{phase}.jsonl"
    if not audit.is_file():
        raise ValueError("Complete the 16-query six-arm smoke before freezing.")
    rows = read_jsonl(audit)
    smoke_info = read_json(args.run / phase / "running.json")
    if (smoke_info["protocol_sha256"] != current["protocol_sha256"]
            or smoke_info["method_source_sha256"] != current["code_sha256"]["src/acr/support_fit/methods.py"]
            or smoke_info["runner_sha256"] != current["code_sha256"]["src/acr/support_fit/runner.py"]):
        raise ValueError("Rerun the smoke with the exact version intended for the pilot.")
    smoke_cases = [row for row in read_jsonl(args.run / "queries.jsonl") if row["smoke"]]
    _check_matrix(smoke_cases, rows)
    if lock.exists():
        _freeze_behavior(args, protocol, verify=True)
        return
    freeze_json(lock, {
        "behavior": current,
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "smoke_sha256": file_hash(audit), "smoke_provenance": read_json(args.run / phase / "running.json"),
        "frozen_at_utc": utc_now(),
    })


def _check_matrix(cases, rows, field="method"):
    expected = {(x["id"], method) for x in cases for method in METHODS}
    actual = [(row["id"], row[field]) for row in rows]
    if set(actual) != expected or len(actual) != len(expected):
        raise ValueError("Expected exactly one record for every case–method cell.")


def _rank_payload(pool):
    by_id = {row["id"]: row for row in pool["candidates"]}
    ordered = [{"id": row["slot"], "display": by_id[row["candidate_id"]]["display"]}
               for row in pool["presentation"]]
    if len(ordered) != 8 or len({row["id"] for row in ordered}) != 8:
        raise ValueError("Ranking requires eight unique blinded slots.")
    return ordered


def _record(first, repair, initial, final):
    status = "repaired" if repair else "initial"
    if final["error"]:
        status = "partial" if final.get("value") else "failed"
    return {
        "initial": initial, "final": final, "first_request": first["cache_key"],
        "repair_request": repair["cache_key"] if repair else None,
        "first_truncated": first["truncated"], "repair_truncated": bool(repair and repair["truncated"]),
        "parse_status": status,
    }


def _parse_phase(engine, phase, namespace, sources, prompt, parse, budget, *, merge=None):
    first = engine.infer(
        phase, {key: prompt_messages(prompt(value)) for key, value in sources.items()},
        max_tokens=budget, cache_namespace=namespace,
    )
    initial = {key: parse(item["raw"], sources[key]) for key, item in first.items()}
    repair = engine.infer(
        phase + "/repair",
        {key: prompt_messages(prompt(sources[key], repair={"raw": first[key]["raw"], "error": item["error"],
                                                         "field_errors": item.get("field_errors")}))
         for key, item in initial.items() if item["error"]},
        max_tokens=budget, cache_namespace=namespace + "/repair",
    )
    outputs = {}
    for key, value in sources.items():
        final = initial[key]
        if key in repair:
            patched = parse(repair[key]["raw"], value)
            final = merge(final, patched) if merge is not None else patched
        outputs[key] = _record(first[key], repair.get(key), initial[key], final)
    return outputs


def run_ranker(args, config, cases, pools, method, engine):
    from .methods import analysis_prompt, merge_analysis, parse_analysis, parse_rank, rank_prompt

    phase = _phase(args)
    directory = args.run / "rankings" / phase
    output = directory / f"{method}.jsonl"
    if output.exists():
        rows = read_jsonl(output)
        if [row["id"] for row in rows] != [row["id"] for row in cases]:
            raise ValueError(f"Frozen rankings do not match requested cohort: {output}.")
        return
    start = time.perf_counter()
    if method in {"N0", "B"}:
        freeze_jsonl(output, [
            {"id": case["id"], "method": method,
             "ranking": [row["id"] for row in pools[case["id"]]["candidates"]] if method == "B" else [],
             "parse_status": "not_applicable", "fallback": False}
            for case in cases
        ])
        return
    staged = method in {"G", "M"}
    user, examples = {}, {}
    prefix = f"{phase}/{method}"
    key_prefix = f"{SCHEMA}/{method}"
    if staged:
        # Each candidate is joined by a fingerprint of the actual displayed text.
        displays = {digest(row["display"]): row["display"] for case in cases
                    for row in pools[case["id"]]["candidates"]}
        user = _parse_phase(
            engine, prefix + "/A", key_prefix + "/A",
            {case["id"]: case["turns"] for case in cases},
            lambda value, **kwargs: analysis_prompt(method, "A", value, **kwargs),
            lambda raw, value: parse_analysis(method, "A", raw, value), config["query_analysis_tokens"], merge=merge_analysis,
        )
        examples = _parse_phase(
            engine, prefix + "/B", key_prefix + "/B", displays,
            lambda value, **kwargs: analysis_prompt(method, "B", value, **kwargs),
            lambda raw, value: parse_analysis(method, "B", raw, value), config["candidate_analysis_tokens"], merge=merge_analysis,
        )
        freeze_jsonl(args.run / "analyses" / phase / f"{method}-A.jsonl",
                     ({"id": key, **row} for key, row in user.items()))
        freeze_jsonl(args.run / "analyses" / phase / f"{method}-B.jsonl",
                     ({"display_sha256": key, **row} for key, row in examples.items()))

    def make_rank_prompt(case, repair=None):
        payload = _rank_payload(pools[case["id"]])
        return rank_prompt(
            method, case["turns"], payload, repair=repair,
            query_analysis=user[case["id"]]["final"]["value"] if staged else None,
            candidate_analyses={row["id"]: examples[digest(row["display"])]["final"]["value"]
                                for row in payload} if staged else None,
        )

    rank = _parse_phase(
        engine, prefix + "/ranking", key_prefix + "/ranking", {row["id"]: row for row in cases}, make_rank_prompt,
        lambda raw, case: parse_rank(raw, [x["slot"] for x in pools[case["id"]]["presentation"]]),
        config["rank_tokens"],
    )
    results = []
    for case in cases:
        case_id = case["id"]
        row = rank[case_id]
        pool = pools[case_id]
        mapping = {x["slot"]: x["candidate_id"] for x in pool["presentation"]}
        labels = row["final"]["ranking"]
        ordered = [mapping[label] for label in labels] if labels else [item["id"] for item in pool["candidates"]]
        results.append({"id": case_id, "method": method, "ranking": ordered,
                        "fallback": labels is None, **row})
    freeze_jsonl(output, results)
    freeze_json(directory / f"{method}-wall.json", {"stage_wall_seconds": time.perf_counter() - start,
                                                      "device": args.device, "finished_at_utc": utc_now()})


def _reply_shards(cases, count):
    if not 1 <= count <= len(cases):
        raise ValueError("Invalid generation shard count.")
    # Cases with identical actual dialogue always share one cache writer.
    from ..runtime import render_turns

    history = {case["id"]: digest(render_turns(case["turns"])) for case in cases}
    key_index = {key: index % count for index, key in enumerate(sorted(set(history.values())))}
    if len(key_index) < count:
        raise ValueError("Not enough distinct histories for the requested generation shards.")
    return {case_id: key_index[key] for case_id, key in history.items()}


def combine_replies(args, cases):
    phase = _phase(args)
    assignments = _reply_shards(cases, args.shard_count)
    directory = args.run / "replies" / "shards" / phase
    rows = []
    for index in range(args.shard_count):
        records = read_jsonl(directory / f"part-{index}.jsonl")
        if any(assignments.get(row["id"]) != index for row in records):
            raise ValueError("Generation output is outside its assigned shard.")
        rows.extend(records)
    _check_matrix(cases, rows)
    indexed = {(row["method"], row["id"]): row for row in rows}
    freeze_jsonl(args.run / "replies" / f"{phase}.jsonl",
                 (indexed[method, case["id"]] for method in METHODS for case in cases))


def run_replies(args, config, cases, pools, engine):
    phase = _phase(args)
    rows = [row for arm in METHODS for row in read_jsonl(args.run / "rankings" / phase / f"{arm}.jsonl")]
    _check_matrix(cases, rows)
    count, index = args.shard_count, args.shard_index
    assignments = _reply_shards(cases, count)
    freeze_json(args.run / "generation-plans" / f"{phase}.json", {"count": count, "case_to_shard": assignments})
    if not 0 <= index < count:
        raise ValueError("Generation shard index is outside the plan.")
    rows = [row for row in rows if assignments[row["id"]] == index]
    by_case = {row["id"]: row for row in cases}
    tokenizer = local_tokenizer(args.models / config["generator"])
    messages = {}
    metadata = {}
    for row in rows:
        case_id, method = row["id"], row["method"]
        lookup = {item["id"]: item for item in pools[case_id]["candidates"]}
        ranking = row["ranking"]
        if method != "N0" and (len(ranking) != 8 or set(ranking) != lookup.keys()):
            raise ValueError(f"Incomplete ranking for {case_id} {method}")
        # All six methods use the original neutral generation prompt. B is the common prompt route.
        key = f"{case_id}:{method}"
        messages[key], metadata[key] = generation_request(
            by_case[case_id], [lookup[item] for item in ranking[:3]], "B", tokenizer, config,
        )
    suffix = "" if count == 1 else f"-{index}"
    raw = engine.infer(phase + "/generation" + suffix, messages, max_tokens=config["reply_tokens"], cache_namespace=SCHEMA + "/generation")
    if set(raw) != set(messages):
        raise ValueError("Generation did not return every frozen request.")
    directory = args.run / "replies"
    output = directory / f"{phase}.jsonl" if count == 1 else directory / "shards" / phase / f"part-{index}.jsonl"
    freeze_jsonl(output, (
        {"id": row["id"], "method": row["method"], "split": by_case[row["id"]]["cohort"],
         "source_dialogue_id": by_case[row["id"]]["source_dialogue_id"],
         "ranking": row["ranking"], "selected_ids": row["ranking"][:3], "fallback": row["fallback"],
         "parse_status": row["parse_status"], "reply": result["raw"] or None, "status": result["status"],
         "truncated": result["truncated"], "cache_key": result["cache_key"], **metadata[key]}
        for row in rows if (key := f'{row["id"]}:{row["method"]}') in raw for result in [raw[key]]
    ))


def _stage_start(args, protocol):
    path = args.run / _phase(args) / "running.json"
    revision = args.revision
    if not 0 <= revision <= protocol["budgets"]["maximum_calibration_revisions"]:
        raise ValueError("This protocol allows at most two calibration revisions.")
    record = {
        "phase": _phase(args), "inference": protocol["inference"], "protocol_sha256": file_hash(args.protocol),
        "method_source_sha256": file_hash("src/acr/support_fit/methods.py"),
        "runner_sha256": file_hash("src/acr/support_fit/runner.py"),
    }
    if path.exists():
        if read_json(path) != record:
            raise ValueError("Frozen phase settings changed.")
    else:
        freeze_json(path, record)


def _require_eval_design(args):
    # The manifest is generated by the blinded evaluation package builder before main inference.
    from .reporting import verify_design

    verify_design(args.run)


def _dispatch(args):
    protocol = read_json(args.protocol)
    config = protocol["inference"]
    command = args.command
    if command == "sources":
        from .data import prepare_sources
        return prepare_sources(args.run, seed=protocol["seed"], history_tokens=config["history_tokens"])
    if command == "freeze":
        return _freeze_behavior(args, protocol)
    if args.cohort in {"pilot", "extes"}:
        _freeze_behavior(args, protocol, verify=True)
    if command == "pools":
        from .data import build_pools
        cohort = "calibration" if args.cohort == "smoke" else args.cohort
        return build_pools(args.run, cohort=cohort, device=args.device, model_root=args.models,
                           generator=config["generator"], retriever=config["retriever"],
                           example_tokens=config["example_tokens"])
    if command == "review":
        from .reporting import review_work
        return review_work(args, protocol)
    if command == "cost":
        from .reporting import cost_report
        return cost_report(args.run)
    if args.cohort in {"pilot", "extes"}:
        _require_eval_design(args)
    if args.cohort == "extes" and not (args.run / "replies/pilot.jsonl").is_file():
        raise ValueError("Complete frozen ESConv pilot replies before running ExTES methods.")
    _stage_start(args, protocol)
    cases, pools = _inputs(args)
    if command in {"replies", "join-replies"} and args.cohort in {"pilot", "extes"}:
        if args.shard_count != protocol.get("generation_shards", 1):
            raise ValueError("Generation shard count differs from the frozen protocol.")
    if command == "join-replies":
        return combine_replies(args, cases)
    engine = inference(args, config)
    try:
        if command == "ranks":
            for method in args.methods.split(","):
                if method not in METHODS:
                    raise ValueError(f"Unsupported arm {method}")
                run_ranker(args, config, cases, pools, method, engine)
        elif command == "replies":
            run_replies(args, config, cases, pools, engine)
    finally:
        engine.release()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, default=ROOT)
    cli.add_argument("--protocol", type=Path, default=ROOT / "protocol.json")
    cli.add_argument("--models", type=Path, default=DEFAULT_MODEL_ROOT)
    cli.add_argument("--device", default="cuda:0")
    cli.add_argument("--cohort", choices=("smoke", "calibration", "pilot", "extes"), default="smoke")
    cli.add_argument("--revision", type=int, default=0)
    commands = cli.add_subparsers(dest="command", required=True)
    commands.add_parser("sources")
    commands.add_parser("pools")
    commands.add_parser("freeze")
    ranks = commands.add_parser("ranks")
    ranks.add_argument("--methods", default=",".join(METHODS))
    replies = commands.add_parser("replies")
    replies.add_argument("--shard-count", type=int, default=1)
    replies.add_argument("--shard-index", type=int, default=0)
    join = commands.add_parser("join-replies")
    join.add_argument("--shard-count", type=int, required=True)
    review = commands.add_parser("review")
    review.add_argument("kind", choices=("freeze-design", "export-replies", "metrics", "semantic"))
    commands.add_parser("cost")
    args = cli.parse_args()
    _dispatch(args)


if __name__ == "__main__":
    main()
