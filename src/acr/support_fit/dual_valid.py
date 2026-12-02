"""Read-only integration checks for the two independently defined ESConv valid protocols."""

import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
import tempfile

from ..io import digest, file_hash, freeze_bytes, freeze_json, freeze_jsonl, read_json, read_jsonl

ROOT = Path("experiments/esconv-dual-valid-v1")
STANDARD = Path("experiments/support-fit-standard-eval-v1")


def write_summary(path, content):
    """Atomically rebuild a derived report or acceptance view from verified artifacts."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        handle.write(content)
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def prepare(root):
    """Materialize a separate read-only block input view and its original request index."""
    from .standard_benchmark import _request
    from .standard_metrics import match_inputs, verified_inputs
    from .dual_metrics import assert_writable_run

    preserved_inputs(root)
    assert_writable_run(root)
    binding = verified_inputs(STANDARD, STANDARD.parent / "support-fit-pilot-v1", "valid")
    matched, replies, _ = match_inputs(STANDARD / "references-valid.jsonl",
                                      [STANDARD / "replies/valid.jsonl"], "valid")
    refs = {row["query_id"]: row for row in matched["ESConv"]}
    directory = root / "block2156"
    files = {}
    for source, destination in (
            (STANDARD / "queries.jsonl", directory / "queries.jsonl"),
            (STANDARD / "references-valid.jsonl", directory / "references.jsonl"),
            (STANDARD / "replies/valid.jsonl", directory / "replies.jsonl")):
        assert_writable_run(destination.parent)
        freeze_bytes(destination, source.read_bytes())
        files[destination.name] = {"source": str(source), "sha256": file_hash(destination)}
    cached, index = {}, []
    for row in read_jsonl(STANDARD / "replies/valid.jsonl"):
        key = row["cache_key"]
        if key not in cached:
            record = _request(STANDARD, key)
            path = STANDARD / "inference/cache" / key[:2] / (key + ".json")
            cached[key] = (record, file_hash(path))
        record, checksum = cached[key]
        if record["raw"] != row["reply"] or row["status"] != "ok":
            raise ValueError("A block prediction differs from its original generation cache.")
        ref = refs[row["id"]]
        index.append({
            "protocol": "block2156", "query_id": row["id"], "method": row["method"],
            "source_dialogue_id": row["source_dialogue_id"], "history_sha256": row["history_sha256"],
            "prediction_sha256": digest(row["reply"]), "reference_sha256": digest(ref["reference"]),
            "cache_key": key, "original_cache_sha256": checksum,
            "cache_namespace": record["request"]["cache_namespace"],
            "new_generation_calls": 0,
        })
    if len(replies) != 12936 or len(index) != 12936:
        raise ValueError("The original block protocol is incomplete.")
    freeze_jsonl(directory / "prediction-index.jsonl", index)
    protocol = read_json(root / "protocol.json")
    for name in ("block2156", "utterance2621"):
        assert_writable_run(root / name)
        freeze_json(root / name / "protocol.json", {
            "version": protocol["version"], "protocol": name, **protocol[name],
            "generation": protocol["generation"], "metrics": protocol["metrics"],
        })
    freeze_json(directory / "input-manifest.json", {
        "protocol": "block2156", "binding": binding, "copied_frozen_inputs": files,
        "prediction_index_sha256": file_hash(directory / "prediction-index.jsonl"),
        "method_items": len(index), "unique_original_generation_requests": len(cached),
        "new_generation_calls": 0, "copy_policy": "Exact source bytes in independent protocol directory",
    })
    return {"block_queries": len(refs), "block_method_items": len(index),
            "original_unique_generation_requests": len(cached), "new_generation_calls": 0}


def preserved_inputs(root):
    """Verify every original file byte and detect additions in the read-only input trees."""
    record = read_json(root / "source-manifest.json")
    snapshot = root / "verification/baseline-inventories.json"
    if file_hash(snapshot) != record["inventory_sha256"]:
        raise ValueError("The original experiment inventory changed.")
    if file_hash(root / "protocol.json") != record["protocol_sha256"]:
        raise ValueError("The dual-valid protocol differs from the source manifest.")
    counts = {}
    for directory, expected in read_json(snapshot).items():
        base = Path(directory)
        actual = {str(path.relative_to(base)): file_hash(path) for path in sorted(base.rglob("*"))
                  if path.is_file()}
        if actual != expected:
            changed = sorted(set(actual) ^ set(expected) | {
                name for name in actual.keys() & expected.keys() if actual[name] != expected[name]
            })
            raise ValueError(f"Read-only inputs changed in {base}: {changed[:10]}")
        counts[directory] = len(actual)
    for name, checksum in record["frozen_sources"].items():
        if file_hash(name) != checksum:
            raise ValueError(f"A frozen source differs from its original fingerprint: {name}")
    for field in ("train_library", "fixed_index"):
        source = record[field]
        if file_hash(source["path"]) != source["sha256"]:
            raise ValueError(f"The frozen {field} changed.")
    return {"status": "verified", "inventoried_files": counts,
            "total_files": sum(counts.values()), "train_examples": record["train_library"]["rows"]}


def checked_items(path, methods, expected_queries):
    rows = read_jsonl(path)
    keys = [(row["method"], row["query_id"]) for row in rows]
    counts = Counter(row["method"] for row in rows)
    if (len(set(keys)) != len(keys) or counts != Counter({m: expected_queries for m in methods})
            or len({row["query_id"] for row in rows}) != expected_queries
            or len({row["source_dialogue_id"] for row in rows}) != 195):
        raise ValueError(f"Metric item coverage is incomplete or duplicated: {path}")
    for method in methods:
        if {row["query_id"] for row in rows if row["method"] == method} != {key[1] for key in keys}:
            raise ValueError(f"Method {method} has different target membership.")
    return rows


def rebuilt_means(items, metrics):
    groups = defaultdict(lambda: defaultdict(list))
    for row in items:
        for field in metrics:
            value = row[field]
            if not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"Invalid item score for {row['method']}/{row['query_id']}/{field}")
            groups[row["method"]][field].append(value)
    return {method: {field: math.fsum(values) / len(values) for field, values in fields.items()}
            for method, fields in groups.items()}


def verify_score_recovery(root):
    """Execute completed scoring entry points with a scorer that fails if called."""
    from . import dual_bertscore, dual_metrics

    original = dual_bertscore.score

    def unexpected_score(*args, **kwargs):
        raise AssertionError("A completed scoring recovery attempted a new BERTScore call.")

    result = {}
    dual_bertscore.score = unexpected_score
    try:
        for protocol, action, label in (
                ("block2156", dual_metrics.score_block, "block"),
                ("utterance2621", dual_metrics.score_utterance, "utterance")):
            directory = root / protocol / "metrics"
            files = (*dual_metrics.FILES, "metric-manifest.json")
            before = {name: file_hash(directory / name) for name in files}
            completed = action(root)
            after = {name: file_hash(directory / name) for name in files}
            if before != after:
                raise ValueError(f"Completed scoring recovery modified its frozen results for {protocol}.")
            receipt = {
                "protocol": protocol, "status": "passed", "scored_items": completed["scored_items"],
                "new_bert17_scoring_calls": 0, "new_generation_calls": 0,
                "score_function_replaced_by_fail_if_called": True,
                "artifact_hashes_unchanged": True, "artifact_sha256": after,
            }
            freeze_json(root / "verification" / f"metrics-{label}-resume.json", receipt)
            result[protocol] = receipt
    finally:
        dual_bertscore.score = original
    return result


def verify(root):
    """Independently connect delivered metric rows to the intended texts and targets."""
    from ..run import DEFAULT_MODEL_ROOT
    from . import dual_data, dual_metrics, dual_runner
    from .dual_cost import generation_cost

    result = {"preservation": preserved_inputs(root), "metrics": dual_metrics.verify(root)}
    queries = dual_data.load_cases(root / "utterance2621")
    data_manifest = read_json(root / "utterance2621/data-manifest.json")
    for name, record in data_manifest["artifacts"].items():
        if file_hash(root / "utterance2621" / name) != record["sha256"]:
            raise ValueError(f"An author-protocol data artifact changed: {name}")
    references = read_jsonl(root / "utterance2621/references.jsonl")
    raw = read_jsonl(data_manifest["source"]["path"])
    source_map = {}
    for row in read_jsonl(STANDARD / "queries.jsonl"):
        source_map[row["source_row"]] = row["source_dialogue_id"]
    expected_targets = {
        f"utterance2621/{source_map[line]}/{index}"
        for line, dialogue in enumerate(raw, 1)
        for index, message in enumerate(dialogue["dialog"])
        if index > 0 and message["speaker"] == "sys"
    }
    if expected_targets != {row["id"] for row in queries} or len(expected_targets) != 2621:
        raise ValueError("The final single-utterance target set differs from independent raw enumeration.")
    for row in queries:
        target = row["target_message_index"]
        if (len(row["author_history_token_ids"]) > 160 or row["history_sha256"] != digest(row["turns"])
                or any(int(turn["id"][1:]) >= target for turn in row["turns"])
                or any(span["source_message_index"] >= target for span in row["history_token_spans"])):
            raise ValueError(f"Future material or an invalid history window in {row['id']}.")
    _, oracle = dual_data.audit_oracle(Path(data_manifest["source"]["path"]), queries, references)
    if not oracle["passed"] or oracle["targets_compared"] != 2621:
        raise ValueError("The original author tokenizer/inputter oracle did not match all targets.")
    result["author_oracle_targets"] = oracle["targets_compared"]
    result["generation"] = dual_runner.verify(root / "utterance2621", DEFAULT_MODEL_ROOT)
    attempts = result["generation"]["attempts"]
    last_valid = {}
    for attempt in attempts:
        if attempt["phase"] == "valid":
            slot = int(Path(attempt["path"]).name.split("-")[1])
            last_valid[slot] = attempt
    if (set(last_valid) != set(range(result["generation"]["workers"]))
            or any(row["finished"] is None or row["finished"]["new_requests"] != 0
                   for row in last_valid.values())):
        raise ValueError("A completed zero-new-request recovery run is required for every worker.")
    result["recovery_actual_new_generation_requests"] = 0
    cost = generation_cost(root / "utterance2621")
    saved_cost = read_json(root / "utterance2621/generation-cost.json")
    for key, value in saved_cost.items():
        if cost.get(key) != value:
            raise ValueError(f"Saved generation costs differ from the completed request records: {key}.")
    result["actual_new_generation_requests"] = cost["actual_new_generation_requests"]
    tests_path = root / "verification/regression-tests.txt"
    tests = tests_path.read_text(encoding="utf-8")
    if "passed" not in tests or any(word in tests for word in ("FAILED", "ERROR", "skipped")):
        raise ValueError("A complete passing regression test receipt is required.")
    result["regression_test_receipt_sha256"] = file_hash(tests_path)
    protocol_items = {}
    for protocol, methods, count in (
            ("block2156", ("N0", "B", "D", "P", "G", "M"), 2156),
            ("utterance2621", ("N0", "B"), 2621)):
        directory = root / protocol
        if protocol == "block2156":
            materialized = read_json(directory / "input-manifest.json")
            for name, record in materialized["copied_frozen_inputs"].items():
                if (file_hash(directory / name) != record["sha256"]
                        or file_hash(record["source"]) != record["sha256"]):
                    raise ValueError(f"The independent block input view changed: {name}.")
            if file_hash(directory / "prediction-index.jsonl") != materialized["prediction_index_sha256"]:
                raise ValueError("The block generation request index changed.")
        items = checked_items(directory / "metrics/per_item_metrics.jsonl", methods, count)
        if protocol == "block2156":
            refs = {row["query_id"]: row for row in read_jsonl(STANDARD / "references-valid.jsonl")}
            replies = read_jsonl(STANDARD / "replies/valid.jsonl")
        else:
            refs = {row["query_id"]: {**row, "reference": row["reference_author_decoded"]}
                    for row in references}
            replies = read_jsonl(directory / "replies.jsonl")
        reply_map = {(row["method"], row["id"]): row for row in replies}
        if len(reply_map) != len(replies) or len(reply_map) != count * len(methods):
            raise ValueError(f"Duplicated or incomplete delivered predictions for {protocol}.")
        for row in items:
            key = (row["method"], row["query_id"])
            ref, reply = refs[row["query_id"]], reply_map[key]
            history = ref.get("history_sha256", ref.get("visible_turns_sha256"))
            if (row["reference_sha256"] != digest(ref["reference"])
                    or row["prediction_sha256"] != digest(reply["reply"])
                    or row["history_sha256"] != history or reply["history_sha256"] != history
                    or row["source_dialogue_id"] != ref["source_dialogue_id"]
                    or reply["source_dialogue_id"] != ref["source_dialogue_id"]):
                raise ValueError(f"Metric row/text/source join mismatch for {protocol}/{key}.")
        means = rebuilt_means(items, ("ROUGE-L", "BERT17", "Len"))
        with (directory / "metrics/generation_metrics.csv").open(newline="", encoding="utf-8") as handle:
            aggregates = list(csv.DictReader(handle))
        if len(aggregates) != len(methods) or {row["method"] for row in aggregates} != set(methods):
            raise ValueError(f"Incomplete main result table for {protocol}.")
        for row in aggregates:
            if (row["protocol"] != protocol or int(row["N_dialogues"]) != 195 or int(row["N_queries"]) != count
                    or not all(math.isfinite(float(row[name])) for name in (
                        "BLEU-2", "BLEU-4", "ROUGE-L", "BERT17", "Distinct-1", "Distinct-2", "Len"))):
                raise ValueError(f"Invalid aggregate score or coverage metadata for {protocol}.")
        bleu_statistics, item_scores = {}, {}
        item_map = {(row["method"], row["query_id"]): row for row in items}
        reference_order = list(refs)
        for aggregate in aggregates:
            for name, value in means[aggregate["method"]].items():
                if abs(value - float(aggregate[name])) > 1e-10:
                    raise ValueError(f"Per-item scores do not rebuild {protocol}/{aggregate['method']}/{name}.")
            method = aggregate["method"]
            ordered = [item_map[method, query] for query in reference_order]
            predictions = [dual_metrics.tokenize(reply_map[method, row["query_id"]]["reply"]) for row in ordered]
            reference_tokens = [dual_metrics.tokenize(refs[row["query_id"]]["reference"]) for row in ordered]
            corpus_bleu = dual_metrics.direct_bleu(predictions, reference_tokens)
            if (abs(corpus_bleu[1] - float(aggregate["BLEU-2"])) > 1e-10
                    or abs(corpus_bleu[3] - float(aggregate["BLEU-4"])) > 1e-10):
                raise ValueError(f"Direct author corpus BLEU does not rebuild {protocol}/{method}.")
            for n in (1, 2):
                grams = Counter(tuple(tokens[i:i + n]) for tokens in predictions
                                for i in range(len(tokens) - n + 1))
                expected = 100 * len(grams) / grams.total() if grams else 0
                if abs(expected - float(aggregate[f"Distinct-{n}"])) > 1e-10:
                    raise ValueError(f"Complete-window Distinct does not rebuild {protocol}/{method}.")
            if any(row["Len"] != len(tokens) for row, tokens in zip(ordered, predictions, strict=True)):
                raise ValueError(f"Per-item token lengths differ from actual texts for {protocol}/{method}.")
            bleu_statistics[method] = dual_metrics.bleu_sufficient(predictions, reference_tokens)
            item_scores[method] = {metric: [row[metric] for row in ordered] for metric in ("ROUGE-L", "BERT17")}
        with (directory / "metrics/paired_differences.csv").open(newline="", encoding="utf-8") as handle:
            pairs = list(csv.DictReader(handle))
        comparisons = read_json(root / "protocol.json")[protocol]["comparisons"]
        expected_pairs = {(f"{a}-{b}", metric) for a, b in comparisons
                          for metric in ("BLEU-2", "BLEU-4", "ROUGE-L", "BERT17")}
        if len(pairs) != len(expected_pairs) or {(r["comparison"], r["metric"]) for r in pairs} != expected_pairs:
            raise ValueError(f"Incomplete planned paired comparisons for {protocol}.")
        for pair in pairs:
            if (int(pair["bootstrap_draws"]) != 10000 or int(pair["bootstrap_seed"]) != 20261117
                    or int(pair["N_dialogues"]) != 195 or int(pair["N_queries"]) != count
                    or pair["bootstrap_unit"] != "source_dialogue_id"
                    or float(pair["ci95_low"]) > float(pair["ci95_high"])
                    or not all(math.isfinite(float(pair[key])) for key in ("difference", "ci95_low", "ci95_high"))):
                raise ValueError(f"Invalid cluster-bootstrap metadata for {protocol}.")
        recomputed = dual_metrics.bootstrap(
            [refs[query]["source_dialogue_id"] for query in reference_order],
            bleu_statistics, item_scores, comparisons,
        )
        recomputed_by_key = {(row["comparison"], row["metric"]): row for row in recomputed}
        for row in pairs:
            current = recomputed_by_key[row["comparison"], row["metric"]]
            if any(abs(float(row[field]) - current[field]) > 1e-10
                   for field in ("difference", "ci95_low", "ci95_high")):
                raise ValueError(f"Rebuilt full-precision cluster interval differs for {protocol}/{row['comparison']}/{row['metric']}.")
        resume_path = root / "verification" / f"metrics-{'block' if protocol == 'block2156' else 'utterance'}-resume.json"
        resume = read_json(resume_path)
        if (resume["status"] != "passed" or resume["scored_items"] != len(items)
                or resume["new_bert17_scoring_calls"] != 0 or not resume["artifact_hashes_unchanged"]):
            raise ValueError(f"A verified zero-new-score recovery receipt is required for {protocol}.")
        for name, checksum in resume["artifact_sha256"].items():
            if file_hash(directory / "metrics" / name) != checksum:
                raise ValueError(f"The score recovery receipt differs from its actual artifacts for {protocol}.")
        protocol_items[protocol] = len(items)
    result["independently_verified_method_items"] = protocol_items
    result["sources_common_to_both_protocols"] = len({
        row["source_dialogue_id"] for row in queries
    } & {row["source_dialogue_id"] for row in read_jsonl(STANDARD / "queries.jsonl")})
    if result["sources_common_to_both_protocols"] != 195:
        raise ValueError("The two protocols have different validation source membership.")
    result["verification_code_sha256"] = file_hash(__file__)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT)
    parser.add_argument("--receipt", type=Path, help="Save verified evidence under the new run; verification defaults to stdout only.")
    parser.add_argument("action", choices=("prepare", "preserve", "recover", "verify"))
    args = parser.parse_args()
    if args.action == "prepare":
        result = prepare(args.run)
    elif args.action == "recover":
        result = verify_score_recovery(args.run)
    elif args.action == "verify":
        result = verify(args.run)
    else:
        result = preserved_inputs(args.run)
    if args.receipt:
        from .dual_metrics import assert_writable_run

        if args.action != "verify" or not args.receipt.resolve().is_relative_to(args.run.resolve()):
            parser.error("--receipt requires full verify and a destination within this new run.")
        assert_writable_run(args.receipt.parent)
        write_summary(args.receipt, json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    print(result)


if __name__ == "__main__":
    main()
