"""Two-table scoring and read-only verification for the five-arm block experiment."""

import argparse
from collections import Counter
import csv
from dataclasses import dataclass
import fcntl
import json
import math
from pathlib import Path
import time

import numpy as np

from ..io import digest, file_hash, freeze_json, freeze_jsonl, freeze_text, read_json
from ..runtime import model_fingerprint
from . import dual_bertscore as bert
from . import dual_metrics as dual
from . import profile_data as data
from .profile_prompts import EXTRACTION_STAGES, METHODS, METHOD_NAMES, PROFILE_TOKENS
from .standard_metrics import strict_jsonl
from .vendor.esconv_coco.rouge import Rouge


DEFAULT_RUN = dual.ROOT / "experiments/support-profile-rerank-v1"
HISTORICAL_RUN = dual.ROOT / "experiments/esconv-dual-valid-v1"
HISTORICAL_MANIFEST_SHA256 = "06211cba5ef158cda49ee453fc8a84e54d806a12726a7c709af1baa35603e4a6"
HISTORICAL_BERT_SIGNATURE = {
    "model_sha256": dual.MODEL_SHA, "base_layers": 24, "active_layers": 17, "dtype": "float32", "idf": False,
    "rescale_with_baseline": False, "all_layers": False, "use_fast_tokenizer": False,
    "tokenizer": "RobertaTokenizer", "bert-score": "0.3.13", "transformers": "4.57.3",
}
# Historical evaluate() uses a fixed display-name map. Translate its internal labels
# at this boundary so its verified source bytes and legacy entry points stay intact.
LEGACY_LABEL = dict(zip(METHODS, dual.METHODS))
COMPARISONS = tuple((method, "baseline") for method in METHODS[1:])
CI_METRICS = ("BLEU-2", "BLEU-4", "ROUGE-L", "BERT17")
METRIC_COLUMNS = (*CI_METRICS, "Distinct-2", "Len")
DISPLAY_COLUMN = {metric: ("BERTScore-F1" if metric == "BERT17" else metric) for metric in METRIC_COLUMNS}
TABLE_FIELDS = ("方法", "对话数", "目标数", *DISPLAY_COLUMN.values())
CI_FIELDS = ("方法", "基线", "指标", "对话数", "目标数", "差值", "95%下界", "95%上界", "重采样次数", "种子", "簇单位")
TABLES = ("main", "pal_subset")
ARTIFACTS = ("per_item_metrics.jsonl", *(f"{name}_{kind}.csv" for name in TABLES
                                       for kind in ("metrics", "paired_intervals")))


@dataclass
class Inputs:
    refs: list
    subset_ids: list
    replies: dict
    rankings: dict
    hashes: dict
    inference: dict
    inference_dir: Path

    def tables(self):
        by_id = {ref["query_id"]: ref for ref in self.refs}
        return {"main": self.refs, "pal_subset": [by_id[qid] for qid in self.subset_ids]}


def _real_stage(run, stage):
    if stage not in {"smoke", "full"}:
        raise ValueError(f"Unknown inference stage: {stage}")
    return run / "runs" / stage


def _writable(run, directory):
    run, directory = Path(run).absolute(), Path(directory).absolute()
    dual.assert_writable_run(run)
    protected = [HISTORICAL_RUN, dual.ROOT / "experiments/support-fit-v2"]
    if any(p.resolve() in (run.resolve(), *run.resolve().parents) for p in protected):
        raise ValueError(f"Output directory overlaps a historical experiment: {run}")
    if directory.resolve() != directory or run.resolve() not in directory.parents:
        raise ValueError(f"Output directory must be inside the run and use no symlinks: {directory}")


def _history_inputs():
    directory = HISTORICAL_RUN / "block2156/metrics"
    path = directory / "metric-manifest.json"
    sha = dual.require_hash(path, HISTORICAL_MANIFEST_SHA256)
    item_path = directory / "per_item_metrics.jsonl"
    item_sha = dual.require_hash(item_path, read_json(path)["artifact_sha256"][item_path.name])
    return {str(path): sha, str(item_path): item_sha}


def _index_stage_rows(path, expected, refs, subset_ids, *, reply=False):
    rows = {}
    for row in strict_jsonl(path):
        key = (row.get("id"), row.get("method"))
        if key in rows or key not in expected:
            raise ValueError(f"Unexpected or duplicated inference row in {path}: {key}")
        ref = refs[key[0]]
        if reply and (
            row.get("status") != "ok"
            or not isinstance(row.get("reply"), str) or not row["reply"].strip()
            or row.get("source_dialogue_id") != ref["source_dialogue_id"]
            or row.get("history_sha256") != ref["visible_turns_sha256"]
            or row.get("in_pal_subset") is not (key[0] in subset_ids)
            or row.get("extra_state_tokens") != 0
            or not isinstance(row.get("cache_key"), str) or not row["cache_key"]
        ):
            raise ValueError(f"Failed or mismatched prediction: {key}")
        rows[key] = row
    if rows.keys() != expected:
        raise ValueError(f"Missing {len(expected - rows.keys())} method rows in {path}")
    return rows


def load_inputs(run, stage):
    from .profile_runner import files_in_stage, source_hashes

    run = Path(run).resolve()
    stage_dir = _real_stage(run, stage)
    data.validate(run)
    data_manifest = run / "data/manifest.json"
    paths = {name: stage_dir / name for name in ("replies.jsonl", "rankings.jsonl", "representations.jsonl",
                                                  "generation-plan.jsonl", "inference-manifest.json")}
    inference = read_json(paths["inference-manifest.json"])
    if (inference["status"] != "complete" or inference["stage"] != stage or inference["simulated"] is not False
            or tuple(inference["methods"]) != METHODS
            or inference["data_manifest_sha256"] != file_hash(data_manifest)
            or inference["protocol_sha256"] != file_hash(run / "protocol.json")
            or inference["source_sha256"] != source_hashes()):
        raise ValueError("Inference provenance does not match this scoring stage")
    for name, key in (("replies.jsonl", "reply_sha256"), ("rankings.jsonl", "rankings_sha256"),
                      ("representations.jsonl", "representations_sha256"), ("generation-plan.jsonl", "plan_sha256")):
        dual.require_hash(paths[name], inference[key])
    if any(inference[key] != value for key, value in files_in_stage(stage_dir, run / "real").items()):
        raise ValueError("Inference request or cache fingerprints no longer match the manifest")
    all_refs = data.load_references(run)
    refs_by_id = {ref["query_id"]: ref for ref in all_refs}
    selected = [row["case"]["id"] for row in data.load_inference(run)] if stage == "full" else data.load_smoke_ids(run)
    if list(inference["query_ids"]) != selected or len(set(selected)) != len(selected):
        raise ValueError("Inference lacks the fixed ordered query IDs for this stage")
    refs = [refs_by_id[qid] for qid in selected]
    selected_ids = set(selected)
    subset = [qid for qid in data.load_subset_ids(run) if qid in selected_ids]
    if not subset:
        raise ValueError("This stage has no eligible PAL subset targets")
    if stage == "full" and (len(selected), len(subset), len({r["source_dialogue_id"] for r in refs}),
                           len({refs_by_id[qid]["source_dialogue_id"] for qid in subset})) != (2156, 1620, 195, 195):
        raise ValueError("Scoring requires the complete 2,156- and 1,620-target corpora, each with 195 sources")
    grid = {(qid, method) for qid in selected for method in METHODS}
    replies = _index_stage_rows(paths["replies.jsonl"], grid, refs_by_id, set(subset), reply=True)
    rankings = _index_stage_rows(paths["rankings.jsonl"], grid, refs_by_id, set(subset))
    _index_stage_rows(paths["representations.jsonl"], grid, refs_by_id, set(subset))
    for key, row in replies.items():
        selected_ids = row.get("selected_ids")
        rank = rankings[key]
        if (not isinstance(selected_ids, list) or len(selected_ids) != 3 or len(set(selected_ids)) != 3
                or rank["top3"] != selected_ids or rank["ranking"][:3] != selected_ids
                or len(rank["ranking"]) != 8 or set(rank["slot_to_candidate"]) != set("ABCDEFGH")
                or len(set(rank["ranking"])) != 8 or set(rank["ranking"]) != set(rank["slot_to_candidate"].values())):
            raise ValueError(f"Reply and ranking selected examples do not agree: {key}")
    input_paths = (*paths.values(), run / "protocol.json", data_manifest, *(data_manifest.parent / name for name in (
        "inference.jsonl", "references.jsonl", "pal-subset-ids.txt", "smoke.json")))
    hashes = {str(path): file_hash(path) for path in input_paths}
    hashes.update(_history_inputs())
    return Inputs(refs, subset, replies, rankings, hashes, inference, stage_dir)


def _grid(inputs):
    return [(method, ref["query_id"], ref["source_dialogue_id"]) for method in METHODS for ref in inputs.refs]


def _text_pairs(inputs, signature):
    refs = {ref["query_id"]: ref["reference"] for ref in inputs.refs}
    return {
        (method, qid, source): (inputs.replies[qid, method]["reply"], refs[qid], digest({
            "signature": signature, "prediction": inputs.replies[qid, method]["reply"], "reference": refs[qid]}))
        for method, qid, source in _grid(inputs)
    }


def _bert_cache_entry(cache, key, prediction, reference, signature):
    path = cache / f"{key}.json"
    if not path.exists():
        return None
    row = read_json(path)
    expected = {"key": key, "signature": signature, "prediction_sha256": digest(prediction),
                "reference_sha256": digest(reference)}
    if any(row.get(k) != v for k, v in expected.items()) or not math.isfinite(row.get("BERT17", math.nan)):
        raise ValueError(f"Invalid BERTScore cache record: {path}")
    bert.validate_lengths(row)
    return row


def _cache_records(pairs, cache, signature):
    unique = {key: (prediction, reference) for prediction, reference, key in pairs.values()}
    return {key: row for key, (prediction, reference) in unique.items()
            if (row := _bert_cache_entry(cache, key, prediction, reference, signature)) is not None}


def _pair_source(row):
    return "historical_block2156" if row.get("origin") == "block2156 exact text pair and signature import" else "scorer"


def _validate_historical_values(records):
    # A cache key identifies the texts and scorer, not the F1 value. A resumed
    # import must still agree with the original immutable per-item result.
    pending = {(row["prediction_sha256"], row["reference_sha256"]): row
               for row in records.values() if _pair_source(row) == "historical_block2156"}
    if not pending:
        return
    for original in strict_jsonl(HISTORICAL_RUN / "block2156/metrics/per_item_metrics.jsonl"):
        pair = (original["prediction_sha256"], original["reference_sha256"])
        cached = pending.pop(pair, None)
        if cached is None:
            continue
        if (cached["signature"] != HISTORICAL_BERT_SIGNATURE
                or any(cached[field] != original[field] for field in ("BERT17", *bert.LENGTH_FIELDS))):
            raise ValueError("Imported BERTScore differs from its frozen historical score or length audit")
        if not pending:
            return
    raise ValueError("Imported BERTScore text pair is absent from the frozen historical corpus")


def score_pairs(inputs, *, cache, model_path, signature, device, batch_size, cpu_threads):
    pairs = _text_pairs(inputs, signature)
    before = _cache_records(pairs, cache, signature)
    _validate_historical_values(before)
    predictions = [prediction for prediction, _, _ in pairs.values()]
    references = [reference for _, reference, _ in pairs.values()]
    seed = {"block_score_eligible_items": 0, "block_score_eligible_pairs": 0, "block_score_imported_pairs": 0}
    if signature == HISTORICAL_BERT_SIGNATURE:
        seed = dual.seed_block_scores(HISTORICAL_RUN, predictions, references, cache, model_path)
    values, state = bert.score(predictions, references, cache=cache, model_path=model_path,
                               device=device, batch_size=batch_size, cpu_threads=cpu_threads)
    audits = state.pop("_item_length_audits")
    if state["signature"] != signature or len(values) != len(pairs) or len(audits) != len(pairs):
        raise ValueError("Scorer signature or score matrix differs from the request")
    completed = _cache_records(pairs, cache, signature)
    imported = {}
    for (item, (_, _, key)), score, audit in zip(pairs.items(), values, audits):
        row = completed[key]
        if score != row["BERT17"] or any(audit[name] != row[name] for name in bert.LENGTH_FIELDS):
            raise ValueError(f"Score and cache record disagree: {item}")
        imported[item] = {"BERT17": score, "bert_cache_key": key, "bert_source": _pair_source(row), **audit}
    state.update(seed, logical_items=len(pairs), unique_pairs=len(completed), existing_pairs=len(before),
                 historical_pairs=sum(_pair_source(row) == "historical_block2156" for row in completed.values()),
                 scorer_pairs=sum(_pair_source(row) == "scorer" for row in completed.values()))
    return imported, state


def _table_row(method, metrics):
    return {"方法": METHOD_NAMES[method], "对话数": metrics["N_dialogues"], "目标数": metrics["N_queries"],
            **{DISPLAY_COLUMN[name]: float(metrics[name]) for name in METRIC_COLUMNS}}


def _interval_row(method, row):
    return {"方法": METHOD_NAMES[method], "基线": METHOD_NAMES["baseline"], "指标": DISPLAY_COLUMN[row["metric"]],
            "对话数": row["N_dialogues"], "目标数": row["N_queries"], "差值": row["difference"],
            "95%下界": row["ci95_low"], "95%上界": row["ci95_high"], "重采样次数": row["bootstrap_draws"],
            "种子": row["bootstrap_seed"], "簇单位": row["bootstrap_unit"]}


def evaluate(inputs, imported):
    legacy_replies = {(qid, LEGACY_LABEL[m]): reply for (qid, m), reply in inputs.replies.items()}
    legacy_import = {(LEGACY_LABEL[m], qid, source): scores for (m, qid, source), scores in imported.items()}
    legacy_comparisons = tuple((LEGACY_LABEL[a], LEGACY_LABEL[b]) for a, b in COMPARISONS)
    method_by_label = {label: m for m, label in LEGACY_LABEL.items()}
    outputs = {}
    for table, refs in inputs.tables().items():
        rows, agg, ci = dual.evaluate(table, refs, legacy_replies, legacy_import,
                                      tuple(LEGACY_LABEL.values()), legacy_comparisons)
        if table == "main":
            subset = set(inputs.subset_ids)
            outputs["per_item_metrics.jsonl"] = [_item_row(inputs, row, method_by_label[row["method"]], subset)
                                                 for row in rows]
        outputs[f"{table}_metrics.csv"] = [_table_row(method_by_label[row["method"]], row) for row in agg]
        outputs[f"{table}_paired_intervals.csv"] = [
            _interval_row(method_by_label[row["comparison"].split("-")[0]], row) for row in ci]
    return outputs


def _item_row(inputs, row, method, subset):
    qid = row["query_id"]
    key = (qid, method)
    reply, rank = inputs.replies[key], inputs.rankings[key]
    return {**row, "method": method, "method_name": METHOD_NAMES[method], "in_pal_subset": qid in subset,
            "selected_ids": reply["selected_ids"], "generation_request_key": reply["cache_key"],
            "ranking": rank["ranking"], "slot_to_candidate": rank["slot_to_candidate"],
            "ranking_first_request_key": rank["first_request"], "ranking_repair_request_key": rank["repair_request"],
            "ranking_parse_status": rank["parse_status"], "ranking_fallback": rank["fallback"],
            "inference_records": {"id": qid, "method": method, "replies": "../replies.jsonl",
                                  "rankings": "../rankings.jsonl", "representations": "../representations.jsonl",
                                  "generation_plan": "../generation-plan.jsonl"}}


def _source_hashes():
    files = (Path(__file__), Path(dual.__file__), Path(bert.__file__))
    return {str(p.resolve()): file_hash(p) for p in files}


def _protocol():
    return {"lexical_protocol": dual.lexical_provenance(), "environment": dual.environment_provenance(),
            "bootstrap": {"draws": dual.BOOTSTRAP_DRAWS, "seed": dual.BOOTSTRAP_SEED,
                          "unit": "source_dialogue_id", "interval": "percentile", "multiple_comparison_correction": False},
            "code_sha256": _source_hashes()}


def _model_signature(model_path):
    model = model_fingerprint(str(Path(model_path).resolve()))
    if model["sha256"] != dual.MODEL_SHA:
        raise ValueError("The frozen RoBERTa-large checkpoint is required")
    return model, bert.scoring_signature(model)


def _recomputed_tables(inputs, cache, signature, outputs):
    # Independently derive corpus statistics from texts and verified score entries.
    # This uses BLEU sufficient statistics, while the primary table uses direct COCO.
    pairs = _text_pairs(inputs, signature)
    cache_rows = _cache_records(pairs, cache, signature)
    missing = {key for _, _, key in pairs.values()} - cache_rows.keys()
    if missing:
        raise ValueError(f"Missing {len(missing)} BERTScore pairs from the verified result chain")
    _validate_historical_values(cache_rows)
    rouge = Rouge()
    rows = {}
    for item, (prediction, reference, key) in pairs.items():
        method, qid, source = item
        ref = inputs.replies[qid, method]
        entry = cache_rows[key]
        hyp, truth = dual.tokenize(prediction), dual.tokenize(reference)
        expected = {"protocol": "main", "query_id": qid, "source_dialogue_id": source,
                    "history_sha256": ref["history_sha256"], "prediction_sha256": digest(prediction),
                    "reference_sha256": digest(reference), "Len": len(hyp), "BERT17": entry["BERT17"],
                    "ROUGE-L": 100 * rouge.calc_score([" ".join(hyp)], [" ".join(truth)]),
                    "bert_cache_key": key, "bert_source": _pair_source(entry),
                    **{name: entry[name] for name in bert.LENGTH_FIELDS}}
        rows[item] = (hyp, truth, expected)
    subset = set(inputs.subset_ids)
    expected_items = [_item_row(inputs, row, item[0], subset) for item, (_, _, row) in rows.items()]
    if outputs["per_item_metrics.jsonl"] != expected_items:
        raise ValueError("Per-item metrics, input fingerprints, or request lineage disagree with independent verification")
    for table, refs in inputs.tables().items():
        stats, metrics, aggregates = {}, {}, []
        sources = [r["source_dialogue_id"] for r in refs]
        for method in METHODS:
            items = [rows[method, r["query_id"], r["source_dialogue_id"]] for r in refs]
            hypotheses, truths, selected = zip(*items)
            stats[method] = dual.bleu_sufficient(hypotheses, truths)
            bleu = dual.bleu_from_sufficient(stats[method].sum(axis=0))
            metrics[method] = {name: [row[name] for row in selected] for name in ("ROUGE-L", "BERT17")}
            bigrams = {pair for tokens in hypotheses for pair in zip(tokens, tokens[1:])}
            bigram_count = sum(max(len(tokens) - 1, 0) for tokens in hypotheses)
            aggregates.append(_table_row(method, {
                "N_dialogues": len(set(sources)), "N_queries": len(refs), "BLEU-2": bleu[1], "BLEU-4": bleu[3],
                "ROUGE-L": np.mean(metrics[method]["ROUGE-L"]), "BERT17": np.mean(metrics[method]["BERT17"]),
                "Distinct-2": 100 * len(bigrams) / bigram_count if bigram_count else 0.0,
                "Len": sum(len(tokens) for tokens in hypotheses) / len(hypotheses),
            }))
        intervals = [_interval_row(row["comparison"].split("-")[0], row)
                     for row in dual.bootstrap(sources, stats, metrics, COMPARISONS)]
        _compare_tables(outputs[f"{table}_metrics.csv"], aggregates)
        _compare_tables(outputs[f"{table}_paired_intervals.csv"], intervals)
    historical = sum(_pair_source(row) == "historical_block2156" for row in cache_rows.values())
    return {"logical_items": len(rows), "unique_pairs": len(cache_rows),
            "historical_pairs": historical, "scorer_pairs": len(cache_rows) - historical}


def _compare_tables(actual, expected):
    if len(actual) != len(expected):
        raise ValueError("Unexpected number of metric or interval rows")
    for row, wanted in zip(actual, expected):
        if row.keys() != wanted.keys():
            raise ValueError("Unexpected columns in a metric or interval table")
        for name, value in wanted.items():
            if isinstance(value, (int, float)):
                if math.isclose(float(row[name]), value, rel_tol=0, abs_tol=1e-12):
                    continue
            elif row[name] == value:
                continue
            raise ValueError(f"Metric table disagrees with independent verification in {name}: {row}")


def _csv_rows(path):
    with Path(path).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _attempts(directory):
    rows = []
    for started in sorted((directory / "attempts").glob("*/started.json")):
        outcome = started.with_name("outcome.json")
        rows.append({**read_json(started), **(read_json(outcome) if outcome.is_file() else {"status": "interrupted"}),
                     "path": str(started.parent.relative_to(directory))})
    return rows


def _coverage(inputs):
    return {name: {"queries": len(refs), "sources": len({r["source_dialogue_id"] for r in refs}),
                   "logical_items": len(refs) * len(METHODS), "paired_intervals": 16}
            for name, refs in inputs.tables().items()}


def _verify(inputs, directory, cache, model, signature, protocol):
    manifest = read_json(directory / "metric-manifest.json")
    expected = {"status": "complete", "version": "support-profile-rerank-v1/metrics-v1",
                "reviewed_commit": inputs.inference["reviewed_commit"],
                "stage": inputs.inference["stage"], "inputs_sha256": inputs.hashes, "coverage": _coverage(inputs),
                "method_names": METHOD_NAMES, "subset_id_sha256": digest(inputs.subset_ids), "model": model,
                "protocol": protocol, "bert_cache": str(cache)}
    saved_protocol = manifest["protocol"]
    for name, value in protocol.items():
        if name == "environment":
            if all(saved_protocol[name][k] == value[k] for k in ("packages", "dependency_lock_sha256")):
                continue
        elif saved_protocol[name] == value:
            continue
        raise ValueError(f"Current metric protocol differs from saved results: {name}")
    expected["protocol"] = saved_protocol
    if (any(manifest.get(key) != value for key, value in expected.items())
            or manifest["bertscore"]["signature"] != signature or manifest["attempts"] != _attempts(directory)):
        raise ValueError("Current data, model, scorer, or protocol differs from completed metrics")
    if set(manifest["artifact_sha256"]) != set(ARTIFACTS):
        raise ValueError("Metric artifacts incomplete")
    outputs = {}
    for name, sha in manifest["artifact_sha256"].items():
        path = directory / name
        dual.require_hash(path, sha)
        outputs[name] = list(strict_jsonl(path)) if name.endswith(".jsonl") else _csv_rows(path)
    actual = _recomputed_tables(inputs, cache, signature, outputs)
    if any(manifest["bertscore"].get(k) != v for k, v in actual.items()):
        raise ValueError("BERTScore logical and unique counts disagree with the result chain")
    last = manifest["attempts"][-1]
    state = manifest["bertscore"]
    if (last["status"] != "complete" or last["scorer_calls"] != state["scorer_calls"]
            or last["new_scorer_pairs"] != state["unique_new_pairs"] or last["existing_pairs"] != state["existing_pairs"]):
        raise ValueError("BERTScore cost summary differs from the completed scoring attempt")
    return manifest


def _write_metrics(inputs, directory, cache, model, signature, protocol, *, device, batch_size, cpu_threads):
    pairs = _text_pairs(inputs, signature)
    existing = _cache_records(pairs, cache, signature)
    attempt = directory / "attempts" / str(time.time_ns())
    freeze_json(attempt / "started.json", {"existing_pairs": len(existing), "logical_items": len(pairs),
                                         "device": device, "batch_size": batch_size})
    try:
        imported, state = score_pairs(inputs, cache=cache, model_path=model["path"], signature=signature,
                                      device=device, batch_size=batch_size, cpu_threads=cpu_threads)
        outputs = evaluate(inputs, imported)
        _recomputed_tables(inputs, cache, signature, outputs)
        for name, rows in outputs.items():
            if name.endswith(".jsonl"):
                freeze_jsonl(directory / name, rows)
            else:
                fields = CI_FIELDS if name.endswith("_paired_intervals.csv") else TABLE_FIELDS
                freeze_text(directory / name, dual.csv_text(rows, fields))
    except Exception as exc:
        freeze_json(attempt / "outcome.json", {"status": "failed", "error_type": type(exc).__name__,
                                             "error": str(exc), "new_pairs_persisted": len(_cache_records(
                                                 pairs, cache, signature).keys() - existing.keys())})
        raise
    freeze_json(attempt / "outcome.json", {"status": "complete", "new_pairs_persisted": state["unique_pairs"] - len(existing),
                                          "new_scorer_pairs": state["unique_new_pairs"], "scorer_calls": state["scorer_calls"]})
    manifest = {"version": "support-profile-rerank-v1/metrics-v1", "status": "complete", "stage": inputs.inference["stage"],
                "reviewed_commit": inputs.inference["reviewed_commit"],
                "inputs_sha256": inputs.hashes, "coverage": _coverage(inputs), "method_names": METHOD_NAMES,
                "subset_id_sha256": digest(inputs.subset_ids), "model": model, "protocol": protocol,
                "bert_cache": str(cache), "bertscore": state, "attempts": _attempts(directory),
                "artifact_sha256": {name: file_hash(directory / name) for name in ARTIFACTS}}
    freeze_json(directory / "metric-manifest.json", manifest)
    return manifest


def score(run, stage, *, reviewed_commit, model_path=dual.DEFAULT_MODEL, device="cpu", batch_size=24, cpu_threads=4):
    run = Path(run).resolve()
    inputs = load_inputs(run, stage)
    if inputs.inference["reviewed_commit"] != reviewed_commit:
        raise ValueError("Completed inference must use the reviewed commit selected for scoring")
    directory, cache = inputs.inference_dir / "metrics", run / "runs/bert-cache"
    for path in (directory, cache, directory / "attempts", cache / ".lock"):
        _writable(run, path)
    model, signature = _model_signature(model_path)
    protocol = _protocol()
    cache.mkdir(parents=True, exist_ok=True)
    # The shared lock coordinates scoring and exact historical imports across smoke and full.
    with (cache / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (directory / "metric-manifest.json").exists():
            manifest = _verify(inputs, directory, cache, model, signature, protocol)
            freeze_json(directory / "recovery.json", {"status": "verified_existing", "new_scorer_pairs": 0, "scorer_calls": 0,
                                                     "new_historical_imports": 0, "coverage": manifest["coverage"],
                                                     "metric_manifest_sha256": file_hash(directory / "metric-manifest.json")})
            return {**manifest, "recovered": True}
        return _write_metrics(inputs, directory, cache, model, signature, protocol, device=device,
                              batch_size=batch_size, cpu_threads=cpu_threads)


def verify(run, stage):
    run = Path(run).resolve()
    inputs = load_inputs(run, stage)
    directory = inputs.inference_dir / "metrics"
    saved = read_json(directory / "metric-manifest.json")
    model, signature = _model_signature(saved["model"]["path"])
    return _verify(inputs, directory, run / "runs/bert-cache", model, signature, _protocol())


def _markdown_table(rows, fields, *, arrows=False):
    headers = [name + " ↑" if arrows and name in DISPLAY_COLUMN.values() and name != "Len" else name for name in fields]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in fields) + " |"]
    for row in rows:
        values = []
        for name in fields:
            value = row[name]
            numeric = name in DISPLAY_COLUMN.values() or name in {"差值", "95%下界", "95%上界"}
            values.append(f"{float(value):.4f}" if numeric else str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def _inference_cost(directory):
    runs = sorted((directory / "runs").glob("*.json"))
    path = runs[-1] if runs else directory / "cost.json"
    if not path.exists():
        return ""
    phase_names = {"extract/spin_core": "SPIN 稳定层", "extract/spin_state": "SPIN 情境层", "extract/care": "CARE 当轮画像",
                   "extract/ag": "AG-CTR² 当轮评价链", "ranking": "首次重排", "ranking/repair": "重排修复", "generation": "回复生成"}
    fields = ("阶段", "逻辑项", "唯一请求", "历史命中", "前序阶段命中（唯一请求）", "共享项", "新增请求", "输入 tokens",
              "输出 tokens", "累计批次秒", "失败或中断尝试", "全命中尝试")
    rows = [dict(zip(fields, (phase_names.get(phase, phase), costs["logical"], costs["unique"],
                              costs["historical_eligible_unique"], costs["prior_stage_unique"],
                              costs["shared_logical"], costs["new_unique_recorded"],
                              costs["new_input_tokens"], costs["new_output_tokens"], round(costs["new_batch_seconds"], 3),
                              costs["failed_attempts"], costs["cache_only_attempts"])))
            for phase, costs in read_json(path)["phases"].items()]
    return "\n## 推理调用与缓存\n\n" + _markdown_table(rows, fields) + "\n"


def _representation_coverage(directory):
    def complete(value, fields):
        return bool(value) and all(value.get(field) for field in fields)

    rows = list(strict_jsonl(directory / "representations.jsonl"))
    ranks = list(strict_jsonl(directory / "rankings.jsonl"))
    coverage = []
    field_coverage = []
    display_limit = f"送排表示裁短（{PROFILE_TOKENS} tokens）"
    for method in METHODS:
        selected = [row for row in rows if row["method"] == method]
        ranked = [row for row in ranks if row["method"] == method]
        status = Counter(row["extraction"]["status"] for row in selected)
        coverage.append({"方法": METHOD_NAMES[method], "有表示": sum(bool(row["user_information"]) for row in selected),
                         "未产出或缺档": sum(row["user_information"] is None for row in selected),
                         "部分解析": status["partial"], "格式错误": status["format_error"],
                         "当轮抽取输出触顶": (sum(row["extraction"]["truncated"] for row in selected)
                                         if method in ("spin", "care", "ag_ctr2") else "—"),
                         display_limit: sum(row["truncated_tokens"] > 0 for row in selected),
                         "排序修复": sum(row["repair_request"] is not None for row in ranked),
                         "BGE 回退": sum(row["fallback"] for row in ranked)})
        if method in ("care", "ag_ctr2"):
            stage = "care" if method == "care" else "ag"
            fields = EXTRACTION_STAGES[stage].schema
            field_coverage.append({"方法": METHOD_NAMES[method], "所需字段": "、".join(fields),
                                   "查询数": len(selected),
                                   "抽取字段齐全": sum(complete(row["extraction"]["value"], fields) for row in selected),
                                   "送排字段齐全": sum(complete(row["user_information"], fields) for row in selected)})
    cores = [row["extraction"]["core"] for row in rows if row["method"] == "spin"]
    attempted = [core for core in cores if core["status"] != "skipped_missing_pal"]
    spin = Counter(core["status"] for core in cores)
    empty = sum(core["value"] is None for core in attempted)
    return ("\n## 用户表示与排序覆盖\n\n" + _markdown_table(coverage, tuple(coverage[0]))
            + "\n\n按查询计数。输出触顶记录抽取生成达到 token 上限的次数。字段是否缺失以解析后的值为准。"
            + "送排表示裁短记录重排器的独立输入预算。\n\n"
            + f"SPIN 稳定层共 {len(cores)} 个查询，其中 {len(attempted)} 个执行抽取，"
            + f"{len(cores) - len(attempted)} 个缺 PAL 而跳过。已抽取查询中，"
            + f"输出触顶 {sum(core['truncated'] for core in attempted)} 个，解析值为空 {empty} 个。"
            + f"情境层收到空核心 {empty + len(cores) - len(attempted)} 个。稳定层状态为 "
            + "、".join(f"`{key}` {count}" for key, count in sorted(spin.items()))
            + "。\n\n" + _markdown_table(field_coverage, tuple(field_coverage[0]))
            + "\n\n字段齐全按同一查询中全部所需字段有值计数。以上覆盖反映表示可用性，回复质量由生成指标衡量。\n")


def simulated_score_check(run):
    """Pass the actual dry-run outputs through both aggregation scopes with a fake F1."""
    from .profile_runner import dry_run_directory, files_in_stage

    directory = dry_run_directory(run) / "simulation"
    manifest = read_json(directory / "inference-manifest.json")
    if manifest["simulated"] is not True or manifest["reviewed_commit"] is not None:
        raise ValueError("This check requires the isolated simulated execution.")
    if any(manifest[key] != value for key, value in files_in_stage(directory, directory).items()):
        raise ValueError("Simulated execution fingerprints changed.")
    selected = manifest["query_ids"]
    refs = {row["query_id"]: row for row in data.load_references(run)}
    subset = [qid for qid in data.load_subset_ids(run) if qid in set(selected)]
    matrix = {(qid, method) for qid in selected for method in METHODS}
    replies = _index_stage_rows(directory / "replies.jsonl", matrix, refs, set(subset), reply=True)
    ranks = _index_stage_rows(directory / "rankings.jsonl", matrix, refs, set(subset))
    inputs = Inputs([refs[qid] for qid in selected], subset, replies, ranks, {}, manifest, directory)
    audit = {field: (False if field.endswith("_truncated") else 2) for field in bert.LENGTH_FIELDS}
    fake = {key: {"BERT17": 80.0, **audit} for key in _grid(inputs)}
    outputs = evaluate(inputs, fake)
    if (len(outputs["per_item_metrics.jsonl"]) != len(matrix)
            or any(len(outputs[f"{table}_metrics.csv"]) != 5
                   or len(outputs[f"{table}_paired_intervals.csv"]) != 16 for table in TABLES)):
        raise ValueError("The dry-run scoring tables have incomplete arm or contrast coverage.")
    return {"simulated": True, "real_model_calls": 0, "real_bertscore_calls": 0,
            "per_item_rows": len(matrix), "table_queries": {key: len(value) for key, value in inputs.tables().items()},
            "method_rows_per_table": 5, "intervals_per_table": 16}


def report(run, stage):
    run = Path(run).resolve()
    manifest = verify(run, stage)
    inference = _real_stage(run, stage)
    directory = inference / "metrics"
    _writable(run, directory)
    stage_note = ("主表为预先冻结的 smoke 查询。补表取这些查询与冻结 PAL 有档 ID 的交集。"
                  if stage == "smoke" else
                  "主表为全部 2,156 轮。补表从同一批预测和参考筛出预先冻结的 1,620 轮。两表覆盖同一批 195 个来源对话。")
    bert_state = manifest["bertscore"]
    attempts = Counter(a["status"] for a in manifest["attempts"])
    text = f"""# ESConv 五组用户表示与心理学重排

{stage_note}

## 主表

{_markdown_table(_csv_rows(directory / 'main_metrics.csv'), TABLE_FIELDS, arrows=True)}

## PAL 有档补表

{_markdown_table(_csv_rows(directory / 'pal_subset_metrics.csv'), TABLE_FIELDS, arrows=True)}

两表均使用后续完整支持者回复块为参考。词面指标采用小写英文 NLTK 分词、COCO/NLGEval corpus BLEU、无词干 LCS ROUGE-L（β=1.2）、以及按回复边界汇总的语料 Distinct-2。补表在选定语料上重新汇总。BERTScore 使用 RoBERTa-large 第 17 层、FP32、slow tokenizer，IDF 与基线缩放关闭。Len 描述平均 token 数，其余指标乘 100。四项主指标对应 AG-CTR² 表 1，Distinct-2 和 Len 对应 CARE 终稿表 1。本实验使用扩展版 ESConv valid 和共享检索、重排及生成链路，论文中的绝对分数基于各自实验设置。

## 配对差值与 95% 区间

每项差值为该组减无档案提取。以来源对话为簇做 10,000 次配对 bootstrap，种子 20261117。各次抽样保留来源的全部纳入轮次与重复抽中次数，并重算语料 BLEU。所列区间为逐项未作多重比较校正的百分位区间。

### 主表

{_markdown_table(_csv_rows(directory / 'main_paired_intervals.csv'), CI_FIELDS[:8])}

### PAL 有档补表

{_markdown_table(_csv_rows(directory / 'pal_subset_paired_intervals.csv'), CI_FIELDS[:8])}

## 评分与复核

BERTScore 覆盖 {bert_state['logical_items']:,} 个主表逻辑项，共 {bert_state['unique_pairs']:,} 个唯一文本对。其中 {bert_state['historical_pairs']:,} 对来自已核验历史第 17 层结果，{bert_state['scorer_pairs']:,} 对由评分器计算。完成评分的这次尝试复用 {bert_state['existing_pairs']:,} 个已有缓存对，新增评分对 {bert_state['unique_new_pairs']:,} 个，调用评分器 {bert_state['scorer_calls']:,} 次。评分尝试记录包含 {attempts['failed']:,} 次失败与 {attempts['interrupted']:,} 次中断。
{_inference_cost(inference)}

[逐例指标与请求追溯](per_item_metrics.jsonl) · [评分清单与复核指纹](metric-manifest.json) · [推理请求与缓存统计](../inference-manifest.json)
"""
    from .dual_valid import write_summary

    write_summary(directory / "report.md", text + _representation_coverage(inference))
    return directory / "report.md"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("score", "verify", "report", "dry-run"))
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--stage", choices=("smoke", "full"), default="full")
    parser.add_argument("--reviewed-commit")
    parser.add_argument("--bert-model", type=Path, default=dual.DEFAULT_MODEL)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--cpu-threads", type=int, default=4)
    args = parser.parse_args()
    if args.batch_size < 1 or args.cpu_threads < 1:
        parser.error("batch size and CPU threads must be positive")
    if args.action == "dry-run":
        print(json.dumps(simulated_score_check(args.run), ensure_ascii=False, indent=2))
        return
    if args.action == "report":
        print(report(args.run, args.stage))
        return
    if args.action == "score":
        from .profile_runner import require_reviewed_commit

        approved = require_reviewed_commit(args.reviewed_commit)
        result = score(args.run, args.stage, reviewed_commit=approved, model_path=args.bert_model, device=args.device,
                       batch_size=args.batch_size, cpu_threads=args.cpu_threads)
    else:
        result = verify(args.run, args.stage)
    print(json.dumps({"status": "complete", "stage": args.stage, "coverage": result["coverage"],
                      "recovered": result.get("recovered", False)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
