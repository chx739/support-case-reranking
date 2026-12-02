"""Strict matched generation evaluation using CARE's main evaluate.py definitions."""

import argparse
from collections import Counter
import csv
from functools import lru_cache
import hashlib
import io
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import platform
import string
import tempfile
import time

import numpy as np

from ..paths import CARE, MODELS
from ..io import digest, file_hash, freeze_json, freeze_jsonl, freeze_text, read_json
from ..runtime import model_fingerprint
from .runner import METHODS, ROOT as PARENT

ROOT = Path("experiments/support-fit-standard-eval-v1")
LOCK = Path("requirements-standard-metrics.lock")
CARE_EVALUATOR = CARE / "src/eval/evaluate.py"
BERT_PATH = MODELS / "roberta-large"
BERT_LAYERS = 24
BOOTSTRAP_SEED = 20261117
BOOTSTRAP_DRAWS = 10_000
COMPARISONS = (("P", "B"), ("P", "D"), ("M", "P"), ("M", "G"), ("B", "N0"))
EXPECTED = {"pilot": {"ESConv": (80, 58), "ExTES": (40, 38)}, "valid": {"ESConv": (2156, 2156)}}
COHORTS = {"pilot": {"ESConv": "pilot", "ExTES": "extes"}, "valid": {"ESConv": "valid"}}
GENERATION = "generation_metrics.csv"
DIFFERENCES = "paired_metric_differences.csv"
ITEMS = "per_item_metrics.jsonl"
MANIFEST = "metric-manifest.json"
INPUT_AUDIT = "metric-input-audit.json"
GEN_FIELDS = ("phase", "dataset", "method", "N_dialogues", "N_queries",
              "B-4", "R-L", "BERT", "Dist-1", "Dist-2", "Len")
DIFF_FIELDS = ("phase", "dataset", "comparison", "metric", "N_dialogues", "N_queries",
               "difference", "ci95_low", "ci95_high", "bootstrap_draws", "bootstrap_seed", "bootstrap_unit")
ASCII_PUNCTUATION = str.maketrans("", "", string.punctuation)


def tokenize(text):
    """CARE src/eval/evaluate.py (ASCII punctuation deletion)."""
    return text.translate(ASCII_PUNCTUATION).lower().strip().split()


def distinct(corpus_tokens, n):
    ngrams = Counter(
        tuple(tokens[index:index + n])
        for tokens in corpus_tokens
        for index in range(len(tokens) - n + 1)
    )
    total = ngrams.total()
    return 100.0 * len(ngrams) / total if total else 0.0


def corpus_bleu4(predictions, references):
    from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu

    return 100.0 * corpus_bleu(
        [[reference] for reference in references], predictions,
        weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=SmoothingFunction().method1,
    )


def strict_jsonl(path):
    with path.open(encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, 1):
            where = f"{path}:{lineno}"
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{where}: invalid JSON: {exc.msg}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{where}: expected a JSON object")
            yield row


class CoverageError(ValueError):
    def __init__(self, issues, coverage):
        self.issues = issues
        self.coverage = coverage
        super().__init__(f"Generation metric input validation failed: {len(issues)} issue(s); first: {issues[0]}")


def present(text):
    return isinstance(text, str) and bool(text.strip())


def match_inputs(ref_path, reply_paths, phase):
    references = {}
    replies = {}
    issues = []
    for ref in strict_jsonl(ref_path):
        query = ref.get("query_id")
        dataset = ref.get("dataset")
        if not isinstance(dataset, str) or dataset not in EXPECTED[phase] or not present(query):
            issues.append({"reason": "invalid_reference_identity", "query_id": query, "dataset": dataset})
            continue
        if query in references:
            issues.append({"reason": "duplicate_reference", "query_id": query})
            continue
        references[query] = ref
        if (not present(ref.get("source_dialogue_id"))
                or ref.get("cohort") != COHORTS[phase][dataset]
                or not present(ref.get("visible_turns_sha256"))):
            issues.append({"reason": "invalid_reference_provenance", "query_id": query})
        if ref.get("eligible") is True:
            if not present(ref.get("reference")) or ref.get("exclusion_reason") is not None:
                issues.append({"reason": "invalid_eligible_reference", "query_id": query})
        elif (ref.get("eligible") is not False or ref.get("reference") is not None
              or not present(ref.get("exclusion_reason"))):
            issues.append({"reason": "invalid_reference_exclusion", "query_id": query})

    for path in reply_paths:
        for reply in strict_jsonl(path):
            query, method = reply.get("id"), reply.get("method")
            ref = references.get(query) if isinstance(query, str) else None
            if ref is None or method not in METHODS:
                issues.append({"reason": "unexpected_prediction", "query_id": query, "method": method})
                continue
            if (query, method) in replies:
                issues.append({"reason": "duplicate_prediction", "query_id": query, "method": method})
                continue
            replies[query, method] = reply
            if (reply.get("source_dialogue_id") != ref.get("source_dialogue_id")
                    or reply.get("split") != ref.get("cohort")
                    or reply.get("history_sha256") != ref.get("visible_turns_sha256")):
                issues.append({"reason": "prediction_provenance_mismatch", "query_id": query, "method": method})
            if reply.get("status") != "ok" or not present(reply.get("reply")):
                issues.append({"reason": "missing_or_failed_prediction", "query_id": query, "method": method,
                               "prediction_status": reply.get("status")})

    matched = {}
    coverage = {}
    for dataset, (expected_total, expected_matched) in EXPECTED[phase].items():
        source_rows = [ref for ref in references.values() if ref["dataset"] == dataset]
        matched[dataset] = [ref for ref in source_rows if ref.get("eligible") is True]
        ids = [ref["query_id"] for ref in source_rows]
        if (len(source_rows), len(matched[dataset])) != (expected_total, expected_matched):
            issues.append({"reason": "reference_count_mismatch", "dataset": dataset,
                           "expected_total": expected_total, "actual_total": len(source_rows),
                           "expected_eligible": expected_matched, "actual_eligible": len(matched[dataset])})
        for query in ids:
            for method in METHODS:
                if (query, method) not in replies:
                    issues.append({"reason": "missing_prediction", "query_id": query, "method": method})
        coverage[dataset] = {
            "total_queries": len(source_rows), "eligible_queries": len(matched[dataset]),
            "exclusions": dict(Counter(str(ref.get("exclusion_reason")) for ref in source_rows
                                       if ref.get("eligible") is False)),
            "expected_total_predictions": expected_total * len(METHODS),
            "observed_total_predictions": sum((query, method) in replies for query in ids for method in METHODS),
            "expected_matched_predictions": expected_matched * len(METHODS),
            "observed_matched_predictions": sum((ref["query_id"], method) in replies
                                                for ref in matched[dataset] for method in METHODS),
        }
    if issues:
        raise CoverageError(issues, coverage)
    return matched, replies, coverage


def bert_lengths(tokenizer, text):
    """Track the effective BERTScore slow RoBERTa encoding, including both special tokens."""
    from bert_score.utils import sent_encode

    full = tokenizer.encode(text.strip(), add_special_tokens=True, add_prefix_space=True,
                            truncation=False, verbose=False)
    actual = sent_encode(tokenizer, text)
    limit = tokenizer.model_max_length
    if len(actual) != min(len(full), limit) or (len(full) <= limit and actual != full):
        raise RuntimeError("Length audit disagrees with the installed BERTScore tokenizer path.")
    return len(full), len(actual)


def bert_score_items(predictions, references, args):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["MPLBACKEND"] = "Agg"

    import torch
    from bert_score import BERTScorer
    from transformers import RobertaTokenizer

    torch.set_num_threads(args.cpu_threads)
    torch.set_float32_matmul_precision("highest")
    cuda = torch.device(args.device).type == "cuda"
    hardware = {"device": args.device, "cpu_threads": torch.get_num_threads()}
    if cuda:
        if not os.environ.get("CUDA_VISIBLE_DEVICES") or not torch.cuda.is_available():
            raise RuntimeError("Select one available GPU with CUDA_VISIBLE_DEVICES before scoring.")
        if torch.cuda.device_count() != 1:
            raise RuntimeError("Expose exactly one GPU to BERTScore.")
        hardware.update({"CUDA_VISIBLE_DEVICES": os.environ["CUDA_VISIBLE_DEVICES"],
                         "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(args.device)})
        torch.cuda.reset_peak_memory_stats(args.device)

    start = time.perf_counter()
    scorer = BERTScorer(model_type=str(args.bert_model.resolve()), num_layers=BERT_LAYERS,
                        batch_size=args.batch_size, device=args.device, idf=False,
                        rescale_with_baseline=False, use_fast_tokenizer=False, all_layers=False)
    # BERTScorer exposes no public tokenizer; audit the same instance used by the pinned scorer.
    tokenizer = scorer._tokenizer
    checkpoint = scorer._model
    if (not isinstance(tokenizer, RobertaTokenizer) or tokenizer.model_max_length != 512
            or checkpoint.config.num_hidden_layers != BERT_LAYERS
            or next(checkpoint.parameters()).dtype != torch.float32):
        raise RuntimeError("Unexpected BERTScore tokenizer, encoding window, checkpoint layers or dtype.")
    load_seconds = time.perf_counter() - start

    start = time.perf_counter()
    lengths = lru_cache(maxsize=None)(lambda text: bert_lengths(tokenizer, text))
    pred_lengths = [lengths(text) for text in predictions]
    ref_lengths = [lengths(text) for text in references]
    length_audit_seconds = time.perf_counter() - start

    start = time.perf_counter()
    _, _, f1 = scorer.score(predictions, references, batch_size=args.batch_size, verbose=True)
    values = [100.0 * score for score in f1.tolist()]
    if len(values) != len(predictions) or any(not math.isfinite(value) for value in values):
        raise RuntimeError("BERTScore did not return one finite F1 per matched item.")
    if cuda:
        torch.cuda.synchronize(args.device)
        hardware.update({"peak_allocated_bytes": torch.cuda.max_memory_allocated(args.device),
                         "peak_reserved_bytes": torch.cuda.max_memory_reserved(args.device)})
    state = {
        "hardware": hardware,
        "dtype": "float32",
        "tokenizer_class": type(tokenizer).__name__,
        "tokenizer_model_max_length_with_special_tokens": tokenizer.model_max_length,
        "bertscore_hash": scorer.hash,
        "bert_model_load_seconds": load_seconds,
        "bert_length_audit_seconds": length_audit_seconds,
        "bert_score_seconds": time.perf_counter() - start,
    }
    return values, pred_lengths, ref_lengths, state


def paired_differences(sources, scores, *, draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED):
    """Paired, query-weighted means under a source dialogue cluster bootstrap."""
    _, source_index = np.unique(sources, return_inverse=True)
    counts = np.bincount(source_index)
    sampled = np.random.default_rng(seed).integers(len(counts), size=(draws, len(counts)))
    denominators = counts[sampled].sum(axis=1)
    output = []
    for first, second in COMPARISONS:
        for metric in ("R-L", "BERT"):
            delta = np.asarray(scores[first][metric]) - np.asarray(scores[second][metric])
            sums = np.bincount(source_index, weights=delta)
            distribution = sums[sampled].sum(axis=1) / denominators
            low, high = np.quantile(distribution, [0.025, 0.975])
            output.append({
                "comparison": f"{first}-{second}", "metric": metric,
                "N_dialogues": len(counts), "N_queries": len(sources),
                "difference": float(delta.mean()), "ci95_low": float(low), "ci95_high": float(high),
                "bootstrap_draws": draws, "bootstrap_seed": seed, "bootstrap_unit": "source_dialogue_id",
            })
    return output


def evaluate(phase, matched, replies, bert):
    from rouge_score.rouge_scorer import RougeScorer

    grid = [(dataset, method, ref) for dataset, refs in matched.items() for method in METHODS for ref in refs]
    predictions = [replies[ref["query_id"], method]["reply"] for _, method, ref in grid]
    references = [ref["reference"] for _, _, ref in grid]
    values, pred_lengths, ref_lengths, bert_state = bert(predictions, references)

    start = time.perf_counter()
    rouge = RougeScorer(["rougeL"], use_stemmer=True)
    pred_tokens = [tokenize(text) for text in predictions]
    item_rows = []
    for index, (dataset, method, ref) in enumerate(grid):
        pred_full, pred_used = pred_lengths[index]
        ref_full, ref_used = ref_lengths[index]
        item_rows.append({
            "phase": phase, "dataset": dataset, "method": method, "query_id": ref["query_id"],
            "source_dialogue_id": ref["source_dialogue_id"], "split": ref["split"],
            "reference_sha256": digest(references[index]), "prediction_sha256": digest(predictions[index]),
            "R-L": 100.0 * rouge.score(references[index], predictions[index])["rougeL"].fmeasure,
            "BERT": values[index], "Len": len(pred_tokens[index]),
            "prediction_bert_tokens": pred_full, "prediction_bert_tokens_encoded": pred_used,
            "prediction_bert_truncated": pred_full > pred_used,
            "reference_bert_tokens": ref_full, "reference_bert_tokens_encoded": ref_used,
            "reference_bert_truncated": ref_full > ref_used,
        })

    aggregates = []
    differences = []
    offset = 0
    truncation = {}
    bootstrap_seconds = 0.0
    for dataset, refs in matched.items():
        sources = [ref["source_dialogue_id"] for ref in refs]
        ref_tokens = [tokenize(ref["reference"]) for ref in refs]
        n_queries = len(refs)
        metric_scores = {}
        audit = {"prediction_truncated_by_method": {}, "prediction_max_tokens_by_method": {},
                 "reference_truncated_queries": 0, "reference_max_tokens": 0}
        for method in METHODS:
            selected = item_rows[offset:offset + n_queries]
            preds = pred_tokens[offset:offset + n_queries]
            offset += n_queries
            metric_scores[method] = {metric: [row[metric] for row in selected] for metric in ("R-L", "BERT")}
            aggregates.append({
                "phase": phase, "dataset": dataset, "method": method,
                "N_dialogues": len(set(sources)), "N_queries": n_queries,
                "B-4": corpus_bleu4(preds, ref_tokens),
                "R-L": float(np.mean(metric_scores[method]["R-L"])),
                "BERT": float(np.mean(metric_scores[method]["BERT"])),
                "Dist-1": distinct(preds, 1), "Dist-2": distinct(preds, 2),
                "Len": float(np.mean([row["Len"] for row in selected])),
            })
            audit["prediction_truncated_by_method"][method] = sum(row["prediction_bert_truncated"] for row in selected)
            audit["prediction_max_tokens_by_method"][method] = max(row["prediction_bert_tokens"] for row in selected)
            if method == METHODS[0]:
                audit["reference_truncated_queries"] = sum(row["reference_bert_truncated"] for row in selected)
                audit["reference_max_tokens"] = max(row["reference_bert_tokens"] for row in selected)
        paired_start = time.perf_counter()
        differences.extend({"phase": phase, "dataset": dataset, **row}
                           for row in paired_differences(sources, metric_scores))
        bootstrap_seconds += time.perf_counter() - paired_start
        truncation[dataset] = audit
    return item_rows, aggregates, differences, {
        **bert_state, "lexical_metrics_seconds": time.perf_counter() - start - bootstrap_seconds,
        "paired_bootstrap_seconds": bootstrap_seconds, "truncation": truncation,
    }


def csv_text(rows, fields):
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def verified_outputs(directory, manifest):
    output_hashes = manifest["artifact_sha256"]
    if manifest["status"] != "complete" or output_hashes.keys() != {ITEMS, GENERATION, DIFFERENCES}:
        raise ValueError(f"Incomplete scoring manifest: {directory / MANIFEST}")
    for artifact, expected in output_hashes.items():
        if file_hash(directory / artifact) != expected:
            raise ValueError(f"Metric artifact fingerprint mismatch: {directory / artifact}")


def metric_paths(run, parent, phase):
    ref_path = run / f"references-{phase}.jsonl"
    reply_directory = (parent if phase == "pilot" else run) / "replies"
    cohorts = ("pilot", "extes") if phase == "pilot" else ("valid",)
    return ref_path, {cohort: reply_directory / f"{cohort}.jsonl" for cohort in cohorts}


def verified_inputs(run, parent, phase):
    ref_path, reply_paths = metric_paths(run, parent, phase)
    source_path = run / "source_manifest.json"
    anchors = {}

    def checked(path, expected, authority):
        actual = file_hash(path)
        if actual != expected:
            raise ValueError(f"Metric input fingerprint mismatch for {path} against {authority}")
        return actual

    def anchor(path):
        content = path.read_bytes()
        anchors[str(path.resolve())] = hashlib.sha256(content).hexdigest()
        return json.loads(content)

    source = anchor(source_path)
    scored = {str(ref_path.resolve()): checked(ref_path, source["references"][phase]["sha256"], source_path)}
    verified = {}
    if phase == "pilot":
        query_path = parent / "queries.jsonl"
        verified[str(query_path.resolve())] = checked(query_path, source["parent_queries"]["sha256"], source_path)
        for cohort, reply_path in reply_paths.items():
            report_path = parent / "verification" / f"{cohort}.json"
            report = anchor(report_path)
            if report["phase"] != cohort:
                raise ValueError(f"Unexpected parent verification phase: {report_path}")
            actual = checked(reply_path, report["reply_sha256"], report_path)
            if actual != source["parent_replies"][cohort]["sha256"]:
                raise ValueError(f"Metric input fingerprint mismatch for {reply_path} against {source_path}")
            scored[str(reply_path.resolve())] = actual
    else:
        code_path = run / "code-manifest.json"
        code = anchor(code_path)
        if anchors[str(source_path.resolve())] != code["source_manifest_sha256"]:
            raise ValueError(f"Metric input fingerprint mismatch for {source_path} against {code_path}")
        query_path = run / "queries.jsonl"
        query_hash = checked(query_path, source["queries"]["sha256"], source_path)
        if query_hash != code["queries_sha256"]:
            raise ValueError(f"Metric input fingerprint mismatch for {query_path} against {code_path}")
        verified[str(query_path.resolve())] = query_hash
        report_path = run / "verification" / "valid.json"
        report = anchor(report_path)
        n_queries = EXPECTED["valid"]["ESConv"][0]
        if report["queries"] != n_queries or report["replies"] != n_queries * len(METHODS):
            raise ValueError(f"Full benchmark verification has incomplete coverage: {report_path}")
        reply_path = reply_paths["valid"]
        scored[str(reply_path.resolve())] = checked(reply_path, report["reply_sha256"], report_path)
    return {"scored_inputs_sha256": scored, "related_inputs_sha256": verified, "anchors_sha256": anchors}


def confirm_scored_inputs(provenance_data, binding):
    actual = {str(Path(path).resolve()): sha for path, sha in provenance_data["inputs"].items()}
    if actual != binding["scored_inputs_sha256"]:
        raise ValueError("The score manifest and verified reference/prediction inputs differ.")


def audit_completed(directory, phase, binding, manifest):
    if manifest["provenance"]["phase"] != phase:
        raise ValueError(f"Unexpected scoring phase: {directory / MANIFEST}")
    confirm_scored_inputs(manifest["provenance"], binding)
    verified_outputs(directory, manifest)
    freeze_json(directory / INPUT_AUDIT, {
        "phase": phase, "status": "verified", **binding, "validation_code_sha256": file_hash(__file__),
        "metric_manifest_sha256": file_hash(directory / MANIFEST),
        "score_artifacts_sha256": manifest["artifact_sha256"],
    })


def provenance(args, ref_path, reply_paths):
    expected = {}
    for line in LOCK.read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#"):
            name, pinned = line.split()[0].split("==")
            expected[name] = pinned
    packages = {name: version(name) for name in (
        *expected, "torch", "transformers", "tokenizers", "numpy", "safetensors", "accelerate", "pandas",
        "huggingface-hub", "regex", "six", "click", "tqdm",
    )}
    if any(packages[name] != pinned for name, pinned in expected.items()):
        raise RuntimeError("Metric versions do not match requirements-standard-metrics.lock.")

    model = model_fingerprint(args.bert_model)
    tokenizer = {name: model["files"][name] for name in ("vocab.json", "merges.txt", "tokenizer_config.json")}
    return {
        "phase": args.phase,
        "python": platform.python_version(),
        "packages": packages,
        "requirements_sha256": file_hash(LOCK),
        "metric_code_sha256": file_hash(__file__),
        "care_evaluator": {"path": str(CARE_EVALUATOR),
                           "sha256": file_hash(CARE_EVALUATOR) if CARE_EVALUATOR.is_file() else None},
        "inputs": {str(path): file_hash(path) for path in (ref_path, *reply_paths)},
        "model": model,
        "tokenizer": {"files": tokenizer, "sha256": digest(tokenizer)},
        "BERTScore": {
            "num_layers": BERT_LAYERS, "idf": False, "rescale_with_baseline": False,
            "all_layers": False, "use_fast_tokenizer": False, "batch_size": args.batch_size,
            "device": args.device, "cpu_threads": args.cpu_threads, "offline": True,
            "python_hash_seed": os.environ.get("PYTHONHASHSEED"),
        },
        "bootstrap": {"seed": BOOTSTRAP_SEED, "draws": BOOTSTRAP_DRAWS, "unit": "source_dialogue_id",
                      "aggregation": "query_weighted_mean", "interval": "percentile"},
    }


def run_metrics(args):
    directory = args.run / "metrics" / args.phase
    ref_path, reply_paths = metric_paths(args.run, args.parent, args.phase)
    coverage = None
    start = time.perf_counter()
    try:
        binding = verified_inputs(args.run, args.parent, args.phase)
        matched, replies, coverage = match_inputs(ref_path, reply_paths.values(), args.phase)
        marker = directory / MANIFEST
        if args.verify_completed:
            existing = read_json(marker)
            if existing["coverage"] != coverage:
                raise ValueError(f"Current prediction coverage differs from the completed scores: {directory}")
            audit_completed(directory, args.phase, binding, existing)
            return

        current = provenance(args, ref_path, reply_paths.values())
        confirm_scored_inputs(current, binding)
        if marker.exists():
            existing = read_json(marker)
            if existing["provenance"] != current:
                raise ValueError(f"Frozen metrics have different scoring provenance: {directory}. "
                                 "Use --verify-completed to audit the saved scores.")
            audit_completed(directory, args.phase, binding, existing)
            return

        items, generation, paired, state = evaluate(
            args.phase, matched, replies, lambda preds, refs: bert_score_items(preds, refs, args),
        )
        freeze_jsonl(directory / ITEMS, items)
        freeze_text(directory / GENERATION, csv_text(generation, GEN_FIELDS))
        freeze_text(directory / DIFFERENCES, csv_text(paired, DIFF_FIELDS))
        result = {
            "status": "complete", "provenance": current, "coverage": coverage,
            "evaluation": {**state, "stage_wall_seconds": time.perf_counter() - start},
            "artifact_sha256": {name: file_hash(directory / name) for name in (ITEMS, GENERATION, DIFFERENCES)},
        }
        freeze_json(marker, result)
        audit_completed(directory, args.phase, binding, result)
    except Exception as exc:
        error = {"status": "failed", "phase": args.phase, "error_type": type(exc).__name__, "error": str(exc),
                 "coverage": coverage, "elapsed_seconds": time.perf_counter() - start}
        if isinstance(exc, CoverageError):
            error.update({"issues": exc.issues, "coverage": exc.coverage})
        failed = directory / "errors" / f"{time.time_ns()}.json"
        freeze_json(failed, error)
        raise RuntimeError(f"Metric evaluation failed. Diagnostic: {failed}") from exc


def combine_metrics(run, parent):
    complete = []
    for phase in EXPECTED:
        directory = run / "metrics" / phase
        if (directory / MANIFEST).is_file():
            manifest = read_json(directory / MANIFEST)
            audit_completed(directory, phase, verified_inputs(run, parent, phase), manifest)
            complete.append(directory)
    if not complete:
        raise ValueError("No completed metric phases to combine.")
    for artifact, fields in ((GENERATION, GEN_FIELDS), (DIFFERENCES, DIFF_FIELDS)):
        rows = []
        for directory in complete:
            with (directory / artifact).open(encoding="utf-8", newline="") as handle:
                rows.extend(csv.DictReader(handle))
        # These two top-level files are views rebuilt as phases complete. Phase results stay immutable.
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="", dir=run, delete=False) as handle:
            temporary = Path(handle.name)
            try:
                handle.write(csv_text(rows, fields))
                handle.close()
                temporary.replace(run / artifact)
            finally:
                temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", required=True, choices=(*EXPECTED, "combine"))
    parser.add_argument("--run", type=Path, default=ROOT)
    parser.add_argument("--parent", type=Path, default=PARENT)
    parser.add_argument("--bert-model", type=Path, default=BERT_PATH)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--cpu-threads", type=int, default=8)
    parser.add_argument("--verify-completed", action="store_true",
                        help="Audit existing phase scores and their exact inputs without recomputing them.")
    args = parser.parse_args()
    if args.batch_size < 1 or args.cpu_threads < 1:
        parser.error("--batch-size and --cpu-threads must be positive.")
    if args.phase == "combine":
        if args.verify_completed:
            parser.error("--verify-completed requires a scoring phase.")
        combine_metrics(args.run, args.parent)
    else:
        run_metrics(args)


if __name__ == "__main__":
    main()
