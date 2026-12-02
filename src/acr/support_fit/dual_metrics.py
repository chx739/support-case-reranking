"""Strict dual-valid scoring: author COCO lexical metrics and layer-17 BERTScore.

From the repository root::
  python -m acr.support_fit.dual_metrics --run experiments/esconv-dual-valid-v1 block
  python -m acr.support_fit.dual_metrics --run experiments/esconv-dual-valid-v1 utterance --device cuda:0
  python -m acr.support_fit.dual_metrics --run experiments/esconv-dual-valid-v1 verify
"""

import argparse
from collections import Counter
import csv
from functools import lru_cache
from importlib.metadata import version
import io
import json
from hashlib import sha256
import math
from pathlib import Path
import platform
import subprocess
import time

import numpy as np

from ..paths import METRIC_AUDIT, MODELS
from ..io import digest, file_hash, freeze_json, freeze_jsonl, freeze_text, read_json
from ..runtime import model_fingerprint
from . import dual_bertscore
from .standard_metrics import COMPARISONS, match_inputs, strict_jsonl, verified_inputs
from .vendor.esconv_coco.bleu_scorer import BleuScorer, cook_refs, cook_test
from .vendor.esconv_coco.rouge import Rouge

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RUN = Path("experiments/esconv-dual-valid-v1")
DEFAULT_AUDIT = METRIC_AUDIT
DEFAULT_STANDARD = Path("experiments/support-fit-standard-eval-v1")
DEFAULT_MODEL = MODELS / "roberta-large"
METHODS = ("N0", "B", "D", "P", "G", "M")
NAMES = {"N0": "No retrieval", "B": "BGE direct example selection", "D": "General LLM direct reranking",
         "P": "Psychology principles direct reranking", "G": "General stepwise reranking",
         "M": "Psychology stepwise reranking"}
BOOTSTRAP_DRAWS = 10_000
BOOTSTRAP_SEED = 20261117
CSV_SHA = "19f68a9f70a28c64b09f941d83d188c7b87063f1583aaddb8b2939aced9294bd"
MODEL_SHA = "e0f24b22e26fe8128b59fb5588c1e3fc01da77ba4a302b880a094233e218d261"
AUDIT_PINS = {"inputs.json": "69224d86ac0dbd06b656e8d6e2497919d52e97426c8b618dfee315b2d9897ca3",
              "BERTScore17_核验.json": "40b3b15b8a004d1585d572ceaefe3381f0be608b9f8c41aabc856a965672b948",
              "score_layer17.py": "9def85e8dd01f89fcb7f238ffaaae3113bcc11287962da005542f84e2155a2b0",
              "compare_metrics.py": "0f3c632e4ef0e9af83176c7035f5214100aa2f5478b0589e3ddbbb52999059bc"}
VENDOR = Path(__file__).parent / "vendor/esconv_coco"
NLTK_DATA = Path(__file__).parent / "resources/nltk_data"
FILES = ("per_item_metrics.jsonl", "generation_metrics.csv", "paired_differences.csv")
GEN_FIELDS = ("protocol", "method", "method_name", "N_dialogues", "N_queries", "BLEU-2", "BLEU-4",
              "ROUGE-L", "BERT17", "Distinct-1", "Distinct-2", "Len")
DIFF_FIELDS = ("protocol", "comparison", "metric", "N_dialogues", "N_queries", "difference",
               "ci95_low", "ci95_high", "bootstrap_draws", "bootstrap_seed", "bootstrap_unit")


@lru_cache(maxsize=1)
def lexical_provenance():
    manifest = read_json(VENDOR / "PROVENANCE.json")
    for name, spec in manifest["unmodified_sources"].items():
        if file_hash(VENDOR / name) != spec["sha256"]:
            raise ValueError(f"Vendored upstream file changed: {name}")
    nltk_files = {}
    for name, expected in manifest["nltk"]["files"].items():
        path = NLTK_DATA / "tokenizers/punkt_tab/english" / name
        nltk_files[name] = file_hash(path)
        if nltk_files[name] != expected:
            raise ValueError(f"Pinned NLTK resource changed: {path}")
    if version("nltk") != "3.9.1":
        raise RuntimeError("The author lexical protocol requires pinned nltk==3.9.1.")
    import nltk
    nltk.data.path.insert(0, str(NLTK_DATA))
    return {"upstream": manifest, "nltk_data_sha256": digest(nltk_files),
            "tokenization": "nltk.word_tokenize(text.lower()), language=english, preserve_line=False",
            "BLEU": "COCO closest reference; small=1e-9; tiny=1e-15; corpus scores x100",
            "ROUGE-L": "COCO LCS beta=1.2; no stemming; per-target mean x100",
            "Distinct": "all legal within-prediction n-gram windows; corpus unique/total x100; empty=0"}


def tokenize(text):
    lexical_provenance()
    from nltk import word_tokenize
    return word_tokenize(text.lower())


def distinct(tokens, n):
    if n < 1:
        raise ValueError("n must be positive")
    counts = Counter(tuple(row[i:i+n]) for row in tokens for i in range(len(row)-n+1))
    return 100.0 * len(counts) / sum(counts.values()) if counts else 0.0


def direct_bleu(predictions, references):
    """Unmodified author COCO kernel, also the oracle for optimized bootstrap."""
    if len(predictions) != len(references) or not predictions:
        raise ValueError("BLEU needs a nonempty aligned corpus")
    scorer = BleuScorer(n=4)
    for hyp, ref in zip(predictions, references):
        scorer += (" ".join(hyp), [" ".join(ref)])
    return 100.0 * np.asarray(scorer.compute_score(option="closest")[0])


def bleu_sufficient(predictions, references):
    """One-reference COCO additive corpus counts: test/ref lengths, 4 guesses, 4 matches."""
    if len(predictions) != len(references):
        raise ValueError("BLEU predictions/references mismatch")
    result = []
    for hyp, ref in zip(predictions, references):
        cooked = cook_test(" ".join(hyp), cook_refs([" ".join(ref)]))
        result.append([cooked["testlen"], cooked["reflen"][0], *cooked["guess"], *cooked["correct"]])
    return np.asarray(result, dtype=np.int64).reshape(-1, 10)


def bleu_from_sufficient(counts):
    counts = np.asarray(counts)
    small, tiny = 1e-9, 1e-15
    product = np.cumprod((counts[..., 6:10] + tiny) / (counts[..., 2:6] + small), axis=-1)
    scores = product ** (1.0 / np.arange(1, 5))
    ratio = (counts[..., 0] + tiny) / (counts[..., 1] + small)
    penalty = np.exp(np.minimum(0.0, 1.0 - 1.0 / ratio))
    return 100.0 * scores * penalty[..., None]


def bootstrap(sources, stats, per_item, comparisons, *, draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED):
    """Source cluster pairs, retaining every target and repeated sampled source."""
    unique, index = np.unique(sources, return_inverse=True)
    sampled = np.random.default_rng(seed).integers(len(unique), size=(draws, len(unique)))
    multiplicities = np.zeros((draws, len(unique)), dtype=np.int64)
    for i in range(len(unique)):
        multiplicities[:, i] = (sampled == i).sum(axis=1)
    sizes = np.bincount(index)
    denominator = multiplicities @ sizes
    distributions, totals = {}, {}
    for method, counts in stats.items():
        grouped = np.zeros((len(unique), 10), dtype=np.int64)
        np.add.at(grouped, index, counts)
        scores = bleu_from_sufficient(multiplicities @ grouped)
        full = bleu_from_sufficient(counts.sum(axis=0))
        distributions[method] = {"BLEU-2": scores[:, 1], "BLEU-4": scores[:, 3]}
        totals[method] = {"BLEU-2": full[1], "BLEU-4": full[3]}
        for metric in ("ROUGE-L", "BERT17"):
            values = np.asarray(per_item[method][metric])
            sums = np.bincount(index, weights=values)
            distributions[method][metric] = (multiplicities @ sums) / denominator
            totals[method][metric] = values.mean()
    output = []
    for first, second in comparisons:
        for metric in ("BLEU-2", "BLEU-4", "ROUGE-L", "BERT17"):
            low, high = np.quantile(distributions[first][metric] - distributions[second][metric], [.025, .975])
            output.append({"comparison": f"{first}-{second}", "metric": metric,
                           "N_dialogues": len(unique), "N_queries": len(sources),
                           "difference": float(totals[first][metric] - totals[second][metric]),
                           "ci95_low": float(low), "ci95_high": float(high),
                           "bootstrap_draws": draws, "bootstrap_seed": seed,
                           "bootstrap_unit": "source_dialogue_id"})
    return output


def require_hash(path, expected):
    actual = file_hash(path)
    if actual != expected:
        raise ValueError(f"File fingerprint mismatch: {path}")
    return actual


def assert_writable_run(run):
    """Protect explicitly frozen inputs even when callers override --run."""
    run = Path(run).resolve()
    repo = Path(__file__).resolve().parents[3]
    # This file lives below src/acr/support_fit, so parents[3] is the repository.
    protected = [repo / "experiments" / name for name in (
        "support-fit-standard-eval-v1", "support-fit-standard-eval-v2", "support-fit-pilot-v1", "support-fit-pilot-v2")]
    protected += [DEFAULT_AUDIT]
    for path in protected:
        path = path.resolve()
        if run == path or path in run.parents or run in path.parents:
            raise ValueError(f"Scoring destination overlaps a read-only frozen input: {path}")


def environment_provenance():
    lock = Path(__file__).resolve().parents[3] / "requirements-standard-metrics.lock"
    pinned = {}
    for line in lock.read_text().splitlines():
        if line and not line.startswith("#"):
            name, expected = line.split()[0].split("==")
            pinned[name] = expected
    actual = {name: version(name) for name in (*pinned, "numpy", "torch", "transformers", "tokenizers")}
    if any(actual[name] != expected for name, expected in pinned.items()):
        raise RuntimeError("Metric dependencies differ from requirements-standard-metrics.lock")
    return {"python": platform.python_version(), "packages": actual,
            "dependency_lock_sha256": file_hash(lock),
            "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=lock.parent, text=True).strip()}


def import_bert17(path, references, replies, *, expected_sha=CSV_SHA, methods=METHODS, old_items=None):
    """CSV bytes use SHA-256; CSV text hashes use acr.io.digest canonical JSON."""
    require_hash(path, expected_sha)
    expected = {(m, r["query_id"], r["source_dialogue_id"]): r for m in methods for r in references}
    result = {}
    with Path(path).open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            key = (row["method"], row["query_id"], row["source_dialogue_id"])
            if key not in expected or key in result:
                raise ValueError(f"Unexpected or duplicate BERTScore import key: {key}")
            ref = expected[key]
            prediction = replies[key[1], key[0]]["reply"]
            if row["reference_sha256"] != digest(ref["reference"]) or row["prediction_sha256"] != digest(prediction):
                raise ValueError(f"BERTScore text hash mismatch: {key}")
            value, old = float(row["BERT17"]), float(row["BERT24"])
            if not math.isfinite(value) or not math.isfinite(old):
                raise ValueError(f"Non-finite BERTScore import: {key}")
            if old_items is not None:
                previous = old_items[key[0], key[1]]
                if (old != previous["BERT"] or previous["reference_sha256"] != row["reference_sha256"]
                        or previous["prediction_sha256"] != row["prediction_sha256"]
                        or previous["source_dialogue_id"] != key[2]):
                    raise ValueError(f"Historical layer-24 linkage mismatch: {key}")
                dual_bertscore.validate_lengths(previous)
            result[key] = {"BERT17": value, "BERT24": old,
                           **({name: previous[name] for name in dual_bertscore.LENGTH_FIELDS}
                              if old_items is not None else {})}
    if result.keys() != expected.keys():
        raise ValueError(f"BERTScore import missing {len(expected.keys()-result.keys())} keys")
    return result


def validate_audit_signature(verification, *, model_sha=MODEL_SHA):
    expected = {"base_layers": 24, "active_layers": 17, "dtype": "float32", "idf": False,
                "rescale": False, "num_queries": 2156, "num_sources": 195, "predictions": 12936,
                "model_sha256": model_sha}
    # This historical receipt includes a machine-specific checkpoint path in its identifier.
    scorer_hash = verification.get("scorer_hash")
    if (not isinstance(scorer_hash, str) or sha256(scorer_hash.encode()).hexdigest() !=
            "6ab379efc53a23d3a5540b58c667a3d186699e57df98915389e43eaa2a8363d2"):
        raise ValueError("Frozen layer-17 scoring signature mismatch")
    if any(verification.get(k) != v for k, v in expected.items()):
        raise ValueError("Frozen layer-17 scoring signature mismatch")


def load_block(standard, audit, model_path):
    binding = verified_inputs(standard, standard.parent / "support-fit-pilot-v1", "valid")
    matched, replies, coverage = match_inputs(standard / "references-valid.jsonl", [standard / "replies/valid.jsonl"], "valid")
    refs = matched["ESConv"]
    queries = list(strict_jsonl(standard / "queries.jsonl"))
    if len(queries) != len(refs) or len({q["id"] for q in queries}) != len(refs):
        raise ValueError("Block queries duplicate or incomplete")
    by_id = {q["id"]: q for q in queries}
    for ref in refs:
        query = by_id[ref["query_id"]]
        if (query["source_dialogue_id"] != ref["source_dialogue_id"]
                or query["visible_turns_sha256"] != ref["visible_turns_sha256"]
                or digest(query["turns"]) != ref["visible_turns_sha256"]):
            raise ValueError("Block query/reference source or history mismatch")
    if len({r["source_dialogue_id"] for r in refs}) != 195:
        raise ValueError("Block protocol requires 195 source dialogues")
    if Counter(len(r["reference_turn_ids"]) for r in refs) != {1:1738, 2:379, 3:36, 4:3}:
        raise ValueError("Frozen complete supporter-block reference composition mismatch")
    for name, expected in AUDIT_PINS.items():
        require_hash(audit / name, expected)
    verification = read_json(audit / "BERTScore17_核验.json")
    validate_audit_signature(verification)
    inputs = read_json(audit / "inputs.json")
    for path, expected in verification["inputs"].items():
        require_hash(Path(path), expected)
    if verification["inputs"] != binding["scored_inputs_sha256"]:
        raise ValueError("Frozen BERTScore signature does not bind these scored inputs")
    if any(inputs["sha256"].get(p) != h for p, h in verification["inputs"].items()):
        raise ValueError("Audit lexical and BERTScore input fingerprints differ")
    model = model_fingerprint(model_path)
    if model["sha256"] != MODEL_SHA:
        raise ValueError("Frozen BERTScore model fingerprint mismatch")
    old_manifest = read_json(standard / "metrics/valid/metric-manifest.json")
    if old_manifest["provenance"]["model"]["sha256"] != MODEL_SHA:
        raise ValueError("Historical model fingerprint mismatch")
    old_path = standard / "metrics/valid/per_item_metrics.jsonl"
    require_hash(old_path, old_manifest["artifact_sha256"]["per_item_metrics.jsonl"])
    old_rows = list(strict_jsonl(old_path))
    old_items = {(r["method"], r["query_id"]): r for r in old_rows}
    if len(old_items) != 12936 or len(old_rows) != len(old_items):
        raise ValueError("Historical layer-24 rows duplicate or incomplete")
    imported = import_bert17(audit / "BERTScore17_逐例.csv", refs, replies, old_items=old_items)
    files = [standard / "queries.jsonl", standard / "references-valid.jsonl", standard / "replies/valid.jsonl",
             standard / "verification/valid.json", old_path, standard / "metrics/valid/metric-manifest.json",
             audit / "BERTScore17_逐例.csv", *(audit / n for n in AUDIT_PINS),
             audit / "BERTScore17与24_六组.csv", audit / "BERTScore17_配对差.csv",
             audit / "同一批回复_三种评分口径.csv", audit / "Distinct同分词边界核验.csv"]
    provenance = {"binding": binding, "inputs_sha256": {str(p.resolve()): file_hash(p) for p in files},
                  "BERTScore": {"mode": "strict_import", "new_scoring_calls": 0, "imported_items": len(imported),
                                "verification": verification, "model": model}, "new_generation_calls": 0,
                  "coverage": coverage}
    return refs, replies, imported, provenance


def load_utterance(directory, *, expected_targets=2621, expected_sources=195):
    paths = [directory / n for n in ("queries.jsonl", "references.jsonl", "replies.jsonl")]
    source_files = []
    source_manifest = directory / "data-manifest.json"
    if source_manifest.exists():
        data = read_json(source_manifest)
        if data["protocol"] != "utterance2621" or data["coverage"]["targets"] != expected_targets:
            raise ValueError("Unexpected utterance data protocol/coverage")
        for spec in data["artifacts"].values():
            require_hash(Path(spec["path"]), spec["sha256"])
        for spec in (data["source"], data["fixed_index"], data["standard_source_manifest"], *data["tokenizer"]["files"]):
            require_hash(Path(spec["path"]), spec["sha256"])
            source_files.append(Path(spec["path"]))
        source_files.append(source_manifest)
    elif expected_targets == 2621:
        raise ValueError("Utterance scoring requires its frozen data-manifest.json")
    queries = list(strict_jsonl(paths[0])); refs = list(strict_jsonl(paths[1])); predictions = list(strict_jsonl(paths[2]))
    by_query = {q.get("query_id", q.get("id")): q for q in queries}
    by_ref = {r["query_id"]: r for r in refs}
    if (len(by_query) != len(queries) or len(by_ref) != len(refs) or by_query.keys() != by_ref.keys()
            or len(refs) != expected_targets or len({r["source_dialogue_id"] for r in refs}) != expected_sources):
        raise ValueError("Utterance queries/references duplicate, mismatched, or incomplete")
    for ref in refs:
        query = by_query[ref["query_id"]]
        if (query["source_dialogue_id"] != ref["source_dialogue_id"]
                or query["history_sha256"] != ref["history_sha256"]
                or digest(query["turns"]) != query["history_sha256"]
                or not isinstance(ref.get("reference_author_decoded"), str) or not ref["reference_author_decoded"].strip()):
            raise ValueError("Utterance source/history/reference mismatch")
        ref["reference"] = ref["reference_author_decoded"]
    matrix = {}
    for row in predictions:
        key = (row.get("id", row.get("query_id")), row.get("method"))
        if key in matrix or key[0] not in by_ref or key[1] not in ("N0", "B"):
            raise ValueError(f"Unexpected or duplicate utterance prediction: {key}")
        ref = by_ref[key[0]]
        if (row.get("status") != "ok" or not isinstance(row.get("reply"), str) or not row["reply"].strip()
                or row.get("source_dialogue_id") != ref["source_dialogue_id"]
                or row.get("history_sha256") != ref["history_sha256"]):
            raise ValueError(f"Failed or mismatched utterance prediction: {key}")
        matrix[key] = row
    if len(matrix) != expected_targets * 2:
        raise ValueError("Utterance predictions incomplete")
    return refs, matrix, {"inputs_sha256": {str(p.resolve()): file_hash(p) for p in (*paths, *source_files)},
                          "coverage": {"queries": len(refs), "source_dialogues": expected_sources,
                                       "method_items": len(matrix), "methods": ["N0", "B"]}}


def evaluate(protocol, refs, replies, imported, methods, comparisons):
    ref_tokens = [tokenize(r["reference"]) for r in refs]
    rows, aggregates, stats, scores = [], [], {}, {}
    rouge = Rouge()
    for method in methods:
        predictions = [replies[r["query_id"], method]["reply"] for r in refs]
        tokens = [tokenize(p) for p in predictions]
        stats[method] = bleu_sufficient(tokens, ref_tokens)
        bleus = direct_bleu(tokens, ref_tokens)
        if not np.allclose(bleus, bleu_from_sufficient(stats[method].sum(axis=0)), atol=1e-12, rtol=0):
            raise ValueError("COCO optimized and direct kernels differ")
        selected = []
        for ref, pred, hyp, rt in zip(refs, predictions, tokens, ref_tokens):
            key = (method, ref["query_id"], ref["source_dialogue_id"])
            row = {"protocol": protocol, "method": method, "query_id": ref["query_id"],
                   "source_dialogue_id": ref["source_dialogue_id"],
                   "history_sha256": ref.get("history_sha256", ref.get("visible_turns_sha256")),
                   "prediction_sha256": digest(pred), "reference_sha256": digest(ref["reference"]),
                   "ROUGE-L": 100.0 * rouge.calc_score([" ".join(hyp)], [" ".join(rt)]),
                   "Len": len(hyp), **imported[key]}
            if any(not math.isfinite(row[m]) for m in ("ROUGE-L", "BERT17", "Len")):
                raise ValueError("Non-finite metric result")
            selected.append(row); rows.append(row)
        scores[method] = {metric: [r[metric] for r in selected] for metric in ("ROUGE-L", "BERT17")}
        aggregates.append({"protocol": protocol, "method": method, "method_name": NAMES[method],
                           "N_dialogues": len({r["source_dialogue_id"] for r in refs}), "N_queries": len(refs),
                           "BLEU-2": float(bleus[1]), "BLEU-4": float(bleus[3]),
                           "ROUGE-L": float(np.mean(scores[method]["ROUGE-L"])),
                           "BERT17": float(np.mean(scores[method]["BERT17"])),
                           "Distinct-1": distinct(tokens, 1), "Distinct-2": distinct(tokens, 2),
                           "Len": float(np.mean([len(t) for t in tokens]))})
    differences = [{"protocol": protocol, **r} for r in bootstrap(
        [r["source_dialogue_id"] for r in refs], stats, scores, comparisons)]
    return rows, aggregates, differences


def csv_text(rows, fields):
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=fields, lineterminator="\n")
    writer.writeheader(); writer.writerows(rows)
    return out.getvalue()


def check_block_regression(aggregates, differences, audit):
    """Check full-precision author rows and independently published layer-17 pairs."""
    with (audit / "同一批回复_三种评分口径.csv").open(encoding="utf-8", newline="") as handle:
        author = [r for r in csv.DictReader(handle) if r["评分协议"] == "ESConv作者复现版 NLGEval 词面内核"]
    with (audit / "BERTScore17与24_六组.csv").open(encoding="utf-8", newline="") as handle:
        bert = list(csv.DictReader(handle))
    with (audit / "Distinct同分词边界核验.csv").open(encoding="utf-8", newline="") as handle:
        distinct_rows = list(csv.DictReader(handle))
    for row, a, b, d in zip(aggregates, author, bert, distinct_rows):
        expected = {k: float(a[k]) for k in ("BLEU-2", "BLEU-4", "ROUGE-L")}
        expected.update(BERT17=float(b["17层"]), **{"Distinct-1": float(d["全窗口Dist-1"]),
                                                   "Distinct-2": float(d["全窗口Dist-2"])})
        if any(abs(row[k] - value) > 1e-10 for k, value in expected.items()):
            raise ValueError(f"Block audit regression mismatch: {row['method']}")
    with (audit / "BERTScore17_配对差.csv").open(encoding="utf-8", newline="") as handle:
        old_pairs = list(csv.DictReader(handle))
    new_pairs = [r for r in differences if r["metric"] == "BERT17"]
    for new, old in zip(new_pairs, old_pairs):
        for nk, ok in (("difference", "17层差值"), ("ci95_low", "95%下界"), ("ci95_high", "95%上界")):
            if abs(new[nk] - float(old[ok])) > 1e-10:
                raise ValueError("Imported BERTScore mean/paired interval differs from audit")


def verify_directory(directory, *, current_inputs=None):
    manifest = read_json(directory / "metric-manifest.json")
    if manifest.get("status") != "complete" or set(manifest["artifact_sha256"]) != set(FILES):
        raise ValueError(f"Incomplete score manifest: {directory}")
    for name, expected in manifest["artifact_sha256"].items():
        require_hash(directory / name, expected)
    for path, expected in manifest["provenance"]["inputs_sha256"].items():
        require_hash(Path(path), expected)
    for name, expected in manifest.get("scoring_source_sha256", {}).items():
        require_hash(directory / name, expected)
    for path, expected in manifest["metric_code_sha256"].items():
        require_hash(Path(path), expected)
    if current_inputs is not None and current_inputs != manifest["provenance"]["inputs_sha256"]:
        raise ValueError("Current metric inputs differ from completed scores")
    lexical_provenance.cache_clear()
    if lexical_provenance() != manifest["lexical_protocol"]:
        raise ValueError("Saved lexical scoring signature differs from current pinned resources")
    current_environment = environment_provenance()
    if any(current_environment[k] != manifest["environment"][k] for k in ("packages", "dependency_lock_sha256")):
        raise ValueError("Saved metric environment signature differs from current locked dependencies")
    bert_state = manifest["provenance"]["BERTScore"]
    current_model = model_fingerprint(Path(bert_state["model"]["path"]))
    if current_model != bert_state["model"] or current_model["sha256"] != MODEL_SHA:
        raise ValueError("Saved BERTScore model fingerprint differs from the frozen checkpoint")
    if bert_state.get("mode") == "strict_import":
        validate_audit_signature(bert_state["verification"])
    elif bert_state["signature"] != dual_bertscore.scoring_signature(current_model):
        raise ValueError("Saved BERTScore signature differs from the current scorer")
    return manifest


def seed_block_scores(run, predictions, references, cache, model_path):
    """Reuse a block score only when both actual texts and the metric signature agree."""
    directory = Path(run) / "block2156/metrics"
    result = {"block_score_eligible_items": 0, "block_score_eligible_pairs": 0,
              "block_score_imported_pairs": 0}
    if not (directory / "metric-manifest.json").exists():
        return result
    manifest = verify_directory(directory)
    validate_audit_signature(manifest["provenance"]["BERTScore"]["verification"])
    model = model_fingerprint(model_path)
    if model["sha256"] != MODEL_SHA:
        raise ValueError("Utterance BERTScore must use the frozen RoBERTa-large model")
    signature = dual_bertscore.scoring_signature(model)
    if signature["bert-score"] != "0.3.13" or signature["transformers"] != "4.57.3":
        raise ValueError("Imported BERTScore has a different scorer library signature")
    by_text = {}
    for row in strict_jsonl(directory / "per_item_metrics.jsonl"):
        dual_bertscore.validate_lengths(row)
        key = (row["prediction_sha256"], row["reference_sha256"])
        by_text.setdefault(key, row)
    eligible = {}
    for prediction, reference in zip(predictions, references):
        row = by_text.get((digest(prediction), digest(reference)))
        if row is None:
            continue
        result["block_score_eligible_items"] += 1
        key = digest({"signature": signature, "prediction": prediction, "reference": reference})
        eligible[key] = row
    result["block_score_eligible_pairs"] = len(eligible)
    for key, row in eligible.items():
        target = Path(cache) / f"{key}.json"
        if not target.exists():
            freeze_json(target, {"key": key, "signature": signature, "BERT17": row["BERT17"],
                                "prediction_sha256": row["prediction_sha256"], "reference_sha256": row["reference_sha256"],
                                "origin": "block2156 exact text pair and signature import",
                                **{name: row[name] for name in dual_bertscore.LENGTH_FIELDS}})
            result["block_score_imported_pairs"] += 1
    return result


def verify(run):
    """Read-only verification of every completed scoring protocol in a run."""
    run = Path(run)
    directories = [run / phase / "metrics" for phase in ("block2156", "utterance2621")
                   if (run / phase / "metrics/metric-manifest.json").exists()]
    if not directories:
        raise ValueError("No completed protocol metrics to verify")
    return {directory.parent.name: verify_directory(directory)["scored_items"] for directory in directories}


def write_results(directory, protocol, result, provenance, elapsed):
    assert_writable_run(directory)
    assert_writable_run(directory / "scoring-sources")
    rows, aggregates, differences = result
    source_files = (Path(__file__), Path(dual_bertscore.__file__))
    snapshots = {"scoring-sources/" + path.name: path for path in source_files}
    for name, source in snapshots.items():
        freeze_text(directory / name, source.read_text(encoding="utf-8"))
    freeze_jsonl(directory / FILES[0], rows)
    freeze_text(directory / FILES[1], csv_text(aggregates, GEN_FIELDS))
    freeze_text(directory / FILES[2], csv_text(differences, DIFF_FIELDS))
    freeze_json(directory / "metric-manifest.json", {
        "status": "complete", "protocol": protocol, "provenance": provenance,
        "lexical_protocol": lexical_provenance(),
        "environment": environment_provenance(),
        "bootstrap": {"draws": BOOTSTRAP_DRAWS, "seed": BOOTSTRAP_SEED, "unit": "source_dialogue_id",
                      "interval": "percentile", "aggregation": "target weighted; BLEU corpus recomputed"},
        "metric_code_sha256": {str(p.resolve()): file_hash(p) for p in source_files},
        "scoring_source_sha256": {name: file_hash(directory / name) for name in snapshots},
        "scored_items": len(rows), "elapsed_seconds": elapsed,
        "bert_token_audit": {
            method: {"prediction_truncated": sum(r["prediction_bert_truncated"] for r in rows if r["method"] == method),
                     "reference_truncated": sum(r["reference_bert_truncated"] for r in rows if r["method"] == method),
                     "prediction_max_tokens": max(r["prediction_bert_tokens"] for r in rows if r["method"] == method),
                     "reference_max_tokens": max(r["reference_bert_tokens"] for r in rows if r["method"] == method)}
            for method in dict.fromkeys(r["method"] for r in rows)},
        "artifact_sha256": {name: file_hash(directory / name) for name in FILES}})
    verify_directory(directory)


def score_block(run, *, standard=DEFAULT_STANDARD, audit=DEFAULT_AUDIT, model_path=DEFAULT_MODEL):
    assert_writable_run(run)
    environment_provenance()
    start = time.perf_counter(); directory = Path(run) / "block2156/metrics"
    assert_writable_run(directory)
    refs, replies, imported, provenance = load_block(Path(standard), Path(audit), Path(model_path))
    if (directory / "metric-manifest.json").exists():
        return verify_directory(directory, current_inputs=provenance["inputs_sha256"])
    result = evaluate("block2156", refs, replies, imported, METHODS, COMPARISONS)
    check_block_regression(result[1], result[2], Path(audit))
    write_results(directory, "block2156", result, provenance, time.perf_counter()-start)
    return verify_directory(directory)


def score_utterance(run, *, model_path=DEFAULT_MODEL, device="cpu", batch_size=24, cpu_threads=4):
    assert_writable_run(run)
    environment_provenance()
    start = time.perf_counter(); directory = Path(run) / "utterance2621/metrics"
    assert_writable_run(directory)
    assert_writable_run(directory / "bert-cache")
    refs, replies, provenance = load_utterance(Path(run) / "utterance2621")
    model = model_fingerprint(model_path)
    if model["sha256"] != MODEL_SHA:
        raise ValueError("Utterance BERTScore must use the frozen RoBERTa-large model")
    current_signature = dual_bertscore.scoring_signature(model)
    if (directory / "metric-manifest.json").exists():
        completed = verify_directory(directory, current_inputs=provenance["inputs_sha256"])
        if completed["provenance"]["BERTScore"]["signature"] != current_signature:
            raise ValueError("Completed utterance BERTScore signature differs from current scorer")
        return completed
    grid = [(m, r) for m in ("N0", "B") for r in refs]
    predictions = [replies[r["query_id"], m]["reply"] for m, r in grid]
    references = [r["reference"] for m, r in grid]
    seed_state = seed_block_scores(run, predictions, references, directory / "bert-cache", model_path)
    values, state = dual_bertscore.score(
        predictions, references,
        cache=directory / "bert-cache", model_path=model_path, device=device,
        batch_size=batch_size, cpu_threads=cpu_threads)
    length_audits = state.pop("_item_length_audits")
    imported = {(m, r["query_id"], r["source_dialogue_id"]): {"BERT17": v, **audit}
                for (m, r), v, audit in zip(grid, values, length_audits)}
    provenance["BERTScore"] = state
    provenance["BERTScore"].update(seed_state)
    result = evaluate("utterance2621", refs, replies, imported, ("N0", "B"), (("B", "N0"),))
    write_results(directory, "utterance2621", result, provenance, time.perf_counter()-start)
    return verify_directory(directory)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, default=DEFAULT_RUN)
    p.add_argument("action", choices=("block", "utterance", "verify"))
    p.add_argument("--standard", type=Path, default=DEFAULT_STANDARD)
    p.add_argument("--audit", type=Path, default=DEFAULT_AUDIT)
    p.add_argument("--bert-model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch-size", type=int, default=24)
    p.add_argument("--cpu-threads", type=int, default=4)
    args = p.parse_args()
    if args.batch_size < 1 or args.cpu_threads < 1:
        p.error("batch-size/cpu-threads must be positive")
    if args.action == "block":
        result = score_block(args.run, standard=args.standard, audit=args.audit, model_path=args.bert_model)
    elif args.action == "utterance":
        result = score_utterance(args.run, model_path=args.bert_model, device=args.device,
                                 batch_size=args.batch_size, cpu_threads=args.cpu_threads)
    else:
        result = verify(args.run)
    print(json.dumps({"status": "complete", "action": args.action,
                      "scored_items": result.get("scored_items", result)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
