"""Bootstrap paired corpus BLEU-4 contrasts from the frozen ESConv valid replies."""

import argparse
import csv
from importlib.metadata import version
import math
from pathlib import Path

import numpy as np

from ..io import file_hash, freeze_json, freeze_text, read_json
from . import standard_metrics as standard

OUTPUT = Path("experiments/support-fit-v2/bleu")
RESULTS = "bleu_cluster_bootstrap.csv"
MANIFEST = "bleu-cluster-bootstrap-manifest.json"
FIELDS = (
    "phase", "dataset", "comparison", "metric", "N_dialogues", "N_queries",
    "first_B4", "second_B4", "difference_points", "relative_change_percent",
    "ci95_low", "ci95_high", "bootstrap_draws", "bootstrap_seed", "bootstrap_unit",
)
WEIGHTS = (0.25, 0.25, 0.25, 0.25)


def cluster_statistics(sources, predictions, references):
    """Collect additive NLTK BLEU inputs per source, in sorted source ID order."""
    from nltk.translate.bleu_score import modified_precision

    source_ids, source_index = np.unique(sources, return_inverse=True)
    n_orders = len(WEIGHTS)
    totals = np.zeros((len(source_ids), len(predictions), 2 * n_orders + 2), dtype=np.int64)
    for source, ref, *hypotheses in zip(source_index, references, *predictions.values(), strict=True):
        for method, hypothesis in enumerate(hypotheses):
            cluster = totals[source, method]
            for order in range(1, n_orders + 1):
                precision = modified_precision([ref], hypothesis, order)
                cluster[order - 1] += precision.numerator
                cluster[n_orders + order - 1] += precision.denominator
            cluster[-2] += len(hypothesis)
            cluster[-1] += len(ref)
    return totals


def corpus_scores(totals):
    """Reduce sums of clipped matches, denominators and lengths to NLTK corpus BLEU."""
    from nltk.translate.bleu_score import SmoothingFunction, brevity_penalty

    epsilon = SmoothingFunction().epsilon
    n_orders = len(WEIGHTS)

    def score(row):
        # NLTK short-circuits zero unigram matches before applying method1.
        if row[0] == 0:
            return 0.0
        log_precisions = (
            weight * math.log((matches or epsilon) / denominator)
            for weight, matches, denominator in zip(WEIGHTS, row[:n_orders], row[n_orders:-2], strict=True)
        )
        bp = brevity_penalty(row[-1], row[-2])
        return 100.0 * (bp * math.exp(math.fsum(log_precisions)))

    flat_totals = totals.reshape(-1, totals.shape[-1]).tolist()
    return np.fromiter(map(score, flat_totals), dtype=float, count=len(flat_totals)).reshape(totals.shape[:-1])


def bootstrap_scores(totals, sampled):
    """Recompute corpus BLEU for each paired draw, preserving repeated dialogues."""
    n_sources = totals.shape[0]
    multiplicities = np.zeros((len(sampled), n_sources), dtype=np.int64)
    np.add.at(multiplicities, (np.arange(len(sampled))[:, None], sampled), 1)
    draw_totals = multiplicities @ totals.reshape(n_sources, -1)
    return corpus_scores(draw_totals.reshape(-1, *totals.shape[1:]))


def _verify_query_identity(path, refs):
    queries = list(standard.strict_jsonl(path))
    query_by_id = {query["id"]: query for query in queries}
    if len(queries) != len(query_by_id) or query_by_id.keys() != {ref["query_id"] for ref in refs}:
        raise ValueError("Frozen queries and references have different valid query IDs.")
    identity = ("source_dialogue_id", "cohort", "split", "visible_turns_sha256")
    for ref in refs:
        query = query_by_id[ref["query_id"]]
        if any(query[field] != ref[field] for field in identity):
            raise ValueError(f"Frozen query and reference provenance differ for {ref['query_id']}.")


def _frozen_points(path, n_sources, n_queries):
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if (len(rows) != len(standard.METHODS) or {r["method"] for r in rows} != set(standard.METHODS)
            or any((r["phase"], r["dataset"], int(r["N_dialogues"]), int(r["N_queries"]))
                   != ("valid", "ESConv", n_sources, n_queries) for r in rows)):
        raise ValueError("Frozen corpus BLEU points have different methods or valid coverage.")
    return {row["method"]: float(row["B-4"]) for row in rows}


def run_bootstrap(run, output):
    targets = (output, output / MANIFEST, output / RESULTS)
    if any(target.resolve().is_relative_to(protected.resolve()) for target in targets
           for protected in (run, standard.ROOT, standard.PARENT)):
        raise ValueError("Choose an output directory outside the frozen standard run and pilot run.")

    phase = "valid"
    dataset = "ESConv"
    score_dir = run / "metrics" / phase
    score_marker = score_dir / standard.MANIFEST
    score_manifest = read_json(score_marker)
    provenance = score_manifest["provenance"]
    packages = {"nltk": version("nltk"), "numpy": np.__version__}
    if (provenance["phase"] != phase or provenance["metric_code_sha256"] != file_hash(standard.__file__)
            or packages["nltk"] != provenance["packages"]["nltk"]):
        raise ValueError("The BLEU scorer or NLTK differs from the frozen valid metric provenance.")

    binding = standard.verified_inputs(run, standard.PARENT, phase)
    standard.confirm_scored_inputs(provenance, binding)
    standard.verified_outputs(score_dir, score_manifest)
    ref_path, reply_paths = standard.metric_paths(run, standard.PARENT, phase)
    matched, replies, coverage = standard.match_inputs(ref_path, reply_paths.values(), phase)
    if coverage != score_manifest["coverage"]:
        raise ValueError("Current valid prediction coverage differs from the completed scores.")
    refs = matched[dataset]
    _verify_query_identity(run / "queries.jsonl", refs)

    sources = [ref["source_dialogue_id"] for ref in refs]
    reference_tokens = [standard.tokenize(ref["reference"]) for ref in refs]
    predictions = {
        method: [standard.tokenize(replies[ref["query_id"], method]["reply"]) for ref in refs]
        for method in standard.METHODS
    }
    totals = cluster_statistics(sources, predictions, reference_tokens)
    n_sources, n_queries = len(totals), len(refs)
    points = dict(zip(predictions, corpus_scores(totals.sum(axis=0)).tolist(), strict=True))
    if points != _frozen_points(score_dir / standard.GENERATION, n_sources, n_queries):
        raise ValueError("Recomputed corpus BLEU points differ from the frozen valid metric outputs.")

    draws, seed = standard.BOOTSTRAP_DRAWS, standard.BOOTSTRAP_SEED
    sampled = np.random.default_rng(seed).integers(n_sources, size=(draws, n_sources))
    draws_by_method = dict(zip(predictions, bootstrap_scores(totals, sampled).T, strict=True))
    rows = []
    for first, second in standard.COMPARISONS:
        baseline = points[second]
        delta = points[first] - baseline
        low, high = np.quantile(draws_by_method[first] - draws_by_method[second], [0.025, 0.975])
        rows.append({
            "phase": phase, "dataset": dataset, "comparison": f"{first}-{second}", "metric": "B-4",
            "N_dialogues": n_sources, "N_queries": n_queries, "first_B4": points[first], "second_B4": baseline,
            "difference_points": delta, "relative_change_percent": 100.0 * delta / baseline if baseline else None,
            "ci95_low": float(low), "ci95_high": float(high), "bootstrap_draws": draws,
            "bootstrap_seed": seed, "bootstrap_unit": "source_dialogue_id",
        })

    freeze_text(output / RESULTS, standard.csv_text(rows, FIELDS))
    manifest = {
        "status": "complete", "phase": phase, "dataset": dataset, "coverage": coverage,
        "source_dialogues": n_sources, "queries": n_queries, "new_generation_requests": 0,
        "comparisons": [row["comparison"] for row in rows],
        "metric": {"name": "B-4", "scale": 100, "weights": list(WEIGHTS), "references_per_query": 1,
                   "tokenizer": "CARE main: ASCII punctuation deletion, lowercasing, whitespace splitting",
                   "smoothing": "NLTK SmoothingFunction.method1", "point_scores_match_frozen_csv": points},
        "bootstrap": {"seed": seed, "draws": draws, "unit": "source_dialogue_id",
                      "sampling": "sorted source IDs, resampled with replacement and multiplicity",
                      "aggregation": "corpus BLEU recomputed from sampled turns for each paired contrast",
                      "rng": "NumPy default_rng (PCG64)",
                      "interval": "unadjusted 95% percentile (linear quantiles)"},
        "input_provenance": {
            **binding, "metric_manifest_sha256": file_hash(score_marker),
            "frozen_metric_artifacts_sha256": score_manifest["artifact_sha256"],
        },
        "implementation_sha256": file_hash(__file__), "packages": packages,
        "artifact_sha256": {RESULTS: file_hash(output / RESULTS)},
    }
    freeze_json(output / MANIFEST, manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=standard.ROOT, help="Frozen standard-evaluation run.")
    parser.add_argument("--output", type=Path, default=OUTPUT, help="Separate directory for BLEU artifacts.")
    args = parser.parse_args()
    run_bootstrap(args.run, args.output)
    print(args.output / RESULTS)


if __name__ == "__main__":
    main()
