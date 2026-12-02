"""Author-compatible response metrics and retrieval diagnostics for optimal matching."""

import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from ..io import digest, file_hash, freeze_json, freeze_jsonl, freeze_text, read_json
from ..runtime import model_fingerprint
from ..support_fit import dual_bertscore as bert
from ..support_fit import dual_metrics as dual
from ..support_fit.profile_metrics import HISTORICAL_BERT_SIGNATURE
from ..support_fit.standard_metrics import strict_jsonl
from ..support_fit.vendor.esconv_coco.rouge import Rouge
from .diagnostics import RESOLVED_ADVICE, _action_report, explicit_resource_patterns

METHOD_NAMES = {
    "semantic": "BGE 原文＋心理学原则重排",
    "support": "支持功能单路＋心理学原则重排",
    "generic_hybrid": "原文＋通用摘要双路",
    "support_hybrid": "原文＋支持功能双路",
    "refusal": "支持功能双路＋明确拒绝核对",
    "prerequisite": "支持功能双路＋明确拒绝及行动前提核对",
    "cograg": "CogRAG 式多视图检索",
}
PRIMARY = (("support_hybrid", "generic_hybrid"), ("prerequisite", "refusal"))
CONTRASTS = (
    ("support", "semantic"),
    ("generic_hybrid", "semantic"),
    ("support_hybrid", "semantic"),
    ("support_hybrid", "support"),
    ("refusal", "support_hybrid"),
    ("prerequisite", "semantic"),
    *PRIMARY,
    ("prerequisite", "cograg"),
)
PROFILE_METRICS = dual.ROOT / "experiments/support-profile-rerank-v1/runs/full/metrics"
PROFILE_MANIFEST_SHA = "154d8580f84993ab569a34cc97e5f927bdd8b9fd159e4fbdca741f10d5972a0d"


def _rows(value):
    return list(value.values()) if isinstance(value, dict) else list(value)


def _indexed(rows, key, description):
    result = {}
    for row in _rows(rows):
        k = key(row)
        if k in result:
            raise ValueError(f"Duplicate {description}: {k}")
        result[k] = row
    return result


def _aligned(refs, replies, traces, cases, methods):
    byr = _indexed(refs, lambda x: x["query_id"], "reference")
    byc = _indexed(cases, lambda x: x["id"], "query")
    byt = _indexed(traces, lambda x: x["id"], "trace")
    byp = _indexed(replies, lambda x: (x["id"], x["method"]), "prediction")
    if not methods or set(methods) - METHOD_NAMES.keys() or len(set(methods)) != len(methods):
        raise ValueError("Unknown, duplicate, or empty method list")
    if (
        not byr
        or byc.keys() != byr.keys()
        or byt.keys() != byr.keys()
        or set(byp) != {(q, m) for q in byr for m in methods}
    ):
        raise ValueError("Incomplete or mismatched query/reference/prediction/trace grid")
    for q, r in byr.items():
        case, trace = byc[q], byt[q]
        expected = digest(case["turns"])
        ref_hash = r.get("visible_turns_sha256", r.get("history_sha256"))
        if (
            not isinstance(r["reference"], str)
            or not r["reference"].strip()
            or ref_hash != expected
            or case["source_dialogue_id"] != r["source_dialogue_id"]
            or trace["source_dialogue_id"] != r["source_dialogue_id"]
            or set(trace["top20_by_method"]) != set(methods)
        ):
            raise ValueError(f"Invalid reference, history or trace for {q}")
        for m in methods:
            pred, order = byp[q, m], trace["top20_by_method"][m]
            if (
                pred["source_dialogue_id"] != r["source_dialogue_id"]
                or not pred["request_key"]
                or len(order) != 20
                or len(set(order)) != 20
                or len(pred["top3"]) != 3
                or len(set(pred["top3"])) != 3
                or not set(pred["top3"]).issubset(order[:8])
                or not isinstance(pred["reply"], str)
                or not pred["reply"].strip()
            ):
                raise ValueError(f"Invalid prediction or selection for {m}, {q}")
            pred_hash = pred.get("history_sha256", pred.get("visible_turns_sha256"))
            if pred_hash is not None and pred_hash != expected:
                raise ValueError(f"Prediction history mismatch for {m}, {q}")
    return list(byr.values()), byp, byt, byc


def _seed_profile(cache, texts, signature):
    """Read historical per-item records only after binding both texts and the scorer signature."""
    if signature != HISTORICAL_BERT_SIGNATURE or not PROFILE_METRICS.is_dir():
        return 0
    path = PROFILE_METRICS / "metric-manifest.json"
    dual.require_hash(path, PROFILE_MANIFEST_SHA)
    manifest = read_json(path)
    if manifest["status"] != "complete" or manifest["bertscore"]["signature"] != signature:
        raise ValueError("Profile scoring provenance differs")
    items = PROFILE_METRICS / "per_item_metrics.jsonl"
    dual.require_hash(items, manifest["artifact_sha256"][items.name])
    wanted = {
        (digest(p), digest(r)): digest({"signature": signature, "prediction": p, "reference": r})
        for p, r in texts
    }
    handled = set()
    for row in strict_jsonl(items):
        key = wanted.get((row["prediction_sha256"], row["reference_sha256"]))
        if key is None or key in handled:
            continue
        if row["bert_cache_key"] != key or not math.isfinite(row["BERT17"]):
            raise ValueError("Historical pair identity or score mismatch")
        bert.validate_lengths(row)
        target = cache / (key + ".json")
        cached = {
            "key": key,
            "signature": signature,
            "BERT17": row["BERT17"],
            **{k: row[k] for k in ("prediction_sha256", "reference_sha256", *bert.LENGTH_FIELDS)},
        }
        if target.exists():
            old = read_json(target)
            if any(old.get(k) != v for k, v in cached.items()):
                raise ValueError("Existing score differs from the verified historical pair")
        else:
            freeze_json(target, {**cached, "origin": "verified profile per-item record"})
        handled.add(key)
    return len(handled)


def _bert_scores(refs, predictions, methods, cache, model_path, device):
    model = model_fingerprint(model_path)
    if model["sha256"] != dual.MODEL_SHA:
        raise ValueError("Require the frozen RoBERTa-large checkpoint")
    signature = bert.scoring_signature(model)
    pairs = [(predictions[r["query_id"], m]["reply"], r["reference"]) for r in refs for m in methods]
    unique = list(dict.fromkeys(pairs))
    # The regression run already includes historical block imports; profile
    # per-item values cover its revised no-profile ranking as well.
    profile_count = _seed_profile(cache, unique, signature)
    ps, rs = zip(*unique)
    if signature == HISTORICAL_BERT_SIGNATURE:
        dual.seed_block_scores(dual.ROOT / "experiments/esconv-dual-valid-v1", ps, rs, cache, model_path)
    vals, state = bert.score(ps, rs, cache=cache, model_path=model_path, device=device)
    state.pop("_item_length_audits", None)
    return dict(zip(unique, vals, strict=True)), {
        "signature": signature,
        "distinct_text_pairs": len(unique),
        "matching_profile_scores": profile_count,
        "requested_items": len(pairs),
        "new_pairs": state["unique_new_pairs"],
    }


def _primary_interval(sources, differences, draws=dual.BOOTSTRAP_DRAWS):
    unique, inds = np.unique(sources, return_inverse=True)
    sizes = np.bincount(inds)
    sums = np.bincount(inds, weights=differences)
    sample = np.random.default_rng(dual.BOOTSTRAP_SEED).integers(len(unique), size=(draws, len(unique)))
    means = sums[sample].sum(axis=1) / sizes[sample].sum(axis=1)
    return [float(x) for x in np.quantile(means, [0.0125, 0.9875])]


def _cluster_draws(sources, draws):
    unique, indices = np.unique(sources, return_inverse=True)
    sample = np.random.default_rng(dual.BOOTSTRAP_SEED).integers(len(unique), size=(draws, len(unique)))
    multiplicity = np.zeros((draws, len(unique)), dtype=np.int64)
    for j in range(len(unique)):
        multiplicity[:, j] = (sample == j).sum(axis=1)
    return indices, multiplicity


def _aux_distributions(hypotheses, source_index, multiplicity):
    """Exact within-response corpus Distinct-2 and mean length for every shared cluster draw."""
    lengths = np.asarray([len(h) for h in hypotheses])
    source_count = multiplicity.shape[1]
    turn_count = np.bincount(source_index, minlength=source_count)
    token_total = np.bincount(source_index, weights=lengths, minlength=source_count)
    bigram_total = np.bincount(source_index, weights=np.maximum(0, lengths - 1), minlength=source_count)
    mean_len = (multiplicity @ token_total) / (multiplicity @ turn_count)
    gram_sources = defaultdict(set)
    for tokens, cluster in zip(hypotheses, source_index, strict=True):
        for gram in zip(tokens, tokens[1:]):
            gram_sources[gram].add(cluster)
    # Types with identical dialogue membership occur together in every draw.
    # Pack the draw dimension to keep the incidence calculation bounded.
    incidence = Counter(tuple(sorted(clusters)) for clusters in gram_sources.values())
    present = np.packbits(multiplicity.T > 0, axis=1)
    numerators = np.zeros(len(multiplicity), dtype=np.int64)
    groups = list(incidence.items())
    for start in range(0, len(groups), 128):
        chunk = groups[start : start + 128]
        masks = [np.bitwise_or.reduce(present[list(clusters)], axis=0) for clusters, _ in chunk]
        n_types = np.asarray([count for _, count in chunk])
        numerators += n_types @ np.unpackbits(np.stack(masks), axis=1, count=len(multiplicity))
    denominator = multiplicity @ bigram_total
    distinct = np.divide(100 * numerators, denominator, where=denominator > 0, out=np.zeros_like(denominator))
    return {"Len": mean_len, "Distinct-2": distinct}


def lexical_tables(
    scope, refs, predictions, methods, bert_scores, *, confirm=False, draws=dual.BOOTSTRAP_DRAWS
):
    """Use published lexical kernels unchanged, with our own group names and contrast grid."""
    if not refs:
        return [], [], []
    source_ids = [r["source_dialogue_id"] for r in refs]
    ref_tokens = [dual.tokenize(r["reference"]) for r in refs]
    source_index, multiplicity = _cluster_draws(source_ids, draws)
    auxiliary = {}
    rouge = Rouge()
    per_item, metrics, stats, scores = [], [], {}, {}
    for m in methods:
        rows = []
        preds = [predictions[r["query_id"], m] for r in refs]
        hypotheses = [dual.tokenize(p["reply"]) for p in preds]
        counts = dual.bleu_sufficient(hypotheses, ref_tokens)
        bleus = dual.direct_bleu(hypotheses, ref_tokens)
        if not np.allclose(bleus, dual.bleu_from_sufficient(counts.sum(axis=0)), atol=1e-12, rtol=0):
            raise ValueError("Author corpus BLEU differs from bootstrap sufficient statistics")
        for r, p, hyp, rt in zip(refs, preds, hypotheses, ref_tokens, strict=True):
            v = float(bert_scores[p["reply"], r["reference"]])
            if not math.isfinite(v):
                raise ValueError("Non-finite BERTScore")
            rows.append(
                {
                    "query_id": r["query_id"],
                    "source_dialogue_id": r["source_dialogue_id"],
                    "method": m,
                    "request_key": p["request_key"],
                    "prediction_sha256": digest(p["reply"]),
                    "reference_sha256": digest(r["reference"]),
                    "BERT17": v,
                    "Len": len(hyp),
                    "ROUGE-L": 100 * rouge.calc_score([" ".join(hyp)], [" ".join(rt)]),
                }
            )
        per_item.extend(rows)
        stats[m] = counts
        auxiliary[m] = _aux_distributions(hypotheses, source_index, multiplicity)
        scores[m] = {k: [row[k] for row in rows] for k in ("BERT17", "ROUGE-L")}
        metrics.append(
            {
                "protocol": scope,
                "method": m,
                "method_name": METHOD_NAMES[m],
                "N_dialogues": len(set(source_ids)),
                "N_queries": len(refs),
                "BLEU-2": float(bleus[1]),
                "BLEU-4": float(bleus[3]),
                "ROUGE-L": float(np.mean(scores[m]["ROUGE-L"])),
                "BERT17": float(np.mean(scores[m]["BERT17"])),
                "Distinct-2": dual.distinct(hypotheses, 2),
                "Len": float(np.mean([len(t) for t in hypotheses])),
            }
        )
    contrasts = [c for c in CONTRASTS if all(m in methods for m in c)]
    intervals = dual.bootstrap(source_ids, stats, scores, contrasts, draws=draws)
    for row in intervals:
        row.update(scope=scope, confidence=0.95, ci_low=row.pop("ci95_low"), ci_high=row.pop("ci95_high"))
    estimates = {r["method"]: r for r in metrics}
    for a, b in contrasts:
        for metric in ("Distinct-2", "Len"):
            lo, hi = np.quantile(auxiliary[a][metric] - auxiliary[b][metric], [0.025, 0.975])
            intervals.append(
                {
                    "scope": scope,
                    "comparison": f"{a}-{b}",
                    "metric": metric,
                    "N_queries": len(refs),
                    "N_dialogues": len(set(source_ids)),
                    "confidence": 0.95,
                    "ci_low": float(lo),
                    "ci_high": float(hi),
                    "difference": estimates[a][metric] - estimates[b][metric],
                    "bootstrap_draws": draws,
                    "bootstrap_seed": dual.BOOTSTRAP_SEED,
                    "bootstrap_unit": "source_dialogue_id",
                }
            )
    if confirm:
        for a, b in PRIMARY:
            if (a, b) not in contrasts:
                raise ValueError("Confirmatory analysis requires both predeclared contrasts")
            delta = np.asarray(scores[a]["BERT17"]) - scores[b]["BERT17"]
            lo, hi = _primary_interval(source_ids, delta, draws)
            intervals.append(
                {
                    "scope": scope,
                    "comparison": f"{a}-{b}",
                    "metric": "BERT17",
                    "N_queries": len(refs),
                    "N_dialogues": len(set(source_ids)),
                    "confidence": 0.975,
                    "ci_low": lo,
                    "ci_high": hi,
                    "difference": float(delta.mean()),
                    "bootstrap_draws": draws,
                    "bootstrap_seed": dual.BOOTSTRAP_SEED,
                    "bootstrap_unit": "source_dialogue_id",
                }
            )
    return per_item, metrics, intervals


def _rate(k, n):
    return {"numerator": k, "denominator": n, "rate": k / n if n else None}


def natural_audit(traces, predictions, cases, methods):
    items, method_counts, statuses = [], defaultdict(Counter), Counter()
    prerequisite_statuses, refusal_statuses = Counter(), Counter()
    for q, t in traces.items():
        raw = t["routes"]["semantic"]
        functional = t["routes"]["support"]
        raw_set, fn_set = set(raw), set(functional)
        sub = explicit_resource_patterns(cases[q])
        check = t["checks"]
        proj = t["query_projections"]["support"]
        initial = t["top20_by_method"]["support_hybrid"]
        if set(initial) != set(check):
            raise ValueError("Compatibility coverage must match the shared support hybrid pool")
        if any(set(t["top20_by_method"][m]) != set(initial) for m in ("refusal", "prerequisite")):
            raise ValueError("Check ablation changed the pool membership")
        base = predictions[q, "semantic"]
        unrestricted = t["routes"]["generic_hybrid_unrestricted"]
        # Track routes presented to the algorithm, including fallback outcomes.
        row = {
            "id": q,
            "source_dialogue_id": cases[q]["source_dialogue_id"],
            "gate_open": t["gate_open"],
            "with_request": bool(proj.get("request")),
            "with_concern": bool(proj.get("concern")),
            "with_condition": bool(proj.get("condition")),
            "named_constraints": sub,
            "projection_statuses": {
                view: t["query_projections"][view]["status"] for view in ("support", "generic")
            },
            "overlap": len(raw_set & fn_set) / len(raw_set | fn_set) if raw_set and fn_set else None,
            "unrestricted_summary_changed_top8": unrestricted[:8] != t["top20_by_method"]["generic_hybrid"][:8],
            "unrestricted_summary_top20": unrestricted,
            "core_candidates": sum(bool(c["has_core_action"]) for c in check.values()),
            "refused_cases": sum(bool(c["refusal"]) for c in check.values()),
            "new_prerequisite_cases": sum(bool(c["prerequisite"]) and not c["refusal"] for c in check.values()),
            "all_flagged": all(c["refusal"] or c["prerequisite"] for c in check.values()),
            "any_premise_changed_display": t["top20_by_method"]["refusal"][:8]
            != t["top20_by_method"]["prerequisite"][:8],
            "any_refusal_changed_display": initial[:8] != t["top20_by_method"]["refusal"][:8],
            "per_method": {},
        }
        statuses.update(c["status"] for c in check.values())
        prerequisite_statuses.update(c["prerequisite_status"] for c in check.values())
        refusal_statuses.update(c["refusal_status"] for c in check.values())
        for m in methods:
            pred = predictions[q, m]
            top8 = t["top20_by_method"][m][:8]
            top3 = pred["top3"]
            previous = {"prerequisite": "refusal", "refusal": "support_hybrid"}.get(m, "semantic")
            versus = predictions[q, previous]
            reports = [_action_report(pred["reply"], x["action_regex"]) for x in sub]
            flags = {
                "new_in_top8": bool(set(top8) - raw_set),
                "new_in_top3": bool(set(top3) - raw_set),
                "fallback": bool(t["fallback_by_method"].get(m)),
                "changed_members": set(top3) != set(versus["top3"]),
                "only_reordered": set(top3) == set(versus["top3"]) and top3 != versus["top3"],
                "changed_request": pred["request_key"] != versus["request_key"],
                "changed_request_from_semantic": pred["request_key"] != base["request_key"],
            }
            row["per_method"][m] = {**flags, "compared_to": previous, "named_action_observations": reports}
            method_counts[m].update({k: int(v) for k, v in flags.items()})
        items.append(row)
    count = len(items)
    query_fields = (
        "gate_open",
        "with_request",
        "with_concern",
        "with_condition",
        "any_premise_changed_display",
        "any_refusal_changed_display",
        "unrestricted_summary_changed_top8",
        "all_flagged",
    )
    overlaps = [r["overlap"] for r in items if r["overlap"] is not None]
    summary = {
        "queries": count,
        "sources": len({row["source_dialogue_id"] for row in items}),
        "mean_top20_jaccard": float(np.mean(overlaps)) if overlaps else None,
        "top20_jaccard_coverage": _rate(len(overlaps), count),
        "query_rates": {f: _rate(sum(r[f] for r in items), count) for f in query_fields},
        "candidate_rates": {
            f: _rate(sum(r[f] for r in items), sum(len(t["checks"]) for t in traces.values()))
            for f in ("core_candidates", "refused_cases", "new_prerequisite_cases")
        },
        "decision_status_counts": dict(statuses),
        "prerequisite_status_counts": dict(prerequisite_statuses),
        "refusal_status_counts": dict(refusal_statuses),
        "per_method": {m: {f: _rate(n, count) for f, n in cs.items()} for m, cs in method_counts.items()},
    }
    for m in methods:
        observed = [o for r in items for o in r["per_method"][m]["named_action_observations"]]
        summary["per_method"][m]["named_action_checks"] = {
            "constraint_instances": len(observed),
            "queries_with_constraints": sum(bool(r["named_constraints"]) for r in items),
            "categories": dict(Counter(observed)),
            "direct_on_all_constraints": _rate(observed.count("direct_advice"), len(observed)),
            "resolved_coverage": _rate(sum(o in RESOLVED_ADVICE for o in observed), len(observed)),
            "direct_on_resolved": _rate(
                observed.count("direct_advice"), sum(o in RESOLVED_ADVICE for o in observed)
            ),
        }
    return items, summary


def _write_csv(path, rows, fields):
    freeze_text(path, dual.csv_text(rows, fields))


def score_run(
    output_dir,
    refs,
    replies,
    traces,
    *,
    split,
    cases,
    methods=None,
    model_path=dual.DEFAULT_MODEL,
    device="cpu",
    cache=None,
):
    """Evaluate a complete paired grid. All artifacts are immutable and crash-resumable."""
    out = Path(output_dir)
    reply_rows = _rows(replies)
    if methods is None:
        present = {x["method"] for x in reply_rows}
        methods = [m for m in METHOD_NAMES if m in present]
    methods = tuple(methods)
    if not set(METHOD_NAMES).difference({"cograg"}).issubset(methods):
        raise ValueError("Require all six main arms for end-to-end scoring")
    refs, preds, trace_map, case_map = _aligned(refs, reply_rows, traces, cases, methods)
    audit, audit_summary = natural_audit(trace_map, preds, case_map, methods)
    cache = Path(cache) if cache else out / "bert-cache"
    values, usage = _bert_scores(refs, preds, methods, cache, model_path, device)
    constraint_ids = {r["id"] for r in audit if r["named_constraints"]}
    both_valid = {
        r["id"]
        for r in audit
        if all(state in {"ok", "repaired"} for state in r["projection_statuses"].values())
    }
    support_valid = {
        r["id"] for r in audit if r["gate_open"] and r["projection_statuses"]["support"] in {"ok", "repaired"}
    }
    subsets = {
        "full": {r["query_id"] for r in refs},
        "explicit_constraint": constraint_ids,
        "both_projections_valid": both_valid,
        "support_projection_valid": support_valid,
    }
    agg = []
    intervals = []
    cover = {}
    for subset, ids in subsets.items():
        selected = [r for r in refs if r["query_id"] in ids]
        cover[subset] = {
            "queries": len(ids),
            "sources": len({r["source_dialogue_id"] for r in selected}),
            "query_ids": sorted(ids),
        }
        per_item, table, ci = lexical_tables(
            f"{split}/{subset}", selected, preds, methods, values, confirm=split == "test" and subset == "full"
        )
        agg.extend(table)
        intervals.extend(ci)
        if subset == "full":
            freeze_jsonl(out / "per-item.jsonl", per_item)
    _write_csv(out / "generation-metrics.csv", agg, tuple(agg[0]))
    _write_csv(out / "paired-intervals.csv", intervals, tuple(intervals[0]))
    freeze_jsonl(out / "natural-trajectory.jsonl", audit)
    freeze_json(out / "natural-summary.json", audit_summary)
    freeze_json(out / "subsets.json", cover)
    files = (
        "per-item.jsonl",
        "generation-metrics.csv",
        "paired-intervals.csv",
        "natural-trajectory.jsonl",
        "natural-summary.json",
        "subsets.json",
    )
    # A second scoring pass can reuse more cached values and is expected to
    # reproduce exactly the same scientific result manifest.
    manifest = {
        "split": split,
        "protocol": "optimal-matching/block-v1",
        "methods": list(methods),
        "method_names": {m: METHOD_NAMES[m] for m in methods},
        "bootstrap": {"unit": "source_dialogue_id", "draws": dual.BOOTSTRAP_DRAWS, "seed": dual.BOOTSTRAP_SEED},
        "primary": [list(c) for c in PRIMARY],
        "bert": usage["signature"],
        "artifacts": {k: file_hash(out / k) for k in files},
        "lexical": dual.lexical_provenance(),
    }
    freeze_json(out / "score-manifest.json", manifest)
    return {"manifest": manifest, "score_usage": usage, "tables": agg, "intervals": intervals}
