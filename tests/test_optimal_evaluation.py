from copy import deepcopy

import numpy as np
import pytest

from acr.io import digest
from acr.optimal import evaluation as ev


def sample(n=3):
    rows, traces, refs, cases = [], [], [], []
    labels = list(ev.METHOD_NAMES)[:-1]
    for i in range(n):
        u, source = f"q{i}", f"s{i//2}"
        turns = [{"id": 1, "speaker": "user", "text": "I don't have a car."}]
        refs.append(
            {
                "query_id": u,
                "source_dialogue_id": source,
                "reference": "Some kind feedback helps.",
                "visible_turns_sha256": digest(turns),
            }
        )
        cases.append({"id": u, "source_dialogue_id": source, "turns": turns})
        order = [f"c{j}" for j in range(20)]
        raw = order.copy()
        paths = {m: list(raw) for m in labels}
        paths["prerequisite"] = [*raw[1:], raw[0]]
        traces.append(
            {
                "id": u,
                "source_dialogue_id": source,
                "top20_by_method": paths,
                "gate_open": True,
                "routes": {"semantic": raw, "support": raw, "generic_hybrid_unrestricted": raw},
                "checks": {
                    c: {
                        "prerequisite": j == 0,
                        "refusal": False,
                        "status": "ok",
                        "prerequisite_status": "conflict" if j == 0 else "unknown",
                        "refusal_status": "no_conflict",
                        "has_core_action": True,
                    }
                    for j, c in enumerate(raw)
                },
                "query_projections": {
                    "support": {"status": "ok", "request": [], "concern": ["car"], "condition": ["car"]},
                    "generic": {"status": "ok"},
                },
                "fallback_by_method": {},
            }
        )
        for m, ranking in paths.items():
            rows.append(
                {
                    "id": u,
                    "method": m,
                    "source_dialogue_id": source,
                    "reply": "Some kind feedback.",
                    "request_key": digest([u, ranking[:3]]),
                    "top3": ranking[:3],
                }
            )
    return refs, rows, traces, cases


def test_pairs_and_references_require_exact_grid_and_alignment():
    refs, rows, traces, cases = sample(1)
    methods = list(ev.METHOD_NAMES)[:-1]
    ev._aligned(refs, rows, traces, cases, methods)
    with pytest.raises(ValueError, match="Incomplete"):
        ev._aligned(refs, rows[1:], traces, cases, methods)
    with pytest.raises(ValueError, match="Duplicate"):
        ev._aligned(refs, rows + [rows[0]], traces, cases, methods)
    corrupt = deepcopy(rows)
    corrupt[0]["top3"][0] = "not-visible"
    with pytest.raises(ValueError, match="selection"):
        ev._aligned(refs, corrupt, traces, cases, methods)


def test_primary_intervals_are_cluster_paired_and_wider_than_pointwise():
    sources = ["A", "A", "A", "B", "C"]
    delta = np.array([0, 1, 1, 10, -4])
    lo, hi = ev._primary_interval(sources, delta, 200)
    rng = np.random.default_rng(20261117)
    clusters = [[0, 1, 1], [10], [-4]]
    draws = [np.mean([d for group in ids for d in clusters[group]]) for ids in rng.integers(3, size=(200, 3))]
    assert [lo, hi] == pytest.approx(np.quantile(draws, [0.0125, 0.9875]))


def test_natural_subsets_and_heldout_report_with_stub_bert(tmp_path, monkeypatch):
    refs, rows, traces, cases = sample()

    def dummy(rs, pred, methods, *args):
        return {(p["reply"], r["reference"]): 82.4 for r in rs for p in pred.values()}, {
            "signature": {"active_layers": 17},
            "new_pairs": 0,
        }

    monkeypatch.setattr(ev, "_bert_scores", dummy)
    traces[0]["gate_open"] = False
    traces[0]["query_projections"]["support"]["concern"] = []
    traces[1]["query_projections"]["generic"]["status"] = "fallback"
    report = ev.score_run(tmp_path, refs, rows, traces, split="test", cases=cases)
    table = report["tables"][0]
    assert table["N_queries"] == 3 and table["N_dialogues"] == 2 and table["BERT17"] == pytest.approx(82.4)
    assert sum(r["confidence"] == 0.975 for r in report["intervals"]) == 2
    assert report["manifest"]["split"] == "test"
    from acr.io import read_json

    assert (
        read_json(tmp_path / "natural-summary.json")["query_rates"]["any_premise_changed_display"]["rate"] == 1
    )
    subsets = read_json(tmp_path / "subsets.json")
    assert len(subsets["explicit_constraint"]["query_ids"]) == 3
    assert subsets["both_projections_valid"]["query_ids"] == ["q0", "q2"]
    assert subsets["support_projection_valid"]["query_ids"] == ["q1", "q2"]
    second = ev.score_run(tmp_path, refs, rows, traces, split="test", cases=cases)
    assert second["manifest"] == report["manifest"]


def test_auxiliary_cluster_bootstrap_recomputes_bigram_union_not_mean_of_ratios():
    sources = ["a", "b", "b", "c"]
    hypotheses = [["a", "b", "c", "a"], [], ["a", "b", "a", "c"], ["x"]]
    indices, counts = ev._cluster_draws(sources, 71)
    got = ev._aux_distributions(hypotheses, indices, counts)
    for draw, weight in enumerate(counts):
        rows = [tokens for tokens, i in zip(hypotheses, indices) for _ in range(weight[i])]
        assert got["Distinct-2"][draw] == pytest.approx(ev.dual.distinct(rows, 2))
        assert got["Len"][draw] == pytest.approx(sum(map(len, rows)) / len(rows))


def test_unavailable_route_is_missing_overlap_and_unclassified_reply_is_not_a_resolved_negative():
    refs, rows, traces, cases = sample(1)
    traces[0]["routes"]["support"] = []
    methods = list(ev.METHOD_NAMES)[:-1]
    _, p, t, c = ev._aligned(refs, rows, traces, cases, methods)
    items, summary = ev.natural_audit(t, p, c, methods)
    assert items[0]["overlap"] is None
    assert summary["mean_top20_jaccard"] is None
    assert summary["top20_jaccard_coverage"] == {"numerator": 0, "denominator": 1, "rate": 0}
    observed = summary["per_method"]["semantic"]["named_action_checks"]
    assert observed["direct_on_resolved"]["denominator"] == 0
    assert observed["direct_on_all_constraints"]["denominator"] == 1
    assert summary["prerequisite_status_counts"] == {"conflict": 1, "unknown": 19}
