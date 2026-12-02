import json

import numpy as np
import pytest

from acr.io import digest, file_hash, freeze_json, freeze_jsonl
from acr.optimal import budget, budget_cost, budget_run
from acr.optimal.runner import CORE, generate_chunk, options, raw_rankings
from test_optimal_runner import Downstream
from acr.optimal.diagnostics import build_fixtures


def query(source, turn):
    return {"id": f"{source}_t{turn}", "source_dialogue_id": source, "split": "valid",
            "endpoint_turn_id": f"t{turn}", "history_tokens": turn * 4,
            "turns": [{"id": f"t{turn}", "speaker": "user", "text": "hi"}],
            "excluded_candidate_source_ids": ["near"]}


def test_frozen_dialogue_halves_and_train_order_are_nested():
    cases = [query(f"valid{i}", t) for i in range(130) for t in (2, 4, 8, 11, 15)]
    selected, audit = budget.validation_order(cases)
    assert budget.validation_order(reversed(cases)) == (selected, audit)
    for limit in (64, 128, 192, 256):
        prefix = audit[:limit]
        assert len({r["source_dialogue_id"] for r in prefix}) == limit // 2
        for early, late in zip(prefix[::2], prefix[1::2], strict=True):
            assert early["source_dialogue_id"] == late["source_dialogue_id"]
            assert early["position"] <= 2 < late["position"]
    with pytest.raises(ValueError, match="only official valid prefixes"):
        budget.validation_order([dict(cases[0], reference="keep sealed"), *cases[1:]])
    library = [{"id": f"train{i:04d}", "source_dialogue_id": f"train{i % 211}", "split": "train",
                "turns": [], "reply": "x" * (i + 1)} for i in range(1024)]
    bank, _ = budget.library_order(library)
    assert len({r["id"] for r in bank[:512]}) == 512
    assert [r["quartile"] for r in bank[:512]] == [1, 2, 3, 4] * 128
    assert all(library[r["original_index_row"]]["id"] == r["id"] for r in bank)


@pytest.mark.parametrize("observed", [0, 3])
def test_extra_premise_checks_budgeted_on_top_of_candidate_checks(tmp_path, observed):
    verification = budget_cost.PREMISE_VERIFICATION
    sample = {"timed_batches": 10, "slow_seconds_per_request": 1, "median_seconds_per_request": 1}
    measured = {name: sample for name in (*budget_cost.DOC, *budget_cost.QUERY)}
    requests = [{"phase": "compatibility/test_digest", "logical": 320, "unique": 320, "batch_seconds": 10},
                {"phase": "project/document/support/test_digest", "logical": 128, "unique": 128,
                 "batch_seconds": 10}]
    if observed:
        requests.append({"phase": verification + "/digest", "logical": observed,
                         "unique": observed, "batch_seconds": 2})
        measured[verification] = dict(sample, slow_seconds_per_request=2)
    trials = [{"queries": 16, "requests": requests, "embeddings": [], "initialization_seconds": 1,
               "index_load_seconds": 1, "scoring_wall_seconds": 1, "model_seconds": 40}]
    # The larger subsequent trial uses the existing bank and only times online stages.
    trials.append({**trials[0], "queries": 32, "requests": []})
    plan = budget_cost.forecast(tmp_path, trials, measured, budget.Deadline(1e11, 1e11), save=False)
    stages = plan["tiers"]["512x64"]["details"]
    assert stages["compatibility"]["cold_requests"] == 1280
    assert stages[verification]["cold_requests"] == 4 * (observed + 1)
    assert stages[verification]["cold_seconds"] == (2 if observed else 1) * 4 * (observed + 1)
    assert stages[verification + "/repair"]["cold_seconds"] > 0
    assert budget_cost.is_document_stage(verification + "/repair")
    assert not budget_cost.is_document_stage("compatibility/repair")


def test_calibration_from_before_candidate_verification_cannot_choose_a_new_tier(tmp_path):
    freeze_json(tmp_path / "cost/calibration/16/old.json", {"queries": 16})
    with pytest.raises(ValueError, match="Recalibrate"):
        budget_cost.calibrations(tmp_path)


def test_deadline_uses_original_epoch_after_restart():
    wall, monotonic = [1000.], [20.]
    guard = budget.Deadline(37000, 32500, 4500, lambda: wall[0], lambda: monotonic[0])
    wall[0] -= 10
    monotonic[0] += 500
    assert guard.remaining() == 31000
    wall[0] = 32495.
    restarted = budget.Deadline(37000, 32500, 4500, lambda: wall[0], lambda: 3.)
    with pytest.raises(budget.BudgetStop):
        restarted.require("next batch", 6)
    restarted.require("close out", 120, inference=False)
    wall[0] += 5000
    with pytest.raises(budget.BudgetStop):
        restarted.require("past deadline", inference=False)


def test_sliced_index_aligns_ids_and_recomputes_after_exclusion(monkeypatch, tmp_path):
    lib = [{"id": f"case{i:03d}", "source_dialogue_id": {0: "blocked", 1: "near"}.get(i, f"s{i}")}
           for i in range(64)]
    rng = np.random.default_rng(20261120)
    vectors = rng.normal(size=(64, 8))
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    example_rows = [1, *range(2, 64, 2), 0]
    subset = [{"id": lib[i]["id"], "original_index_row": i} for i in example_rows]
    index = tmp_path / "index.npy"
    np.save(index, vectors)
    monkeypatch.setattr(budget_run.data, "INDEX_PATH", index)
    monkeypatch.setattr(budget_run.data.fit_data, "INDEX_SHA256", file_hash(index))
    monkeypatch.setattr(budget_run, "corpus_vectors", lambda bank, args: vectors)
    examples, sliced, _ = budget_run.load_vectors(None, lib, subset)
    assert np.array_equal(sliced, vectors[sorted(example_rows)])
    wrong = [dict(subset[0], id=subset[1]["id"]), dict(subset[1], id=subset[0]["id"]), *subset[2:]]
    with pytest.raises(ValueError, match="certified matrix"):
        budget_run.load_vectors(None, lib, wrong)
    qvec = vectors[0]

    class Encoder:
        def encode(self, texts, *, query):
            return np.asarray([qvec]), [False]

    case = query("blocked", 2)
    rows = raw_rankings([case], examples, sliced, Encoder())[case["id"]]["top20"]
    eligible = [i for i in example_rows if lib[i]["source_dialogue_id"] not in {"blocked", "near"}]
    expected = sorted(eligible, key=lambda i: (-np.dot(qvec, vectors[i]), lib[i]["id"]))[:20]
    assert [r["id"] for r in rows] == [lib[i]["id"] for i in expected]
    assert not np.array_equal(sliced, vectors[:len(sliced)])


def _write_block(path, cases, lib):
    ids = list(lib)
    flags = {i: {"refusal": False, "prerequisite": j == 1} for j, i in enumerate(ids)}
    pools = {m: ids for m in CORE}
    pools["prerequisite"] = [ids[0], *ids[2:], ids[1]]
    traces = [{"id": c["id"], "source_dialogue_id": c["source_dialogue_id"], "top20_by_method": pools,
               "routes": {"semantic": ids}, "checks": flags, "source_ids": lib} for c in cases]
    replies = [{"id": c["id"], "method": m} for c in cases for m in CORE]
    freeze_jsonl(path / "traces.jsonl", traces)
    freeze_jsonl(path / "replies.jsonl", replies)
    freeze_json(path / "complete.json", {"queries": 16, "logical_replies": 96, "methods": list(CORE),
        "files": {f: file_hash(path / f) for f in ("traces.jsonl", "replies.jsonl")}})


def test_only_complete_prefix_enters_scores_and_uses_a_common_pool(tmp_path):
    cases = [query(f"valid{i}", t) for i in range(24) for t in (1, 4)]
    lib = {f"ex{i}": f"train{i}" for i in range(20)}
    _write_block(tmp_path / "blocks/000", cases[:16], lib)
    _write_block(tmp_path / "partial/001", cases[16:32], lib)
    traces, replies = budget_run.block_inputs(tmp_path, cases, lib)
    assert [r["id"] for r in traces] == [r["id"] for r in cases[:16]]
    assert len(replies) == 96
    with pytest.raises(ValueError, match="Blocked case"):
        budget_run.block_inputs(tmp_path, cases, {**lib, "ex0": "near"})
    _write_block(tmp_path / "blocks/002", cases[32:], lib)
    with pytest.raises(ValueError, match="frozen prefix"):
        budget_run.block_inputs(tmp_path, cases, lib)


def test_trimmed_pool_and_order_are_both_bound_into_generation_identity():
    fixture = build_fixtures("dev")[0]
    example = {r["id"]: r for r in fixture["examples"]}
    case = dict(fixture["cases"][0], reference="SECRET-VALID-REFERENCE")
    ids = list(example)
    baseline = {"id": case["id"], "source_dialogue_id": case["source_dialogue_id"],
                "top20_by_method": {m: ids for m in CORE}}
    smaller = {**baseline, "top20_by_method": {m: [ids[1], ids[0], *ids[2:]] for m in CORE}}
    engine = Downstream(invalid=True)
    rows = generate_chunk([case], [baseline], example, engine, engine.tokenizer, options(), CORE, "archived")
    new_rows = generate_chunk([case], [smaller], example, engine, engine.tokenizer, options(), CORE, "trimmed")
    assert set(rows[0]["top3"]) == set(new_rows[0]["top3"])
    assert rows[0]["rank_request"] != new_rows[0]["rank_request"]
    assert rows[0]["request_key"] != new_rows[0]["request_key"]
    assert all(r["messages_sha256"] == digest(engine.requests[r["request_key"]]) for r in new_rows)
    assert "SECRET-VALID-REFERENCE" not in json.dumps(engine.requests)
