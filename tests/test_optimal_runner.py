import json

import numpy as np
import pytest

from acr.io import digest
from acr.optimal import __main__ as cli
from acr.optimal.diagnostics import build_fixtures
from acr.optimal.runner import CORE, NAMESPACE, generate_chunk, options, raw_rankings


class Tokenizer:
    def encode(self, text, **kwargs):
        return text.split()

    def decode(self, ids, **kwargs):
        return " ".join(ids)


class Downstream:
    tokenizer = Tokenizer()

    def __init__(self, invalid=False):
        self.invalid = invalid
        self.requests = {}

    def infer(self, phase, inputs, *, max_tokens, cache_namespace):
        out = {}
        for label, messages in inputs.items():
            key = digest([cache_namespace, messages, max_tokens])
            self.requests[key] = messages
            rank = json.dumps({"ranking": list("HGFEDCBA")}) if not self.invalid else "invalid"
            out[label] = {"status": "ok", "raw": "An example response" if cache_namespace == NAMESPACE else rank,
                          "cache_key": key, "truncated": False, "output_tokens": 3}
        return out


def test_downstream_grid_blind_repair_fallback_and_neutral_generation(tmp_path):
    design = build_fixtures("dev")[0]
    case, examples = design["cases"][0], design["examples"]
    ids = [row["id"] for row in examples]
    pools = {method: list(ids) for method in CORE}
    pools["prerequisite"] = list(reversed(ids))
    traces = [{"id": case["id"], "source_dialogue_id": case["source_dialogue_id"],
               "top20_by_method": pools, "query_projections": {"text": "SECRET-PROJECTION"}}]
    engine = Downstream(invalid=True)
    _, replies = cli.run_cells(tmp_path, [case], examples, traces, engine, CORE)
    assert len(replies) == len(CORE) == cli.verified_outputs(tmp_path)["logical_replies"]
    assert all(row["rank_fallback"] and row["rank_repair"] for row in replies)
    assert all(row["top3"] == pools[row["method"]][:3] for row in replies)
    assert len({row["request_key"] for row in replies}) == 2
    assert "SECRET-PROJECTION" not in json.dumps(engine.requests)
    # References have no path into either prompt; ordered case substitutions do.
    altered = dict(case, reference="SECRET-REFERENCE")
    out = generate_chunk([altered], traces, {ex["id"]: ex for ex in examples}, engine,
                         engine.tokenizer, options(), CORE, "replay")
    assert out == replies
    assert "SECRET-REFERENCE" not in json.dumps(engine.requests)
    (tmp_path / "replies.jsonl").write_text("{}")
    with pytest.raises(ValueError, match="changed"):
        cli.verified_outputs(tmp_path)


def test_reordered_members_are_blinded_and_resolved_to_real_ids():
    design = build_fixtures("dev")[0]
    cases = [dict(design["cases"][0], source="ESConv")]
    ids = [r["id"] for r in design["examples"]]
    trace = {"id": cases[0]["id"], "source_dialogue_id": cases[0]["source_dialogue_id"],
             "top20_by_method": {"semantic": ids}}
    engine = Downstream()
    row, = generate_chunk(cases, [trace], {x["id"]: x for x in design["examples"]},
                          engine, engine.tokenizer, options(), ["semantic"], "test")
    assert row["top3"] == [row["slots"][s] for s in "HGF"]
    assert not row["rank_fallback"]
    cases[0]["excluded_candidate_source_ids"] = [design["examples"][-1]["source_dialogue_id"]]
    with pytest.raises(ValueError, match="Ineligible"):
        generate_chunk(cases, [trace], {x["id"]: x for x in design["examples"]},
                       engine, engine.tokenizer, options(), ["semantic"], "test")


def test_raw_query_excludes_near_duplicates_before_cutoff_and_ties():
    class Encoder:
        def encode(self, texts, query):
            return np.ones((len(texts), 1)), []
    cases = [{"id": "target", "source_dialogue_id": "blocked", "excluded_candidate_source_ids": ["near"],
              "turns": [{"id": 0, "speaker": "user", "text": "hello"}]}]
    ex = [{"id": f"case{i:02}", "source_dialogue_id": src} for i, src in enumerate(
        ["blocked", "near"] + ["train"] * 20)]
    pool = raw_rankings(cases, ex, np.ones((len(ex), 1)), Encoder())["target"]["top20"]
    assert [r["id"] for r in pool] == [r["id"] for r in ex[2:]]


def test_within_eight_demotion_changes_prompt_but_preserves_original_baseline():
    from acr.support_fit.data import presentation
    from acr.optimal.runner import SEED

    design = build_fixtures("dev")[0]
    cases = [dict(design["cases"][0], source="ESConv")]
    ids = [r["id"] for r in design["examples"]]
    demoted = [*ids[:1], *ids[2:7], ids[1], *ids[7:]]
    trace = {"id": cases[0]["id"], "source_dialogue_id": cases[0]["source_dialogue_id"],
             "top20_by_method": {"semantic": ids, "prerequisite": demoted}}
    engine = Downstream()
    base, checked = generate_chunk(cases, [trace], {r["id"]: r for r in design["examples"]},
                                   engine, engine.tokenizer, options(), ["semantic", "prerequisite"], "test")
    assert base["slots"] == {r["slot"]: r["candidate_id"] for r in presentation(
        SEED, cases[0]["id"], [{"id": i} for i in ids[:8]])}
    assert checked["slots"] == {slot: demoted[ids.index(i)] for slot, i in base["slots"].items()}
    assert base["rank_request"] != checked["rank_request"]


def test_counterfactual_siblings_share_the_same_position_permutation():
    design = next(x for x in build_fixtures("formal") if x["kind"] == "condition")
    cases, ex = design["cases"], design["examples"]
    ids = [r["id"] for r in ex]
    traces = [{"id": c["id"], "source_dialogue_id": c["source_dialogue_id"],
               "top20_by_method": {"semantic": ids}} for c in cases]
    engine = Downstream()
    rows = generate_chunk(cases, traces, {e["id"]: e for e in ex}, engine,
                          engine.tokenizer, options(), ["semantic"], "siblings")
    assert len({digest(row["slots"]) for row in rows}) == 1


def test_test_lock_rejects_code_changed_since_validation(tmp_path, monkeypatch):
    from acr.io import freeze_json

    freeze_json(tmp_path / "implementation.json", {"protocol": "validated"})
    monkeypatch.setattr(cli, "code_identity", lambda: {"protocol": "different"})
    with pytest.raises(ValueError, match="validated experiment"):
        cli.test_lock(tmp_path)


def test_interrupted_attempt_settles_only_persisted_unique_requests(tmp_path):
    from acr.io import freeze_json, read_json
    from acr.optimal.runner import Transport

    transport = Transport.__new__(Transport)
    transport.run = tmp_path
    request = {"messages": ["cached after first batch"]}
    key = digest(request)
    freeze_json(tmp_path / "inference/cache" / key[:2] / (key + ".json"), {
        "cache_key": key, "request": request, "batch_key": "first", "batch_wall_s": 3,
        "input_tokens": 4, "output_tokens": 8})
    attempt = tmp_path / "cost/requests/scope/attempt"
    freeze_json(attempt / "allocation.json", {"missing": [key, "never_executed"]})
    marker = tmp_path / "cost/pending/identity.json"
    freeze_json(marker, {"attempt": str(attempt.relative_to(tmp_path))})
    transport._settle(marker)
    assert not marker.exists()
    assert read_json(attempt / "finished.json") == {
        "persisted_keys": [key], "input_tokens": 4, "output_tokens": 8, "batch_seconds": 3}


def test_forecast_separates_logical_upper_bound_from_cache_adjusted_work():
    costs = [{"phase": "downstream/00000/generate", "executed": 2, "logical": 12, "batch_seconds": 1.}]
    row = cli.forecast(costs, 64, 128)["stages"]["generation"]
    assert row["projected_new_at_observed_cache_rate"] < row["projected_logical"]
    assert row["estimated_gpu_hours_at_observed_cache_rate"] < row["cold_gpu_hours_at_observed_rate"]


def test_calibration_forecast_recovers_work_across_processes(tmp_path):
    from acr.io import freeze_json

    unit = tmp_path / "cost/requests/calibration/core/project/document/generic/unit"
    for n, keys, seconds in [(1, ["first"], 2.), (2, ["remaining"], 1.), (3, [], 0.)]:
        freeze_json(unit / str(n) / "allocation.json", {"phase": "project/document/generic", "logical": 4})
        freeze_json(unit / str(n) / "finished.json", {"persisted_keys": keys, "batch_seconds": seconds})
    assert cli.measured_phases(tmp_path, "calibration/core") == [
        {"phase": "project/document/generic", "logical": 4, "executed": 2, "batch_seconds": 3.}]


def test_stop_between_first_journal_and_allocation_is_recoverable(tmp_path):
    from acr.io import freeze_json
    from acr.optimal.runner import Transport

    transport = Transport.__new__(Transport)
    transport.run = tmp_path
    attempt = "cost/requests/calibration/core/project/document/generic/unit/1"
    marker = tmp_path / "cost/pending/started.json"
    freeze_json(marker, {"attempt": attempt, "allocation": {
        "phase": "project/document/generic", "logical": 4, "missing": ["not-executed"]}})
    transport._settle(marker)
    assert cli.measured_phases(tmp_path, "calibration/core") == [
        {"phase": "project/document/generic", "logical": 4, "executed": 0, "batch_seconds": 0.}]
