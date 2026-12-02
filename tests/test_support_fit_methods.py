import json

import pytest

from acr.support_fit.methods import SLOTS, analysis_prompt, merge_analysis, parse_analysis, parse_rank, rank_prompt


TURNS = [
    {"id": "u1", "speaker": "user", "text": "I've decided to stay. I only have ten minutes."},
    {"id": "s2", "speaker": "supporter", "text": "Could you call your manager?"},
    {"id": "u3", "speaker": "user", "text": "I tried calling. I don't want to call again. Please help me draft an email."},
]
DISPLAY = "User: My manager asked for an update.\nExample supportive reply: You could send a two-line update."
CANDIDATES = [
    {"id": slot, "display": f"{DISPLAY} [{slot}]", "bge_score": 0.7, "source_dialogue_id": f"private-{slot}"}
    for slot in "ECGAFDBH"
]


def test_method_inputs_keep_raw_text_and_stage_analyses_independent():
    direct = rank_prompt("D", TURNS, CANDIDATES)
    psychology = rank_prompt("P", TURNS, CANDIDATES)
    generic = rank_prompt("G", TURNS, CANDIDATES, query_analysis=None, candidate_analyses=dict.fromkeys(SLOTS))
    staged = rank_prompt("M", TURNS, CANDIDATES, query_analysis=None, candidate_analyses=dict.fromkeys(SLOTS))
    raw = json.loads(direct[1]["content"])
    assert raw == json.loads(psychology[1]["content"])
    assert raw["visible_conversation"] == TURNS
    assert raw["candidates"] == [{"id": item["id"], "display": item["display"]} for item in CANDIDATES]
    assert json.loads(generic[1]["content"]) == json.loads(staged[1]["content"]) == {
        **raw, "query_analysis": None, "candidate_analyses": dict.fromkeys(SLOTS),
    }
    assert "preserve the user's ability to choose" in psychology[0]["content"]
    assert "preserve the user's ability to choose" in staged[0]["content"]
    assert "preserve the user's ability to choose" not in generic[0]["content"]
    for method in ("G", "M"):
        a = analysis_prompt(method, "A", TURNS)
        b = analysis_prompt(method, "B", DISPLAY)
        assert json.loads(a[1]["content"]) == {"visible_conversation": [
            {"id": "u1", "speaker": "user", "spans": {
                "u1.1": "I've decided to stay.", "u1.2": "I only have ten minutes.",
            }},
            TURNS[1],
            {"id": "u3", "speaker": "user", "spans": {
                "u3.1": "I tried calling.", "u3.2": "I don't want to call again.",
                "u3.3": "Please help me draft an email.",
            }},
        ]}
        assert json.loads(b[1]["content"]) == {
            "case_context": {"c1": "User: My manager asked for an update."},
            "final_supportive_reply": {"r1": "You could send a two-line update."},
        }
    with pytest.raises(ValueError, match="Single-call"):
        rank_prompt("D", TURNS, CANDIDATES, candidate_analyses=dict.fromkeys(SLOTS))


def test_psychology_query_analysis_checks_turn_scope_and_unknown():
    value = {
        "needs": [["draft email", "u3.3"]],
        "choices": [["reject", "call again", "u3.2"]],
        "constraints": [["time", "ten minutes", "u1.2"],
                        ["tried", "calling", "u3.1"]],
        "decision": ["settled", "u1.1"],
    }
    result = parse_analysis("M", "A", json.dumps(value), TURNS)
    assert result["error"] is None
    assert result["value"]["choices"][0]["evidence"] == {"turn_id": "u3", "quote": "I don't want to call again."}
    assert result["value"]["decision"]["status"] == "settled"
    invalid = {**value, "needs": [["call manager", "s2.1"]]}
    assert "existing visible evidence span ID" in parse_analysis("M", "A", json.dumps(invalid), TURNS)["error"]
    invalid = {**value, "decision": ["open", "u1.10"]}
    assert "decision" not in parse_analysis("M", "A", json.dumps(invalid), TURNS)["value"]
    unknown = {"needs": [], "choices": [], "constraints": [], "decision": None}
    assert parse_analysis("M", "A", json.dumps(unknown), TURNS)["value"]["decision"] == {
        "status": "unknown", "evidence": None,
    }


def test_candidate_behavior_checks_reply_evidence_and_premise():
    data = {
        "moves": [["suggests an easy step", "r1"]],
        "advice": [["send a two-line update", "c1", "r1"]],
        "push": False,
    }
    result = parse_analysis("M", "B", json.dumps(data), DISPLAY)
    assert result["error"] is None
    assert result["value"]["advice"][0]["premise_quote"] == "User: My manager asked for an update."
    wrong_role = {**data, "moves": [["asks for an update", "c1"]]}
    assert "moves" not in parse_analysis("M", "B", json.dumps(wrong_role), DISPLAY)["value"]
    wrong_premise = {**data, "advice": [["send a two-line update", "u3.1", "r1"]]}
    assert "advice" not in parse_analysis("M", "B", json.dumps(wrong_premise), DISPLAY)["value"]


def test_generic_analysis_reports_evidence_with_its_own_schema():
    a = {
        "focus": [["email", "u3.3"]],
        "context": [], "requirements": [], "trajectory": None,
    }
    b = {
        "moves": [["concrete suggestion", "r1"]],
        "details": [], "emphasis": None,
    }
    assert parse_analysis("G", "A", json.dumps(a), TURNS)["value"]["focus"][0]["evidence"]["turn_id"] == "u3"
    assert parse_analysis("G", "B", json.dumps(b), DISPLAY)["value"]["moves"][0]["quote"] in DISPLAY
    assert parse_analysis("M", "A", json.dumps(a), TURNS)["value"] is None
    assert set(parse_analysis("M", "B", json.dumps(b), DISPLAY)["value"]) == {"moves"}


def test_rank_requires_complete_unique_slots_and_concrete_format_repair():
    order = list("HGFEDCBA")
    reasons = [f"Reason for {slot}" for slot in order]
    valid = {"ranking": order, "reasons": reasons}
    result = parse_rank(f"```json\n{json.dumps(valid)}\n```", SLOTS)
    assert result == {"ranking": order, "reasons": dict(zip(order, reasons)), "error": None, "fenced": True}
    bad_rankings = [order[:-1], order[:-1] + ["H"], order[:-1] + ["X"], order[:-1] + [["A"]]]
    for ranking in bad_rankings:
        raw = json.dumps({**valid, "ranking": ranking})
        failure = parse_rank(raw, SLOTS)
        assert failure["ranking"] is None
        prompt = rank_prompt("D", TURNS, CANDIDATES, repair={"raw": raw, "error": failure["error"]})
        inputs = json.loads(prompt[1]["content"])
        assert inputs["previous_output"] == raw
        assert inputs["validation_error"] == failure["error"]
    assert parse_rank(json.dumps({**valid, "reasons": reasons[:-1]}), SLOTS)["ranking"] is None
    assert parse_rank(json.dumps(valid) + " trailing prose", SLOTS)["ranking"] is None


def test_targeted_analysis_repair_keeps_original_valid_fields():
    raw = '{"needs":[["email","u3.3"]],"choices":[],"constraints":[["time","ten minutes","u1.20"]],"decision":null}'
    initial = parse_analysis("M", "A", raw, TURNS)
    assert set(initial["field_errors"]) == {"constraints"}
    assert set(initial["value"]) == {"needs", "choices", "decision"}
    prompt = analysis_prompt(
        "M", "A", TURNS,
        repair={"raw": raw, "error": initial["error"], "field_errors": initial["field_errors"]},
    )
    assert json.loads(prompt[1]["content"])["repair_fields"] == ["constraints"]
    revised = '{"needs":[["stay","u1.1"]],"constraints":[["time","ten minutes","u1.2"]]}'
    merged = merge_analysis(initial, parse_analysis("M", "A", revised, TURNS))
    assert merged["field_errors"] == {}
    assert merged["error"] is None
    assert merged["value"]["needs"] == initial["value"]["needs"]
    assert merged["value"]["constraints"][0]["evidence"]["quote"] == "I only have ten minutes."
    failed = merge_analysis(initial, parse_analysis("M", "A", "truncated", TURNS))
    assert set(failed["field_errors"]) == {"constraints"}
    assert failed["value"] == initial["value"]


def test_observed_query_shapes_still_require_exact_evidence():
    raw = {
        "needs": [{"description": "edit email", "span_id": "u3.3"}, {"u1.2": "work quickly"}],
        "choices": [],
        "constraints": [{"kind": "time", "description": "ten minutes", "span_id": "u1.2"}],
        "decision": [{"status": "settled", "span_id": "u1.1"}],
    }
    parsed = parse_analysis("M", "A", json.dumps(raw), TURNS)
    assert parsed["error"] is None
    assert [item["evidence"]["turn_id"] for item in parsed["value"]["needs"]] == ["u3", "u1"]
    assert parsed["value"]["decision"]["evidence"]["quote"] == "I've decided to stay."
    for finding in (["urgently call"], [{"description": "call"}], [{"s2.1": "call manager"}]):
        invalid = {**raw, "needs": finding}
        parsed = parse_analysis("M", "A", json.dumps(invalid), TURNS)
        assert "needs" in parsed["field_errors"]
        assert "needs" not in parsed["value"]


@pytest.mark.parametrize(("method", "field", "other", "other_value"), [
    ("G", "details", "emphasis", None),
    ("M", "advice", "push", False),
])
def test_two_column_candidate_detail_requires_reply_evidence(method, field, other, other_value):
    data = {"moves": [], field: [["write short update", "r1"]], other: other_value}
    result = parse_analysis(method, "B", json.dumps(data), DISPLAY)
    assert result["error"] is None
    assert result["value"][field] == [{
        "description": "write short update", "premise_quote": None,
        "quote": "You could send a two-line update.",
    }]
    invalid = {**data, field: [["write short update", "c1"]]}
    assert field in parse_analysis(method, "B", json.dumps(invalid), DISPLAY)["field_errors"]
