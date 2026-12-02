import json

import pytest

from acr.io import digest
from acr.support_fit.methods import SLOTS, rank_prompt
from acr.support_fit.profile_prompts import (
    AG_EMOTIONS, EXTRACTION_STAGES, PROFILE_TOKENS, SPIN_STATE_VARIABLES,
    extraction_prompt, parse_extraction, profile_rank_prompt, render_representation, simulated_extraction,
)


TURNS = [
    {"id": "t0", "speaker": "user", "text": "I try to plan for changes."},
    {"id": "t1", "speaker": "supporter", "text": "Did anything change?"},
    {"id": "t2", "speaker": "user", "text": "I heard my job could be cut.", "emotion_type": "DATASET LABEL"},
    {"id": "t3", "speaker": "user", "text": "I am scared I cannot handle it.", "survey": "DATASET SURVEY"},
]
BLOCK = ["t2", "t3"]
PAL = "The user tries to plan for changes and usually asks questions when uncertain."
CANDIDATES = [{"id": slot, "display": f"Raw anonymous example {slot}."} for slot in reversed(SLOTS)]


class CharacterTokenizer:
    def encode(self, value, *, add_special_tokens):
        assert add_special_tokens is False
        return list(value)


def context_prompt(stage, **kwargs):
    return extraction_prompt(stage, turns=TURNS, current_user_block_turn_ids=BLOCK, **kwargs)


def user_payload(messages):
    return json.loads(messages[1]["content"])


def finding(value, *, turn="t3", quote="scared I cannot handle it"):
    return {"value": value, "evidence": {"turn_id": turn, "quote": quote}}


@pytest.mark.parametrize("missing", [None, "", "  ", {}])
def test_missing_representation_preserves_p_messages_even_for_repair(missing):
    repair = {"raw": '{"ranking":["A"]}', "error": "Ranking must contain every anonymous slot exactly once."}
    for context in (None, repair):
        original = rank_prompt("P", TURNS, CANDIDATES, repair=context)
        adapted = profile_rank_prompt(TURNS, CANDIDATES, user_information=missing, repair=context)
        assert json.dumps(adapted).encode() == json.dumps(original).encode()


def test_present_representation_only_appends_one_field_to_p_and_repair():
    value = {"emotion": "fear", "state": "recently heard of possible job loss"}
    repair = {"raw": "invalid", "error": "Expected complete JSON"}
    for context in (None, repair):
        original = rank_prompt("P", TURNS, CANDIDATES, repair=context)
        adapted = profile_rank_prompt(TURNS, CANDIDATES, user_information=value, repair=context)
        assert adapted[0] == original[0]
        assert adapted[1]["content"].startswith(original[1]["content"][:-1] + ', "user_information": ')
        payload = user_payload(adapted)
        assert payload.pop("user_information") == value
        assert payload == user_payload(original)
        assert [item["id"] for item in payload["candidates"]] == list(reversed(SLOTS))


def test_spin_core_has_only_pre_block_profile_and_content_bound_identity():
    first = extraction_prompt("spin_core", pal_text=PAL)
    assert user_payload(first) == {"historical_profile": PAL}
    assert digest(first) == digest(extraction_prompt("spin_core", pal_text=PAL))
    assert digest(first) != digest(extraction_prompt("spin_core", pal_text=PAL + " A later preference was disclosed."))
    for forbidden in ({"turns": TURNS}, {"current_user_block_turn_ids": BLOCK}, {"core": {}}):
        with pytest.raises(ValueError, match="only"):
            extraction_prompt("spin_core", pal_text=PAL, **forbidden)
    with pytest.raises(ValueError, match="nonempty"):
        extraction_prompt("spin_core", pal_text=" ")


def test_context_only_uses_complete_visible_user_suffix():
    for stage in ("spin_state", "care", "ag"):
        messages = context_prompt(stage)
        payload = user_payload(messages)
        assert [item["id"] for item in payload["history_before_current_user_block"]] == ["t0", "t1"]
        assert [item["id"] for item in payload["current_user_block"]] == BLOCK
        assert "DATASET" not in messages[-1]["content"]
        assert (payload.get("personality_core") == {}) == (stage == "spin_state")
        for future in ("Future one", "A different future"):
            full = TURNS + [{"id": "t4", "speaker": "supporter", "text": future}]
            assert extraction_prompt(stage, turns=full[:4], current_user_block_turn_ids=BLOCK) == messages
            with pytest.raises(ValueError, match="suffix"):
                extraction_prompt(stage, turns=full, current_user_block_turn_ids=BLOCK)
        with pytest.raises(ValueError, match="suffix"):
            extraction_prompt(stage, turns=TURNS, current_user_block_turn_ids=["t3"])


def test_spin_keeps_supported_core_without_midpoint_defaults_and_hides_raw_profile():
    messages = extraction_prompt("spin_core", pal_text=PAL)
    raw = json.loads(simulated_extraction("spin_core", messages))
    raw["trait_dimensions"]["self_protection_tendency"] = {"value": True, "evidence": "asks questions"}
    raw["trait_dimensions"]["fairness_sensitivity"] = {"value": 0.5, "evidence": "not in the supplied profile"}
    parsed = parse_extraction("spin_core", json.dumps(raw), messages=messages)
    assert parsed["status"] == "partial"
    assert parsed["value"]["trait_dimensions"] == {"uncertainty_aversion": 0.7}
    assert parsed["value"]["disposition_rules"][0]["trigger"] == "uncertainty"
    assert "trait_dimensions.self_protection_tendency" in parsed["field_errors"]
    assert "trait_dimensions.fairness_sensitivity" in parsed["field_errors"]

    state_messages = context_prompt("spin_state", core=parsed["value"])
    payload = user_payload(state_messages)
    assert payload["personality_core"] == parsed["value"]
    assert PAL not in state_messages[-1]["content"]
    state_raw = simulated_extraction("spin_state", state_messages)
    state = parse_extraction("spin_state", state_raw, messages=state_messages)
    assert state["value"]["activated_dispositions"][0]["rule_trigger"] == "uncertainty"
    assert state["value"]["state_variables"] == {"conflict": 0.6}
    assert not any(key in state["value"] for key in ("personality_core", "disposition_rules"))

    only_context = context_prompt("spin_state")
    rejected = parse_extraction("spin_state", state_raw, messages=only_context)
    assert "activated_dispositions" not in rejected["value"]
    assert "activated_dispositions[0]" in rejected["field_errors"]
    assert rejected["value"]["state_variables"] == {"conflict": 0.6}


def test_care_validation_distinguishes_empty_format_and_partial():
    messages = context_prompt("care")
    cases = [
        ('{"emotion":null,"state":null}', "empty"),
        ("", "empty"),
        ("not json", "format_error"),
        ('{"emotion":null}', "format_error"),
        ('{"emotion":null,"emotion":1,"state":null}', "format_error"),
    ]
    for raw, status in cases:
        parsed = parse_extraction("care", raw, messages=messages)
        assert (parsed["raw"], parsed["status"], parsed["value"]) == (raw, status, None)

    raw = json.dumps({
        "emotion": finding("fear"),
        "state": finding("question from supporter", turn="t1", quote="Did anything change?"),
        "traits": "unallowed field",
    })
    parsed = parse_extraction("care", " ```json\n" + raw + "\n``` ", messages=messages)
    assert parsed["status"] == "partial"
    assert parsed["fenced"]
    assert parsed["value"] == {"emotion": "fear"}
    assert set(parsed["field_errors"]) == {"state", "traits"}
    assert parsed["evidence"] == {"emotion": finding("fear")["evidence"]}
    rendered = render_representation(parsed["value"], CharacterTokenizer())
    assert rendered["user_information"] == {"emotion": "fear"}


def test_evidence_cannot_reverse_a_finding_by_quoting_part_of_a_word():
    turns = [{"id": "t3", "speaker": "user", "text": "I am unhappy. I can’t go."}]
    messages = extraction_prompt("care", turns=turns, current_user_block_turn_ids=["t3"])
    raw = {"emotion": finding("happy", quote="happy"), "state": finding("can go", quote="can")}
    parsed = parse_extraction("care", json.dumps(raw), messages=messages)
    assert parsed["value"] is None
    assert set(parsed["field_errors"]) == {"emotion", "state"}

    turns[0]["text"] += " Sometimes I feel ‘happy’ too."
    messages = extraction_prompt("care", turns=turns, current_user_block_turn_ids=["t3"])
    raw["state"] = finding("staying home", quote="can’t go")
    parsed = parse_extraction("care", json.dumps(raw), messages=messages)
    assert not parsed["field_errors"]  # A complete occurrence later in the text also counts.

    core = extraction_prompt("spin_core", pal_text="Usually unable to go.")
    raw = {"trait_dimensions": {}, "disposition_rules": [], "default_decision_style": None,
           "natural_language_summary": {"value": "Usually able to go", "evidence": "able to go"}}
    parsed = parse_extraction("spin_core", json.dumps(raw), messages=core)
    assert "natural_language_summary" in parsed["field_errors"]


def test_spin_quoted_scores_and_explicit_empty_wrappers():
    messages = context_prompt("spin_state")
    raw = json.loads(simulated_extraction("spin_state", messages))
    # Observed JSON shapes include an explicit empty finding and a numeric string.
    raw["state_variables"]["arousal"] = {"value": None, "evidence": None}
    raw["state_variables"]["conflict"] = finding("0.75")
    raw["state_variables"]["social_concern"] = finding("1.00")
    raw["state_variables"]["self_protection_drive"] = finding("1.00000000000000001")
    raw["state_variables"]["perceived_exploitation_risk"] = finding("0.7 percent")
    raw["state_variables"]["trust_in_other"] = {"value": "0.5", "evidence": None}
    parsed = parse_extraction("spin_state", json.dumps(raw), messages=messages)
    assert parsed["value"]["state_variables"] == {"conflict": 0.75, "social_concern": 1.0}
    assert "state_variables.arousal" in parsed["unknown_fields"]
    assert set(parsed["field_errors"]) == {
        "state_variables.self_protection_drive", "state_variables.perceived_exploitation_risk",
        "state_variables.trust_in_other",
    }
    incomplete = parse_extraction("spin_state", json.dumps(raw)[:-1], messages=messages)
    assert incomplete["status"] == "format_error" and incomplete["value"] is None


def test_ag_preserves_figure_eight_labels_and_chain_dependencies():
    messages = context_prompt("ag")
    assert AG_EMOTIONS == ("anger", "sadness", "disgust", "depression", "neutral", "joy", "fear")
    raw = json.loads(simulated_extraction("ag", messages))
    parsed = parse_extraction("ag", json.dumps(raw), messages=messages)
    assert parsed["status"] == "ok"
    assert list(parsed["value"]) == [
        "event_understanding", "negative_appraisal", "perceived_coping_ability", "inferred_emotion",
    ]
    assert parsed["value"]["perceived_coping_ability"]["assessment"] == "unable"

    raw["perceived_coping_ability"] = None
    partial = parse_extraction("ag", json.dumps(raw), messages=messages)
    assert partial["status"] == "partial"
    assert set(partial["value"]) == {"event_understanding", "negative_appraisal"}
    assert "inferred_emotion" in partial["field_errors"]

    raw["inferred_emotion"]["value"] = "anxiety"
    invalid_label = parse_extraction("ag", json.dumps(raw), messages=messages)
    assert "expected one of" in invalid_label["field_errors"]["inferred_emotion"]


def test_rendering_budgets_actual_json_keeps_structure_and_uses_no_placeholder():
    tokenizer = CharacterTokenizer()
    assert render_representation(None, tokenizer)["actual_tokens"] == 0
    assert render_representation("", tokenizer)["user_information"] is None
    pal = ("I asked for earlier help. " * 30) + "later part"
    long_state = {
        "event_understanding": "unexpected change " * 70,
        "negative_appraisal": 'the user said "worried"\n' * 80,
        "perceived_coping_ability": {"assessment": "unable", "interpretation": "limited options " * 60},
        "inferred_emotion": "fear",
    }
    for value in (pal, long_state):
        bounded = render_representation(value, tokenizer, budget=260)
        result = bounded["user_information"]
        assert bounded["actual_tokens"] == len(json.dumps(result, ensure_ascii=False)) <= 260
        assert bounded["original_tokens"] == bounded["actual_tokens"] + bounded["truncated_tokens"]
        assert bounded["truncated_tokens"] > 0
        assert render_representation(value, tokenizer, budget=260) == bounded
    assert list(result) == list(long_state)
    assert result["perceived_coping_ability"]["assessment"] == "unable"
    assert result["inferred_emotion"] == "fear"
    assert result["event_understanding"] in long_state["event_understanding"]
    assert render_representation(pal, tokenizer, budget=1)["user_information"] is None
    assert PROFILE_TOKENS == 160


def test_stages_have_fixed_versions_budgets_and_no_parse_retry():
    assert {name: stage.max_tokens for name, stage in EXTRACTION_STAGES.items()} == {
        "spin_core": 640, "spin_state": 1280, "care": 224, "ag": 768,
    }
    assert len({stage.version for stage in EXTRACTION_STAGES.values()}) == 4
    assert all(stage.retries == 0 for stage in EXTRACTION_STAGES.values())
    assert SPIN_STATE_VARIABLES == (
        "arousal", "conflict", "social_concern", "trust_in_other",
        "perceived_exploitation_risk", "self_protection_drive",
    )
