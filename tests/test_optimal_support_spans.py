import json

import pytest

from acr.optimal.projections import MissingEvidence, parse_projection


def _parse_turn(source, concern, *after):
    turn = {"id": 1, "speaker": "user", "text": source}
    raw = json.dumps({"text": "A concern", "request": [], "concern": [{"turn_id": "1", "quote": concern}],
                      "refusal": [], "condition": []})
    return parse_projection(raw, "query", "support", {"turns": [turn, *after]})


def test_latest_user_request_sentence_keeps_type_context_and_extraction_provenance():
    source = "I'm waiting for my biopsy results. Please hear me out while I wait. I just want to talk about how this feels."
    result = _parse_turn(source, "I just want to talk about how this feels.")
    recovered, = result["request"]
    assert recovered["quote"] == "Please hear me out while I wait."
    assert source[recovered["start"]:recovered["end"]] == recovered["quote"]
    assert recovered["turn_id_source"] == "direct_request_in_current_turn"
    assert result["concern"] == result["model_evidence"]["concern"]
    assert result["model_evidence"]["request"] == []
    assert "hear me out" in result["text"] and "biopsy results" in result["text"]


@pytest.mark.parametrize("source", [
    "I'm nervous about tomorrow. Please hear me out. Actually, leave me alone.",
    "I'm nervous about tomorrow. Please hear me out. Please give me a list of steps.",
    "I'm repeating what he asked. Please hear me out.",
    'I have a note from him: "Please hear me out."',
    "My sister asked me this. Please hear me out.",
    "I'm nervous about tomorrow. Please give me advice. I just want to talk about missing school.",
    "I'm nervous about tomorrow. Please hear me out. I just want to talk about this instead.",
])
def test_retracted_quoted_or_ambiguous_request_is_not_silently_assigned(source):
    assert not _parse_turn(source, source.split(".")[0])["request"]


def test_recovery_is_limited_to_the_latest_user_message():
    source = "I'm nervous about tomorrow. Please hear me out."
    later = {"id": 2, "speaker": "user", "text": "Forget it. I want to be alone."}
    assert not _parse_turn(source, "nervous", later)["request"]


def _action_doc(source, model_quote):
    action = {"description": "offering encouragement", "role": "main", "kind": "emotional_support",
              "quote": model_quote, "prerequisite": ""}
    raw = json.dumps({"text": "", "actions": [action], "target": None})
    return parse_projection(raw, "document", "support", {"turns": [], "reply": source})


def test_unique_case_only_quote_recovers_original_case_and_offsets():
    source = "You finished the draft. Believe in your writing and be proud of taking that step."
    raw = "believe in your writing"
    observed, = _action_doc(source, raw)["actions"]
    i, j = observed["quote_span"]
    assert observed["model_quote"] == raw and observed["quote_match"] == "case_only"
    assert source[i:j] == observed["quote"] == "Believe in your writing"
    assert observed["source_sentence"] == "Believe in your writing and be proud of taking that step."


@pytest.mark.parametrize(("source", "raw"), [
    ("Believe in your writing. BELIEVE in your writing.", "believe in your writing"),
    ("Unbelievable progress", "BELIEVABLE"),
    ("Believe in your writings.", "believe in your writing"),
    ("Believe in YOUR own writing.", "believe in your writing"),
    ("GO go GO", "go go"),
])
def test_case_recovery_rejects_ambiguous_or_nonliteral_word_spans(source, raw):
    with pytest.raises(MissingEvidence):
        _action_doc(source, raw)
