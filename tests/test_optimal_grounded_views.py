import json

import pytest

from acr.optimal.projections import MissingEvidence, PROJECTION_PROMPT_VERSION, parse_projection, project, projection_prompt


def _turn(turn_id, text, speaker="user"):
    return {"id": turn_id, "speaker": speaker, "text": text}


def _citation(turn_id, quote):
    return {"turn_id": turn_id, "quote": quote}


def _query(text, *, request=(), concern=()):
    return dict(text=text, request=list(request), concern=list(concern), condition=[], refusal=[])


def test_the_same_generated_label_cannot_replace_different_grounded_requests():
    for request in ("I would love some words of encouragement", "Please just listen to me",
                    "请听我说完", "Could we practice the interview together?"):
        row = {"turns": [_turn("a", "My job interview is on Friday."), _turn("b", request)]}
        model_text = "Wants someone to listen"
        obj = _query(model_text, request=[_citation("b", request)], concern=[_citation("a", "job interview")])
        projection = parse_projection(json.dumps(obj), "query", "support", row)
        assert projection["text"] == request + " job interview"
        assert projection["model_text"] == model_text
        assert projection["representation_source"] == "verified_user_quotes"


@pytest.mark.parametrize("greeting", ["Hello", "Hi !", "Hey there."])
def test_salutations_cannot_be_used_as_a_request_or_a_concern(greeting):
    row = {"turns": [_turn("u", greeting)]}
    for field in ("request", "concern"):
        obj = _query("Wants someone to listen", **{field: [_citation("u", greeting)]})
        with pytest.raises(MissingEvidence):
            parse_projection(json.dumps(obj), "query", "support", row)
    empty = parse_projection(json.dumps(_query("")), "query", "support", row)
    assert empty["representation_source"] == "no_grounded_query" and not empty["text"]


def test_document_representation_uses_offered_act_and_resolved_topic():
    reply = "That was hard. You can ask for feedback."
    case = {"turns": [_turn("u", "My job interview went badly.")], "reply": reply}
    actions = [{"description": "a generic description", "kind": "recommended_action",
                "role": "main", "quote": "ask for feedback", "prerequisite": ""}]
    obj = {"text": "Helps the seeker prepare a call", "actions": actions, "target": _citation("u", "job interview")}
    doc = parse_projection(json.dumps(obj), "document", "support", case)
    assert doc["text"] == "You can ask for feedback. job interview"
    assert doc["actions"][0]["quote"] == actions[0]["quote"] and doc["target"] == obj["target"]
    with pytest.raises(MissingEvidence):
        parse_projection(json.dumps({**obj, "target": _citation("u", "school exam")}), "document", "support", case)


def test_generic_summary_accepts_paraphrase_but_requires_an_anchor_from_the_right_side():
    case = {"turns": [_turn("u", "My interview went badly.")], "reply": "You could request written feedback."}
    obj = {"text": "The reply suggests asking for written feedback.", "anchor": "written feedback"}
    doc = parse_projection(json.dumps(obj), "document", "generic", case)
    assert doc["text"] == obj["text"] and doc["representation_source"] == "grounded_summary"
    for summary, anchor in [("Brief English projection.", "written feedback"), ("Asks about the interview", "interview"),
                            ("Brief English projection.", "."), ("I would listen.", "I")]:
        with pytest.raises(MissingEvidence):
            parse_projection(json.dumps({"text": summary, "anchor": anchor}), "document", "generic", case)


class _Tokenizer:
    def encode(self, text, **kwargs):
        return text.split()

    def decode(self, ids, **kwargs):
        return " ".join(ids)


class _RepeatedResponse:
    tokenizer = _Tokenizer()

    def __init__(self, obj):
        self.obj = obj

    def infer(self, phase, inputs, **kwargs):
        return {key: {"raw": json.dumps(self.obj), "cache_key": phase} for key in inputs}


def test_failed_greeting_repair_closes_gate_and_document_fallback_is_identified():
    case = {"id": "x", "turns": [_turn("u", "Hello")], "reply": "Hello"}
    obj = _query("Wants someone to listen", concern=[_citation("u", "Hello")])
    projected = project([case], "query", "support", _RepeatedResponse(obj))["x"]
    assert not projected["request"] and not projected["concern"] and not projected["text"]
    assert projected["status"] == "missing_evidence" and len(projected["request_keys"]) == 2
    assert projected["representation_source"] == "empty_after_failure"
    broken = _RepeatedResponse({"text": "Brief English projection.", "anchor": "none"})
    doc = project([case], "document", "generic", broken)["x"]
    assert doc["text"] == "Hello" and doc["representation_source"] == "reply_after_failure"


def test_generic_social_summary_and_anchor_boundaries():
    row = {"turns": [_turn("u", "I say Hello to the local historian.")]}
    for text, anchor in [("I wandered off topic.", "I"), ("A classroom projection.", "."),
                         ("A story about science", "story")]:
        with pytest.raises(MissingEvidence):
            parse_projection(json.dumps({"text": text, "anchor": anchor}), "query", "generic", row)
    obj = {"text": "The user greets the other person with Hello.", "anchor": "Hello"}
    assert parse_projection(json.dumps(obj), "query", "generic", {"turns": [_turn("u", "Hello")]})["text"] == obj["text"]


def test_versioned_prompt_contains_no_semantic_example_values():
    case = {"turns": [], "reply": "conversation"}
    for side in ("query", "document"):
        for view in ("generic", "support"):
            prompt = projection_prompt(side, view, case)[0]["content"]
            assert PROJECTION_PROMPT_VERSION in prompt
            def leaves(layout):
                if isinstance(layout, dict):
                    for value in layout.values():
                        yield from leaves(value)
                elif isinstance(layout, list):
                    for value in layout:
                        yield from leaves(value)
                else:
                    yield layout
            assert all(value == "" for value in leaves(json.loads(prompt.splitlines()[-1])))


@pytest.mark.parametrize("raw", ["hear me out", ["hear me out"], {"quote": "hear me out"}])
def test_exact_unattributed_quote_can_be_resolved_only_to_one_user_span(raw):
    row = {"turns": [_turn("s", "hear me out", "supporter"), _turn("u", "Please hear me out")]}
    obj = {"text": "Wants to talk", "request": raw, "concern": []}
    result = parse_projection(json.dumps(obj), "query", "support", row)
    quote, = result["request"]
    assert quote == {"turn_id": "u", "quote": "hear me out", "turn_id_source": "unique_visible_user_span",
                     "start": 7, "end": 18}
    assert result["unreported_evidence_fields"] == ["refusal", "condition"]
    for duplicate in ([_turn("u", "hear me out twice, hear me out")],
                      [_turn("u", "hear me out"), _turn("v", "hear me out")],
                      [_turn("s", "hear me out", "supporter")]):
        with pytest.raises(MissingEvidence):
            parse_projection(json.dumps(obj), "query", "support", {"turns": duplicate})
    for bad in ({"turn_id": "wrong", "quote": "hear me out"}, "hear out", "ear"):
        with pytest.raises(MissingEvidence):
            parse_projection(json.dumps({**obj, "request": bad}), "query", "support", row)


def test_only_social_prefix_can_normalize_a_social_model_text_to_valid_empty():
    for greeting in ("Good afternoon!", "Hi, how are you?", "Hello my friend!"):
        row = {"turns": [_turn("u", greeting)]}
        result = parse_projection(json.dumps(_query(greeting)), "query", "support", row)
        assert result["empty_reason"] == "social_greeting_only" and result["text"] == ""
    for source in ("Hi, how are you coping with losing your job?", "Hello, my friend died.",
                   "How are you helping me?", "Hi! Can you help me plan this?", "Hello 😢"):
        with pytest.raises(MissingEvidence):
            parse_projection(json.dumps(_query("Hello!")), "query", "support", {"turns": [_turn("u", source)]})
    row = {"turns": [_turn("u1", "My dog is sick."), _turn("u2", "Hi, how are you?")]}
    with pytest.raises(MissingEvidence):
        parse_projection(json.dumps(_query("Hi")), "query", "support", row)


@pytest.mark.parametrize(("source", "fragment"), [
    ("Hello my friend!", "my friend"), ("Hi, how are you?", "how are you"),
    ("Hello 👋", "Hello"), ("Hello 👋🏽", "Hello"),
])
def test_fragment_of_a_purely_social_turn_cannot_activate_support(source, fragment):
    row = {"turns": [_turn("u", source)]}
    for field in ("concern", "request"):
        with pytest.raises(MissingEvidence):
            parse_projection(json.dumps(_query("Needs help", **{field: [_citation("u", fragment)]})),
                             "query", "support", row)
    assert parse_projection(json.dumps(_query(source)), "query", "support", row)["empty_reason"] == "social_greeting_only"
    distressed = {"turns": [_turn("u", "Hello 👋, my friend is in the hospital.")]}
    parsed = parse_projection(json.dumps(_query("Concern", concern=[_citation("u", "my friend is in the hospital")])),
                              "query", "support", distressed)
    assert "hospital" in parsed["text"]


class _ByteTokenizer:
    def encode(self, text, **kwargs):
        return list(text.encode("utf-8"))

    def decode(self, ids, **kwargs):
        return bytes(ids).decode("utf-8", errors="replace")


@pytest.mark.parametrize("tokenizer", [_Tokenizer(), _ByteTokenizer()])
@pytest.mark.parametrize("side", ["document", "query"])
def test_generic_budgeted_text_retains_distinct_multi_token_anchors(tokenizer, side):
    texts = []
    for anchor in ("rent arrears", "chronic insomnia"):
        source = "The speaker mentions " + anchor + "."
        case = {"id": "x", "turns": [_turn("u", source)], "reply": source}
        # Force the first window either to miss the anchor completely or to split a multibyte boundary.
        summary = ("共享 words " * 76) + "explains the consequences of " + anchor + " for daily life."
        engine = _RepeatedResponse({"text": summary, "anchor": anchor})
        engine.tokenizer = tokenizer
        output = project([case], side, "generic", engine)["x"]
        assert output["status"] == "ok" and output["truncated"]
        assert output["representation_source"] == "grounded_summary_window"
        assert anchor in output["text"] and len(tokenizer.encode(output["text"])) <= 64
        texts.append(output["text"])
    assert texts[0] != texts[1]


def test_overlong_anchor_requires_new_evidence_and_records_fallback_if_unrepaired():
    anchor = " ".join(["serious"] * 65)
    case = {"id": "x", "turns": [_turn("u", anchor)]}
    obj = {"text": "The speaker says " + anchor, "anchor": anchor}
    output = project([case], "query", "generic", _RepeatedResponse(obj))["x"]
    assert output["status"] == "missing_evidence" and len(output["request_keys"]) == 2
    assert output["representation_source"] == "empty_after_failure"


class _TwoResponses(_RepeatedResponse):
    def __init__(self, first, second):
        self.responses = iter([first, second])

    def infer(self, phase, inputs, **kwargs):
        raw = next(self.responses)
        return {key: {"raw": raw, "cache_key": phase} for key in inputs}


def test_generic_failed_repair_recovers_a_span_and_records_both_anchors():
    row = {"id": "x", "turns": [_turn("s", "How is the Chronic Pain clinic?", "assistant")]}
    summary = "The supporter asks about a chronic pain clinic."
    claim = "I have chronic pain and take medication"
    response = json.dumps({"text": summary, "anchor": claim})
    output = project([row], "query", "generic", _TwoResponses(response, response))["x"]
    assert output["text"] == output["model_text"] == summary and output["model_anchor"] == claim
    assert output["anchor"] == "Chronic Pain" and output["anchor_source"] == "claimed_quote_fragment"
    assert output["anchor_evidence"] == {"source": "visible_turn", "turn_id": "s", "span": [11, 23]}
    assert output["status"] == "repaired" and output["model_parse_status"] == "missing_evidence"
    assert output["model_attempt"] == len(output["request_keys"]) == 2


def test_model_repair_has_priority_and_recovery_uses_latest_well_formed_attempt():
    row = {"id": "x", "turns": [], "reply": "Chronic pain. Electrical burns."}
    first = json.dumps({"text": "Treating chronic pain.", "anchor": "chronic pain"})
    second = json.dumps({"text": "Treating electrical burns.", "anchor": "electrical burns"})
    for raw, expected_attempt in [(second, 2), ("{", 1)]:
        output = project([row], "document", "generic", _TwoResponses(first, raw))["x"]
        expected = "Electrical burns" if expected_attempt == 2 else "Chronic pain"
        assert output["text"] == json.loads(raw if expected_attempt == 2 else first)["text"]
        assert output["anchor_source"] == "source_casing" and output["anchor"] == expected
        assert output["model_attempt"] == expected_attempt
        assert output["model_parse_status"] == ("missing_evidence" if expected_attempt == 2 else "parse_error")
        evidence = output["anchor_evidence"]
        assert evidence["source"] == "final_historical_reply" and evidence["turn_id"] is None
        start, end = evidence["span"]
        assert row["reply"][start:end] == expected
    valid = json.dumps({"text": "Treating electrical burns.", "anchor": "Electrical burns"})
    output = project([row], "document", "generic", _TwoResponses(first, valid))["x"]
    assert output["status"] == output["model_parse_status"] == "repaired"
    assert output["anchor_source"] == "model" and output["anchor"] == output["model_anchor"]
    unrelated = json.dumps({"text": "Discusses helpful advice.", "anchor": "suggested career change"})
    output = project([row], "document", "generic", _TwoResponses(first, unrelated))["x"]
    assert output["status"] == "missing_evidence" and output["model_anchor"] == "suggested career change"


@pytest.mark.parametrize(("summary", "claim", "reply"), [
    ("Treating chronic pain.", "I have chronic pain", "That sounds tough."),
    ("Discusses the injury.", "permanent injury", "The injuries are long term."),
    ("I understand how you feel.", "concern about school", "I understand how you feel."),
    ("The issue is with you and me.", "With you and me", "with you and me"),
    ("A serious serious serious situation.", "Serious serious serious", "serious serious serious"),
    ("context " * 64 + "chronic pain", "I have chronic pain", "chronic pain"),
])
def test_generic_recovery_requires_specific_literal_evidence_in_budget_and_on_correct_side(summary, claim, reply):
    row = {"id": "x", "turns": [_turn("u", "I have chronic pain.")], "reply": reply}
    output = project([row], "document", "generic", _RepeatedResponse({"text": summary, "anchor": claim}))["x"]
    assert output["status"] == "missing_evidence" and "anchor" not in output
    assert output["representation_source"] == "reply_after_failure"


def test_generic_recovery_accepts_a_fully_verbatim_summary_with_an_unrelated_claim():
    row = {"id": "x", "reply": "Did the migraine start after the dental surgery?", "turns": []}
    claim = "a suggestion about breathing exercises"
    output = project([row], "document", "generic", _RepeatedResponse({"text": row["reply"], "anchor": claim}))["x"]
    assert output["anchor"] == row["reply"] == output["text"] and output["model_anchor"] == claim
    assert output["anchor_source"] == "verbatim_summary"


def test_omitted_empty_field_and_misclassified_direct_request_keep_full_source():
    sentence = "Could you help me decide what to say when I ask my landlord to fix the leak?"
    grounded = {"text": "An unrelated model label", "request": [_citation("u", sentence)]}
    row = {"turns": [_turn("u", sentence)]}
    result = parse_projection(json.dumps(grounded), "query", "support", row)
    assert result["text"] == sentence and "concern" in result["unreported_evidence_fields"]
    original = "Please listen while I talk through saying goodbye to my childhood dog."
    row = {"turns": [_turn("u", original)]}
    obj = _query("saying goodbye to my childhood dog", concern=[_citation("u", "listen while I talk")])
    result = parse_projection(json.dumps(obj), "query", "support", row)
    assert result["request"][0]["quote"] == original and result["text"] == original
    assert result["request"][0]["turn_id_source"] == "standalone_direct_request"
    assert result["model_evidence"]["concern"][0]["quote"] == "listen while I talk"
    assert not result["concern"]


def test_standalone_direct_request_fallback_requires_failed_repair_and_conservative_source_form():
    engine = _RepeatedResponse({"text": "Wants someone to listen"})
    direct = "Could you help me decide what to say when I ask my landlord to fix the leak?"
    output = project([{"id": "x", "turns": [_turn("u", direct)]}], "query", "support", engine)["x"]
    assert output["status"] == "repaired" and output["model_parse_status"] == "parse_error"
    assert output["representation_source"] == "standalone_request_after_failed_repair"
    assert output["text"] == direct and len(output["request_keys"]) == 2
    for turn in ("Could you hear the thunder?", "Please don't listen to the teacher.",
                 'She said "Could you help me with homework?"', "Please give me advice and don't call me.",
                 "Could you help me? Never mind.", "Hello", "How do I pay the rent?"):
        output = project([{"id": "x", "turns": [_turn("u", turn)]}], "query", "support", engine)["x"]
        assert output["representation_source"] == "empty_after_failure" and not output["request"]


def test_empty_document_summary_preserves_action_identity_and_anchored_sentence_object():
    reply = "I've been there. You could ask a friend to help you work through your homework at home. Take care!"
    action = dict(description="ask a friend for help", kind="recommended_action", role="main",
                  quote="ask a friend to help", prerequisite="")
    obj = {"text": "", "actions": [action], "target": None}
    parsed = parse_projection(json.dumps(obj), "document", "support", {"reply": reply, "turns": []})
    observed, = parsed["actions"]
    start, end = observed["sentence_span"]
    assert observed["quote"] == action["quote"] and parsed["model_text"] == ""
    assert reply[start:end] == observed["source_sentence"] == parsed["text"]
    assert parsed["text"] == "You could ask a friend to help you work through your homework at home."
    for text in ["We can ask a friend to help with dishes. Or ask a friend to help with homework.",
                 "They used the phrase ask a friend to help. I used the phrase ask a friend to help."]:
        parsed = parse_projection(json.dumps(obj), "document", "support", {"reply": text, "turns": []})
        assert parsed["text"] == action["quote"]
        assert parsed["actions"][0]["source_sentence"] is None and parsed["actions"][0]["sentence_span"] is None


def test_quote_across_sentence_boundary_keeps_its_own_words_only():
    action = dict(description="two things", kind="other", role="main", quote="heard. You can cope", prerequisite="")
    obj = {"text": "", "actions": [action], "target": None}
    doc = {"turns": [], "reply": "You deserve to be heard. You can cope with this change."}
    row = parse_projection(json.dumps(obj), "document", "support", doc)
    assert row["actions"][0]["sentence_span"] is None and row["text"] == action["quote"]
