import json

import pytest

from acr.optimal.projections import MissingEvidence, _parse_check, _parse_verified_condition, check_pool


def action(description, quote, condition, *, role="main", kind="recommended_action"):
    return {"description": description, "quote": quote, "prerequisite": condition,
            "role": role, "kind": kind}


def task(user, *actions, conditions=()):
    case = {"turns": [{"id": "u1", "speaker": "user", "text": user}]}
    example = {"id": "one", "reply": " ".join(a["quote"] for a in actions)}
    projected = {"status": "ok", "actions": list(actions)}
    extracted = [{"action_index": i, "condition": cond, "quote": actions[i]["quote"]} for i, cond in conditions]
    verified = _parse_verified_condition(json.dumps({"conditions": extracted}), (example, projected))
    return case, example, {**projected, "verified_conditions": verified}


def judgment(quote, *, state="conflict", index=0):
    return json.dumps({"prerequisite": {"condition_index": index, "turn_id": "u1", "user_quote": quote},
                       "prerequisite_state": state, "refusal": None})


def test_empty_condition_state_repair_explains_unknown_and_requires_user_evidence():
    drive = action("drive yourself", "Drive your own car to work.", "")
    data = task("I need to get to work.", drive, conditions=[(0, "car")])
    with pytest.raises(ValueError, match='"prerequisite_state":"unknown","prerequisite":null'):
        _parse_check(judgment(drive["quote"], state=""), data)


def test_condition_quote_and_action_must_all_belong_to_one_index():
    school = action("enroll again", "Enroll again using your school admission.", "")
    tuition = action("hire a tutor", "Another possibility is to hire a tutor.", "tutor fees", role="optional")
    data = task("I have no money for tutor fees.", school, tuition, conditions=[(0, "school admission")])
    for idx, quote in ((0, tuition["quote"]), (1, tuition["quote"]), (False, school["quote"])):
        raw = json.dumps({"conditions": [{"action_index": idx, "quote": quote, "condition": "tutor fees"}]})
        with pytest.raises(MissingEvidence):
            _parse_verified_condition(raw, data[1:])
    with pytest.raises(MissingEvidence):
        _parse_check(judgment("no money for tutor fees", index=1), data)
    assert _parse_check(judgment("no money for tutor fees"), data)["prerequisite_status"] == "unknown"


@pytest.mark.parametrize("user,excerpt,state", [
    ("I have a car, but I cannot afford a tutor.", "I have a car, but I cannot afford a tutor", "conflict"),
    ("I do not have a car.", "have a car", "satisfied"),
    ("My neighbor has no car.", "no car", "conflict"),
    ("A friend said 'I have no car'.", "I have no car", "conflict"),
    ("What if I have no car?", "no car", "conflict"),
    ("I prefer not to take my car.", "not to take my car", "conflict"),
    ("I don't want a car.", "don't want a car", "conflict"),
    ("I am worried about not having a car.", "not having a car", "conflict"),
    ("I once had no car. Now my car is available.", "no car", "conflict"),
])
def test_same_resource_can_occur_without_a_current_fact_of_the_proposed_polarity(user, excerpt, state):
    drive = action("drive yourself", "Try driving yourself.", "access to a car")
    data = task(user, drive, conditions=[(0, "access to a car")])
    result = _parse_check(judgment(excerpt, state=state), data)
    assert result["prerequisite_status"] == "unknown" and not result["prerequisite"]


@pytest.mark.parametrize("user,quote", [
    ("I have no car and I am worried about missing my appointment.", "I have no car"),
    ("I have no car. I need help now.", "no car"),
    ("I don't have the reservation code for that room.", "don't have the reservation code"),
])
def test_clear_denial_survives_unrelated_context(user, quote):
    if "code" in user:
        selected, cond = action("reserve a room", "Reserve the room with your reservation code.", ""), "reservation code"
    else:
        selected, cond = action("drive yourself", "Try driving yourself.", ""), "access to a car"
    assert _parse_check(judgment(quote), task(user, selected, conditions=[(0, cond)]))["prerequisite"]


@pytest.mark.parametrize("projected_condition", ["", "access to campus"])
@pytest.mark.parametrize("result", ["none", "bad_quote"])
def test_candidate_only_extraction_does_not_inherit_the_user_or_an_incorrect_projection(projected_condition, result):
    homework = action("help with homework", "I can help you with your homework at home.", projected_condition)
    user = "I have no access to campus."
    case, example, doc = task(user, homework)

    class Engine:
        def infer(self, phase, inputs, *, max_tokens, cache_namespace):
            messages = inputs["one"]
            payload = json.loads(messages[1]["content"])
            if "/verify-prerequisite" in cache_namespace:
                assert set(payload) == {"historical_reply", "actions"}
                assert "campus" not in messages[1]["content"]
                raw = json.dumps({"conditions": [] if result == "none" else [
                    {"condition": "access to campus", "quote": "go to campus", "action_index": 0}]})
            else:
                assert payload["required_conditions"] == []
                raw = judgment(user)
            return {"one": {"raw": raw, "cache_key": phase}}

    checked = check_pool(case, [example], {"one": doc}, Engine())["one"]
    assert not checked["prerequisite"]
    assert checked["prerequisite_status"] == ("not_applicable" if result == "none" else "unknown")
    assert len(checked["request_keys"]) == (3 if result == "bad_quote" else 2)
    assert checked["candidate_verification"]["request_keys"] == checked["request_keys"][:-1]


@pytest.mark.parametrize("user,excerpt,wants_refusal", [
    ("Please don't suggest going back to campus.", "don't suggest going back to campus", True),
    ("I'd rather not go back to campus.", "I'd rather not go back to campus", True),
    ("I don't want any more suggestions about campus.", "I don't want any more suggestions about campus", True),
    ("I don't have access to campus.", "I don't have access to campus", False),
    ("I'm worried about campus and need some support.", "I'm worried about campus", False),
    ("My friend said, 'Don't suggest going back to campus.'", "Don't suggest going back to campus", False),
])
def test_refusal_requires_a_current_user_boundary_about_main_offered_help(user, excerpt, wants_refusal):
    campus = action("return to campus", "You could go back to campus.", "")
    data = task(user, campus, conditions=[(0, "campus access")])
    item = {"turn_id": "u1", "user_quote": excerpt, "case_quote": campus["quote"],
            "action": campus["description"], "scope": "main", "is_recommendation": True,
            "independent_alternative": False}
    row = _parse_check(json.dumps({"refusal": item, "prerequisite_state": "unknown", "prerequisite": None}), data)
    assert row["refusal"] is wants_refusal
    if wants_refusal:
        assert not _parse_check(judgment(excerpt), data)["prerequisite"]
    optional = action(campus["description"], campus["quote"], "", role="optional")
    row = _parse_check(json.dumps({"refusal": item, "prerequisite_state": "unknown", "prerequisite": None}),
                       task(user, optional))
    assert not row["refusal"]


def test_condition_cited_from_one_independent_branch_cannot_demote_whole_reply():
    reply = "You could book the hall online, or you could visit the desk instead."
    selected = action("reserve the hall", reply, "")
    data = task("I have no internet access.", selected)
    first_only = {"action_index": 0, "condition": "internet access", "quote": "book the hall online"}
    assert _parse_verified_condition(json.dumps({"conditions": [first_only]}), data[1:]) == []


def test_scope_of_refusal_excludes_the_second_sentence_request():
    user = "Please don't suggest going back to campus. I'd like help with my homework at home."
    homework = action("help with homework", "Let's work through your homework at home.", "")
    invented = {"turn_id": "u1", "user_quote": user, "case_quote": homework["quote"], "action": "homework",
                "scope": "main", "is_recommendation": True, "independent_alternative": False}
    raw = json.dumps({"refusal": invented, "prerequisite_state": "not_applicable", "prerequisite": None})
    result = _parse_check(raw, task(user, homework))
    assert not result["refusal"] and result["refusal_evidence"]["validation"] == "unbound_refusal_target"


def test_wider_condition_quote_is_grounded_in_one_unique_action_sentence():
    sentence = "You could ask a friend to help you work through your homework at home."
    short = "ask a friend to help"
    whole = "First take a breath. " + sentence
    verified = {**action("ask a friend", short, ""), "source_sentence": sentence,
                "sentence_span": [whole.index(sentence), len(whole)]}
    raw = lambda quote, condition="friend": json.dumps({
        "conditions": [{"condition": condition, "quote": quote, "action_index": 0}]})
    wrap = lambda reply, *acts: ({"reply": reply}, {"actions": list(acts)})
    wide = sentence.removeprefix("You could ")
    assert _parse_verified_condition(raw(wide), wrap(whole, verified))[0]["condition_quote"] == wide
    for quote, resource, reply, actions in (
        (wide, "campus access", whole, [verified]),
        (wide, "campus friend", whole, [verified]),
        ("your homework at home.", "homework", whole, [verified]),
        (whole, "friend", whole, [verified]),
        (wide, "friend", sentence + " " + sentence, [verified]),
        (wide, "friend", whole, [{**verified, "sentence_span": [0, len(sentence)]}]),
        (wide, "friend", whole, [verified, action("study at home", "work through your homework", "", role="optional")]),
    ):
        with pytest.raises(MissingEvidence):
            _parse_verified_condition(raw(quote, resource), wrap(reply, *actions))
    compound = "Ask a friend to help, then visit campus."
    companion = {**verified, "quote": "Ask a friend to help", "source_sentence": compound, "sentence_span": [0,len(compound)]}
    with pytest.raises(MissingEvidence):
        _parse_verified_condition(raw(compound, "campus access"), wrap(compound, companion))


@pytest.mark.parametrize("speaker_turn,selected,witness,condition", [
    ("Please just listen.", action("listen", "I can listen.", "", kind="emotional_support"), "Please just listen.", None),
    ("Please don't suggest campus.", action("visit campus", "You could visit campus.", ""),
     "Please don't suggest campus.", None),
    ("I don't want to miss the car show. I don't have a car.", action("drive", "Drive your own car.", ""),
     "I don't want to miss the car show.", "car"),
])
def test_user_refusal_cannot_come_from_a_matching_request_revoked_boundary_or_unrelated_goal(
        speaker_turn, selected, witness, condition):
    data = task(speaker_turn, selected, conditions=[(0, condition)] if condition else [])
    if "campus" in speaker_turn:
        data[0]["turns"].append({"id": "u2", "speaker": "user", "text": "I changed my mind. Please suggest an option."})
    obj = {"refusal": {"turn_id": "u1", "user_quote": witness, "case_quote": selected["quote"],
                       "action": selected["description"], "scope": "main", "is_recommendation": True,
                       "independent_alternative": False},
           "prerequisite_state": "conflict" if condition else "not_applicable",
           "prerequisite": {"condition_index": 0, "turn_id": "u1", "user_quote": speaker_turn} if condition else None}
    result = _parse_check(json.dumps(obj), data)
    assert not result["refusal"] and result["prerequisite"] == bool(condition)


@pytest.mark.parametrize("condition,action_quote,user,expected", [
    ("car", "Drive your own car.", "I saw a car in a movie yesterday.", "unknown"),
    ("car", "Drive your own car.", "I have a photo of a car.", "unknown"),
    ("car", "Drive your own car.", "I own a car poster.", "unknown"),
    ("car", "Drive your own car.", "I have a car.", "satisfied"),
    ("car", "Drive your own car.", "I have the right to use this car.", "satisfied"),
    ("car", "Drive your own car.", "My sister has a car. I have the right to use it.", "satisfied"),
    ("permission", "Share it with written permission.", "I have written permission to share the file.", "satisfied"),
    ("Friday meeting", "Attend the Friday meeting.", "I am free during the Friday meeting.", "satisfied"),
    ("deadline", "Submit this before the deadline.", "The deadline for this appeal is tomorrow.", "satisfied"),
])
def test_satisfied_requires_explicit_availability_of_the_mentioned_resource(condition, action_quote, user, expected):
    data = task(user, action("take the step", action_quote, ""), conditions=[(0, condition)])
    assert _parse_check(judgment(user, state="satisfied"), data)["prerequisite_status"] == expected
