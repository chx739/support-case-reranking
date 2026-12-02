"""Extract evidence-grounded current action concerns from the visible dialogue."""

from __future__ import annotations

from copy import deepcopy
import json
import re

SCHEMA_VERSION = "ambivalence-state-v1"
RELATIONS = ("tension", "coexisting", "insufficient")
CONCERN_IDS = ("A", "B")
STATE_SCHEMA = {
    "decision": {"object": "current decision object", "time_scope": "current time scope"},
    "eligible": True,
    "concerns": [
        {"id": key, "value": "stated concern", "action": "stated direction or null",
         "action_status": "explicit|inferred|not_expressed",
         "evidence": [{"turn_id": "t0", "quote": "exact user substring"}]}
        for key in CONCERN_IDS
    ],
    "relation": {"label": "tension", "concern_ids": ["A", "B"],
                 "evidence_turn_ids": ["t0"], "missing_evidence": []},
    "decision_status": "unresolved",
}
_FIELDS = (
    "decision.object", "decision.time_scope", "eligible", "concerns.A", "concerns.B",
    "concerns.A.action", "concerns.B.action", "relation", "decision_status",
)
_NEGATIVE = re.compile(r"\b(?:no|not|never|cannot|without|unwilling|refuse|avoid|unable)\b|n['’]t\b", re.I)
_PRIOR = re.compile(r"\b(?:previously|used to|earlier|yesterday|last (?:week|month))\b", re.I)
_RESOLVED = re.compile(
    r"\b(?:I['’]ve (?:already )?decided|I (?:already |have )?decided|I've made up my mind|"
    r"my decision is final)\b", re.I,
)
_WISH = re.compile(r"\b(?:wish|want|hope|might|maybe|would like|could)\b", re.I)
_OTHER_ACTOR = re.compile(r"\b(?:he|she|they|my (?:boss|friend|parent|partner))\b", re.I)
_SELF = re.compile(r"\b(?:i|me|myself|we|us)\b", re.I)
_INSTRUCTIONS = """Analyze only this visible support dialogue. Identify a current decision and up to two
concerns that the user actually expressed. Evidence must be exact contiguous quotes from the named user turns
and include the complete meaningful clause, including negation, speaker, and time. A supporter's suggestion
cannot establish the user's intentions. A value or cost can be explicit while its associated action is inferred
or not expressed. Do not invent a second concern or infer willingness to stay from the cost of leaving.

Eligible is true only with an identifiable current decision and two evidenced concerns. Use eligible=false
and relation=null for one clear goal or no identifiable pair. For eligible cases, tension requires two current
explicit action tendencies of this user that constrain each other at the same decision and time. Use coexisting
if both evidenced concerns can coexist and insufficient if there is a candidate pair but action or temporal
evidence is missing. Name the missing evidence for insufficient. A previous direction superseded by a decision
does not count as a current direction. Preserve a settled current decision, rather than reopening it. Use
decision_status=unknown when unresolved vs settled cannot be determined. Use null for the decision if none
is identifiable. A missing action is an actual JSON null (no quotation marks), with action_status
"not_expressed". Allowed action_status values are "explicit", "inferred", "not_expressed". Allowed
decision_status values are "unresolved", "resolved", "unknown"."""


class JSONObject(dict):
    """Record conflicting duplicate keys so valid siblings can survive."""

    def __init__(self, pairs):
        super().__init__()
        self.conflicts = set()
        for key, value in pairs:
            if key in self and self[key] != value:
                self.conflicts.add(key)
            self[key] = value


def _reject_constant(value):
    raise ValueError(f"Non-JSON constant: {value}")


def load_object(raw):
    if not isinstance(raw, str):
        raise ValueError("Expected model text")
    body = raw.strip()
    fenced = body.startswith("```") and body.endswith("```")
    if fenced:
        heading, separator, remainder = body.partition("\n")
        if not separator or heading.lower() not in ("```", "```json"):
            raise ValueError("Invalid JSON fence")
        body = remainder[:-3].rstrip()
    try:
        value = json.loads(body, object_pairs_hook=JSONObject, parse_constant=_reject_constant)
    except (ValueError, RecursionError) as error:
        raise ValueError("Expected complete JSON") from error
    if not isinstance(value, JSONObject):
        raise ValueError("Expected a JSON object")
    return value, fenced


def user_turns(turns):
    indexed = {}
    turn_ids = set()
    for turn in turns:
        key = str(turn["id"])
        if key in turn_ids or turn["speaker"] not in ("user", "supporter"):
            raise ValueError(f"Invalid or duplicate visible turn: {key}")
        turn_ids.add(key)
        if turn["speaker"] == "user":
            indexed[key] = turn["text"]
    return indexed


def text(value):
    return isinstance(value, str) and bool(value.strip())


def exact_evidence(fragment, indexed):
    if (not isinstance(fragment, dict) or set(fragment) != {"turn_id", "quote"}
            or getattr(fragment, "conflicts", None)):
        return None
    turn_id, quote = fragment["turn_id"], fragment["quote"]
    if type(turn_id) not in (str, int) or str(turn_id) not in indexed or not text(quote):
        return None
    if quote not in indexed[str(turn_id)]:
        return None
    return {"turn_id": str(turn_id), "quote": quote}


def _semantic_alerts(value, action, evidence):
    quote = "\n".join(item["quote"] for item in evidence)
    value_action = f"{value} {action or ''}"
    checks = [
        ("check_negation", _NEGATIVE.search(quote) and not _NEGATIVE.search(value_action)),
        ("check_historical_scope", bool(action) and _PRIOR.search(quote)),
        ("check_wish_vs_fact", _WISH.search(quote) and not action and not _WISH.search(value)),
        ("check_actor", _OTHER_ACTOR.search(quote) and not _SELF.search(quote)),
    ]
    return [name for name, applies in checks if applies]


def state_prompt(turns):
    return [
        {"role": "system", "content": (
            _INSTRUCTIONS + "\nReturn exactly one JSON object. For eligible=false, set relation to literal null. "
            "If no concern was expressed, use concerns: []. For an insufficient relation, missing_evidence "
            "must contain the specific missing item. Examples of output shapes (replace their contents):\n"
            + json.dumps({"decision": None, "eligible": False, "concerns": [], "relation": None,
                          "decision_status": "unknown"})
            + "\nEligible output shape:\n" + json.dumps(STATE_SCHEMA)
        )},
        {"role": "user", "content": json.dumps({"visible_dialogue": turns}, ensure_ascii=False)},
    ]


def _record(result, field, code, **details):
    result["issues"].append({"field": field, "code": code, **details})


def _fail(result, field, code):
    _record(result, field, code)
    if field not in result["failed_fields"]:
        result["failed_fields"].append(field)


def _is_conflict(item, key):
    return key in getattr(item, "conflicts", ())


def _validated_action(raw, result, field):
    status, action = raw.get("action_status"), raw.get("action")
    if status == "not_expressed" and action == "null":
        action = None
        _record(result, field, "normalize_null_action_literal")
    if (not any(_is_conflict(raw, key) for key in ("action", "action_status"))
            and "action" in raw
            and ((status in ("explicit", "inferred") and text(action) and action.strip().casefold() != "null")
                 or (status == "not_expressed" and action is None))):
        return (action.strip() if action is not None else None), status
    _fail(result, field, "absent_or_invalid_action")
    return None, "unknown"


def _validated_concern(raw, key, indexed, result):
    field = f"concerns.{key}"
    if (not isinstance(raw, dict) or raw.get("id") != key
            or any(_is_conflict(raw, name) for name in ("id", "value", "evidence"))
            or not text(raw.get("value"))):
        _fail(result, field, "invalid_concern")
        return None
    fragments = raw.get("evidence")
    if isinstance(fragments, dict):
        _record(result, field, "normalize_single_evidence_object")
        fragments = [fragments]
    if not isinstance(fragments, list):
        fragments = []
    evidence = []
    for fragment_index, fragment in enumerate(fragments):
        checked = exact_evidence(fragment, indexed)
        if checked is None:
            _record(result, field, "invalid_user_evidence", fragment=fragment_index)
        elif checked not in evidence:
            evidence.append(checked)
    if not evidence:
        _fail(result, field, "no_exact_user_evidence")
        return None
    action, status = _validated_action(raw, result, f"{field}.action")
    value = raw["value"].strip()
    for alert in _semantic_alerts(value, action, evidence):
        _record(result, field, alert)
    return {"id": key, "value": value, "action": action, "action_status": status, "evidence": evidence}


def _parse_concerns(data, result, indexed):
    entries = data.get("concerns")
    if isinstance(entries, dict) and not _is_conflict(data, "concerns"):
        _record(result, "concerns", "normalize_single_concern_object")
        entries = [entries]
    if not isinstance(entries, list) or _is_conflict(data, "concerns"):
        for key in CONCERN_IDS:
            _fail(result, f"concerns.{key}", "missing_or_invalid_concerns")
        return
    for key in CONCERN_IDS:
        proposed = [item for item in entries if isinstance(item, dict) and item.get("id") == key]
        if len(proposed) == 1:
            checked = _validated_concern(proposed[0], key, indexed, result)
            if checked:
                result["concerns"].append(checked)
        elif len(proposed) > 1:
            _fail(result, f"concerns.{key}", "duplicate_concern")
        elif result["eligible"] is not False:
            _fail(result, f"concerns.{key}", "missing_concern")
    unknown = sum(not isinstance(item, dict) or item.get("id") not in CONCERN_IDS for item in entries)
    if unknown:
        _record(result, "concerns", "unrecognized_concern_entries", count=unknown)


def _validated_relation(value, indexed, result):
    if value is None and result["eligible"] is False:
        return None
    if not isinstance(value, dict) or getattr(value, "conflicts", None):
        _fail(result, "relation", "missing_or_invalid_relation")
        return None
    label, ids = value.get("label"), value.get("concern_ids")
    evidence_ids, missing = value.get("evidence_turn_ids"), value.get("missing_evidence")
    if (label not in RELATIONS or ids not in (["A", "B"], ["B", "A"])
            or not isinstance(evidence_ids, list) or not evidence_ids
            or any(type(key) not in (str, int) or str(key) not in indexed for key in evidence_ids)
            or not isinstance(missing, list) or not all(text(item) for item in missing)
            or (label == "insufficient" and not missing)
            or (label != "insufficient" and missing)
            or result["eligible"] is False):
        _fail(result, "relation", "invalid_relation_fields")
        return None
    return {"label": label, "concern_ids": ["A", "B"],
            "evidence_turn_ids": list(dict.fromkeys(map(str, evidence_ids))),
            "missing_evidence": [value.strip() for value in missing]}


def _finish(result, indexed):
    concerns = result["concerns"]
    if result["eligible"] is True and (len(concerns) != 2 or not result["decision"]
                                       or not all(result["decision"].values())):
        result["eligible"] = None
        _fail(result, "eligible", "eligibility_requires_current_object_and_two_concerns")
    relation = result["relation"]
    if relation:
        quotes = [q for concern in concerns for q in concern["evidence"]]
        evidence_ids = {q["turn_id"] for q in quotes}
        if isinstance(result["decision"], dict) and not all(result["decision"].values()):
            _fail(result, "relation", "relation_requires_current_decision")
        elif result["eligible"] is not True or len(concerns) != 2:
            _fail(result, "relation", "relation_requires_two_grounded_concerns")
        elif not set(relation["evidence_turn_ids"]) <= evidence_ids:
            _fail(result, "relation", "relation_turn_missing_concern_quote")
        elif relation["label"] == "tension":
            latest_id = next(reversed(indexed), None)
            latest_user = indexed.get(latest_id, "")
            if result["decision_status"] != "unresolved":
                _fail(result, "relation", "tension_requires_current_unresolved_decision")
            elif any(c["action_status"] != "explicit" for c in concerns):
                _fail(result, "relation", "tension_requires_two_explicit_actions")
            elif concerns[0]["action"].casefold() == concerns[1]["action"].casefold():
                _fail(result, "relation", "tension_requires_distinct_action_directions")
            elif _RESOLVED.search(latest_user) and (
                any(q["turn_id"] != latest_id for q in quotes) or any(_PRIOR.search(q["quote"]) for q in quotes)
            ):
                _fail(result, "relation", "tension_may_use_superseded_action")
                _fail(result, "decision_status", "later_settlement_conflicts_with_unresolved")
                result["decision_status"] = "unknown"
        if "relation" in result["failed_fields"]:
            result["relation"] = None
    result["failed_fields"].sort(key=_FIELDS.index)
    result["parse_status"] = "valid"
    if result["failed_fields"]:
        result["parse_status"] = "partial" if concerns or result["eligible"] is not None else "unknown"
    return result


def parse_state(raw, turns):
    indexed = user_turns(turns)
    result = {"schema_version": SCHEMA_VERSION, "decision": None, "eligible": None, "concerns": [],
              "relation": None, "decision_status": "unknown", "issues": [], "failed_fields": [],
              "repair_attempted": False}
    try:
        data, fenced = load_object(raw)
    except ValueError:
        for field in ("decision.object", "decision.time_scope", "eligible", "concerns.A",
                      "concerns.B", "relation", "decision_status"):
            _fail(result, field, "invalid_document")
        return _finish(result, indexed)
    if fenced:
        _record(result, None, "unwrap_json_fence")
    eligible = data.get("eligible")
    if type(eligible) is bool and not _is_conflict(data, "eligible"):
        result["eligible"] = eligible
    else:
        _fail(result, "eligible", "missing_or_invalid_eligibility")
    decision = data.get("decision")
    if (result["eligible"] is False and isinstance(decision, dict)
            and not _is_conflict(data, "decision") and not getattr(decision, "conflicts", None)
            and decision == {"object": None, "time_scope": None}):
        _record(result, "decision", "normalize_empty_decision_object")
    elif isinstance(decision, dict) and not _is_conflict(data, "decision"):
        result["decision"] = {}
        for key in ("object", "time_scope"):
            value = decision.get(key)
            if text(value) and not _is_conflict(decision, key):
                result["decision"][key] = value.strip()
            else:
                result["decision"][key] = None
                _fail(result, f"decision.{key}", "missing_or_invalid_decision_field")
    elif _is_conflict(data, "decision") or "decision" not in data or decision is not None or eligible is not False:
        for key in ("object", "time_scope"):
            _fail(result, f"decision.{key}", "missing_or_invalid_decision")
    status = data.get("decision_status")
    if status not in ("resolved", "unresolved", "unknown") or _is_conflict(data, "decision_status"):
        _fail(result, "decision_status", "missing_or_invalid_decision_status")
    else:
        result["decision_status"] = status
    _parse_concerns(data, result, indexed)
    if "relation" not in data or _is_conflict(data, "relation"):
        _fail(result, "relation", "missing_or_conflicting_relation_field")
    else:
        result["relation"] = _validated_relation(data["relation"], indexed, result)
    return _finish(result, indexed)


def state_representation(state):
    """Use accepted concern nodes and explicit actions identically across ranking methods."""
    representation = {
        key: deepcopy(state[key])
        for key in ("decision", "eligible", "concerns", "relation", "decision_status")
    }
    for concern in representation["concerns"]:
        if concern["action_status"] == "inferred":
            concern["action"] = None
    return representation


def repair_state_prompt(turns, state):
    if state["repair_attempted"] or not state["failed_fields"]:
        return None
    types = {
        "decision.object": "current decision in a short string, or null when no object exists",
        "decision.time_scope": "current timeframe in a short string, or null when unavailable",
        "eligible": "JSON boolean",
        "concerns.A": "concern object with ID A, value, action, action_status, and exact user evidence, or null",
        "concerns.B": "concern object with ID B, value, action, action_status, and exact user evidence, or null",
        "concerns.A.action": 'object with action and action_status, e.g. {"action":null,"action_status":"not_expressed"}',
        "concerns.B.action": 'object with action and action_status, e.g. {"action":null,"action_status":"not_expressed"}',
        "relation": 'literal null when ineligible, otherwise object with label, concern_ids, evidence_turn_ids, missing_evidence',
        "decision_status": '"unresolved", "resolved", or "unknown"',
    }
    fields = {field: types[field] for field in state["failed_fields"]}
    prompt = (
        "Repair invalid fields in an evidence inventory of a support dialogue. Copy evidence from a user turn "
        "verbatim with its turn_id. Do not infer a second action from a practical concern. Preserve accepted facts. "
        "Return exactly one JSON object whose top-level keys are the literal strings in repair_fields. "
        "For a key containing a dot, include the dot in the JSON key. Never expand dotted keys into nested objects. "
        'If the only repair field is concerns.B.action and the action is absent, output '
        '{"concerns.B.action":{"action":null,"action_status":"not_expressed"}}. '
        "Fill the fields actually requested below. If eligibility is false, relation must be JSON null."
    )
    return [
        {"role": "system", "content": prompt},
        {"role": "user", "content": json.dumps(
            {"visible_dialogue": turns, "accepted_state": state_representation(state),
             "repair_fields": fields, "issues": state["issues"]}, ensure_ascii=False,
        )},
    ]



def _has_json_conflict(value):
    if isinstance(value, dict):
        return bool(getattr(value, "conflicts", None)) or any(_has_json_conflict(item) for item in value.values())
    if isinstance(value, list):
        return any(_has_json_conflict(item) for item in value)
    return False

def merge_state_repair(state, raw, turns):
    if state["repair_attempted"] or not state["failed_fields"]:
        raise ValueError("At most one repair is allowed")
    repaired = deepcopy(state)
    repaired["repair_attempted"] = True
    want = set(state["failed_fields"])
    try:
        patch, fenced = load_object(raw)
    except ValueError:
        _record(repaired, None, "invalid_repair_document")
        return repaired
    if fenced:
        _record(repaired, None, "unwrap_repair_json_fence")
    for key in sorted(set(patch) - want):
        _record(repaired, key, "unrequested_repair_field")
    merged = {key: deepcopy(state[key]) for key in STATE_SCHEMA}
    concerns = {item["id"]: item for item in merged["concerns"]}
    for key in _FIELDS:
        if key not in want or key not in patch or _is_conflict(patch, key):
            continue
        value = patch[key]
        if _has_json_conflict(value):
            _record(repaired, key, "conflicting_nested_repair_key")
            continue
        parts = key.split(".")
        if len(parts) == 1:
            merged[key] = value
        elif parts[0] == "decision":
            if merged["decision"] is not None or value is not None:
                merged["decision"] = merged["decision"] or {}
                merged["decision"][parts[1]] = value
        elif len(parts) == 2 and value is not None:
            if isinstance(value, dict) and not value.conflicts:
                concerns[parts[1]] = value
        elif len(parts) == 3 and parts[1] in concerns and isinstance(value, dict) and not value.conflicts:
            for action_key in ("action", "action_status"):
                if action_key in value:
                    concerns[parts[1]][action_key] = value[action_key]
    merged["concerns"] = list(concerns.values())
    # Preserve missing fields and duplicate-key rejection in the patch audit.
    result = parse_state(json.dumps(merged, ensure_ascii=False), turns)
    result["issues"] = repaired["issues"] + result["issues"]
    result["repair_attempted"] = True
    for field in sorted(want - set(result["failed_fields"])):
        _record(result, field, "repair_resolved")
    return result
