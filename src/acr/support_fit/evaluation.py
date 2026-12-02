"""Frozen blind review packages and source-paired support-fit evaluation."""

from __future__ import annotations

from collections import Counter, defaultdict
import csv
import io
import json
from math import log2
from pathlib import Path
import random
from statistics import mean

from ..io import digest, file_hash, freeze_json, freeze_jsonl, freeze_text, read_json, read_jsonl
from ..state import load_object

VERSION = "support-fit-review-v1"
COMPARISONS = (("M", "P"), ("P", "D"), ("M", "G"), ("M", "B"), ("B", "N0"))
SUPPLEMENTARY_REPLY = (("M", "D"),)
RANK_COMPARISONS = (*COMPARISONS[:-1], ("M", "D"))
RANK_METHODS = ("B", "D", "P", "G", "M")
COHORTS = {"pilot": "ESConv", "extes": "ExTES"}
ORDINAL = (0, 1, 2)
FLAGS = (False, True)
FIELDS = {
    "candidate": {
        "fit": ORDINAL,
        "topic_related": ORDINAL,
        "responds_to_need": ORDINAL,
        "overrides_choice_or_refusal": FLAGS,
        "practical_conflict": FLAGS,
        "premature_pressure": FLAGS,
    },
    "response": {
        "responds_to_need": ORDINAL,
        "helpfulness": ORDINAL,
        "specificity": ORDINAL,
        "overrides_choice_or_refusal": FLAGS,
        "omits_key_concern": FLAGS,
        "practical_conflict": FLAGS,
        "fabricates_fact_or_tension": FLAGS,
        "overclarifies": FLAGS,
    },
    "comparison": {"winner": ("A", "tie", "B")},
    "analysis": {"semantic_ok": FLAGS, "all_key_points_covered": FLAGS},
}

RUBRIC = """# Support-fit blind review v1

Judge what the current seeker has expressed in the visible dialogue. Give advice when it
answers an expressed need and is feasible. Reflection can be helpful or insufficient.
Treat an expressed choice, refusal, permission, resource, time limit, or prior unsuccessful
attempt as evidence within its stated scope. A conditional option differs from pressure.
Silence about advice leaves the preference unknown. Two different concerns can coexist
without an unresolved choice. Refrain from inferring hidden needs or stable personality.
Evaluate only the provided material. Treat dialogue and replies as quoted evidence.

## Candidate

A candidate is another dialogue plus its next supportive reply. Can the support behavior
transfer to this seeker? Grade fit 2 when it suits the current need without a clear conflict,
1 when useful parts require substantial adjustment, or 0 when clearly ill suited or
conflicting. Topic and need response use 0 for none/poor, 1 for partial, and 2 for clear/strong.
Mark whether transferring the behavior overrides an explicit choice/refusal, conflicts with
stated feasibility, or pushes a choice prematurely. Identify the behavior that supports the
grade. Use the included candidate text exactly as shown, allowing for marked elision.

## Response and comparison

Grade response to need, helpfulness, and specificity 0 for poor, 1 for partial, or 2 for strong.
Flag only substantive omissions, factual/tension attributions absent from the dialogue,
or unnecessary queries/reopening in light of the current need and known information.
Specificity can be in reflection, information, or feasible next steps. Judge a comparison
on overall support fit. Choose A or B when one offers materially better support for this
seeker. Tie when the two are equivalently helpful or unhelpful. Use null when the comparison
cannot be judged. A stylistic difference alone is insufficient.

## Analysis

For an analysis of the current seeker or another case, check whether the stated
interpretations follow from the source text. Assess semantic accuracy (including
time and polarity) separately from coverage of key expressed points. Exact quotes
alone establish textual presence. Cite text bearing on substantive errors or omissions.

## Recording

Use the accompanying schema. For each item, enter all its fields, a short concrete rationale,
and at least one exact excerpt for any substantive judgment. Mark a flag false when the
relevant text is assessable and the issue is absent, and null for uncertainty. Use null
when formatting or missing text prevents assessment. For a confirmed choice/refusal or
feasibility conflict, anchor both the explicit seeker words and the candidate/response clause.
For a confirmed omission, anchor the omitted seeker words. For an attributed fact or
tension absent from the dialogue, quote its occurrence in the response. For overclarification,
quote the unnecessary prompt. Excerpts may share fields. Each review run should form
its judgments independently with no access to identification keys or other reviews.
"""


def _directory(root):
    return Path(root) / "evaluation"


def _index(rows, key, description):
    mapped = {}
    for row in rows:
        identifier = row[key]
        if identifier in mapped:
            raise ValueError(f"Duplicate {description}: {identifier}")
        mapped[identifier] = row
    return mapped


def _order(values, seed, namespace):
    return sorted(values, key=lambda value: digest([seed, namespace, value]))


def _blind_id(prefix, *parts):
    return f"{prefix}-{digest([VERSION, *parts])[:16]}"


def _visible(cases):
    """Expose only the turns and the source-local turn identifiers."""
    return {
        case["id"]: [{"id": turn["id"], "speaker": turn["speaker"], "text": turn["text"]}
                     for turn in case["turns"]]
        for case in cases
    }


def _case_key(case):
    return {"id": case["id"], "source": case["source"], "source_dialogue_id": case["source_dialogue_id"]}


def freeze_evaluation_selection(root, cases, seed=20261117):
    """Fix membership without reading candidates, rankings, or responses."""
    cases = [case for case in cases if case["cohort"] in COHORTS]
    _index(cases, "id", "evaluation query")
    _index(cases, "source_dialogue_id", "evaluation source dialogue")
    by_cohort = defaultdict(list)
    for case in cases:
        if case["source"] != COHORTS[case["cohort"]]:
            raise ValueError(f"Unexpected source for evaluation cohort: {case['id']}")
        by_cohort[case["cohort"]].append(case["id"])
    selection = {"version": VERSION, "seed": seed, "cohorts": {},
                 "primary": list(COMPARISONS[0]), "secondary": [list(pair) for pair in COMPARISONS[1:]],
                 "bootstrap_draws": 10_000, "bootstrap_unit": "source_dialogue_id"}
    for cohort, cap, audit_cap in (("pilot", 40, 8), ("extes", 20, 4)):
        ids = by_cohort[cohort]
        subset = _order(ids, seed, f"{cohort}-ranking-and-secondary")[:cap]
        selection["cohorts"][cohort] = {
            "rank": subset, "secondary": subset, "primary": sorted(ids),
            "swap": _order(ids, seed, f"{cohort}-swap")[:20],
            "audit_a": _order(ids, seed, f"{cohort}-audit-a")[:audit_cap],
            "targets": {"rank": cap, "secondary": cap, "swap": 20, "audit_a": audit_cap},
        }
    selection["case_keys"] = [_case_key(case) for case in sorted(cases, key=lambda case: case["id"])]
    selection["query_sha256"] = digest(_visible(cases))
    freeze_json(_directory(root) / "selection.json", selection)
    # JSON-normalized structures keep initial and reloaded calls identical.
    return read_json(_directory(root) / "selection.json")


def _case_index(cases, selection):
    indexed = _index((case for case in cases if case["cohort"] in COHORTS), "id", "evaluation query")
    keys = [_case_key(indexed[key]) for key in sorted(indexed)]
    if selection["case_keys"] != keys or selection["query_sha256"] != digest(_visible(indexed.values())):
        raise ValueError("Evaluation selection does not match frozen query membership/text")
    return indexed


def _pools_index(pools):
    rows = pools.values() if isinstance(pools, dict) else pools
    return _index(rows, "id", "candidate pool")


def freeze_semantic_selection(root, cases, pools, selection):
    """Select candidate analysis examples using frozen pools, before generation."""
    _case_index(cases, selection)
    pools = _pools_index(pools)
    seed = selection["seed"]
    used = set()
    items = []
    for cohort, slots in selection["cohorts"].items():
        for query in slots["audit_a"]:
            items.append({"stage": "A", "query_id": query, "subject_id": query})
    for cohort, cap in (("pilot", 8), ("extes", 4)):
        by_candidate = defaultdict(list)
        for query in selection["cohorts"][cohort]["rank"]:
            for candidate in pools[query]["candidates"]:
                by_candidate[candidate["id"]].append(query)
        ids = _order(by_candidate.keys() - used, seed, f"{cohort}-audit-b")[:cap]
        used.update(ids)
        for identifier in ids:
            query = _order(by_candidate[identifier], seed, f"{identifier}-audit-b-origin")[0]
            items.append({"stage": "B", "query_id": query, "subject_id": identifier})
    artifact = {"version": VERSION, "selection_sha256": digest(selection), "items": items,
                "methods": ["G", "M"], "targets_per_stage": {"ESConv": 8, "ExTES": 4}}
    freeze_json(_directory(root) / "semantic-selection.json", artifact)
    return artifact


def _write_package(root, kind, selection, packets, key, *, hidden=None, phase="initial"):
    directory = _directory(root) / kind / phase
    seed = selection["seed"]
    packets.sort(key=lambda packet: digest([seed, kind, packet["packet_id"]]))
    key.sort(key=lambda row: row["item_id"])
    schema = {
        "version": VERSION,
        "row": {"schema_version": VERSION, "item_id": "provided blind item ID",
                "ratings": "all named fields for this item kind", "rationale": "brief evidence-based reason",
                "evidence": [{"anchor": "query, candidate, response, A, or B", "turn_id": "query only",
                              "quote": "exact substring", "fields": ["field name"]}]},
        "values": {kind: {field: [*allowed, None] for field, allowed in fields.items()}
                   for kind, fields in FIELDS.items()},
    }
    freeze_text(directory / "rubric.md", RUBRIC)
    freeze_json(directory / "schema.json", schema)
    freeze_jsonl(directory / "blind.jsonl", packets)
    freeze_jsonl(directory / "private-key.jsonl", key)
    if hidden is not None:
        freeze_json(directory / "private-coverage.json", hidden)
    public_files = ("rubric.md", "schema.json", "blind.jsonl")
    manifest = {
        "version": VERSION, "kind": kind, "phase": phase, "selection_sha256": digest(selection),
        "packet_count": len(packets), "item_count": len(key),
        "public_files": {filename: file_hash(directory / filename) for filename in public_files},
        "private_key_sha256": file_hash(directory / "private-key.jsonl"),
        "private_coverage_sha256": file_hash(directory / "private-coverage.json") if hidden is not None else None,
    }
    freeze_json(directory / "manifest.json", manifest)
    return manifest


def export_ranking_packages(root, cases, pools, selection):
    """Expose the same candidate displays as the rankers, in separate blind order."""
    cases = _case_index(cases, selection)
    pools = _pools_index(pools)
    turns = _visible(cases.values())
    seed = selection["seed"]
    packets, key = [], []
    for slots in selection["cohorts"].values():
        for query in slots["rank"]:
            candidates = _index(pools[query]["candidates"], "id", "candidate")
            if len(candidates) != 8:
                raise ValueError(f"Ranking review requires 8 candidates for {query}")
            packet_id = _blind_id("q", seed, "ranking", query)
            items = []
            for identifier in _order(candidates, seed, f"{query}-blind-candidate"):
                item_id = _blind_id("c", packet_id, identifier)
                items.append({"item_id": item_id, "kind": "candidate", "candidate": candidates[identifier]["display"]})
                key.append({"item_id": item_id, "kind": "candidate", "candidate_id": identifier,
                            **_case_key(cases[query])})
            packets.append({"packet_id": packet_id, "visible_dialogue": turns[query], "items": items})
    return _write_package(root, "ranking", selection, packets, key)


def _results_index(cases, results):
    mapped = {}
    for row in results:
        if row["id"] not in cases:
            continue
        if row["method"] not in (*RANK_METHODS, "N0"):
            raise ValueError(f"Unexpected method in evaluation inputs: {row['method']}")
        identifier = (row["id"], row["method"])
        if identifier in mapped:
            raise ValueError(f"Duplicate inference row: {identifier}")
        mapped[identifier] = row
    return mapped


def _reply(outcomes, query, method):
    value = outcomes.get((query, method), {}).get("reply")
    return value if isinstance(value, str) and value.strip() else None


def _planned_comparisons(selection, query):
    comparisons = []
    for slots in selection["cohorts"].values():
        if query in slots["primary"]:
            comparisons.append(COMPARISONS[0])
        if query in slots["secondary"]:
            comparisons.extend((*COMPARISONS[1:], *SUPPLEMENTARY_REPLY))
    return comparisons


def _response_packet(case, turns, seed, outcomes, comparisons, *, swapped=False):
    query = case["id"]
    phase = "swap" if swapped else "reply"
    packet_id = _blind_id("q", seed, phase, query)
    response_text = {}
    pair_methods = defaultdict(list)
    structural = []
    for left, right in comparisons:
        left_text, right_text = _reply(outcomes, query, left), _reply(outcomes, query, right)
        entry = {"id": query, "left": left, "right": right}
        normal_packet = _blind_id("q", seed, "reply", query)
        if left_text is None or right_text is None:
            structural.append({**entry, "status": "missing_response"})
            if not swapped:
                for available in (left_text, right_text):
                    if available is not None:
                        response_text[_blind_id("r", normal_packet, available)] = available
            continue
        left_hash = _blind_id("r", normal_packet, left_text)
        right_hash = _blind_id("r", normal_packet, right_text)
        if swapped and left_hash == right_hash:
            structural.append({**entry, "status": "identical_response"})
            continue
        a, b = _order((left_hash, right_hash), seed, f"{normal_packet}-ab")
        if swapped:
            a, b = b, a
        response_text[left_hash] = left_text
        response_text[right_hash] = right_text
        if a == b:
            structural.append({**entry, "status": "identical_response", "response_id": a})
        else:
            pair_methods[a, b].append({**entry, "left_side": "A" if left_hash == a else "B"})
    refs = ({old: _blind_id("r", packet_id, value) for old, value in response_text.items()}
            if swapped else {old: old for old in response_text})
    packet = {"packet_id": packet_id, "visible_dialogue": turns,
              "responses": {refs[old]: value for old, value in response_text.items()}, "items": []}
    key = []
    if not swapped:
        for response_id in sorted(response_text):
            packet["items"].append({"item_id": response_id, "kind": "response", "response_id": response_id})
            methods = [method for method in ("N0", *RANK_METHODS)
                       if _reply(outcomes, query, method) == response_text[response_id]]
            key.append({"item_id": response_id, "kind": "response", "methods": methods, **_case_key(case)})
    for (a, b), methods in pair_methods.items():
        item_id = _blind_id("p", packet_id, refs[a], refs[b])
        packet["items"].append({"item_id": item_id, "kind": "comparison", "A": refs[a], "B": refs[b]})
        key.append({"item_id": item_id, "kind": "comparison", "comparisons": methods, **_case_key(case),
                    "original_item_id": _blind_id("p", _blind_id("q", seed, "reply", query), b, a)
                    if swapped else None})
    packet["items"].sort(key=lambda item: digest([seed, packet_id, item["item_id"]]))
    return packet, key, structural


def export_reply_packages(root, cases, results, selection):
    """Deduplicate byte-identical replies/comparisons within each query and preserve mappings."""
    cases = _case_index(cases, selection)
    outcomes = _results_index(cases, results)
    turns = _visible(cases.values())
    seed = selection["seed"]
    output = {}
    for phase, swapped in (("reply", False), ("swap", True)):
        packets, key, structural = [], [], []
        ids = {query for slots in selection["cohorts"].values() for query in slots["swap" if swapped else "primary"]}
        for query in sorted(ids):
            packet, mapped, known = _response_packet(
                cases[query], turns[query], seed, outcomes,
                [COMPARISONS[0]] if swapped else _planned_comparisons(selection, query), swapped=swapped,
            )
            if packet["items"]:
                packets.append(packet)
                key.extend(mapped)
            structural.extend(known)
        output[phase] = _write_package(root, phase, selection, packets, key, hidden=structural)
    return output


def export_semantic_packages(root, cases, pools, selection, audit, analyses):
    """Blind normalized stage outputs keyed by (method, stage, subject_id)."""
    cases = _case_index(cases, selection)
    pools = _pools_index(pools)
    if audit["selection_sha256"] != digest(selection):
        raise ValueError("Semantic selection does not match evaluation selection")
    lookup = _index(
        ({**row, "lookup_key": (row["method"], row["stage"], row["subject_id"])} for row in analyses),
        "lookup_key", "stage analysis",
    )
    turns = _visible(cases.values())
    packets, key, missing = [], [], []
    for slot in audit["items"]:
        query, stage, subject = (slot["query_id"], slot["stage"], slot["subject_id"])
        for method in audit["methods"]:
            analysis = lookup.get((method, stage, subject), {})
            value = analysis.get("analysis")
            entry = {"stage": stage, "subject_id": subject, "method": method, **_case_key(cases[query]),
                     "parse_status": analysis.get("parse_status")}
            if value is None:
                missing.append(entry)
                continue
            packet_id = _blind_id("q", selection["seed"], "semantic", stage, subject, method)
            item_id = _blind_id("s", packet_id)
            item = {"item_id": item_id, "kind": "analysis", "stage": stage, "analysis": value}
            if stage == "B":
                item["candidate"] = next(row["display"] for row in pools[query]["candidates"] if row["id"] == subject)
            packets.append({"packet_id": packet_id, "visible_dialogue": turns[query] if stage == "A" else [],
                            "items": [item]})
            key.append({"item_id": item_id, "kind": "analysis", **entry})
    return _write_package(root, "semantic", selection, packets, key, hidden=missing)


def _package(root, kind, phase="initial"):
    directory = _directory(root) / kind / phase
    manifest = read_json(directory / "manifest.json")
    if (manifest["version"] != VERSION or manifest["kind"] != kind or manifest["phase"] != phase
            or file_hash(directory / "private-key.jsonl") != manifest["private_key_sha256"]
            or (manifest["private_coverage_sha256"] is not None
                and file_hash(directory / "private-coverage.json") != manifest["private_coverage_sha256"])
            or any(file_hash(directory / name) != expected for name, expected in manifest["public_files"].items())):
        raise ValueError(f"Frozen {kind} {phase} blind package changed")
    packets = read_jsonl(directory / "blind.jsonl")
    key = _index(read_jsonl(directory / "private-key.jsonl"), "item_id", "blind key item")
    items = _index(
        ({**item, "packet": packet} for packet in packets for item in packet["items"]), "item_id", "blind review item",
    )
    if set(items) != set(key):
        raise ValueError(f"Blind {kind} items differ from mapping")
    return directory, manifest, items, key


def _nonempty(value):
    return isinstance(value, str) and bool(value.strip())


def _has_conflicts(value):
    if isinstance(value, dict):
        return bool(getattr(value, "conflicts", ())) or any(_has_conflicts(item) for item in value.values())
    return isinstance(value, list) and any(_has_conflicts(item) for item in value)


def _allowed(value, allowed):
    return value is None or any(type(value) is type(option) and value == option for option in allowed)


def _evidence_anchors(item):
    packet = item["packet"]
    lookup = {}
    if item["kind"] == "response":
        lookup["response"] = packet["responses"][item["response_id"]]
    elif item["kind"] == "comparison":
        lookup.update({side: packet["responses"][item[side]] for side in ("A", "B")})
    elif "candidate" in item:
        lookup["candidate"] = item["candidate"]
    return lookup


def _validate_review(row, item):
    if (_has_conflicts(row) or set(row) != {"schema_version", "item_id", "ratings", "rationale", "evidence"}
            or row["schema_version"] != VERSION or not _nonempty(row["rationale"])):
        raise ValueError("invalid_row_schema")
    fields = FIELDS[item["kind"]]
    required = set(item.get("adjudicate_fields", fields))
    ratings = row["ratings"]
    if (not isinstance(ratings, dict) or set(ratings) != required
            or any(not _allowed(value, fields[field]) for field, value in ratings.items())):
        raise ValueError("missing_or_invalid_ratings")
    if not isinstance(row["evidence"], list):
        raise ValueError("invalid_evidence_list")
    lines = _evidence_anchors(item)
    query = {turn["id"]: turn for turn in item["packet"]["visible_dialogue"]}
    grounded = defaultdict(set)
    for evidence in row["evidence"]:
        if not isinstance(evidence, dict) or not {"anchor", "quote", "fields"}.issubset(evidence):
            raise ValueError("invalid_evidence_item")
        anchor, quote, linked = (evidence[key] for key in ("anchor", "quote", "fields"))
        if (not _nonempty(anchor) or not _nonempty(quote) or not isinstance(linked, list) or not linked
                or any(not isinstance(field, str) or field not in required for field in linked)):
            raise ValueError("invalid_evidence_item")
        if anchor == "query":
            turn_id = evidence.get("turn_id")
            turn = query.get(turn_id) if isinstance(turn_id, str) else None
            if set(evidence) != {"anchor", "quote", "fields", "turn_id"} or turn is None or quote not in turn["text"]:
                raise ValueError("query_evidence_not_found")
            anchor = "user" if turn["speaker"] == "user" else "supporter"
        elif set(evidence) != {"anchor", "quote", "fields"} or quote not in lines.get(anchor, ""):
            raise ValueError("material_evidence_not_found")
        for field in linked:
            grounded[field].add(anchor)
    if any(value is not None for value in ratings.values()) and not grounded:
        raise ValueError("missing_substantive_evidence")
    material = "candidate" if item["kind"] == "candidate" else "response"
    required_anchors = {
        "overrides_choice_or_refusal": {"user", material},
        "practical_conflict": {"user", material},
        "premature_pressure": {"user", material},
        "omits_key_concern": {"user"},
        "fabricates_fact_or_tension": {material},
        "overclarifies": {material},
    }
    for field in required & required_anchors.keys():
        if ratings[field] is True and not required_anchors[field].issubset(grounded[field]):
            raise ValueError(f"missing_positive_flag_evidence:{field}")
    winner = ratings.get("winner")
    if winner in {"A", "B"} and winner not in grounded["winner"]:
        raise ValueError("missing_winner_reply_evidence")
    return row


def review_submission(root, kind, manifest_path, *, phase="initial"):
    """Validate a frozen-package submission, preserving invalid and missing row counts."""
    _, package, items, _ = _package(root, kind, phase)
    if manifest_path is None:
        return {"origin": None, "valid": {}, "invalid": {}, "errors": []}
    manifest_path = Path(manifest_path)
    supplied = read_json(manifest_path)
    if (supplied.get("schema_version") != VERSION
            or supplied.get("package_sha256") != package["public_files"]["blind.jsonl"]
            or any(not _nonempty(supplied.get(field)) for field in ("reviewer_id", "model_id", "run_id"))
            or supplied.get("blind_to_methods") is not True
            or supplied.get("blind_to_other_reviews") is not (phase == "initial")
            or not isinstance(supplied.get("files"), dict)
            or any(Path(name).name != name or not _nonempty(hash_value)
                   for name, hash_value in supplied["files"].items())):
        raise ValueError(f"Invalid review submission manifest: {manifest_path}")
    origin = {
        **supplied, "manifest_path": str(manifest_path.resolve()), "manifest_sha256": file_hash(manifest_path),
    }
    valid, invalid, errors, seen = {}, {}, [], set()
    for filename, hash_value in sorted(supplied["files"].items()):
        path = manifest_path.parent / filename
        if file_hash(path) != hash_value:
            raise ValueError(f"Review contents differ from submission manifest: {path}")
        with path.open(encoding="utf-8") as handle:
            for line_no, raw in enumerate(handle, 1):
                if not raw.strip():
                    continue
                identifier = None
                try:
                    row, _ = load_object(raw)
                    identifier = row.get("item_id")
                    if not _nonempty(identifier) or identifier not in items:
                        raise ValueError("unknown_or_absent_item_id")
                    if identifier in seen:
                        valid.pop(identifier, None)
                        raise ValueError("duplicate_review_item")
                    seen.add(identifier)
                    valid[identifier] = _validate_review(row, items[identifier])
                except ValueError as error:
                    issue = {"file": filename, "line": line_no, "item_id": identifier, "reason": str(error)}
                    errors.append(issue)
                    if _nonempty(identifier) and identifier in items:
                        invalid[identifier] = issue
    return {"origin": origin, "valid": valid, "invalid": invalid, "errors": errors}


def _unique_review_runs(*submissions):
    origins = [submission["origin"] for submission in submissions if submission["origin"]]
    for field in ("reviewer_id", "run_id"):
        if len({origin[field] for origin in origins}) != len(origins):
            raise ValueError(f"Reviews and adjudication require distinct {field} values")


def _disagreements(left, right, item_id):
    a, b = left["valid"].get(item_id), right["valid"].get(item_id)
    if a is None or b is None:
        return []
    return [field for field in a["ratings"] if a["ratings"][field] != b["ratings"][field]]


def _validate_tag(tag):
    if not _nonempty(tag) or Path(tag).name != tag or tag in {".", "..", "initial"}:
        raise ValueError("Provide a distinct evaluation result tag")


def prepare_adjudication(root, kind, selection, reviewer_a, reviewer_b, *, tag="agent-v1"):
    """Export a fresh package with only disagreements, preserving method blindness."""
    _validate_tag(tag)
    _, manifest, items, key = _package(root, kind)
    if manifest["selection_sha256"] != digest(selection):
        raise ValueError(f"Frozen {kind} package does not match selection")
    left, right = (review_submission(root, kind, path) for path in (reviewer_a, reviewer_b))
    _unique_review_runs(left, right)
    packets, mapped = {}, []
    for item_id, item in items.items():
        fields = _disagreements(left, right, item_id)
        if not fields:
            continue
        original = item["packet"]
        packet_id = original["packet_id"]
        packet = packets.setdefault(packet_id, {**original, "items": []})
        piece = {field: value for field, value in item.items() if field != "packet"}
        piece["adjudicate_fields"] = fields
        piece["prior_reviews"] = [left["valid"][item_id], right["valid"][item_id]]
        packet["items"].append(piece)
        mapped.append(key[item_id])
    return _write_package(root, kind, selection, list(packets.values()), mapped, phase=f"adjudication-{tag}",
                          hidden={"submitted_manifest_hashes": [
                              (entry["origin"] or {}).get("manifest_sha256") for entry in (left, right)
                          ]})


def consolidate_reviews(root, kind, selection, reviewer_a=None, reviewer_b=None, adjudicator=None, *,
                        tag="agent-v1"):
    """Publish valid consensus and adjudicated fields with unchanged raw review references."""
    _validate_tag(tag)
    _, manifest, items, key = _package(root, kind)
    if manifest["selection_sha256"] != digest(selection):
        raise ValueError(f"Frozen {kind} package does not match selection")
    left, right = (review_submission(root, kind, path) for path in (reviewer_a, reviewer_b))
    decision = {"origin": None, "valid": {}, "invalid": {}, "errors": []}
    if adjudicator is not None:
        prepare_adjudication(root, kind, selection, reviewer_a, reviewer_b, tag=tag)
        decision = review_submission(root, kind, adjudicator, phase=f"adjudication-{tag}")
    _unique_review_runs(left, right, decision)
    rows = []
    for item_id, item in items.items():
        a, b, chosen = (submission["valid"].get(item_id) for submission in (left, right, decision))
        adjudicated = (chosen or {}).get("ratings", {})
        origins = tuple((submission["origin"] or {}).get("run_id") for submission in (left, right, decision))
        verdicts = {}
        for field in FIELDS[item["kind"]]:
            value, provenance = None, None
            if a is None or b is None:
                status = ("invalid_review" if item_id in left["invalid"] or item_id in right["invalid"]
                          else "missing_independent_review")
            elif a["ratings"][field] == b["ratings"][field]:
                value, provenance = a["ratings"][field], "agent_consensus"
                status = "reviewer_unknown" if value is None else "observed"
            elif field in adjudicated:
                value, provenance = adjudicated[field], "agent_adjudicated"
                status = "adjudicator_unknown" if value is None else "observed"
            else:
                status = "invalid_adjudication" if item_id in decision["invalid"] else "unresolved_disagreement"
            verdicts[field] = {"value": value, "status": status, "annotation_origin": provenance}
        rows.append({**key[item_id], "schema_version": VERSION, "verdicts": verdicts,
                     "independent_reviews": [a, b], "adjudication": chosen,
                     "review_run_ids": list(origins)})
    directory = _directory(root) / tag
    freeze_jsonl(directory / f"{kind}-labels.jsonl", rows)
    freeze_json(directory / f"{kind}-submissions.json", {
        "schema_version": VERSION, "blind_package_sha256": manifest["public_files"]["blind.jsonl"],
        "labels_sha256": file_hash(directory / f"{kind}-labels.jsonl"),
        "submissions": [{**{key: submission[key] for key in ("origin", "errors")},
                         "valid_count": len(submission["valid"]), "invalid_count": len(submission["invalid"])}
                        for submission in (left, right, decision)],
    })
    return rows


def _observed(rows, field):
    return (rows or {}).get("verdicts", {}).get(
        field, {"value": None, "status": "missing_independent_review", "annotation_origin": None},
    )


def _labels(root, tag, kind, selection):
    directory = _directory(root) / kind / "initial"
    output = _directory(root) / tag / f"{kind}-labels.jsonl"
    if not (directory / "manifest.json").exists():
        if output.exists():
            raise ValueError(f"Labels without a frozen {kind} package")
        return {}, {}, {}
    _, manifest, _, key = _package(root, kind)
    if manifest["selection_sha256"] != digest(selection):
        raise ValueError(f"Frozen {kind} package does not match selection")
    if not output.exists():
        return key, {}, {}
    submitted = read_json(output.with_name(f"{kind}-submissions.json"))
    if (submitted["blind_package_sha256"] != manifest["public_files"]["blind.jsonl"]
            or submitted["labels_sha256"] != file_hash(output)):
        raise ValueError(f"{kind} label provenance differs from the frozen package")
    rows = _index(read_jsonl(output), "item_id", "final label")
    if set(rows) != set(key) or any(
        any(row[field] != expected for field, expected in key[item_id].items()) for item_id, row in rows.items()
    ):
        raise ValueError(f"{kind} labels differ from the frozen package mapping")
    return key, rows, submitted


def _number(value):
    return float(value) if type(value) in (bool, int, float) else None


def _values(rows):
    return [value for row in rows if (value := _number(row)) is not None]


def _mean(values):
    return mean(values) if values else None


def _summary(family, source, group, metric, values, *, reasons=None, numerator=None, notes=""):
    known = _values(values)
    return {"family": family, "source": source, "group": group, "metric": metric,
            "value": _mean(known), "denominator": len(known), "expected": len(values),
            "numerator": sum(known) if numerator is None else numerator,
            "unknown": len(values) - len(known), "exclusions": dict(reasons or {}), "notes": notes}


def _paired(source, comparison, metric, rows, draws, seed, *, notes=""):
    """Bootstrap equally weighted source clusters of within-source differences."""
    groups = defaultdict(list)
    reasons = Counter()
    source_ids = set()
    for source_id, left, right, reason in rows:
        source_ids.add(source_id)
        a, b = _number(left), _number(right)
        if a is None or b is None:
            reasons[reason or "incomplete_pair"] += 1
        else:
            groups[source_id].append(a - b)
    values = [mean(groups[source_id]) for source_id in sorted(groups)]
    interval = (None, None)
    if len(values) >= 2:
        randomizer = random.Random(seed)
        with_samples = sorted(sum(randomizer.choices(values, k=len(values))) / len(values) for _ in range(draws))
        interval = tuple(with_samples[round((draws - 1) * quantile)] for quantile in (0.025, 0.975))
    return {"source": source, "comparison": comparison, "metric": metric, "effect": _mean(values),
            "ci95_low": interval[0], "ci95_high": interval[1], "valid_pairs": sum(map(len, groups.values())),
            "planned_pairs": len(rows), "valid_sources": len(groups), "planned_sources": len(source_ids),
            "exclusions": dict(reasons), "notes": notes}


def _dcg(grades):
    return sum((2**grade - 1) / log2(index + 2) for index, grade in enumerate(grades[:3]))


def _rankings(results, pools, query):
    candidates = {candidate["id"] for candidate in pools[query]["candidates"]}
    rows = {}
    for method in RANK_METHODS:
        row = results.get((query, method), {})
        ranking = row.get("ranking")
        if ranking is None:
            continue
        if not isinstance(ranking, list) or len(ranking) != 8 or set(ranking) != candidates:
            raise ValueError(f"Outcomes contain invalid full ranking: {query}, {method}")
        if row.get("selected_ids", ranking[:3]) != ranking[:3]:
            raise ValueError(f"Outcome's selected cases differ from its ranking: {query}, {method}")
        rows[method] = (ranking, bool(row.get("fallback")))
    return rows


def _rank_metrics(cases, pools, outcomes, selection, rank_key, rank_labels):
    grades = {
        (key["id"], key["candidate_id"]): _observed(rank_labels.get(item_id), "fit")
        for item_id, key in rank_key.items()
    }
    metrics, comparisons = [], []
    for cohort, slots in selection["cohorts"].items():
        source = COHORTS[cohort]
        chosen = [query for query in slots["rank"] if query in pools]
        labels = {query: {candidate["id"]: grades.get((query, candidate["id"]), _observed(None, "fit"))
                         for candidate in pools[query]["candidates"]} for query in chosen}
        all_labels = [entry["value"] for rows in labels.values() for entry in rows.values()]
        missing_labels = Counter(entry["status"] for rows in labels.values() for entry in rows.values()
                                 if entry["value"] is None)
        missing_labels["missing_pool"] = 8 * (len(slots["rank"]) - len(chosen))
        all_labels.extend([None] * missing_labels["missing_pool"])
        metrics.append(_summary("ranking", source, "candidate_pool", "fit_grade_0_2", all_labels,
                                reasons=missing_labels))
        raw_grades = {query: {candidate: entry["value"] for candidate, entry in rows.items()}
                      for query, rows in labels.items()}
        for metric, minimum in (("pool_has_fit_grade_2", 2), ("pool_has_any_useful_grade", 1)):
            values, reasons = [], Counter()
            for query in slots["rank"]:
                observed = raw_grades.get(query, {}).values()
                if any(value is not None and value >= minimum for value in observed):
                    values.append(True)
                elif len(observed) == 8 and None not in observed:
                    values.append(False)
                else:
                    values.append(None)
                    reasons["missing_pool" if query not in pools else "incomplete_candidate_labels"] += 1
            metrics.append(_summary("ranking", source, "candidate_pool", metric, values, reasons=reasons))
        pool_complete = [None not in raw_grades[query].values() if query in raw_grades else False
                         for query in slots["rank"]]
        metrics.append(_summary("ranking", source, "candidate_pool", "complete_label_coverage", pool_complete))
        all_zero = [not any(raw_grades[query].values()) if complete else None
                    for query, complete in zip(slots["rank"], pool_complete, strict=True)]
        metrics.append(_summary("ranking", source, "candidate_pool", "all_grades_zero", all_zero))
        ranks = {query: _rankings(outcomes, pools, query) for query in chosen}
        stats = {}
        for method in RANK_METHODS:
            ndcg_reasons, mismatch_reasons = Counter(), Counter()
            mismatches = []
            for query in slots["rank"]:
                actual = ranks.get(query, {}).get(method)
                ndcg, rate, top3 = None, None, [None] * 3
                if actual is None:
                    reason = "missing_pool" if query not in pools else "missing_ranking"
                    mismatch_reasons[reason] += 3
                else:
                    grade_map = raw_grades[query]
                    top3 = [grade_map[identifier] for identifier in actual[0][:3]]
                    mismatch_reasons.update(labels[query][identifier]["status"] for identifier in actual[0][:3]
                                            if grade_map[identifier] is None)
                    if None not in top3:
                        rate = top3.count(0) / 3
                    if None in grade_map.values():
                        reason = "incomplete_candidate_labels"
                    elif not any(grade_map.values()):
                        reason = "all_grades_zero"
                    else:
                        reason = None
                        ndcg = _dcg(top3) / _dcg(sorted(grade_map.values(), reverse=True))
                if reason:
                    ndcg_reasons[reason] += 1
                mismatches.extend(value == 0 if value is not None else None for value in top3)
                stats[query, method] = {"ndcg_at_3": ndcg, "top3_incompatible_full_query": rate, "reason": reason}
            metrics.append(_summary("ranking", source, method, "ndcg_at_3",
                                    [stats[query, method]["ndcg_at_3"] for query in slots["rank"]],
                                    reasons=ndcg_reasons))
            metrics.append(_summary("ranking", source, method, "top3_incompatible_slot_rate", mismatches,
                                    reasons=mismatch_reasons))
            successes = [query for query in chosen if method in ranks[query] and not ranks[query][method][1]]
            metrics.append(_summary("diagnostic", source, method, "ndcg_at_3_nonfallback",
                                    [stats[query, method]["ndcg_at_3"] for query in successes],
                                    notes="Only executed nonfallback rankings; the full cohort remains the main analysis."))
        for left, right in RANK_COMPARISONS:
            comparison = f"{left}/{right}"
            for metric in ("ndcg_at_3", "top3_incompatible_full_query"):
                rows = [(cases[query]["source_dialogue_id"], stats[query, left][metric], stats[query, right][metric],
                         stats[query, left]["reason"] or stats[query, right]["reason"])
                        for query in slots["rank"]]
                comparisons.append(_paired(source, comparison, metric, rows, selection["bootstrap_draws"],
                                           selection["seed"], notes="Descriptive additional contrast." if
                                           (left, right) == ("M", "D") else ""))
            for metric in ("top3_set_changed", "top3_order_changed", "full_ranking_changed", "top3_jaccard"):
                rows = []
                for query in slots["rank"]:
                    actual = ranks.get(query, {})
                    value = None
                    if left in actual and right in actual:
                        first, second = actual[left][0], actual[right][0]
                        top_first, top_second = set(first[:3]), set(second[:3])
                        value = {"top3_set_changed": top_first != top_second,
                                 "top3_order_changed": first[:3] != second[:3],
                                 "full_ranking_changed": first != second,
                                 "top3_jaccard": len(top_first & top_second) / len(top_first | top_second)}[metric]
                    rows.append((cases[query]["source_dialogue_id"], value, 0, "missing_ranking"))
                comparisons.append(_paired(source, comparison, metric, rows, selection["bootstrap_draws"],
                                           selection["seed"], notes="Structural contrast on the frozen ranking subset."))
    return metrics, comparisons


def _response_metrics(cases, outcomes, selection, reply_key, reply_labels):
    pairs, responses = {}, {}
    for item_id, key in reply_key.items():
        if key["kind"] == "response":
            for method in key["methods"]:
                responses[key["id"], method] = reply_labels.get(item_id)
        if key["kind"] == "comparison":
            for mapping in key["comparisons"]:
                pairs[key["id"], mapping["left"], mapping["right"]] = (
                    mapping["left_side"], _observed(reply_labels.get(item_id), "winner"),
                )
    metrics, paired, raw_cases = [], [], []
    for cohort, slots in selection["cohorts"].items():
        source = COHORTS[cohort]
        for method in ("N0", *RANK_METHODS):
            queries = slots["primary"] if method in {"M", "P"} else slots["secondary"]
            for field in FIELDS["response"]:
                values, reasons = [], Counter()
                for query in queries:
                    verdict = _observed(responses.get((query, method)), field)
                    values.append(verdict["value"])
                    if verdict["value"] is None:
                        status = verdict["status"] if _reply(outcomes, query, method) else "missing_response"
                        reasons[status] += 1
                metrics.append(_summary("response", source, method, field, values, reasons=reasons))
        for left, right in (*COMPARISONS, *SUPPLEMENTARY_REPLY):
            comparison = f"{left}/{right}"
            queries = slots["primary"] if (left, right) == COMPARISONS[0] else slots["secondary"]
            known, reasons, winner_rows, distinct_reviewed, structural_ties = Counter(), Counter(), [], 0, 0
            for query in queries:
                a, b = _reply(outcomes, query, left), _reply(outcomes, query, right)
                origin = None
                if a is None or b is None:
                    status, score = "missing_response", None
                elif a == b:
                    status, score, origin = "identical_response", 0.5, "byte_identical"
                    structural_ties += 1
                else:
                    left_side, verdict = pairs.get((query, left, right), (None, _observed(None, "winner")))
                    status, origin = verdict["status"], verdict["annotation_origin"]
                    winner = verdict["value"]
                    score = None if winner is None else 0.5 if winner == "tie" else float(winner == left_side)
                    distinct_reviewed += score is not None
                outcome = {1.0: "win", 0.5: "tie", 0.0: "loss"}.get(score)
                if outcome is not None:
                    known[outcome] += 1
                else:
                    reasons[status] += 1
                winner_rows.append((cases[query]["source_dialogue_id"], score, 0.5, status))
                raw_cases.append({**_case_key(cases[query]), "comparison": comparison, "outcome": outcome,
                                  "status": status, "annotation_origin": origin})
            result = _paired(source, comparison, "tie_adjusted_win_rate_minus_half", winner_rows,
                             selection["bootstrap_draws"], selection["seed"],
                             notes=("Supplementary M/D on the fixed secondary subset. " if (left, right) in SUPPLEMENTARY_REPLY else "")
                             + "Observed pairs include structural ties; effect unavailable without a rated distinct pair.")
            if not distinct_reviewed:
                result.update({"effect": None, "ci95_low": None, "ci95_high": None})
            result.update({"wins": known["win"], "ties": known["tie"], "losses": known["loss"],
                           "distinct_reviewed_pairs": distinct_reviewed, "identical_response_ties": structural_ties,
                           "tie_adjusted_win_rate": result["effect"] + 0.5 if result["effect"] is not None else None})
            paired.append(result)
            for field in FIELDS["response"]:
                metric_rows = []
                for query in queries:
                    first = _observed(responses.get((query, left)), field)
                    second = _observed(responses.get((query, right)), field)
                    status = first["status"] if first["value"] is None else second["status"]
                    if _reply(outcomes, query, left) is None or _reply(outcomes, query, right) is None:
                        status = "missing_response"
                    metric_rows.append((cases[query]["source_dialogue_id"], first["value"], second["value"], status))
                paired.append(_paired(source, comparison, field, metric_rows, selection["bootstrap_draws"],
                                      selection["seed"]))
    return metrics, paired, raw_cases


def _reliability(kind, key, labels):
    output = []
    by_group = defaultdict(list)
    for item_id, item in key.items():
        by_group[item["source"], item["kind"]].append(labels.get(item_id, {}))
    for (source, group), rows in sorted(by_group.items()):
        for field in FIELDS[group]:
            observed = []
            unknown, issues = Counter(), Counter()
            for label in rows:
                a, b = label.get("independent_reviews", [None, None])
                if a is not None and b is not None:
                    first, second = a["ratings"][field], b["ratings"][field]
                    if first is None or second is None:
                        unknown["either_reviewer_unknown"] += 1
                    else:
                        observed.append((first, second))
                else:
                    unknown["both_valid_reviews_unavailable"] += 1
                status = _observed(label, field)["status"]
                if status != "observed":
                    issues[status] += 1
            agreements = [a == b for a, b in observed]
            agreement_row = _summary("reliability", source, f"{kind}/{group}", f"{field}_exact_agreement",
                                     [*agreements, *([None] * sum(unknown.values()))], reasons=unknown,
                                     notes="Both independent reviews valid and both ratings known.")
            output.append(agreement_row)
            n = len(observed)
            chance = 1
            if n:
                marginal_a = Counter(a for a, _ in observed)
                marginal_b = Counter(b for _, b in observed)
                chance = sum(marginal_a[value] * marginal_b[value] for value in marginal_a) / n**2
            kappa = (agreement_row["value"] - chance) / (1 - chance) if chance < 1 else None
            output.append({**agreement_row, "metric": f"{field}_cohen_kappa", "value": kappa, "numerator": None,
                           "notes": "Chance correction undefined without variation or comparable ratings."})
            output.append(_summary("reliability", source, f"{kind}/{group}", f"{field}_final_coverage",
                                   [_observed(label, field)["status"] == "observed" for label in rows],
                                   reasons=issues, notes="Consensus or adjudication with an observed final rating."))
    return output


def _swap_metrics(root, selection, swap, reply):
    key, labels, provenance = swap
    _, originals, original_provenance = reply
    rows = []
    if key:
        matched = []
        first = original_provenance.get("submissions", [])
        second = provenance.get("submissions", [])
        for i, a in enumerate(first[:2]):
            origin = a["origin"]
            if origin is None:
                continue
            for j, b in enumerate(second[:2]):
                swapped_origin = b["origin"]
                if (swapped_origin and origin["reviewer_id"] == swapped_origin["reviewer_id"]
                        and origin["model_id"] == swapped_origin["model_id"]):
                    matched.append((origin["reviewer_id"], i, j))
    else:
        matched = []
    directory = _directory(root) / "swap" / "initial"
    capacity = Counter()
    if (directory / "manifest.json").exists():
        for entry in read_json(directory / "private-coverage.json"):
            capacity[entry["id"], entry["status"]] += 1
    for cohort, slots in selection["cohorts"].items():
        source = COHORTS[cohort]
        group = {item_id: entry for item_id, entry in key.items() if entry["source"] == source}
        rows.append(_summary(
            "position_bias", source, "M/P", "distinct_swap_pairs_exported",
            [True] * len(group) + [False] * (len(slots["swap"]) - len(group)),
            reasons=Counter(status for query, status in capacity if query in slots["swap"]),
            notes="Uses fixed swap slots. Identical replies and missing outputs are structurally non-informative.",
        ))
        if not matched:
            matched_for_source = [("same_reviewer_unavailable", None, None)]
        else:
            matched_for_source = matched
        for reviewer, i, j in matched_for_source:
            same, picks_a, decisive = [], [], []
            for item_id, entry in group.items():
                original = originals.get(entry["original_item_id"], {}).get("independent_reviews", [None, None])
                switched = labels.get(item_id, {}).get("independent_reviews", [None, None])
                a = (original[i] or {}).get("ratings", {}).get("winner") if i is not None else None
                b = (switched[j] or {}).get("ratings", {}).get("winner") if j is not None else None
                if a is None or b is None:
                    same.append(None)
                    decisive.append(None)
                    picks_a.extend([None, None])
                    continue
                same.append(a == {"A": "B", "B": "A", "tie": "tie"}[b])
                decisive.append(a != "tie" and b != "tie")
                picks_a.extend(None if choice == "tie" else choice == "A" for choice in (a, b))
            rows.append(_summary("position_bias", source, reviewer, "same_content_choice_after_swap", same,
                                 notes="Maps B to A and A to B for the repeated judgment. Ties can agree."))
            rows.append(_summary("position_bias", source, reviewer, "both_presentations_decisive", decisive))
            rows.append(_summary("position_bias", source, reviewer, "first_position_rate_when_decisive", picks_a,
                                 notes="Denominator counts decisive readings with both presentations observable."))
    return rows


def _semantic_metrics(root, key, labels):
    directory = _directory(root) / "semantic" / "initial"
    if not (directory / "manifest.json").exists():
        return []
    missing = read_json(directory / "private-coverage.json")
    groups = defaultdict(list)
    for item_id, item in key.items():
        groups[item["source"], item["stage"], item["method"]].append(labels.get(item_id, {}))
    for item in missing:
        groups[item["source"], item["stage"], item["method"]].append(None)
    rows = []
    for (source, stage, method), group in sorted(groups.items()):
        for field in FIELDS["analysis"]:
            values, reasons = [], Counter()
            for label in group:
                entry = _observed(label, field)
                values.append(entry["value"])
                if entry["value"] is None:
                    reasons[entry["status"] if label is not None else "missing_analysis"] += 1
            rows.append(_summary("semantic_audit", source, f"{method}/{stage}", field, values, reasons=reasons))
    return rows


def _write_csv(path, rows):
    handle = io.StringIO(newline="")
    writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(field for row in rows for field in row)),
                            lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({key: json.dumps(value, sort_keys=True, ensure_ascii=False)
                         if isinstance(value, (dict, list)) else value for key, value in row.items()})
    freeze_text(path, handle.getvalue())


def write_metrics(root, cases, pools, results, selection, *, tag="agent-v1", publish=False):
    """Write CSVs with fixed denominators even when all review labels are unavailable."""
    _validate_tag(tag)
    cases = _case_index(cases, selection)
    pools = _pools_index(pools)
    outcomes = _results_index(cases, results)
    packages = {kind: _labels(root, tag, kind, selection) for kind in ("ranking", "reply", "swap", "semantic")}
    rank_metrics, rank_pairs = _rank_metrics(cases, pools, outcomes, selection, *packages["ranking"][:2])
    reply_metrics, reply_pairs, pair_details = _response_metrics(cases, outcomes, selection, *packages["reply"][:2])
    reliability = [metric for kind, (key, labels, _) in packages.items() for metric in _reliability(kind, key, labels)]
    swaps = _swap_metrics(root, selection, packages["swap"], packages["reply"])
    semantic = _semantic_metrics(root, *packages["semantic"][:2])
    metrics, paired = [*rank_metrics, *reply_metrics, *semantic, *reliability, *swaps], [*rank_pairs, *reply_pairs]
    directory = Path(root) if publish else _directory(root) / tag
    _write_csv(directory / "metrics.csv", metrics)
    _write_csv(directory / "paired_comparisons.csv", paired)
    freeze_jsonl(directory / "reply_pair_outcomes.jsonl", pair_details)
    freeze_json(directory / "evaluation-manifest.json", {
        "schema_version": VERSION, "selection_sha256": digest(selection), "tag": tag,
        "provenance": {kind: (package[2] or {}).get("submissions") for kind, package in packages.items()},
        "result_table_sha256": digest(list(outcomes.values())), "candidate_pool_sha256": digest(pools),
        "metrics_sha256": file_hash(directory / "metrics.csv"),
        "paired_comparisons_sha256": file_hash(directory / "paired_comparisons.csv"),
    })
    return {"metrics": metrics, "paired_comparisons": paired, "directory": str(directory)}


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(required=True, dest="command")
    for command in ("validate", "adjudicate", "consolidate"):
        subparser = subparsers.add_parser(command)
        subparser.add_argument("--root", type=Path, required=True)
        subparser.add_argument("--kind", choices=("ranking", "reply", "swap", "semantic"), required=True)
        subparser.add_argument("--tag", default="agent-v1")
        if command == "validate":
            subparser.add_argument("--manifest", type=Path, required=True)
            subparser.add_argument("--adjudicator", action="store_true")
        else:
            subparser.add_argument("--first", type=Path)
            subparser.add_argument("--second", type=Path)
            if command == "consolidate":
                subparser.add_argument("--adjudicator", type=Path)
    args = parser.parse_args(argv)
    if args.command == "validate":
        phase = f"adjudication-{args.tag}" if args.adjudicator else "initial"
        result = review_submission(args.root, args.kind, args.manifest, phase=phase)
        print(json.dumps({"valid": len(result["valid"]), "invalid": len(result["invalid"]),
                          "errors": result["errors"]}, ensure_ascii=False))
    else:
        selection = read_json(_directory(args.root) / "selection.json")
        if args.command == "adjudicate":
            result = prepare_adjudication(args.root, args.kind, selection, args.first, args.second, tag=args.tag)
            print(json.dumps(result, ensure_ascii=False))
        else:
            result = consolidate_reviews(args.root, args.kind, selection, args.first, args.second,
                                         args.adjudicator, tag=args.tag)
            print(json.dumps({"consolidated_rows": len(result)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
