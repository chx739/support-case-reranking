"""Verify frozen support-fit requests from raw outputs and visible sources."""

from ..runtime import prompt_messages
from .runner import _record


def replay_parsed(load, check, row, namespace, prompt, parse, budget, *, merge=None):
    first = load(row["first_request"])
    check(first, prompt_messages(prompt()), namespace, budget)
    initial = parse(first["raw"])
    if bool(initial["error"]) != bool(row["repair_request"]):
        raise ValueError(f"Repair policy differed for {namespace}.")
    repair = None
    result = initial
    if row["repair_request"]:
        repair = load(row["repair_request"])
        # Persisted summary objects sort keys. The frozen prompt used the parser's
        # insertion order in repair_fields and the final ranker's JSON sidecars.
        reason = {"raw": first["raw"], "error": initial["error"], "field_errors": initial.get("field_errors")}
        check(repair, prompt_messages(prompt(repair=reason)), namespace + "/repair", budget)
        patched = parse(repair["raw"])
        result = merge(initial, patched) if merge is not None else patched
    recorded = _record(first, repair, initial, result)
    if any(row[key] != value for key, value in recorded.items()):
        raise ValueError(f"Recorded parse output differs from replay for {namespace}.")
    return result, 1 + (repair is not None)
