"""V2 ranking validates permutations separately from optional explanations."""

from collections import Counter
from pathlib import Path

from ..io import digest, file_hash, freeze_json, freeze_jsonl, read_json, read_jsonl
from ..state import load_object, text
from .methods import SLOTS
from .standard_benchmark import _request as recorded_request

VERSION = "support-fit-ranking-v2"
REASON_LIMIT = 10


def parse_rank(raw, candidate_ids=SLOTS):
    slots = tuple(candidate_ids)
    if len(slots) != len(SLOTS) or set(slots) != set(SLOTS):
        raise ValueError("Ranking requires the eight anonymous slots A through H")
    try:
        data, fenced = load_object(raw)
    except ValueError as error:
        return {"ranking": None, "rank_failure": "json", "ranking_valid": False, "ranking_errors": [str(error)],
                "reasons": None, "reasons_valid": False, "reasons_errors": ["Output could not be bound to slots."],
                "fenced": False}

    ranking = data.get("ranking")
    rank_errors = []
    if "ranking" in data.conflicts:
        rank_errors.append("Conflicting duplicate ranking key.")
    elif (not isinstance(ranking, list) or len(ranking) != len(slots)
          or any(not isinstance(slot, str) for slot in ranking) or set(ranking) != set(slots)):
        rank_errors.append("Ranking must contain every anonymous slot exactly once.")

    reason_errors, reasons = [], None
    extra = sorted(data.keys() - {"ranking", "reasons"})
    if extra:
        reason_errors.append(f"Unexpected output keys: {', '.join(extra)}.")
    raw_reasons = data.get("reasons")
    if "reasons" in data.conflicts:
        reason_errors.append("Conflicting duplicate reasons key.")
    elif not isinstance(raw_reasons, list) or len(raw_reasons) != len(slots):
        reason_errors.append("Reasons must supply one entry per rank position.")
    elif rank_errors:
        reason_errors.append("Reasons cannot be bound to a valid permutation.")
    else:
        reasons = dict(zip(ranking, raw_reasons, strict=True))
        for slot, reason in reasons.items():
            if not text(reason) or len(reason.split()) > REASON_LIMIT:
                reason_errors.append(f"{slot}: expected nonempty text of at most {REASON_LIMIT} words.")
    return {"ranking": None if rank_errors else ranking, "rank_failure": "ranking" if rank_errors else None,
            "ranking_valid": not rank_errors, "ranking_errors": rank_errors, "reasons": reasons,
            "reasons_valid": not reason_errors, "reasons_errors": reason_errors, "fenced": fenced}


def repair_context(first, initial):
    return {"raw": first["raw"], "error": " ".join(initial["ranking_errors"])}


def finish_rank(first, repair=None, *, archival=False):
    initial = parse_rank(first["raw"])
    if repair is not None and initial["ranking_valid"] and not archival:
        raise ValueError("Do not repair an already-valid ranking.")
    final = (parse_rank(repair["raw"]) if repair is not None and not initial["ranking_valid"] else initial)
    status = "failed" if not final["ranking_valid"] else (
        "repaired" if repair is not None and not initial["ranking_valid"] else "initial"
    )
    return {
        "version": VERSION, "initial": initial, "final": final,
        "first_request": first["cache_key"], "repair_request": repair["cache_key"] if repair is not None else None,
        "first_truncated": first["truncated"], "repair_truncated": bool(repair and repair["truncated"]),
        "parse_status": status, "fallback": not final["ranking_valid"],
    }


def rank_batch(engine, phase, namespace, prompts, budget):
    first = engine.infer(phase, {key: prompt() for key, prompt in prompts.items()},
                         max_tokens=budget, cache_namespace=namespace)
    repairs = {}
    for key, row in first.items():
        initial = parse_rank(row["raw"])
        if not initial["ranking_valid"]:
            repairs[key] = prompts[key](repair=repair_context(row, initial))
    repaired = engine.infer(phase + "/repair", repairs, max_tokens=budget, cache_namespace=namespace + "/repair")
    return {key: finish_rank(first[key], repaired.get(key)) for key in prompts}


def _classification(row):
    if row["rank_failure"]:
        return row["rank_failure"]
    return "valid" if row["reasons_valid"] else "reason_only"


def replay_archived(parent, output, *, expected_sha256=None):
    """Apply the new decision rule to existing first/repair texts, with no inference."""
    parent, output = Path(parent), Path(output)
    pools_file = parent / "pools/valid/fixed-pools.jsonl"
    pools = {row["id"]: row for row in read_jsonl(pools_file)}
    replies_file = parent / "replies/valid.jsonl"
    verified = parent / "verification/valid.json"
    if file_hash(replies_file) != read_json(verified)["reply_sha256"]:
        raise ValueError("The archived valid replies do not match the verification receipt.")
    archived = {(row["method"], row["id"]): row for row in read_jsonl(replies_file)}
    manifest = {"version": VERSION, "new_model_calls": 0, "inputs_sha256": {
        str(path.relative_to(parent)): file_hash(path) for path in (pools_file, replies_file, verified)
    }, "methods": {}}
    cache_hashes = {}

    def request(key):
        relative = f"inference/cache/{key[:2]}/{key}.json"
        data = recorded_request(parent, key)
        checksum = file_hash(parent / relative)
        if expected_sha256 is not None and expected_sha256.get(relative) != checksum:
            raise ValueError(f"Archived ranking response changed: {key}")
        cache_hashes[relative] = checksum
        return data

    saved = []
    for method in ("D", "P", "G", "M"):
        path = parent / "rankings" / "valid" / f"{method}.jsonl"
        manifest["inputs_sha256"][str(path.relative_to(parent))] = file_hash(path)
        rows = read_jsonl(path)
        if len(rows) != len(pools) or {row["id"] for row in rows} != pools.keys():
            raise ValueError(f"Partial or duplicated archived ranking for {method}.")
        counts, first_types, repair_types = Counter(), Counter(), Counter()
        for row in rows:
            case = row["id"]
            pool = pools[case]
            old = archived[method, case]
            if old["ranking"] != row["ranking"] or old["fallback"] != row["fallback"]:
                raise ValueError(f"Archived ranking and reply disagree for {method}/{case}.")
            first = request(row["first_request"])
            repair = request(row["repair_request"]) if row["repair_request"] else None
            replayed = finish_rank(first, repair, archival=True)
            first_types[_classification(replayed["initial"])] += 1
            if repair is not None:
                repair_types[_classification(parse_rank(repair["raw"]))] += 1
            by_slot = {entry["slot"]: entry["candidate_id"] for entry in pool["presentation"]}
            ranking = ([by_slot[slot] for slot in replayed["final"]["ranking"]]
                       if not replayed["fallback"] else [entry["id"] for entry in pool["candidates"]])
            counts["queries"] += 1
            counts["v1_fallback"] += row["fallback"]
            counts["v2_replayed_fallback"] += replayed["fallback"]
            counts["recovered_v1_fallback"] += row["fallback"] and not replayed["fallback"]
            counts["avoided_repair"] += repair is not None and replayed["initial"]["ranking_valid"]
            counts["top3_order_changed"] += ranking[:3] != row["ranking"][:3]
            counts["top3_set_changed"] += set(ranking[:3]) != set(row["ranking"][:3])
            saved.append({"id": case, "method": method, "v1_fallback": row["fallback"], "v1_top3": row["ranking"][:3],
                          "v2_top3": ranking[:3], **replayed})
        manifest["methods"][method] = {**counts, "first": dict(first_types), "archived_repair": dict(repair_types)}
    freeze_jsonl(output / "ranking-replay.jsonl", saved)
    manifest["archived_requests"] = {"unique_files": len(cache_hashes), "files_digest": digest(cache_hashes)}
    manifest["replay_sha256"] = file_hash(output / "ranking-replay.jsonl")
    freeze_json(output / "ranking-replay-summary.json", manifest)
    return manifest
