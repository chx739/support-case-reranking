"""Freeze the official block2156 queries, candidate pools, and historical PAL profiles."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from urllib.request import urlopen

from ..paths import ESCONV
from ..data import REPOSITORY, adapt_esconv, collapse_whitespace, raw_hash
from ..io import canonical, digest, file_hash, freeze_bytes, read_json, read_jsonl
from .data import load_pools
from .standard_data import following_reference, message_blocks, rendered_hash

DEFAULT_RUN = REPOSITORY / "experiments/support-profile-rerank-v1"
DEFAULT_BLOCK = REPOSITORY / "experiments/esconv-dual-valid-v1/block2156"
DEFAULT_STANDARD = REPOSITORY / "experiments/support-fit-standard-eval-v1"
DEFAULT_RAW = ESCONV / "valid.txt"
PAL_REVISION = "a6e38cf621198cf78ed7aee5894a52c6971543ff"
PAL_URL = f"https://raw.githubusercontent.com/chengjl19/PAL/{PAL_REVISION}/PESConv.json"
PAL_SHA256 = "518ea46bdb9c0f2bd46977cf1a725a278c29e74e49072d26ca041f0e023e377b"
PAL_FILE = "sources/PESConv.json"
SCHEMA = "support-profile-rerank-data-v1"
NUM_QUERIES, NUM_SOURCES, NUM_LIBRARY = 2156, 195, 10150
PAL_COUNTS = {"history_too_short": 511, "empty_after_cleaning": 25, "nonempty": 1620}
CASE_FIELDS = (
    "id", "source_dialogue_id", "source_row", "source", "split", "cohort", "endpoint_turn_id",
    "current_user_block_turn_ids", "history_tokens", "visible_turns_sha256", "rendered_history_sha256",
    "original_input_prefix_sha256", "turns",
)
LEGACY_SHA256 = {
    "block_input_manifest": "77023012e68b19052046999af04b9f38cc6c724d329eda2e3072990ca6cf79c8",
    "block_protocol": "b94cb65fd41bc1a7e660b6548257ec2382697c2bc6e456f93b62fb082112a4e3",
    "pool_manifest": "d107a70b1e21f702a2fb036e7d9060a2facd1b6739187638b1405699f789584c",
}


def _normalized_dialogue(turns):
    return tuple((turn["speaker"], collapse_whitespace(turn["text"])) for turn in turns)


def align_pal(raw_rows, pal_rows):
    """Map each official valid row to a unique 1-based PAL row via the entire dialogue."""
    pal_matches = defaultdict(list)
    for row_number, row in enumerate(pal_rows, 1):
        key = _normalized_dialogue(adapt_esconv(row, canonical=True))
        pal_matches[key].append(row_number)
    mapping = {}
    used = set()
    for row_number, row in enumerate(raw_rows, 1):
        key = _normalized_dialogue(adapt_esconv(row, canonical=False))
        matches = pal_matches.get(key, [])
        if len(matches) != 1 or matches[0] in used:
            raise ValueError(f"Expected one unique full-dialogue PAL match for valid.txt:{row_number}; found {matches}")
        mapping[row_number] = {"pal_source_row": matches[0], "normalized_dialogue_sha256": digest(key)}
        used.add(matches[0])
    return mapping


def split_visible_history(turns, current_ids):
    """Separate the visible prefix exactly at the start of the entire current user block."""
    if not current_ids or len(current_ids) > len(turns):
        raise ValueError("The visible input must contain the complete nonempty current user block")
    start = len(turns) - len(current_ids)
    history, current = turns[:start], turns[start:]
    if ([turn["id"] for turn in current] != current_ids or any(turn["speaker"] != "user" for turn in current)
            or (history and history[-1]["speaker"] == "user")):
        raise ValueError("Current user block must be the complete terminal consecutive user messages")
    return history, current


def select_pal(history_before_current_block, persona_list):
    """Resolve one original persona_list entry using only prior seeker message count."""
    m = sum(turn["speaker"] == "user" for turn in history_before_current_block)
    if m < 3:
        return {"m": m, "persona_list_index": None, "raw_item": None, "raw_item_sha256": None,
                "text": None, "text_sha256": None, "missing_reason": "history_too_short", "in_pal_subset": False}
    index = m - 3
    if not isinstance(persona_list, list) or index >= len(persona_list):
        raise ValueError(f"Original PAL persona_list has no index {index} for {m} previous seeker messages")
    raw = persona_list[index]
    if raw is not None and not isinstance(raw, str):
        raise ValueError(f"Original PAL persona_list item {index} is not a string or null")
    clean = collapse_whitespace((raw or "").replace("<persona>", " ").replace("<input>", " "))
    return {"m": m, "persona_list_index": index, "raw_item": raw, "raw_item_sha256": digest(raw),
            "text": clean or None, "text_sha256": digest(clean),
            "missing_reason": None if clean else "empty_after_cleaning", "in_pal_subset": bool(clean)}


def _sha(value):
    return sha256(value).hexdigest()


def _json_bytes(value):
    return (json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


def _jsonl_bytes(rows):
    return "".join(canonical(row) + "\n" for row in rows).encode("utf-8")


def _file_record(path):
    return {"path": str(path), "sha256": file_hash(path)}


def _check_hash(path, expected):
    if file_hash(path) != expected:
        raise ValueError(f"Frozen input fingerprint differs: {path}")


def _legacy_inputs(block, standard, raw):
    pool_directory = standard / "pools/valid"
    paths = {
        "block_queries": block / "queries.jsonl", "block_references": block / "references.jsonl",
        "block_input_manifest": block / "input-manifest.json", "block_protocol": block / "protocol.json",
        "pool_rows": pool_directory / "fixed-pools.jsonl", "pool_manifest": pool_directory / "manifest.json",
        "standard_queries": standard / "queries.jsonl", "standard_references": standard / "references-valid.jsonl",
        "standard_source_manifest": standard / "source_manifest.json", "esconv_valid": raw,
    }
    inputs = {name: _file_record(path) for name, path in paths.items()}
    for name, expected in LEGACY_SHA256.items():
        if inputs[name]["sha256"] != expected:
            raise ValueError(f"Historical freeze fingerprint differs: {paths[name]}")

    old_block = read_json(paths["block_input_manifest"])
    standard_manifest = read_json(paths["standard_source_manifest"])
    block_protocol = read_json(paths["block_protocol"])
    pool_manifest = read_json(paths["pool_manifest"])
    generation = block_protocol["generation"]
    if ((block_protocol["protocol"], block_protocol["targets"], generation["train_library_rows"],
         generation["retrieval_depth"], generation["candidate_pool"]) != ("block2156", NUM_QUERIES, NUM_LIBRARY, 20, 8)
            or (pool_manifest["pool_count"], pool_manifest["pool_size"]) != (NUM_QUERIES, 8)):
        raise ValueError("Unexpected historical block2156 retrieval protocol")
    copies = old_block["copied_frozen_inputs"]
    for name in ("queries", "references"):
        if not (inputs[f"block_{name}"]["sha256"] == inputs[f"standard_{name}"]["sha256"]
                == copies[f"{name}.jsonl"]["sha256"]):
            raise ValueError(f"Block2156 {name} differs from its exact historical copy")
    if (inputs["standard_source_manifest"]["sha256"] != pool_manifest["source_manifest_sha256"]
            or inputs["esconv_valid"]["sha256"] != next(
                item["sha256"] for item in standard_manifest["esconv"]["files"] if Path(item["path"]).name == "valid.txt"
            )):
        raise ValueError("Standard pool source manifest or official ESConv valid fingerprint differs")

    cases = read_jsonl(paths["block_queries"])
    if (digest(cases) != pool_manifest["screen_sha256"]
            or digest(cases) != standard_manifest["queries_content_sha256"]):
        raise ValueError("The candidate pool and standard source manifest bind different queries")
    pools = load_pools(standard, cases, "valid")
    for name, pool_sha in (("train_library", pool_manifest["index_metadata"]["corpus_sha256"]),
                           ("fixed_index", pool_manifest["index_sha256"])):
        source = standard_manifest[name]
        inputs[name] = _file_record(Path(source["path"]).resolve())
        if not (inputs[name]["sha256"] == pool_sha == source["sha256"]):
            raise ValueError(f"Train-only retrieval source fingerprint differs: {name}")
    library_rows = read_jsonl(inputs["train_library"]["path"])
    library = {row["id"]: (row["source_dialogue_id"], digest(row)) for row in library_rows}
    if (len(library) != len(library_rows) or len(library) != NUM_LIBRARY
            or any(row["split"] != "train" for row in library_rows)):
        raise ValueError("Expected 10,150 unique train-only candidate library rows")
    if any(library.get(item["id"]) != (item["source_dialogue_id"], item["example_sha256"])
           for pool in pools.values() for item in pool["top20"]):
        raise ValueError("A frozen top-20 candidate does not match its train-only library source")
    return cases, pools, inputs


def _reference_ok(reference, case, turns, end, valid_sha):
    block, exclusion = following_reference(turns, end)
    if exclusion or not block:
        return False
    fields = ("source_dialogue_id", "source_row", "endpoint_turn_id", "raw_dialogue_sha256",
              "original_input_prefix_sha256", "visible_turns_sha256", "rendered_history_sha256", "split", "cohort")
    return (all(reference[field] == case[field] for field in fields) and reference["eligible"] is True
            and reference["exclusion_reason"] is None and reference["reference_source"] == "original_esconv_corpus_reply"
            and reference["source_file"]["sha256"] == valid_sha
            and reference["endpoint_message_path"] == ["dialog", end, "text"]
            and reference["reference_turn_ids"] == [turn["id"] for turn in block]
            and reference["reference_message_paths"] == [["dialog", end + i, "text"] for i in range(1, len(block) + 1)]
            and reference["next_turn_id"] == block[0]["id"] and reference["reference_first_message"] == block[0]["text"]
            and reference["reference"] == "\n".join(turn["text"] for turn in block) and bool(reference["reference"].strip()))


def _assemble(cases, pools, refs, raw_rows, pal_rows, alignment, valid_sha):
    if len(raw_rows) != NUM_SOURCES:
        raise ValueError(f"Expected {NUM_SOURCES} official valid.txt source dialogues")
    raw_turns = [adapt_esconv(row, canonical=False) for row in raw_rows]
    raw_hashes = [raw_hash(row["dialog"]) for row in raw_rows]
    expected = [(line, f"t{stop - 1}") for line, turns in enumerate(raw_turns, 1)
                for start, stop in message_blocks(turns) if turns[start]["speaker"] == "user" and stop < len(turns)]
    if (len(cases) != NUM_QUERIES or len({case["id"] for case in cases}) != NUM_QUERIES
            or [(case["source_row"], case["endpoint_turn_id"]) for case in cases] != expected
            or [reference["query_id"] for reference in refs] != [case["id"] for case in cases]):
        raise ValueError("Expected all ordered block2156 query IDs and one equally ordered reference per query")
    sources = {(case["source_row"], case["source_dialogue_id"]) for case in cases}
    if not (len(sources) == len({source for _, source in sources}) == NUM_SOURCES):
        raise ValueError("Validation source IDs and row numbers must align one-to-one")

    inference, provenance = [], []
    for case, reference in zip(cases, refs, strict=True):
        identifier, line = case["id"], case["source_row"]
        source = raw_turns[line - 1]
        end = int(case["endpoint_turn_id"][1:])
        visible = case["turns"]
        prefix = source[:end + 1]
        if (identifier != f"{case['source_dialogue_id']}_{case['endpoint_turn_id']}"
                or (case["source"], case["cohort"], case["split"]) != ("ESConv", "valid", "valid")
                or case["raw_dialogue_sha256"] != raw_hashes[line - 1]
                or visible != prefix or digest(visible) != case["visible_turns_sha256"]
                or case["original_input_prefix_sha256"] != case["visible_turns_sha256"]
                or rendered_hash(visible) != case["rendered_history_sha256"]):
            raise ValueError(f"Frozen block2156 query is not the exact original observed prefix: {identifier}")
        if not _reference_ok(reference, case, source, end, valid_sha):
            raise ValueError(f"Reference does not match the immediate complete supporter block: {identifier}")
        history, current = split_visible_history(visible, case["current_user_block_turn_ids"])
        origin = alignment[line]
        pal_row = pal_rows[origin["pal_source_row"] - 1]
        profile = select_pal(history, pal_row["persona_list"])
        provenance.append({"query_id": identifier, "source_dialogue_id": case["source_dialogue_id"],
                           "valid_source_row": line, **origin, "pal_revision": PAL_REVISION, "pal_url": PAL_URL,
                           "visible_turns_sha256": case["visible_turns_sha256"],
                           "current_user_block_turn_ids": case["current_user_block_turn_ids"],
                           "history_before_current_block_sha256": digest(history), **profile})
        inference.append({"case": {key: case[key] for key in CASE_FIELDS}, "pool": pools[identifier],
                          "history_before_current_block": history, "current_user_block": current,
                          "visible_history": visible, "in_pal_subset": profile["in_pal_subset"],
                          "pal": {key: value for key, value in profile.items() if key != "raw_item"}})
    return inference, provenance


def _audit_and_smoke(rows, provenance):
    statuses = ("history_too_short", "nonempty", "empty_after_cleaning")
    def status(row):
        return row["pal"]["missing_reason"] or "nonempty"

    longest = max(rows, key=lambda row: (row["case"]["history_tokens"], row["case"]["id"]))
    audit, smoke = [], []
    used_sources = {longest["case"]["source_dialogue_id"]}
    for label in statuses:
        audit.append(next(record for row, record in zip(rows, provenance, strict=True) if status(row) == label))
        selected = next(row for row in rows if status(row) == label and row["case"]["source_dialogue_id"] not in used_sources)
        case = selected["case"]
        smoke.append({"query_id": case["id"], "selection": label, "source_dialogue_id": case["source_dialogue_id"],
                      "history_tokens": case["history_tokens"], "pal_status": status(selected)})
        used_sources.add(case["source_dialogue_id"])
    case = longest["case"]
    smoke.append({"query_id": case["id"], "selection": "longest_history", "source_dialogue_id": case["source_dialogue_id"],
                  "history_tokens": case["history_tokens"], "pal_status": status(longest)})
    return {"cases": audit}, {"query_ids": [row["query_id"] for row in smoke], "cases": smoke,
                             "selection_rule": "Reserve the longest frozen history (ID breaks ties), then take the first "
                                               "query of each PAL status from an unused source in frozen query order."}


def _derive(root, raw_path, block_root, standard_root):
    cases, pools, inputs = _legacy_inputs(block_root, standard_root, raw_path)
    raw_rows = read_jsonl(raw_path)
    pal_source = root / PAL_FILE
    pal_bytes = pal_source.read_bytes()
    if _sha(pal_bytes) != PAL_SHA256:
        raise ValueError(f"PAL source does not match the pinned release bytes: {pal_source}")
    pal_rows = json.loads(pal_bytes)
    alignment = align_pal(raw_rows, pal_rows)
    ref_bytes = (block_root / "references.jsonl").read_bytes()
    refs = [json.loads(line) for line in ref_bytes.splitlines() if line.strip()]
    inference, provenance = _assemble(cases, pools, refs, raw_rows, pal_rows, alignment, inputs["esconv_valid"]["sha256"])
    counts = Counter(row["missing_reason"] or "nonempty" for row in provenance)
    subset = [row["query_id"] for row in provenance if row["in_pal_subset"]]
    subset_sources = {row["source_dialogue_id"] for row in provenance if row["in_pal_subset"]}
    if counts != PAL_COUNTS or len(subset_sources) != NUM_SOURCES:
        raise ValueError(f"Unexpected historical PAL coverage: {dict(counts)}, subset sources: {len(subset_sources)}")
    audit, smoke = _audit_and_smoke(inference, provenance)
    outputs = {
        "inference.jsonl": _jsonl_bytes(inference), "references.jsonl": ref_bytes,
        "pal-provenance.jsonl": _jsonl_bytes(provenance), "pal-subset-ids.txt": ("\n".join(subset) + "\n").encode("utf-8"),
        "mapping-audit.json": _json_bytes(audit), "smoke.json": _json_bytes(smoke),
    }
    manifest = {
        "schema": SCHEMA,
        "sources": {"block_root": str(block_root), "standard_root": str(standard_root), "raw_path": str(raw_path)},
        "historical_inputs": inputs,
        "pal_source": {"path": PAL_FILE, "url": PAL_URL, "revision": PAL_REVISION, "sha256": PAL_SHA256,
                       "source_rows": len(pal_rows), "unique_aligned_valid_dialogues": len(alignment),
                       "alignment_rule": "Entire ordered speaker sequences and case-sensitive message text after whitespace normalization."},
        "coverage": {"queries": len(inference), "references": len(refs), "source_dialogues": len(alignment),
                     "candidate_pools": len(pools), "candidate_slots": 8, "retrieval_depth": 20,
                     "train_library_rows": NUM_LIBRARY, "pal_counts": dict(counts),
                     "pal_subset_queries": len(subset), "pal_subset_source_dialogues": len(subset_sources)},
        "pal_subset_ids_sha256": _sha(outputs["pal-subset-ids.txt"]),
        "smoke_query_ids": smoke["query_ids"],
        "pal_index_rule": "Count seeker messages m before the complete current consecutive user block; use persona_list[m-3] only for m>=3.",
        "pal_fingerprints": "SHA-256 of sorted UTF-8 canonical JSON for the exact raw item and cleaned text (including empty string).",
        "artifacts": {name: {"path": f"data/{name}", "sha256": _sha(value)} for name, value in outputs.items()},
    }
    return manifest, outputs


def _check_destination(root, raw_path, block_root, standard_root):
    experiments = REPOSITORY / "experiments"
    protected = [path.resolve() for path in (
        block_root, standard_root, raw_path.parent, DEFAULT_BLOCK.parent, DEFAULT_STANDARD,
        experiments / "support-fit-pilot-v1", experiments / "support-fit-v2",
        experiments / "ambivalence-pilot-20261117", experiments / "support-fit-care-kernel-audit-v1",
    )]
    if (any(root.is_relative_to(path) or path.is_relative_to(root) for path in protected)
            or any(not (root / name).resolve().is_relative_to(root) for name in ("data", "sources"))):
        raise ValueError("The experiment output must be separate from historical source directories")


def freeze(root=DEFAULT_RUN, *, pal_path=None, raw_path=DEFAULT_RAW, block_root=DEFAULT_BLOCK, standard_root=DEFAULT_STANDARD):
    """Create an immutable, model-free snapshot using a local pinned PAL file or its exact URL."""
    root, raw_path, block_root, standard_root = (Path(item).resolve() for item in (root, raw_path, block_root, standard_root))
    _check_destination(root, raw_path, block_root, standard_root)
    destination = root / PAL_FILE
    local = Path(pal_path) if pal_path is not None else destination
    if local.exists() or pal_path is not None:
        pal_bytes = local.read_bytes()
    elif (DEFAULT_RUN / PAL_FILE).is_file():
        pal_bytes = (DEFAULT_RUN / PAL_FILE).read_bytes()
    else:
        with urlopen(PAL_URL, timeout=60) as response:
            pal_bytes = response.read()
    if _sha(pal_bytes) != PAL_SHA256:
        raise ValueError(f"Expected the exact bytes of {PAL_URL}. The local PAL source fingerprint differs.")
    freeze_bytes(destination, pal_bytes)
    manifest, outputs = _derive(root, raw_path, block_root, standard_root)
    for source in manifest["historical_inputs"].values():
        _check_hash(source["path"], source["sha256"])
    for name, value in outputs.items():
        freeze_bytes(root / "data" / name, value)
    freeze_bytes(root / "data/manifest.json", _json_bytes(manifest))
    return manifest


def validate(root=DEFAULT_RUN):
    """Recompute PAL alignment, coverage, and snapshot digests from read-only source files."""
    root = Path(root).resolve()
    stored = read_json(root / "data/manifest.json")
    if stored["schema"] != SCHEMA:
        raise ValueError("Unknown frozen profile data schema")
    manifest, outputs = _derive(root, **{name: Path(path) for name, path in stored["sources"].items()})
    if stored != manifest:
        raise ValueError("Profile data manifest differs from the source-derived manifest")
    for name, value in outputs.items():
        _check_hash(root / "data" / name, _sha(value))
    return manifest


def _artifact(root, name):
    data = Path(root) / "data"
    manifest = read_json(data / "manifest.json")
    path = data / name
    _check_hash(path, manifest["artifacts"][name]["sha256"])
    return path


def load_inference(root=DEFAULT_RUN):
    """Load prepared inputs without reading any raw source dialogues, profile items, or references."""
    return read_jsonl(_artifact(root, "inference.jsonl"))


def load_references(root=DEFAULT_RUN):
    """Load the complete reference blocks for scoring."""
    return read_jsonl(_artifact(root, "references.jsonl"))


def load_subset_ids(root=DEFAULT_RUN):
    return _artifact(root, "pal-subset-ids.txt").read_text(encoding="utf-8").splitlines()


def load_smoke_ids(root=DEFAULT_RUN):
    return read_json(_artifact(root, "smoke.json"))["query_ids"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "validate"))
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--pal-file", type=Path)
    args = parser.parse_args()
    if args.action == "validate" and args.pal_file is not None:
        parser.error("--pal-file is only used when freezing")
    manifest = freeze(args.run, pal_path=args.pal_file) if args.action == "freeze" else validate(args.run)
    print(json.dumps(manifest["coverage"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
