"""Freeze the support-fit cohorts and build blinded pools from the fixed BGE index."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from ..paths import MODELS
from .. import data as legacy
from ..io import digest, file_hash, freeze_json, freeze_jsonl, read_json, read_jsonl
from ..retrieval import freeze_pools
from ..runtime import local_tokenizer

SEED = 20261117
HISTORY_TOKENS = 3072
DEFAULT_ROOT = legacy.REPOSITORY / "experiments/support-fit-pilot-v1"
MODEL_ROOT = MODELS
RETRIEVER = "bge-large-en-v1.5"
INDEX_PATH = "experiments/r0-20261117-format-v2/retrieval/index.npz"
INDEX_SHA256 = "f2e2b8b81287751524740ec577cb32bc7ec20ace77d4651cb9570235e6c3d8eb"
QUOTAS = {"calibration": 40, "pilot": 80, "extes": 40}
RETRIEVAL = {"depth": 20, "M": 8, "k": 3}
SLOTS = tuple("ABCDEFGH")


def prior_screening(directory):
    screen = directory / "screening_manifest.jsonl"
    audit_path = directory / "source_audit.json"
    audit = read_json(audit_path)
    if file_hash(screen) != audit["screening"]["sha256"]:
        raise ValueError("The prior screen differs from its frozen SHA256")
    cases = {row["id"]: row for row in read_jsonl(screen)}
    key_path = directory / "annotations/screening/key.jsonl"
    key_rows = read_jsonl(key_path)
    summary_path = directory / "annotations/agent-screening/summary.json"
    summary = read_json(summary_path)
    if (file_hash(key_path) != audit["screening"]["packet_hashes"]["key.jsonl"]
            or summary["key_sha256"] != digest(key_rows)
            or summary["screen_sha256"] != digest(list(cases.values()))):
        raise ValueError("The prior annotation summary is bound to a different screen or key")
    key = {row["review_id"]: row["case_id"] for row in key_rows}
    reviewer_paths = [directory / f"annotations/agent-screening/reviewer-{i}.jsonl" for i in (1, 2)]
    for path in reviewer_paths:
        if file_hash(path) != summary["reviewers"][path.stem]["input_sha256"]:
            raise ValueError(f"The prior reviewer output differs from its summary: {path}")
    seen_case_ids = {key[row["review_id"]] for path in reviewer_paths for row in read_jsonl(path)}
    probe_path = directory / "probes/inputs.json"
    probe_ids = set(read_json(probe_path)["case_ids"])
    probe_ids &= cases.keys()
    records = [legacy.source_file(path) for path in (audit_path, screen, key_path, summary_path,
                                                       *reviewer_paths, probe_path)]
    old_case_by_source = {row["source_dialogue_id"]: row for row in cases.values()}
    return (
        old_case_by_source,
        {cases[identifier]["source_dialogue_id"] for identifier in seen_case_ids},
        {cases[identifier]["source_dialogue_id"] for identifier in probe_ids},
        records,
    )


def inherited_train_inventory(care_data, prior_care):
    audit_path = prior_care / "manifests/split-audit.json"
    audit = read_json(audit_path)["datasets"]["esconv"]["inherited_splits"]["train"]
    train = care_data / audit["source"]["path"]
    fingerprint = legacy.source_file(train)
    if fingerprint["sha256"] != audit["source"]["sha256"]:
        raise ValueError("Inherited CARE train inventory differs from its prior audit")
    source_ids = set()
    with train.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                source_ids.add(re.sub(r"_t\d+$", "", json.loads(line)["id"]))
    if len(source_ids) != audit["dialogue_ids"]:
        raise ValueError("Inherited CARE train inventory has unexpected dialogue count")
    return source_ids, {"audit": legacy.source_file(audit_path), "inventory": fingerprint}


def assign_sources(sources, membership, screened, probe_ids, seed):
    """Assign source groups before selecting endpoints. Test-linked components stay out."""
    occupied = {membership[source_id] for source_id, item in sources.items() if item["split"] == "test"}
    test_groups = occupied.copy()
    calibration_candidates = [item for item in sources.values() if item["split"] == "valid"]
    extes_candidates = [item for item in sources.values() if item["source"] == "ExTES"]
    assignments, skipped = {}, {}
    for cohort, candidates in (("calibration", calibration_candidates), ("pilot", calibration_candidates),
                               ("extes", extes_candidates)):
        priority = sorted(candidates, key=lambda item: (
            cohort == "calibration" and item["id"] not in probe_ids,
            cohort == "calibration" and item["id"] not in screened,
            legacy.random_key(seed, f"support-fit:source:{cohort}", item["id"]),
        ))
        assigned, exclusions = [], Counter()
        for item in priority:
            group = membership[item["id"]]
            if group in occupied:
                exclusions["test_linked" if group in test_groups else "duplicate_or_assigned_group"] += 1
                continue
            assigned.append(item)
            occupied.add(group)
            if len(assigned) == QUOTAS[cohort]:
                break
        assignments[cohort] = assigned
        skipped[cohort] = dict(exclusions)
    return assignments, skipped


def exposure_for(source_id, *, screened, agents, probes, historical, recent, inherited):
    return {
        "seen_by_agent": True if source_id in agents else None,
        "seen_by_human": None,
        "used_for_tuning": True if source_id in probes else None,
        "used_for_training": None,
        "prior_screen_packet_prepared_for_human": source_id in screened,
        "prior_r0_r1_model_input": source_id in recent,
        "historical_esconv_id_recorded": source_id in historical,
        "listed_in_inherited_care_train": source_id in inherited,
        "used_for_weight_training_in_this_study": False,
    }


def prepare_sources(root=DEFAULT_ROOT, *, seed=SEED, history_tokens=HISTORY_TOKENS, esconv=legacy.DEFAULT_ESCONV,
                    extes=legacy.DEFAULT_EXTES, prior_care=legacy.DEFAULT_PRIOR_CARE,
                    prior_rag=legacy.DEFAULT_PRIOR_RAG, prior_screen=legacy.DEFAULT_OUTPUT,
                    tokenizer_path=legacy.DEFAULT_TOKENIZER, care_data=MODEL_ROOT.parent / "data"):
    if history_tokens < 1:
        raise ValueError("The visible history token budget must be positive")
    root, esconv, extes, prior_care, prior_rag, prior_screen, tokenizer_path, care_data = map(
        Path, (root, esconv, extes, prior_care, prior_rag, prior_screen, tokenizer_path, care_data)
    )
    esconv_sources, esconv_files = legacy.load_esconv(esconv)
    counts = legacy.cohort_counts(esconv_sources, esconv_sources)
    if counts != {"train": 910, "valid": 195, "test": 195}:
        raise ValueError(f"Unexpected ESConv source split counts: {counts}")
    esconv_hashes = {Path(record["path"]).name: record["sha256"] for record in esconv_files}
    old_audit = read_json(prior_screen / "source_audit.json")
    if esconv_hashes != {Path(record["path"]).name: record["sha256"] for record in old_audit["esconv"]["files"]}:
        raise ValueError("Official ESConv files differ from the previously audited inputs")
    extes_sources, extes_audit = legacy.load_extes(extes)
    sources = esconv_sources | extes_sources
    library = legacy.verify_library(esconv_sources, prior_rag)
    index = legacy.source_file(prior_rag / INDEX_PATH)
    if index["sha256"] != INDEX_SHA256:
        raise ValueError("The prior fixed BGE index does not match R1's audited SHA256")
    historical, recent, records, old_texts = legacy.prior_exposure(prior_care, prior_rag, set(esconv_sources))
    screened, agent_seen, probe_ids, screen_records = prior_screening(prior_screen)
    inherited, inherited_record = inherited_train_inventory(care_data, prior_care)
    membership, groups, duplicate_audit = legacy.source_groups(sources, old_texts)
    assignments, skipped = assign_sources(sources, membership, screened, probe_ids, seed)
    tokenizer = local_tokenizer(tokenizer_path)
    cases, failures = [], {}
    for cohort, members in assignments.items():
        failures[cohort] = []
        for position, item in enumerate(members, 1):
            source_id = item["id"]
            prefix = legacy.choose_prefix(item, tokenizer, seed, history_tokens)
            if prefix is None:
                failures[cohort].append(source_id)
                continue
            row = legacy.screening_entry(item, prefix, membership[source_id], sources, groups, historical,
                                         recent, route=cohort, position=position)
            previous = screened.get(source_id)
            if previous and previous["raw_dialogue_sha256"] != row["raw_dialogue_sha256"]:
                raise ValueError(f"Prior screening source content differs for {source_id}")
            row.update({
                "cohort": cohort,
                "prior_screen_same_visible_prefix": previous is not None and previous["turns"] == row["turns"],
                "exposure_status": exposure_for(source_id, screened=screened, agents=agent_seen,
                                                probes=probe_ids, historical=historical, recent=recent,
                                                inherited=inherited),
            })
            cases.append(row)
    calibration_ids = [row["id"] for row in cases if row["cohort"] == "calibration"]
    smoke_ids = set(calibration_ids[:16])
    for row in cases:
        row["smoke"] = row["id"] in smoke_ids
    queries_path = root / "queries.jsonl"
    freeze_jsonl(queries_path, cases)
    actual = Counter(row["cohort"] for row in cases)
    test_ids = {source_id for source_id, row in esconv_sources.items() if row["split"] == "test"}
    manifest = {
        "version": "support-fit-source-manifest-v1", "seed": seed, "history_tokens": history_tokens,
        "queries": legacy.source_file(queries_path), "queries_content_sha256": digest(cases),
        "sampling": {
            "calibration": "Prefer prior ESConv probe sources, then prior screened ESConv valid sources, "
                           "then remaining valid sources. Within priority levels use seeded SHA256 source order.",
            "pilot": "Select remaining ESConv valid sources in an independent seeded SHA256 source order.",
            "extes": "Select synthetic ExTES sources in an independent seeded SHA256 source order.",
            "unit": "One source per lexical duplicate group across cohorts. Exclude test-linked groups.",
            "prefix": "Assign groups first. Try the complete source prefixes ending on nonblank user turns "
                      "in the legacy seeded SHA256 endpoint order, taking the first within the history budget. "
                      "Only the prefix is used to determine length. Exclude sources with no eligible endpoint.",
            "smoke": "First 16 valid calibration prefixes in calibration order.",
            "requested": QUOTAS, "assigned": {key: len(value) for key, value in assignments.items()},
            "actual": {key: actual[key] for key in QUOTAS}, "duplicate_groups_skipped": skipped,
            "assigned_with_no_eligible_prefix": failures,
        },
        "esconv": {"official_counts": counts, "files": esconv_files},
        "extes": {**extes_audit, "source_type": "synthetic_llm_generated"},
        "train_library": library, "fixed_index": index,
        "near_duplicates": duplicate_audit,
        "tokenizer": [legacy.source_file(tokenizer_path / name) for name in ("tokenizer.json", "tokenizer_config.json")],
        "test_scope": {
            "official_source_count": len(test_ids), "included_queries": 0, "new_test_method_outputs": 0,
            "historical_ids_recorded": len(test_ids & historical),
            "prior_r0_r1_model_input": len(test_ids & recent),
            "listed_in_inherited_care_train": len(test_ids & inherited),
            "scope": "Official test source IDs and text signatures are used only to audit provenance and isolate groups. "
                     "Historical ID references alone cannot demonstrate reading, tuning, or training.",
        },
        "exposure": {
            "scope": "Positive historical evidence is recorded at the source level. Null means unverified. "
                     "Prior agent screening files are read for review IDs only. Prior packets prepared for people "
                     "do not establish human exposure. The inherited CARE split is an inventory and does not establish "
                     "checkpoint training or Qwen base-model pretraining exposure. This study uses frozen models.",
            "legacy_source_and_inference_manifests": records, "prior_screening_files": screen_records,
            "care_split_inventory": inherited_record,
            "counts": {cohort: {field: Counter(str(row["exposure_status"][field]).lower() for row in cases
                                                if row["cohort"] == cohort)
                                 for field in cases[0]["exposure_status"]} for cohort in QUOTAS} if cases else {},
        },
        "sources": [{key: value for key, value in row.items() if key != "turns"} for row in cases],
    }
    freeze_json(root / "source_manifest.json", manifest)
    return manifest


def load_cases(root):
    root = Path(root)
    manifest = read_json(root / "source_manifest.json")
    rows = read_jsonl(root / "queries.jsonl")
    if manifest["queries_content_sha256"] != digest(rows):
        raise ValueError("Frozen query content differs from the source manifest")
    if len({row["source_dialogue_id"] for row in rows}) != len(rows) or len({
        row["near_duplicate_group"] for row in rows
    }) != len(rows):
        raise ValueError("Frozen cohorts are not source-group-disjoint")
    expected_split = {"calibration": ("ESConv", "valid"), "pilot": ("ESConv", "valid"),
                      "extes": ("ExTES", "official_release")}
    for row in rows:
        if (row["source"], row["split"]) != expected_split[row["cohort"]] or row["turns"][-1]["speaker"] != "user":
            raise ValueError(f"Frozen query is outside the study scope: {row['id']}")
    return rows


def presentation(seed, case_id, candidates):
    identifiers = sorted(row["id"] for row in candidates)
    identifiers.sort(key=lambda identifier: legacy.random_key(seed, f"support-fit:presentation:{case_id}", identifier))
    return [{"slot": slot, "candidate_id": identifier} for slot, identifier in zip(SLOTS, identifiers, strict=True)]


def build_pools(root=DEFAULT_ROOT, *, cohort, device, model_root=MODEL_ROOT, generator=legacy.DEFAULT_TOKENIZER.name,
                retriever=RETRIEVER, example_tokens=1200):
    root = Path(root)
    if cohort not in QUOTAS:
        raise ValueError(f"Unknown pool cohort: {cohort}")
    cases = [row for row in load_cases(root) if row["cohort"] == cohort]
    source = read_json(root / "source_manifest.json")
    target = root / "pools" / cohort
    config = {
        "inference": {"retriever": retriever, "generator": generator, "example_tokens": example_tokens},
        "retrieval": RETRIEVAL,
    }
    if (target / "manifest.json").exists():
        if read_json(target / "manifest.json")["protocol_sha256"] != digest(config):
            raise ValueError("Candidate pools already froze a different retrieval configuration")
        return load_pools(root, cases, cohort)
    index = source["fixed_index"]
    if file_hash(index["path"]) != index["sha256"]:
        raise ValueError("The fixed index changed since the source freeze")
    library = source["train_library"]
    with TemporaryDirectory(dir=root) as scratch:
        rows = freeze_pools(scratch, cases, library=library["path"], library_hash=library["sha256"],
                            prior_index=index["path"], model_root=model_root, protocol=config, device=device)
        manifest = read_json(Path(scratch) / "pools/manifest.json")
    for row in rows:
        row["presentation"] = presentation(source["seed"], row["id"], row["candidates"])
    manifest.update({
        "cohort": cohort, "pools_sha256": digest(rows), "source_manifest_sha256": file_hash(root / "source_manifest.json"),
        "presentation": "Seeded SHA256 permutation per query, independent of BGE order, followed by A–H slot assignment.",
        "query_encoding": "BGE query instruction plus suffix of visible history in the 512-token window, "
                          "with CLS pooling and L2 normalization matching the fixed index.",
        "bge_query_window_truncated": sum(row["bge_query_window_truncated"] for row in rows),
        "top8_display_truncated": sum(item["display_truncated"] for row in rows for item in row["candidates"]),
        "top20_display_truncated": sum(item["display_truncated"] for row in rows for item in row["top20"]),
    })
    freeze_jsonl(target / "fixed-pools.jsonl", rows)
    freeze_json(target / "manifest.json", manifest)
    return load_pools(root, cases, cohort)


def load_pools(root, cases, cohort):
    root = Path(root)
    directory = root / "pools" / cohort
    manifest = read_json(directory / "manifest.json")
    rows = read_jsonl(directory / "fixed-pools.jsonl")
    source_path = root / "source_manifest.json"
    seed = read_json(source_path)["seed"]
    case_map = {row["id"]: row for row in cases if row["cohort"] == cohort}
    if (manifest["cohort"] != cohort or manifest["source_manifest_sha256"] != file_hash(source_path)
            or manifest["pools_sha256"] != digest(rows)
            or len(rows) != len(case_map) or {row["id"] for row in rows} != set(case_map)):
        raise ValueError(f"Frozen candidate pool manifest differs for {cohort}")
    for row in rows:
        case = case_map[row["id"]]
        top20 = row["top20"]
        candidates = row["candidates"]
        blocked = {case["source_dialogue_id"], *case["excluded_candidate_source_ids"]}
        if (row["history_sha256"] != digest(case["turns"])
                or len(top20) != RETRIEVAL["depth"] or len({item["id"] for item in top20}) != len(top20)
                or candidates != top20[:RETRIEVAL["M"]]
                or any(item["source_dialogue_id"] in blocked or not math.isfinite(item["bge_score"]) for item in top20)
                or top20 != sorted(top20, key=lambda item: (-item["bge_score"], item["id"]))
                or row["presentation"] != presentation(seed, row["id"], candidates)):
            raise ValueError(f"Invalid frozen candidates for {row['id']}")
    return {row["id"]: row for row in rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="action", required=True)
    sources = subparsers.add_parser("sources")
    sources.add_argument("--run", type=Path, default=DEFAULT_ROOT)
    sources.add_argument("--seed", type=int, default=SEED)
    sources.add_argument("--history-tokens", type=int, default=HISTORY_TOKENS)
    pools = subparsers.add_parser("pools")
    pools.add_argument("--run", type=Path, default=DEFAULT_ROOT)
    pools.add_argument("--cohort", choices=tuple(QUOTAS), required=True)
    pools.add_argument("--device", required=True)
    pools.add_argument("--model-root", type=Path, default=MODEL_ROOT)
    pools.add_argument("--example-tokens", type=int, default=1200)
    options = vars(parser.parse_args())
    action = options.pop("action")
    root = options.pop("run")
    if action == "sources":
        print(json.dumps(prepare_sources(root, **options)["sampling"], indent=2))
    else:
        build_pools(root, **options)
        print(json.dumps(read_json(root / "pools" / options["cohort"] / "manifest.json"), indent=2))


if __name__ == "__main__":
    main()
