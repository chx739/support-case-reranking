"""Freeze complete ESConv target blocks and replay the historical semantic control.

Each split writes data/<split>/{queries.jsonl,references.jsonl,manifest.json}.
Only scoring consumes references. Development also writes calibration-ids.json,
an ordered list of 128 train library IDs, independent of query sampling.
"""

from collections import Counter
from pathlib import Path
from statistics import fmean

from .. import data as legacy
from ..io import digest, file_hash, freeze_json, freeze_jsonl, read_json, read_jsonl
from ..runtime import local_tokenizer
from ..support_fit import data as fit_data
from ..support_fit.standard_data import build_valid_dialogue


DEFAULT_RUN = legacy.REPOSITORY / "experiments/optimal-matching-retrieval-v1"
STANDARD_RUN = legacy.REPOSITORY / "experiments/support-fit-standard-eval-v1"
PROFILE_RUN = legacy.REPOSITORY / "experiments/support-profile-rerank-v1"
LIBRARY_PATH = legacy.DEFAULT_PRIOR_RAG / legacy.PRIOR_DATA / "exemplars.jsonl"
INDEX_PATH = legacy.DEFAULT_PRIOR_RAG / fit_data.INDEX_PATH
SOURCE_SHA = "a7039c7c777d6a69aa543bf91bc6cd345f97965cba3b92c57d830cdf304b1c91"
METRIC_SHA = "154d8580f84993ab569a34cc97e5f927bdd8b9fd159e4fbdca741f10d5972a0d"
INFERENCE_SHA = "c8b081f8f5f697ed35c118edf8ed739d73fabf21d2b3634a82f0e101d76ab05c"
POOL_MANIFEST_SHA = "d107a70b1e21f702a2fb036e7d9060a2facd1b6739187638b1405699f789584c"
SPLIT_COUNTS = {"dev": (64, 64), "valid": (2156, 195), "test": (None, 195)}
PRELIMINARY_TEST_BLOCKS = 2295
SEED = 20261120


def _checked(path, checksum):
    if file_hash(path) != checksum:
        raise ValueError(f"Unexpected fingerprint for {path}")
    return path


def _source_manifest():
    return read_json(_checked(STANDARD_RUN / "source_manifest.json", SOURCE_SHA))


def load_library():
    rows = sorted(read_jsonl(_checked(LIBRARY_PATH, legacy.LIBRARY_HASH)), key=lambda row: row["id"])
    if (len(rows) != 10150 or len({row["id"] for row in rows}) != 10150
            or len({row["source_dialogue_id"] for row in rows}) != 910
            or any(row["split"] != "train" for row in rows)):
        raise ValueError("Expected 10,150 unique examples from 910 official training dialogues")
    return rows


def load_valid_pools():
    """Return authenticated legacy top20, candidate displays and anonymous slot mappings."""
    source = _source_manifest()
    path = _checked(STANDARD_RUN / "queries.jsonl", source["queries"]["sha256"])
    _checked(STANDARD_RUN / "pools/valid/manifest.json", POOL_MANIFEST_SHA)
    return fit_data.load_pools(STANDARD_RUN, read_jsonl(path), "valid")


def _stratified(rows, size, namespace, key, *, distinct_sources=False):
    if size % 4:
        raise ValueError("Sample size must be divisible by four")
    ordered = sorted(rows, key=lambda row: (key(row), row["id"]))
    selected, seen = [], set()
    for quartile in range(4):
        candidates = ordered[quartile * len(ordered) // 4:(quartile + 1) * len(ordered) // 4]
        target = (quartile + 1) * size // 4
        for row in sorted(candidates, key=lambda item: legacy.random_key(SEED, namespace, item["id"])):
            if distinct_sources and row["source_dialogue_id"] in seen:
                continue
            selected.append(row)
            seen.add(row["source_dialogue_id"])
            if len(selected) == target:
                break
        if len(selected) != target:
            raise ValueError(f"Insufficient eligible rows in {namespace} length quartile {quartile + 1}")
    return selected


def _valid_sources(frozen):
    return read_jsonl(_checked(STANDARD_RUN / "dialogues-valid.jsonl", frozen["dialogues"]["sha256"]))


def _split_file(frozen, split):
    return next(row for row in frozen["esconv"]["files"] if Path(row["path"]).name == f"{split}.txt")


def _development_sources(split, library, frozen):
    """Link official train/valid files without opening the all-split canonical array."""
    fingerprint = _split_file(frozen, split)
    path = _checked(Path(fingerprint["path"]), fingerprint["sha256"])
    archived = library if split == "train" else _valid_sources(frozen)
    id_by_hash = {row["raw_dialogue_sha256"]: row["source_dialogue_id"] for row in archived}
    result = {}
    for number, row in enumerate(read_jsonl(path), 1):
        content_hash = legacy.raw_hash(row["dialog"])
        key = id_by_hash[content_hash]
        if key in result:
            raise ValueError(f"Duplicated official {split} source {key}")
        result[key] = {"id": key, "source": "ESConv", "split": split, "source_row": number,
                       "turns": legacy.adapt_esconv(row, canonical=False), "raw_dialogue_sha256": content_hash}
    if set(result) != set(id_by_hash.values()) or len(result) != frozen["esconv"]["official_counts"][split]:
        raise ValueError(f"Unmapped official {split} sources")
    return result


def _locked_test_groups(sources, frozen):
    # The pinned full historical audit found zero edges joining ESConv and ExTES.
    # Its connected components restricted to ESConv can thus be reproduced alone.
    if frozen["near_duplicates"]["cross_dataset_links"]:
        raise ValueError("Cross-dataset duplicate links require the complete historical source inventory")
    files = frozen["historical_source_files"]
    canonical_ids = {f"esconv_{i}" for i in range(sum(frozen["esconv"]["official_counts"].values()))}
    _, _, actual, prior = legacy.prior_exposure(
        legacy.DEFAULT_PRIOR_CARE, legacy.DEFAULT_PRIOR_RAG, canonical_ids, frozen=files)
    if actual != files:
        raise ValueError("Near-duplicate provenance changed")
    membership, groups, _ = legacy.source_groups(sources, [(key, turns) for key, turns in prior if key in sources])
    for row in _valid_sources(frozen):
        if row["source_dialogue_id"] not in membership:
            continue
        group = membership[row["source_dialogue_id"]]
        if group != row["near_duplicate_group"] or sorted(groups[group]) != row["near_duplicate_group_members"]:
            raise ValueError(f"ESConv source group differs for {row['source_dialogue_id']}")
    return membership, groups


def _blocks(split, sources, membership, groups, tokenizer, fingerprint, train_ids, heldout_links=()):
    official = "train" if split == "dev" else split
    cases, refs = [], []
    for key, source in sources.items():
        if source["split"] != official:
            continue
        group = membership[key]
        members = sorted(groups[group])
        if split == "dev" and set(members).intersection(heldout_links):
            continue
        excluded = sorted({key} | train_ids.intersection(members))
        queries, answers = build_valid_dialogue(
            source, group, members, excluded, tokenizer, 3072, fingerprint, cohort=split)
        cases.extend(queries)
        refs.extend(answers)
    if split == "dev":
        cases = _stratified(cases, 64, "optimal-dev", lambda row: row["history_tokens"], distinct_sources=True)
        answers = {row["query_id"]: row for row in refs}
        refs = [answers[row["id"]] for row in cases]
    return cases, refs


def _baseline_rows(path, checksum, field):
    rows = [row for row in read_jsonl(_checked(path, checksum)) if row["method"] == "baseline"]
    result = {row[field]: row for row in rows}
    if len(rows) != 2156 or len(result) != len(rows):
        raise ValueError(f"Incorrect archived baseline coverage: {path}")
    return result


class _ArchivedTransport:
    """Serve pinned response bytes only for the exact request produced by today's runner."""

    def __init__(self, root, manifest, tokenizer, config):
        self.root = root
        self.manifest = manifest
        self.tokenizer = tokenizer
        self.batch_size = config["batch"]
        self.runtime = manifest["request_signature"]["runtime"]
        self.calls = Counter()

    def _hardware(self):
        return self.manifest["request_signature"]["hardware"]

    def infer(self, phase, inputs, *, max_tokens, cache_namespace):
        from ..support_fit.profile_runner import identity

        outputs = {}
        for label, messages in inputs.items():
            key, request, count = identity(self, messages, self.tokenizer, self.manifest["checkpoint"],
                                           max_tokens, cache_namespace)
            if key not in self.manifest["cache_sha256"]:
                raise ValueError(f"Unrecognized archived request in {phase}: {label}")
            path = self.root / key[:2] / f"{key}.json"
            row = read_json(_checked(path, self.manifest["cache_sha256"][key]))
            if row["request"] != request or row["cache_key"] != key or row["input_tokens"] != count:
                raise ValueError(f"Replayed request differs from the saved record in {phase}: {label}")
            outputs[label] = row
            self.calls[phase] += 1
        return outputs


def replay_baseline(cases, refs, tokenizer, *, execution=None):
    """Run the production semantic arm against pinned rank, repair and generation records."""
    from . import runner

    full = PROFILE_RUN / "runs/full"
    metrics = read_json(_checked(full / "metrics/metric-manifest.json", METRIC_SHA))
    inference = read_json(_checked(full / "inference-manifest.json", INFERENCE_SHA))
    ranks, replies = (
        _baseline_rows(full / name, metrics["inputs_sha256"][str(full / name)], "id")
        for name in ("rankings.jsonl", "replies.jsonl"))
    per_item = _baseline_rows(full / "metrics/per_item_metrics.jsonl",
                              metrics["artifact_sha256"]["per_item_metrics.jsonl"], "query_id")
    case_by_id = {case["id"]: case for case in cases}
    ref_by_id = {row["query_id"]: row for row in refs}
    pools = load_valid_pools()
    if not (case_by_id.keys() == ref_by_id.keys() == pools.keys() == ranks.keys() == replies.keys() == per_item.keys()):
        raise ValueError("Historical baseline and official validation targets differ")
    config = runner.options()
    archive = _ArchivedTransport(PROFILE_RUN / "real/inference/cache", inference, tokenizer, config)
    library = {row["id"]: row for row in load_library()}
    identities = []
    # Chunk for CPU memory only. Requests bind chat tokens, hardware and original batch policy.
    for start in range(0, len(cases), 64):
        chunk = cases[start:start + 64]
        traces = [{"id": case["id"], "source_dialogue_id": case["source_dialogue_id"],
                   "top20_by_method": {"semantic": [row["id"] for row in pools[case["id"]]["top20"]]}}
                  for case in chunk]
        actual = runner.generate_chunk(chunk, traces, library, archive, tokenizer, config, ("semantic",), "replay")
        if [row["id"] for row in actual] != [case["id"] for case in chunk]:
            raise ValueError("Production runner emitted missing or unordered baseline rows")
        for row in actual:
            key = row["id"]
            rank, reply, score = ranks[key], replies[key], per_item[key]
            if (rank["slot_to_candidate"] != row["slots"] or rank["ranking"] != row["ranking"]
                    or rank["top3"] != row["top3"] or rank["first_request"] != row["rank_request"]
                    or rank["repair_request"] != row["rank_repair"] or rank["fallback"] != row["rank_fallback"]
                    or row["rank_status"] != rank["parse_status"]
                    or row["top8"] != [c["id"] for c in pools[key]["candidates"]]
                    or reply["cache_key"] != row["request_key"] or reply["ordered_display_sha256"] != row["display_sha256"]
                    or reply["reply"] != row["reply"] or reply["output_tokens"] != row["reply_tokens"]
                    or any(reply[name] != row[name] for name in (
                        "history_tokens", "history_sha256", "example_tokens", "actual_k", "extra_state_tokens",
                        "candidate_ids", "messages_sha256", "truncated"))
                    or score["ranking"] != row["ranking"] or score["prediction_sha256"] != digest(row["reply"])
                    or score["reference_sha256"] != digest(ref_by_id[key]["reference"])):
                raise ValueError(f"Production ranking, generation or BERT17 pair differs for {key}")
            identities.append([key, row["rank_request"], row["rank_repair"], row["top3"], row["request_key"],
                               score["prediction_sha256"], score["reference_sha256"]])
    mean = fmean(row["BERT17"] for row in per_item.values())
    if round(mean, 4) != 85.5049:
        raise ValueError(f"Archival BERT17 regression failed: {mean}")
    if execution is not None:
        execution.update(inference_manifest_sha256=INFERENCE_SHA, requests=dict(archive.calls),
                         ordered_replay_identities_sha256=digest(identities))
    return {"targets": len(ranks), "bert17": mean, "metric_manifest_sha256": METRIC_SHA,
            "historical_pool_manifest_sha256": POOL_MANIFEST_SHA}


def _valid_regression(cases, refs, tokenizer, frozen):
    original = read_jsonl(_checked(STANDARD_RUN / "queries.jsonl", frozen["queries"]["sha256"]))
    if len(original) != len(cases):
        raise ValueError("Rebuilt valid targets differ in count")
    # The smoke assignment belongs to the historical job, not to the source data.
    for case, old in zip(cases, original, strict=True):
        if case != {key: value for key, value in old.items() if key != "smoke"}:
            raise ValueError(f"Visible prefix or exclusions differ for {case['id']}")
    expected = read_jsonl(_checked(STANDARD_RUN / "references-valid.jsonl", frozen["references"]["valid"]["sha256"]))
    if refs != expected:
        raise ValueError("Rebuilt valid references differ from the full supporter-block protocol")
    return replay_baseline(cases, refs, tokenizer)


def _directory(run, split):
    if split not in SPLIT_COUNTS:
        raise ValueError(f"Unknown optimal matching split: {split}")
    run = Path(run)
    if split == "test":
        from .__main__ import test_lock

        lock = run / "test-lock.json"
        if not lock.is_file() or read_json(lock) != test_lock(run):
            raise ValueError("Freeze the validated protocol with lock-test before opening official test data")
    return run / "data" / split


def prepare(run, split):
    """Freeze immutable split files, validate sources and run model-free regression on valid."""
    target = _directory(run, split)
    frozen = _source_manifest()
    _checked(INDEX_PATH, fit_data.INDEX_SHA256)
    library = load_library()
    train_ids = {row["source_dialogue_id"] for row in library}
    valid_groups = _valid_sources(frozen)
    valid_members = {member for row in valid_groups for member in row["near_duplicate_group_members"]}
    if split == "test":
        sources, files = legacy.load_esconv(legacy.DEFAULT_ESCONV)
        if files != frozen["esconv"]["files"] or Counter(x["split"] for x in sources.values()) != frozen["esconv"]["official_counts"]:
            raise ValueError("Official ESConv split differs from the audited inputs")
        membership, groups = _locked_test_groups(sources, frozen)
    elif split == "valid":
        sources = _development_sources("valid", library, frozen)
        membership = {row["source_dialogue_id"]: row["near_duplicate_group"] for row in valid_groups}
        groups = {row["near_duplicate_group"]: row["near_duplicate_group_members"] for row in valid_groups}
    else:
        sources = _development_sources("train", library, frozen)
        # Legacy benchmark text bundles contain records from multiple official splits.
        # The development query exclusions use only official training dialogue text and
        # previously frozen validation group IDs, without opening any mixed bundle.
        membership, groups, _ = legacy.source_groups(sources, [])
    for record in frozen["tokenizer"]:
        _checked(Path(record["path"]), record["sha256"])
    tokenizer = local_tokenizer(legacy.DEFAULT_TOKENIZER)
    official = "train" if split == "dev" else split
    fingerprint = _split_file(frozen, official)
    cases, refs = _blocks(split, sources, membership, groups, tokenizer, fingerprint, train_ids, valid_members)
    ids = {case["id"] for case in cases}
    unique_sources = {case["source_dialogue_id"] for case in cases}
    expected_queries, expected_sources = SPLIT_COUNTS[split]
    if ((expected_queries is not None and len(cases) != expected_queries) or len(unique_sources) != expected_sources
            or not cases or len(ids) != len(cases)
            or [row["id"] for row in cases] != [row["query_id"] for row in refs]):
        raise ValueError(f"Incomplete or duplicate targets in {split}")
    report = _valid_regression(cases, refs, tokenizer, frozen) if split == "valid" else None
    freeze_jsonl(target / "queries.jsonl", cases)
    freeze_jsonl(target / "references.jsonl", refs)
    outputs = ["queries.jsonl", "references.jsonl"]
    if split == "dev":
        examples = _stratified(library, 128, "optimal-calibration",
                               lambda row: sum(len(turn["text"]) for turn in row["turns"]) + len(row["reply"]))
        freeze_json(target / "calibration-ids.json", [row["id"] for row in examples])
        outputs.append("calibration-ids.json")
    cross_split = sorted(key for key in unique_sources if any(
        member not in sources or sources[member]["split"] != official for member in groups[membership[key]]))
    manifest = {
        "split": split, "official_split": official, "queries": len(cases), "sources": len(unique_sources),
        "cross_split_duplicate_sources": cross_split,
        "cross_split_duplicate_queries": sum(case["source_dialogue_id"] in cross_split for case in cases),
        "source_manifest_sha256": SOURCE_SHA, "library_sha256": legacy.LIBRARY_HASH,
        "index_sha256": fit_data.INDEX_SHA256, "official_split_input": fingerprint,
        "archive_regression": report,
        "artifacts": {name: file_hash(target / name) for name in outputs},
    }
    if split == "dev":
        manifest["duplicate_audit_scope"] = "Train components and frozen valid exclusions; official test stays sealed."
    elif split == "test":
        manifest["target_count_audit"] = {
            "preliminary_role_count": PRELIMINARY_TEST_BLOCKS,
            "observed_complete_supporter_blocks": len(refs),
            "delta": len(refs) - PRELIMINARY_TEST_BLOCKS,
            "rule": "Immediate complete supporter block after a user block in pinned official source.",
            "observed_by_source": dict(sorted(Counter(row["source_dialogue_id"] for row in refs).items())),
        }
        prior = frozen["parent_source_manifest"]
        manifest["historical_test_exposure"] = read_json(_checked(Path(prior["path"]), prior["sha256"]))["test_scope"]
        manifest["test_to_train_duplicate_links"] = {
            key: sorted(train_ids.intersection(groups[membership[key]])) for key in cross_split
            if train_ids.intersection(groups[membership[key]])}
    freeze_json(target / "manifest.json", manifest)
    return manifest


def load_cases(run, split):
    """Read only the query artifact. References are intentionally outside the inference loader."""
    target = _directory(run, split)
    manifest = read_json(target / "manifest.json")
    if manifest["split"] != split or manifest["source_manifest_sha256"] != SOURCE_SHA:
        raise ValueError("Query manifest has a different split or source")
    return read_jsonl(_checked(target / "queries.jsonl", manifest["artifacts"]["queries.jsonl"]))


def load_references(run, split):
    """Access the separate frozen complete-block answers from the scoring stage."""
    target = _directory(run, split)
    manifest = read_json(target / "manifest.json")
    if manifest["split"] != split or manifest["source_manifest_sha256"] != SOURCE_SHA:
        raise ValueError("Reference manifest has a different split or source")
    return read_jsonl(_checked(target / "references.jsonl", manifest["artifacts"]["references.jsonl"]))


def audit_baseline(run):
    """Read the prepared valid data and replay its historical control with zero model calls."""
    execution = {}
    result = replay_baseline(load_cases(run, "valid"), load_references(run, "valid"),
                             local_tokenizer(legacy.DEFAULT_TOKENIZER), execution=execution)
    source = legacy.REPOSITORY / "src/acr"
    used = ("optimal/data.py", "optimal/runner.py", "runtime.py", "retrieval.py", "pipeline.py",
            "support_fit/data.py", "support_fit/ranking_v2.py", "support_fit/profile_prompts.py",
            "support_fit/methods.py", "support_fit/dual_runner.py", "support_fit/profile_runner.py")
    execution["source_sha256"] = {name: file_hash(source / name) for name in used}
    receipt = {**result, **execution}
    path = Path(run) / "verification/baseline" / digest(receipt) / "receipt.json"
    freeze_json(path, receipt)
    return {**receipt, "receipt": str(path)}
