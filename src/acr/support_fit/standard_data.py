"""Freeze source-aligned references and official validation queries for standard evaluation."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import groupby, pairwise
import json
from pathlib import Path
from zipfile import ZipFile

from .. import data as legacy
from ..io import digest, file_hash, freeze_json, freeze_jsonl, read_json, read_jsonl
from ..runtime import local_tokenizer, render_turns, token_count
from .data import DEFAULT_ROOT as DEFAULT_PARENT


DEFAULT_RUN = legacy.REPOSITORY / "experiments/support-fit-standard-eval-v1"
VERSION = "support-fit-standard-data-v1"
ESCONV_COUNTS = {"train": 910, "valid": 195, "test": 195}
VALID_QUERIES = 2156
REFERENCE_JOIN = "newline in original source order"
SUFFIX_RULE = (
    "Keep the longest consecutive sequence of complete message blocks from the newest user block "
    "backward that fits the frozen Qwen role/ID-rendered history budget. If the newest block alone "
    "exceeds the budget, keep recent complete messages within it, then keep the longest fitting "
    "Qwen token suffix of the preceding message, preserving its role and original ID. A token "
    "suffix must decode to a nonempty literal suffix at a valid character boundary."
)
SMOKE_RULE = (
    "Six distinct sources per quartile of history tokens across all valid queries. Exclude exact "
    "parent history digests. Select the longest eligible history first, then fill each quartile by "
    "seeded SHA256 order."
)


def message_blocks(turns):
    """Return start and exclusive stop positions of consecutive same-role blocks."""
    start = 0
    blocks = []
    for _, group in groupby(turns, key=lambda turn: turn["speaker"]):
        stop = start + sum(1 for _ in group)
        blocks.append((start, stop))
        start = stop
    return blocks


def rendered_hash(turns):
    return sha256(render_turns(turns).encode("utf-8")).hexdigest()


def freeze_visible_history(prefix, blocks, tokenizer, budget):
    """Retain a single suffix shared by retrieval, analyses, reranking, and generation."""
    if not prefix or prefix[-1]["speaker"] != "user" or budget <= 0:
        raise ValueError("History must end with a user message and have a positive token budget")
    original_tokens = token_count(tokenizer, render_turns(prefix))
    visible, used_tokens, clipped_tokens = prefix, original_tokens, 0
    if original_tokens > budget:
        visible = []
        for start, _ in reversed(blocks):
            candidate = prefix[start:]
            size = token_count(tokenizer, render_turns(candidate))
            if size > budget:
                break
            visible, used_tokens = candidate, size
        if not visible:
            # The current user block alone exceeds the budget. Preserve complete recent
            # user messages, then fill the remaining space with a suffix of one message.
            current_start, current_stop = blocks[-1]
            for index in range(current_stop - 1, current_start - 1, -1):
                turn = prefix[index]
                candidate = [turn, *visible]
                size = token_count(tokenizer, render_turns(candidate))
                if size <= budget:
                    visible, used_tokens = candidate, size
                    continue
                text = turn["text"]
                tokens = tokenizer.encode(text, add_special_tokens=False, verbose=False)
                for keep in range(min(len(tokens) - 1, budget), 0, -1):
                    suffix = tokenizer.decode(tokens[-keep:], clean_up_tokenization_spaces=False)
                    if not suffix.strip() or not text.endswith(suffix):
                        continue
                    candidate = [{**turn, "text": suffix}, *visible]
                    size = token_count(tokenizer, render_turns(candidate))
                    if size <= budget:
                        visible, used_tokens, clipped_tokens = candidate, size, len(tokens) - keep
                        break
                break
            if not visible:
                raise ValueError(f"Token budget cannot preserve the current user message {prefix[-1]['id']}")
    return visible, {
        "history_tokens": used_tokens,
        "original_history_tokens": original_tokens,
        "history_truncation": {
            "dropped_messages": len(prefix) - len(visible),
            "clipped_first_message_tokens": clipped_tokens,
        },
    }


def following_reference(turns, endpoint):
    """Return the immediate supporter block or an auditable exclusion reason."""
    start = endpoint + 1
    if start == len(turns):
        return [], "terminal"
    if turns[start]["speaker"] != "supporter":
        return [], "next_turn_is_user"
    return list(next(groupby(turns[start:], key=lambda turn: turn["speaker"]))[1]), None


def _extes_message_paths(raw_row):
    return [
        ["content", index, role]
        for index, item in enumerate(raw_row["content"])
        for role in item
        if role.strip().casefold() in {"user", "ai"}
    ]


def _message_path(turn, extes_paths):
    index = int(turn["id"][1:])
    return ["dialog", index, "text"] if extes_paths is None else extes_paths[index]


def reference_entry(case, source, endpoint, fingerprint, *, extes_paths=None):
    turns = source["turns"]
    messages, reason = following_reference(turns, endpoint)
    source_type = "original_esconv_corpus_reply" if extes_paths is None else "synthetic_extes_release_reply"
    return {
        "query_id": case["id"], "source_dialogue_id": source["id"],
        "dataset": source["source"], "split": source["split"], "cohort": case["cohort"],
        "source_file": fingerprint, "source_row": source["source_row"],
        "raw_dialogue_sha256": source["raw_dialogue_sha256"],
        "endpoint_turn_id": turns[endpoint]["id"],
        "endpoint_message_path": _message_path(turns[endpoint], extes_paths),
        "next_turn_id": turns[endpoint + 1]["id"] if endpoint + 1 < len(turns) else None,
        "original_input_prefix_sha256": digest(turns[:endpoint + 1]),
        "visible_turns_sha256": case["visible_turns_sha256"],
        "rendered_history_sha256": case["rendered_history_sha256"],
        "reference_turn_ids": [message["id"] for message in messages],
        "reference_message_paths": [_message_path(message, extes_paths) for message in messages],
        "reference": "\n".join(message["text"] for message in messages) if messages else None,
        "reference_first_message": messages[0]["text"] if messages else None,
        "reference_source": source_type, "reference_join_rule": REFERENCE_JOIN,
        "eligible": bool(messages), "exclusion_reason": reason,
    }


def align_pilot_prefix(case, source):
    """Match original source row, endpoint, and exact prefix before reading any reference."""
    for case_field, source_field in (("source_dialogue_id", "id"), ("source", "source"),
                                     ("source_row", "source_row"), ("split", "split"),
                                     ("raw_dialogue_sha256", "raw_dialogue_sha256")):
        if case[case_field] != source[source_field]:
            raise ValueError(f"Frozen pilot source differs at {case_field}: {case['id']}")
    endpoints = [index for index, turn in enumerate(source["turns"]) if turn["id"] == case["endpoint_turn_id"]]
    if len(endpoints) != 1:
        raise ValueError(f"Frozen pilot endpoint is absent or ambiguous: {case['id']}")
    endpoint = endpoints[0]
    prefix = source["turns"][:endpoint + 1]
    if (prefix[-1]["speaker"] != "user" or prefix != case["turns"]
            or case["visible_turns_sha256"] != digest(prefix)
            or case["rendered_history_sha256"] != rendered_hash(prefix)):
        raise ValueError(f"Frozen pilot input is not the exact endpoint prefix: {case['id']}")
    return endpoint


def _pilot_references(parent_queries, sources, esconv_valid_file, extes_file, extes_rows):
    refs = []
    expected = {"pilot": ("ESConv", "valid"), "extes": ("ExTES", "official_release")}
    for case in parent_queries:
        cohort = case["cohort"]
        if cohort not in expected:
            continue
        source = sources[case["source_dialogue_id"]]
        if (source["source"], source["split"]) != expected[cohort]:
            raise ValueError(f"Pilot reference has the wrong official source: {case['id']}")
        endpoint = align_pilot_prefix(case, source)
        if cohort == "extes":
            paths = _extes_message_paths(extes_rows[source["source_row"] - 1])
            fingerprint = extes_file
        else:
            paths, fingerprint = None, esconv_valid_file
        refs.append(reference_entry(case, source, endpoint, fingerprint, extes_paths=paths))
    counts = {cohort: Counter(row["exclusion_reason"] or "eligible" for row in refs if row["cohort"] == cohort)
              for cohort in expected}
    block_sizes = {cohort: Counter(len(row["reference_turn_ids"]) for row in refs
                                  if row["cohort"] == cohort and row["eligible"])
                   for cohort in expected}
    if (counts != {"pilot": {"eligible": 58, "next_turn_is_user": 20, "terminal": 2},
                   "extes": {"eligible": 38, "terminal": 2}}
            or block_sizes["pilot"] != {1: 46, 2: 11, 3: 1}):
        raise ValueError(f"Unexpected pilot reference coverage: {counts}, supporter blocks: {block_sizes}")
    return refs, {cohort: {"counts": dict(counts[cohort]), "eligible_block_sizes": dict(block_sizes[cohort])}
                  for cohort in expected}


def _check_parent_replies(parent, refs):
    methods = {"N0", "B", "D", "P", "G", "M"}
    for cohort in ("pilot", "extes"):
        expected = {row["query_id"]: row for row in refs if row["cohort"] == cohort}
        observed = set()
        for reply in read_jsonl(parent / f"replies/{cohort}.jsonl"):
            ref = expected.get(reply["id"])
            key = (reply["id"], reply["method"])
            if (ref is None or reply["method"] not in methods or key in observed
                    or reply["history_sha256"] != ref["visible_turns_sha256"]
                    or reply["source_dialogue_id"] != ref["source_dialogue_id"]
                    or reply["split"] != cohort):
                raise ValueError(f"Frozen parent reply fails source alignment: {cohort} {key}")
            observed.add(key)
        if len(observed) != len(expected) * len(methods):
            raise ValueError(f"Frozen parent reply matrix is incomplete: {cohort}")


def build_valid_dialogue(source, group, members, excluded, tokenizer, budget, source_file, *, cohort=None):
    """Build complete user/supporter block pairs on the source's official split."""
    split = source["split"]
    cases, refs = [], []
    turns = source["turns"]
    blocks = message_blocks(turns)
    for block_index, ((start, stop), (reply_start, reply_stop)) in enumerate(pairwise(blocks)):
        if turns[start]["speaker"] != "user":
            continue
        endpoint = turns[stop - 1]["id"]
        prefix = turns[:stop]
        visible, history = freeze_visible_history(prefix, blocks[:block_index + 1], tokenizer, budget)
        case = {
            "id": f"{source['id']}_{endpoint}", "source_dialogue_id": source["id"],
            "source": "ESConv", "split": split, "cohort": cohort or split, "source_row": source["source_row"],
            "near_duplicate_group": group, "near_duplicate_group_members": members,
            "excluded_candidate_source_ids": excluded,
            "endpoint_turn_id": endpoint, "current_user_block_turn_ids": [turn["id"] for turn in turns[start:stop]],
            "original_input_prefix_sha256": digest(prefix), "raw_dialogue_sha256": source["raw_dialogue_sha256"],
            "turns": visible, "visible_turns_sha256": digest(visible), "rendered_history_sha256": rendered_hash(visible),
            **history,
        }
        ref = reference_entry(case, source, stop - 1, source_file)
        if (stop != reply_start or not ref["eligible"]
                or ref["reference_turn_ids"] != [turn["id"] for turn in turns[reply_start:reply_stop]]):
            raise ValueError(f"Reference differs from the immediate supporter block: {case['id']}")
        cases.append(case)
        refs.append(ref)
    return cases, refs


def _smoke_selection(cases, seed, parent_history_digests):
    ordered = sorted(cases, key=lambda case: (case["history_tokens"], case["id"]))
    longest = next(case for case in reversed(ordered) if case["visible_turns_sha256"] not in parent_history_digests)
    selection = []
    used_sources = {longest["source_dialogue_id"]}
    for index in range(4):
        quartile = ordered[index * len(ordered) // 4:(index + 1) * len(ordered) // 4]
        selected = [longest["id"]] if longest in quartile else []
        quartile.sort(key=lambda case: legacy.random_key(seed, f"standard-eval:smoke:{index}", case["id"]))
        for case in quartile:
            if case["source_dialogue_id"] in used_sources or case["visible_turns_sha256"] in parent_history_digests:
                continue
            selected.append(case["id"])
            used_sources.add(case["source_dialogue_id"])
            if len(selected) == 6:
                break
        if len(selected) != 6:
            raise ValueError(f"Insufficient distinct smoke dialogues in history quartile {index + 1}")
        selection.extend(selected)
    return selection


def _fingerprints_match(current, frozen):
    key = lambda record: (Path(record["path"]).name, record["sha256"])
    return sorted(map(key, current)) == sorted(map(key, frozen))


def _read_extes_rows(path):
    if path.suffix.lower() == ".zip":
        with ZipFile(path) as archive:
            return json.loads(archive.read("ExTES.json"))
    return read_json(path)


def _assert_parent_lock(parent, frozen):
    paths = {"protocol_sha256": "protocol.json", "query_sha256": "queries.jsonl",
             "source_manifest_sha256": "source_manifest.json"}
    for field, name in paths.items():
        if file_hash(parent / name) != frozen[field]:
            raise ValueError(f"Parent artifact differs from its behavior lock: {name}")


def prepare(run=DEFAULT_RUN, *, parent=DEFAULT_PARENT, esconv=legacy.DEFAULT_ESCONV,
            extes=legacy.DEFAULT_EXTES, prior_care=legacy.DEFAULT_PRIOR_CARE,
            prior_rag=legacy.DEFAULT_PRIOR_RAG, tokenizer_path=legacy.DEFAULT_TOKENIZER):
    run, parent, esconv, extes, prior_care, prior_rag, tokenizer_path = map(
        Path, (run, parent, esconv, extes, prior_care, prior_rag, tokenizer_path)
    )
    if run.resolve().is_relative_to(parent.resolve()):
        raise ValueError("The new data artifacts require a directory outside the frozen parent experiment")
    frozen = read_json(parent / "frozen-methods.json")["behavior"]
    _assert_parent_lock(parent, frozen)
    parent_manifest = read_json(parent / "source_manifest.json")
    protocol = read_json(parent / "protocol.json")
    seed, history_budget = protocol["seed"], protocol["inference"]["history_tokens"]
    esconv_sources, esconv_files = legacy.load_esconv(esconv)
    official_counts = Counter(source["split"] for source in esconv_sources.values())
    if official_counts != ESCONV_COUNTS or not _fingerprints_match(esconv_files, parent_manifest["esconv"]["files"]):
        raise ValueError("Official ESConv split counts or fingerprints differ from the frozen parent")
    valid_file = next(record for record in esconv_files if Path(record["path"]).name == "valid.txt")
    extes_sources, extes_audit = legacy.load_extes(extes)
    extes_file = {key: extes_audit[key] for key in ("path", "sha256", "member_sha256", "revision")}
    if extes.suffix.lower() == ".zip":
        extes_file["member"] = "ExTES.json"
    for field in ("sha256", "member_sha256", "revision"):
        if extes_file[field] != parent_manifest["extes"][field]:
            raise ValueError(f"ExTES {field} differs from the frozen parent source")

    sources = esconv_sources | extes_sources
    parent_queries = read_jsonl(parent / "queries.jsonl")
    pilot_refs, pilot_coverage = _pilot_references(parent_queries, sources, valid_file, extes_file,
                                                   _read_extes_rows(extes))
    _check_parent_replies(parent, pilot_refs)
    pilot_path = run / "references-pilot.jsonl"
    freeze_jsonl(pilot_path, pilot_refs)

    library = legacy.verify_library(esconv_sources, prior_rag)
    index = legacy.source_file(prior_rag / "experiments/r0-20261117-format-v2/retrieval/index.npz")
    for current, name in ((library, "train_library"), (index, "fixed_index")):
        if current["sha256"] != parent_manifest[name]["sha256"]:
            raise ValueError(f"The current {name} differs from the frozen parent source")
    tokenizer_files = [legacy.source_file(tokenizer_path / name) for name in ("tokenizer.json", "tokenizer_config.json")]
    if not _fingerprints_match(tokenizer_files, parent_manifest["tokenizer"]):
        raise ValueError("The visible history tokenizer differs from the frozen parent source")
    tokenizer = local_tokenizer(tokenizer_path)

    prior_files = parent_manifest["exposure"]["legacy_source_and_inference_manifests"]
    old, recent, checked_files, prior_texts = legacy.prior_exposure(
        prior_care, prior_rag, set(esconv_sources), frozen=prior_files,
    )
    if checked_files != prior_files:
        raise ValueError("Historical exposure source fingerprints differ from the frozen parent")
    membership, groups, duplicate_audit = legacy.source_groups(sources, prior_texts)
    if duplicate_audit != parent_manifest["near_duplicates"]:
        raise ValueError("Near-duplicate audit differs from the frozen parent")
    for case in parent_queries:
        source_id = case["source_dialogue_id"]
        group = membership[source_id]
        if group != case["near_duplicate_group"] or sorted(groups[group]) != case["near_duplicate_group_members"]:
            raise ValueError(f"Near-duplicate membership differs from the frozen parent: {source_id}")

    train_ids = {identifier for identifier, row in esconv_sources.items() if row["split"] == "train"}
    library_counts = Counter(row["source_dialogue_id"] for row in read_jsonl(library["path"]))
    if set(library_counts) != train_ids:
        raise ValueError("Verified library source set differs from the official ESConv train source set")
    queries, valid_refs, dialogues = [], [], []
    parent_cohorts = {row["source_dialogue_id"]: row["cohort"] for row in parent_queries}
    for source in esconv_sources.values():
        if source["split"] != "valid":
            continue
        identifier = source["id"]
        group = membership[identifier]
        members = sorted(groups[group])
        excluded = sorted({identifier, *train_ids.intersection(members)})
        cases, refs = build_valid_dialogue(source, group, members, excluded, tokenizer, history_budget, valid_file)
        queries.extend(cases)
        valid_refs.extend(refs)
        dialogues.append({
            "source_dialogue_id": identifier, "source_row": source["source_row"],
            "canonical_source_row": int(identifier.removeprefix("esconv_")) + 1,
            "raw_dialogue_sha256": source["raw_dialogue_sha256"],
            "near_duplicate_group": group, "near_duplicate_group_members": members,
            "group_member_splits": {member: sources[member]["split"] for member in members},
            "excluded_candidate_source_ids": excluded,
            "excluded_train_library_entries": {item: library_counts[item] for item in excluded if item in library_counts},
            "inherited_parent_cohort": parent_cohorts.get(identifier),
            "prior_care_id_recorded": identifier in old, "prior_r0_r1_model_input": identifier in recent,
            "query_ids": [case["id"] for case in cases],
            "leading_supporter_message_count": len(list(next(groupby(source["turns"], key=lambda turn: turn["speaker"]))[1]))
                                               if source["turns"][0]["speaker"] == "supporter" else 0,
            "terminal_user_block": source["turns"][-1]["speaker"] == "user",
        })
    if len(dialogues) != ESCONV_COUNTS["valid"] or len(queries) != VALID_QUERIES or any(
        not row["query_ids"] for row in dialogues
    ):
        raise ValueError(f"Unexpected valid source or query coverage: {len(dialogues)} dialogues, {len(queries)} queries")
    smoke = _smoke_selection(queries, seed, {case["visible_turns_sha256"] for case in parent_queries})
    smoke_set = set(smoke)
    for case in queries:
        case["smoke"] = case["id"] in smoke_set

    query_path = run / "queries.jsonl"
    dialogue_path = run / "dialogues-valid.jsonl"
    valid_path = run / "references-valid.jsonl"
    freeze_jsonl(query_path, queries)
    freeze_jsonl(dialogue_path, dialogues)
    freeze_jsonl(valid_path, valid_refs)
    manifest = {
        "version": VERSION, "seed": seed, "history_tokens": history_budget, "suffix_policy": SUFFIX_RULE,
        "esconv": {"official_counts": dict(official_counts), "files": esconv_files},
        "extes": {**extes_file, "source_type": "synthetic_llm_generated"},
        "parent_source_manifest": legacy.source_file(parent / "source_manifest.json"),
        "parent_queries": legacy.source_file(parent / "queries.jsonl"),
        "parent_replies": {cohort: legacy.source_file(parent / f"replies/{cohort}.jsonl") for cohort in ("pilot", "extes")},
        "train_library": library, "fixed_index": index, "tokenizer": tokenizer_files,
        "near_duplicates": duplicate_audit, "historical_source_files": checked_files,
        "dialogues": legacy.source_file(dialogue_path), "queries": legacy.source_file(query_path),
        "queries_content_sha256": digest(queries),
        "references": {"pilot": legacy.source_file(pilot_path), "valid": legacy.source_file(valid_path)},
        "source_indexing": "source_row and canonical_source_row are 1-based. Raw corpora omit message IDs. "
                           "Use stable zero-based tN IDs in source message order and retain raw message paths. "
                           "ExTES tN counts the flattened User and AI fields in original object order.",
        "sample_order": "Official valid.txt source line order, then target user-block endpoint order.",
        "pilot_reference_coverage": pilot_coverage,
        "valid_coverage": {
            "dialogues": len(dialogues), "queries": len(queries),
            "supporter_block_sizes": dict(Counter(len(row["reference_turn_ids"]) for row in valid_refs)),
            "opening_supporter_blocks_excluded": sum(bool(row["leading_supporter_message_count"]) for row in dialogues),
            "terminal_user_blocks_excluded": sum(row["terminal_user_block"] for row in dialogues),
            "queries_with_dropped_messages": sum(row["history_truncation"]["dropped_messages"] > 0 for row in queries),
            "queries_with_clipped_message": sum(row["history_truncation"]["clipped_first_message_tokens"] > 0 for row in queries),
            "min_history_tokens": min(row["history_tokens"] for row in queries),
            "max_history_tokens": max(row["history_tokens"] for row in queries),
            "queries_with_blocked_train_sources": sum(len(row["excluded_candidate_source_ids"]) > 1 for row in queries),
            "dialogues_with_blocked_train_sources": sum(bool(row["excluded_train_library_entries"]) for row in dialogues),
        },
        "smoke": {"query_ids": smoke, "selection": SMOKE_RULE},
        "test_scope": {"included_queries": 0, "scope": "Official test loaded solely for partition and source-group audits."},
    }
    freeze_json(run / "source_manifest.json", manifest)
    load_cases(run)
    return manifest


def load_cases(run):
    """Load validated multi-turn inputs from the new experiment without opening reference files."""
    run = Path(run)
    manifest = read_json(run / "source_manifest.json")
    query_path = run / "queries.jsonl"
    cases = read_jsonl(query_path)
    if (manifest["version"] != VERSION or manifest["queries"]["sha256"] != file_hash(query_path)
            or manifest["queries_content_sha256"] != digest(cases)):
        raise ValueError("Standard evaluation query manifest does not match the frozen source data")
    sources = defaultdict(list)
    ids = set()
    budget = manifest["history_tokens"]
    for case in cases:
        turns = case["turns"]
        identifier, endpoint = case["source_dialogue_id"], case["endpoint_turn_id"]
        if ((case["source"], case["split"], case["cohort"]) != ("ESConv", "valid", "valid")
                or case["id"] != f"{identifier}_{endpoint}" or case["id"] in ids
                or not turns or turns[-1]["speaker"] != "user" or turns[-1]["id"] != endpoint
                or any(set(turn) != {"id", "speaker", "text"} for turn in turns)
                or case["visible_turns_sha256"] != digest(turns) or case["rendered_history_sha256"] != rendered_hash(turns)
                or not 0 < case["history_tokens"] <= budget):
            raise ValueError(f"Invalid standard evaluation query: {case['id']}")
        visible_ids = [int(turn["id"][1:]) for turn in turns]
        if visible_ids != list(range(visible_ids[0], int(endpoint[1:]) + 1)):
            raise ValueError(f"Noncontiguous visible history: {case['id']}")
        sources[identifier].append(case)
        ids.add(case["id"])
    if len(cases) != VALID_QUERIES or len(sources) != ESCONV_COUNTS["valid"]:
        raise ValueError("Standard evaluation requires every official valid source and target round")
    for source_id, rows in sources.items():
        if (len({row["source_row"] for row in rows}) != 1
                or len({row["near_duplicate_group"] for row in rows}) != 1
                or any(int(a["endpoint_turn_id"][1:]) >= int(b["endpoint_turn_id"][1:]) for a, b in pairwise(rows))):
            raise ValueError(f"Inconsistent source or endpoint order: {source_id}")
    smoke_ids = manifest["smoke"]["query_ids"]
    if len(smoke_ids) != 24 or set(smoke_ids) != {case["id"] for case in cases if case["smoke"]}:
        raise ValueError("Standard evaluation smoke query selections differ")
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--parent", type=Path, default=DEFAULT_PARENT)
    args = parser.parse_args()
    manifest = prepare(args.run, parent=args.parent)
    print(json.dumps({"valid": manifest["valid_coverage"], "pilot": manifest["pilot_reference_coverage"]},
                     indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
