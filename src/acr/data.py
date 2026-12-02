"""Data provenance and prefix helpers shared by the support-case experiments."""

from __future__ import annotations

from collections import Counter, defaultdict
from hashlib import blake2b, sha256
import json
from pathlib import Path
import re
import subprocess
import unicodedata
from zipfile import ZipFile

from .paths import ESCONV, MODELS, PRIOR_CARE, PRIOR_RAG
from .io import digest, file_hash, freeze_json, freeze_jsonl, read_json, read_jsonl
from .runtime import local_tokenizer, render_turns, token_count


REPOSITORY = Path(__file__).resolve().parents[2]
DEFAULT_ESCONV = ESCONV
DEFAULT_EXTES = REPOSITORY / "data/raw/ExTES-4e30f3d.zip"
DEFAULT_PRIOR_CARE = PRIOR_CARE
DEFAULT_PRIOR_RAG = PRIOR_RAG
DEFAULT_TOKENIZER = MODELS / "Qwen2.5-7B-Instruct"
DEFAULT_OUTPUT = REPOSITORY / "experiments/ambivalence-pilot-20261117"
EXTES_REVISION = "4e30f3d6d4232175e86c17f69e9e5713399caeb4"
EXTES_URL = f"https://raw.githubusercontent.com/pandazzh2020/ExTES/{EXTES_REVISION}/ExTES.zip"
EXTES_ZIP_HASH = "e2235194d316b222a4be594598d1a66ef8aa22a69ee81c3415e8bc8954622cb5"
EXTES_JSON_HASH = "778e7a7923b359fa4f833cb1007065897972b1ab3a32d507854a2dae2c118e56"
SPLITS = ("train", "valid", "test")
PRIOR_DATA = "experiments/r0-20261117-format-v2/data"
LIBRARY_HASH = "cbdd6e22b063c3c86b13965170d05694d4039caa4a991627d083ef06a6f73144"
SOURCE_ID = re.compile(r"\besconv_\d+\b")
SOURCE_FIELD = re.compile(r'"source_dialogue_id"\s*:\s*"(esconv_\d+)"')
WORD = re.compile(r"\w+(?:['’]\w+)*")
ENRICHMENT_CUES = {
    "part_of_me": r"\bpart of me\b",
    "on_the_other_hand": r"\bon (?:the )?other hand\b",
    "torn_or_conflicted": r"\b(?:torn|conflicted|in two minds|at a crossroads)\b",
    "competing_wants": r"\b(?:but (?:i|we) also (?:want|need|would like)|want to .{1,80} but .{1,60}want to)\b",
    "undecided_whether": r"\b(?:can't|cannot|can’t|couldn't|couldn’t|unsure|don't know|don’t know) "
                        r"(?:decide )?(?:about )?whether\b",
    "weighing_options": r"\b(?:should (?:i|we) .{1,80} or |between .{1,70} and .{1,50}not sure)\b",
}


def collapse_whitespace(text):
    return " ".join(text.split())


def exact_text(text):
    return collapse_whitespace(unicodedata.normalize("NFKC", text).casefold())


def source_file(path):
    return {"path": str(path.resolve()), "sha256": file_hash(path)}


def raw_hash(value):
    # Preserve compatibility with the prior library's dialogue fingerprint.
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return sha256(encoded.encode("utf-8")).hexdigest()


def adapt_esconv(row, canonical):
    if canonical:
        role = {"seeker": "user", "supporter": "supporter"}
        field = "content"
    else:
        role = {"usr": "user", "sys": "supporter"}
        field = "text"
    return [
        {"id": f"t{index}", "speaker": role[turn["speaker"]], "text": turn[field]}
        for index, turn in enumerate(row["dialog"])
    ]


def split_signature(situation, turns):
    return (collapse_whitespace(situation), tuple(
        (turn["speaker"], collapse_whitespace(turn["text"])) for turn in turns
    ))


def load_esconv(directory):
    canonical_path = directory / "ESConv.json"
    canonical = read_json(canonical_path)
    by_signature = defaultdict(list)
    for index, row in enumerate(canonical):
        key = split_signature(row["situation"], adapt_esconv(row, canonical=True))
        by_signature[key].append(f"esconv_{index}")

    sources = {}
    for split in SPLITS:
        path = directory / f"{split}.txt"
        for index, row in enumerate(read_jsonl(path)):
            turns = adapt_esconv(row, canonical=False)
            candidates = by_signature[split_signature(row["situation"], turns)]
            if len(candidates) != 1 or candidates[0] in sources:
                raise ValueError(f"Expected one unique canonical ESConv match for {split}:{index + 1}")
            identifier = candidates[0]
            sources[identifier] = {
                "id": identifier, "source": "ESConv", "split": split,
                "source_row": index + 1, "turns": turns,
                "strategies": [turn.get("strategy") for turn in row["dialog"]],
                "raw_dialogue_sha256": raw_hash(row["dialog"]),
            }
    if len(sources) != len(canonical):
        raise ValueError("Official ESConv splits fail to partition the canonical dialogue array")
    return sources, [source_file(path) for path in (
        canonical_path, *(directory / f"{split}.txt" for split in SPLITS)
    )]


def adapt_extes(content):
    """Flatten role entries in source order, ignoring metadata and rejecting opaque turns."""
    roles = {"user": "user", "ai": "supporter"}
    turns = []
    for record in content:
        if not isinstance(record, dict):
            raise ValueError("non-object ExTES dialogue item")
        messages = [(roles[key.strip().casefold()], value) for key, value in record.items()
                    if key.strip().casefold() in roles]
        if not messages or any(not isinstance(value, str) or not value.strip()
                               for _, value in messages):
            raise ValueError("missing or non-text ExTES dialogue turn")
        for speaker, text in messages:
            turns.append({"id": f"t{len(turns)}", "speaker": speaker, "text": text})
    return turns


def load_extes(path):
    fingerprint = source_file(path)
    if path.suffix.lower() == ".zip":
        if fingerprint["sha256"] != EXTES_ZIP_HASH:
            raise ValueError("ExTES ZIP differs from the pinned official archive")
        with ZipFile(path) as archive:
            raw = archive.read("ExTES.json")
    else:
        raw = path.read_bytes()
    if sha256(raw).hexdigest() != EXTES_JSON_HASH:
        raise ValueError("ExTES JSON differs from the pinned official member")
    source_rows = json.loads(raw)
    sources, malformed = {}, []
    for index, row in enumerate(source_rows):
        identifier = f"extes_{index}"
        try:
            turns = adapt_extes(row["content"])
            if not turns or not any(turn["speaker"] == "user" for turn in turns):
                raise ValueError("no visible user turn")
        except ValueError as error:
            malformed.append({"id": identifier, "reason": str(error)})
            continue
        sources[identifier] = {
            "id": identifier, "source": "ExTES", "split": "official_release",
            "source_row": index + 1, "turns": turns,
            "scenario": row.get("description") or row.get("Description"),
            "raw_dialogue_sha256": raw_hash(row["content"]),
        }
    return sources, {
        **fingerprint, "revision": EXTES_REVISION, "official_url": EXTES_URL,
        "member_sha256": EXTES_JSON_HASH, "official_count": len(source_rows),
        "adapted_count": len(sources), "malformed": malformed,
        "adapter": "Flatten User and AI keys in original object order, using case/space normalization "
                   "for role names. Ignore other metadata. Exclude sources with any missing, empty, "
                   "or unsupported role text to avoid inventing or silently dropping a turn.",
    }


def rebuild_library(sources):
    """Reconstruct the old train library in official split order for byte-independent verification."""
    seen = set()
    for source_id, item in sources.items():
        if item["split"] != "train":
            continue
        turns = item["turns"]
        for reply_index in range(1, len(turns)):
            reply = turns[reply_index]
            if reply["speaker"] != "supporter" or turns[reply_index - 1]["speaker"] != "user":
                continue
            prefix = turns[max(0, reply_index - 6):reply_index]
            start = next(i for i, turn in enumerate(prefix) if turn["speaker"] == "user")
            prefix = prefix[start:]
            if not reply["text"].strip() or not prefix[-1]["text"].strip():
                continue
            key = (
                tuple((turn["speaker"], collapse_whitespace(turn["text"]).casefold()) for turn in prefix),
                collapse_whitespace(reply["text"]).casefold(),
            )
            if key in seen:
                continue
            seen.add(key)
            yield {
                "id": f"{source_id}_t{reply_index}", "source_dialogue_id": source_id,
                "split": "train", "turns": [
                    {"id": int(turn["id"][1:]), "speaker": {"user": "user", "supporter": "assistant"}[turn["speaker"]],
                     "text": turn["text"]}
                    for turn in prefix
                ],
                "reply": reply["text"], "strategy": item["strategies"][reply_index],
                "raw_dialogue_sha256": item["raw_dialogue_sha256"],
            }


def verify_library(sources, prior_rag):
    path = prior_rag / PRIOR_DATA / "exemplars.jsonl"
    fingerprint = source_file(path)
    prior_audit = read_json(prior_rag / PRIOR_DATA / "source-audit.json")
    if fingerprint["sha256"] != LIBRARY_HASH or prior_audit["corpus"]["sha256"] != LIBRARY_HASH:
        raise ValueError("The train library differs from the prior frozen SHA256")
    stored = read_jsonl(path)
    rebuilt = list(rebuild_library(sources))
    if stored != rebuilt or len(stored) != 10_150 or len({row["id"] for row in stored}) != len(stored):
        raise ValueError("The train library fails independent reconstruction from official ESConv train")
    comparable = {}
    for candidate in sorted((prior_rag / "experiments").glob("*/data/exemplars.jsonl")):
        candidate_file = source_file(candidate)
        if candidate_file["sha256"] != LIBRARY_HASH:
            raise ValueError(f"Prior train library copies disagree: {candidate}")
        comparable[str(candidate.relative_to(prior_rag))] = candidate_file["sha256"]
    return {
        **fingerprint, "rows": len(stored),
        "source_dialogues": len({row["source_dialogue_id"] for row in stored}),
        "verification": "All rows match independent reconstruction from official train dialogues.",
        "previous_copies": comparable,
    }


def legacy_turns(row):
    if isinstance(row.get("turns"), list):
        return [{"speaker": "user" if turn["speaker"] == "user" else "supporter",
                 "text": turn["text"]} for turn in row["turns"]]
    context = row.get("context")
    if not isinstance(context, str):
        return []
    fields = re.split(r"(?im)^(User|Assistant|Supporter|AI):\s*", context)
    return [{"speaker": "user" if speaker.lower() == "user" else "supporter", "text": value}
            for speaker, value in zip(fields[1::2], fields[2::2], strict=True) if value.strip()]


def prior_exposure(prior_care, prior_rag, valid_ids, *, frozen=None):
    frozen_paths = {item["path"] for item in frozen} if frozen is not None else None
    reservation = prior_care / "manifests/development-source-reservations.json"
    old = set(read_json(reservation)["development_dialogue_ids"])
    files = [{**source_file(reservation), "source_count": len(old)}]
    texts = {}
    for base in (prior_care / "benchmarks", prior_care / "evaluation", prior_care / "runs"):
        for path in sorted(base.rglob("*")):
            if (path.suffix not in {".jsonl", ".json", ".csv", ".tsv"}
                    or (frozen_paths is not None and str(path.resolve()) not in frozen_paths)):
                continue
            source_pattern = SOURCE_ID if path.suffix in {".csv", ".tsv"} else SOURCE_FIELD
            ids = set(source_pattern.findall(path.read_text(encoding="utf-8")))
            if not ids:
                continue
            old.update(ids)
            files.append({**source_file(path), "source_count": len(ids)})
            if path.suffix == ".jsonl" and base.name in {"benchmarks", "evaluation"}:
                for row in read_jsonl(path):
                    identifier = row.get("source_dialogue_id")
                    if identifier not in ids or not (turns := legacy_turns(row)):
                        continue
                    texts[(identifier, raw_hash(turns))] = turns

    recent = set()
    paths = sorted((prior_rag / "experiments").glob("*/data/inputs.jsonl"))
    if not (prior_rag / PRIOR_DATA / "inputs.jsonl").is_file():
        raise FileNotFoundError("The previous R0 format-v2 source manifest is missing")
    for path in paths:
        if frozen_paths is not None and str(path.resolve()) not in frozen_paths:
            continue
        ids = set()
        for row in read_jsonl(path):
            identifier = row.get("source_dialogue_id")
            if not isinstance(identifier, str) or not SOURCE_ID.fullmatch(identifier):
                continue
            ids.add(identifier)
            turns = legacy_turns(row)
            if turns:
                texts[(identifier, raw_hash(turns))] = turns
        recent.update(ids)
        files.append({**source_file(path), "source_count": len(ids)})

    if (old | recent) - valid_ids:
        raise ValueError("Historical manifests reference unknown ESConv source IDs")
    return old, recent, files, [(identifier, turns) for (identifier, _), turns in texts.items()]


def words(text):
    return WORD.findall(exact_text(text))


def shingles(profile_rows):
    # A stable order shared by all signatures is sufficient for prefix filtering.
    role_words = ((role, words(text)) for role, text in profile_rows)
    return frozenset(
        int.from_bytes(blake2b(" ".join((role, *group)).encode(), digest_size=8).digest())
        for role, tokens in role_words
        for group in zip(tokens, tokens[1:], tokens[2:], tokens[3:], tokens[4:])
    )


def matching_texts(profiles):
    """Return exact or Jaccard >= 0.8 text pairs, using a lossless prefix filter."""
    exact_index = {}
    indexed = []
    frequencies = Counter()
    links = {}
    for source_id, role_text_pairs in profiles:
        exact = raw_hash(role_text_pairs)
        if exact in exact_index:
            first = exact_index[exact]
            if first != source_id:
                links[tuple(sorted((first, source_id)))] = "exact"
            continue
        exact_index[exact] = source_id
        signature = shingles(role_text_pairs)
        # Short greetings are too common for a lexical near-duplicate claim.
        if len(signature) >= 8:
            indexed.append((source_id, signature))
            frequencies.update(signature)

    prefix_index = defaultdict(list)
    for index, (source_id, signature) in enumerate(indexed):
        size = len(signature)
        prefix_length = size - (4 * size + 4) // 5 + 1
        prefix = sorted(signature, key=lambda shingle: (frequencies[shingle], shingle))[:prefix_length]
        candidates = {previous for shingle in prefix for previous in prefix_index[shingle]}
        for idx in candidates:
            other_id, other = indexed[idx]
            if source_id == other_id or 5 * min(size, len(other)) < 4 * max(size, len(other)):
                continue
            overlap = len(signature & other)
            if 5 * overlap >= 4 * (size + len(other) - overlap):
                links.setdefault(tuple(sorted((source_id, other_id))), "near")
        for shingle in prefix:
            prefix_index[shingle].append(index)
    return links


def profile(turns):
    return [(turn["speaker"], turn["text"]) for turn in turns]


def source_groups(sources, prior_texts):
    full = [
        (source_id, profile(item["turns"]))
        for source_id, item in sources.items()
    ]
    older = [(source_id, profile(turns)) for source_id, turns in prior_texts]
    sources_links = matching_texts(full + older)
    substantial_users = (
        (source_id, [(role, text)]) for source_id, turns in full + older
        for role, text in turns if role == "user" and len(words(text)) >= 24
    )
    user_links = matching_texts(substantial_users)

    scenario_roots, scenario_pairs = {}, set()
    for source_id, item in sources.items():
        description = item.get("scenario")
        if not isinstance(description, str) or len(words(description)) < 12:
            continue
        key = exact_text(description)
        if key in scenario_roots:
            scenario_pairs.add(tuple(sorted((source_id, scenario_roots[key]))))
        else:
            scenario_roots[key] = source_id

    parent = {source_id: source_id for source_id in sources}

    def root(node):
        while node != parent[node]:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for first, second in sorted(set(sources_links) | set(user_links) | scenario_pairs):
        roots = sorted((root(first), root(second)))
        parent[roots[1]] = roots[0]
    groups = defaultdict(list)
    for source_id in sources:
        groups[root(source_id)].append(source_id)
    audit = {
        "full_dialogue_links": dict(Counter(sources_links.values())),
        "substantial_user_turn_links": dict(Counter(user_links.values())),
        "exact_scenario_prompt_links": len(scenario_pairs),
        "groups_with_multiple_sources": sum(len(group) > 1 for group in groups.values()),
        "largest_group": max(map(len, groups.values()), default=0),
        "cross_dataset_links": [
            {"sources": list(pair), "full_dialogue": sources_links.get(pair),
             "substantial_user_turn": user_links.get(pair)}
            for pair in sorted(set(sources_links) | set(user_links))
            if sources[pair[0]]["source"] != sources[pair[1]]["source"]
        ],
        "method": "Exact text and role equality, or >= 0.8 Jaccard of case/punctuation-insensitive "
                  "within-turn word 5-shingles with speaker roles. "
                  "Compare dialogue texts and user turns of at least 24 words, including prior saved "
                  "ESConv-based benchmark inputs. Also connect ExTES descriptions of at least 12 "
                  "words with the same normalized scenario prompt. Use connected components.",
    }
    return {source_id: root(source_id) for source_id in sources}, groups, audit


def random_key(seed, namespace, identifier):
    return sha256(f"{seed}:{namespace}:{identifier}".encode("utf-8")).hexdigest()


def choose_prefix(item, tokenizer, seed, token_budget, *, allowed_turn_ids=None):
    """Choose among complete source prefixes ending on a visible nonblank user turn."""
    turns = item["turns"]
    endpoints = sorted(
        (index for index, turn in enumerate(turns)
         if turn["speaker"] == "user" and turn["text"].strip()
         and (allowed_turn_ids is None or turn["id"] in allowed_turn_ids)),
        key=lambda index: random_key(seed, f"prefix:{item['id']}", turns[index]["id"]),
    )
    for index in endpoints:
        prefix = turns[:index + 1]
        text = render_turns(prefix, ids=True)
        tokens = token_count(tokenizer, text)
        if tokens <= token_budget:
            return prefix, text, tokens
    return None


def screening_entry(item, prefix, group_id, sources, groups, old, recent, *, route, position):
    source_id, name = item["id"], item["source"]
    turns, rendered, count = prefix
    members = sorted(groups[group_id])
    train_sources = [member for member in members if sources[member]["split"] == "train"]
    flags = [label for label, accessible in (
        ("historically_recorded", source_id in old),
        ("previous_r0_r1", source_id in recent),
        ("prior_text_overlap", any(
            member != source_id and (
                sources[member]["source"] != name or member in (old | recent)
            ) for member in members
        )),
    ) if accessible]
    return {
        "id": f"{source_id}_{turns[-1]['id']}", "source_dialogue_id": source_id,
        "source": name, "split": item["split"], "source_row": item["source_row"],
        "sampling_route": route, "sample_position_in_source": position,
        "near_duplicate_group": group_id, "near_duplicate_group_members": members,
        "excluded_candidate_source_ids": sorted({source_id, *train_sources}),
        "exposure": flags[0] if flags else "no_known_exposure", "exposure_flags": flags,
        "turns": turns, "visible_turns_sha256": digest(turns),
        "rendered_history_sha256": sha256(rendered.encode("utf-8")).hexdigest(),
        "history_tokens": count, "endpoint_turn_id": turns[-1]["id"],
        "raw_dialogue_sha256": item["raw_dialogue_sha256"],
    }


def screen(sources, groups, membership, old, recent, tokenizer, *, seed, token_budget, per_source):
    rows, skipped = [], {}
    for name, split in (("ESConv", "valid"), ("ExTES", "official_release")):
        cohort = [item for item in sources.values() if (item["source"], item["split"]) == (name, split)]
        ordered = sorted(cohort, key=lambda item: random_key(seed, f"random:{name}", item["id"]))
        cohort_rows = []
        skipped[name] = []
        for item in ordered:
            source_id = item["id"]
            prefix = choose_prefix(item, tokenizer, seed, token_budget)
            if prefix is None:
                skipped[name].append(source_id)
                continue
            cohort_rows.append(screening_entry(
                item, prefix, membership[source_id], sources, groups, old, recent,
                route="random", position=len(cohort_rows) + 1,
            ))
            if len(cohort_rows) == per_source:
                break
        if len(cohort_rows) != per_source:
            raise ValueError(f"Required {per_source} {name} prefixes, found {len(cohort_rows)}")
        rows.extend(cohort_rows)
    return rows, skipped


def screening_packets(rows, *, seed):
    packets, key = {}, []
    for reviewer in ("reviewer-1", "reviewer-2"):
        ordered = sorted(rows, key=lambda case: random_key(seed, f"annotation:{reviewer}", case["id"]))
        packet = []
        for row in ordered:
            review_id = "screen-" + random_key(seed, f"annotation-id:{reviewer}", row["id"])[:20]
            packet.append({
                "review_id": review_id, "turns": row["turns"], "eligible": None, "decision": None,
                "concerns": [], "relation": None, "decision_status": None,
                "rationale": None, "annotation_status": "pending",
            })
            key.append({"reviewer_id": reviewer, "review_id": review_id, "case_id": row["id"]})
        packets[reviewer] = packet
    if len({row["review_id"] for row in key}) != len(key):
        raise ValueError("Reviewer IDs collide")
    return packets, key


def freeze_screening_packets(packet_root, rows, seed):
    packets, key = screening_packets(rows, seed=seed)
    for reviewer, packet in packets.items():
        freeze_jsonl(packet_root / f"packet-{reviewer}.jsonl", packet)
    freeze_jsonl(packet_root / "key.jsonl", key)
    return {name: file_hash(packet_root / name)
            for name in ("key.jsonl", "packet-reviewer-1.jsonl", "packet-reviewer-2.jsonl")}


def git_head(path):
    return subprocess.check_output(
        ["git", "-C", str(path), "rev-parse", "HEAD"], text=True,
    ).strip()


def cohort_counts(sources, identities):
    return dict(Counter(sources[source_id]["split"] for source_id in identities))
