"""Freeze ESConv's author-compatible, individual-supporter-utterance valid task.

Queries contain only observed history. References are a separate artifact and are
never read by ``load_cases``. The independent oracle executes the fixed author's
inputter functions and the historical Transformers tokenizer method bodies.
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter
from copy import deepcopy
from functools import lru_cache
from hashlib import sha256
import itertools
import json
import logging
from pathlib import Path
import re
from types import SimpleNamespace

from ..paths import ESCONV
from ..data import REPOSITORY, raw_hash
from ..io import digest, file_hash, freeze_json, freeze_jsonl, read_json, read_jsonl
from ..runtime import render_turns


VERSION = "esconv-author-utterance2621-data-v1"
PROTOCOL = "utterance2621"
DEFAULT_RUN = REPOSITORY / "experiments/esconv-dual-valid-v1/utterance2621"
DEFAULT_RAW = ESCONV / "valid.txt"
DEFAULT_STANDARD = REPOSITORY / "experiments/support-fit-standard-eval-v1"
VENDOR = REPOSITORY / "third_party/esconv-author-compat"
AUTHOR_COMMIT = "f262d062ad74cb39b17ea476facc81568ddcba24"
HISTORY_TOKENS = 160
DECODE_OPTIONS = {"clean_up_tokenization_spaces": True, "skip_special_tokens": False}


def norm(text):
    return " ".join(text.strip().split())


def _definitions(path, names, class_name=None):
    """Compile selected upstream bodies unchanged, without their package imports."""
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    nodes = tree.body
    if class_name:
        nodes = next(n for n in nodes if isinstance(n, ast.ClassDef) and n.name == class_name).body
    selected = []
    for name in names:
        candidates = [n for n in nodes if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == name]
        if not candidates:
            raise ValueError(f"Missing fixed upstream definition: {path}:{name}")
        node = deepcopy(candidates[-1])  # final implementation, after overload stubs
        if isinstance(node, ast.FunctionDef):
            node.decorator_list = []
        selected.append(node)
    module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), *selected], type_ignores=[])
    ast.fix_missing_locations(module)
    namespace = {"json": json, "re": re, "itertools": itertools,
                 "logger": logging.getLogger(__name__)}
    exec(compile(module, str(path), "exec"), namespace)
    return namespace


class _AddedTokenSentinel:
    """No tokens were added to this fixed vocabulary; its specials already exist."""


@lru_cache(maxsize=1)
def _historical_tokenizer_class():
    folder = VENDOR / "transformers-4.9.2"
    bpe_names = ["bpe", "_tokenize", "_convert_token_to_id", "_convert_id_to_token", "convert_tokens_to_string"]
    bpe = _definitions(folder / "tokenization_blenderbot_small.py", bpe_names, "BlenderbotSmallTokenizer")
    pairs = _definitions(folder / "tokenization_blenderbot_small.py", ["get_pairs"])["get_pairs"]
    bpe["get_pairs"] = pairs
    base_names = ["tokenize", "convert_tokens_to_ids", "_convert_token_to_id_with_added_voc", "convert_ids_to_tokens", "_decode"]
    base = _definitions(folder / "tokenization_utils.py", base_names, "PreTrainedTokenizer")
    base["AddedToken"] = _AddedTokenSentinel
    cleanup = _definitions(folder / "tokenization_utils_base.py", ["clean_up_tokenization"], "PreTrainedTokenizerBase")
    methods = {name: bpe[name] for name in bpe_names}
    methods.update({name: base[name] for name in base_names})
    methods["clean_up_tokenization"] = staticmethod(cleanup["clean_up_tokenization"])
    return type("Transformers492BlenderbotSmallOracle", (), methods)


def historical_tokenizer(tokenizer_root=None):
    """Minimal exact 4.9.2 adapter; no weights, network, torch, or model loading."""
    folder = Path(tokenizer_root or VENDOR / "tokenizer")
    tokenizer = _historical_tokenizer_class()()
    tokenizer.encoder = read_json(folder / "vocab.json")
    tokenizer.decoder = {v: k for k, v in tokenizer.encoder.items()}
    merges = (folder / "merges.txt").read_text(encoding="utf-8").split("\n")[1:-1]
    tokenizer.bpe_ranks = {tuple(item.split()): i for i, item in enumerate(merges)}
    tokenizer.cache = {}
    tokenizer.bos_token, tokenizer.eos_token = "__start__", "__end__"
    tokenizer.unk_token, tokenizer.pad_token = "__unk__", "__null__"
    tokenizer.added_tokens_encoder, tokenizer.added_tokens_decoder = {}, {}
    specials = [tokenizer.bos_token, tokenizer.eos_token, tokenizer.unk_token, tokenizer.pad_token]
    tokenizer.all_special_tokens = specials
    tokenizer.all_special_tokens_extended = specials
    tokenizer.all_special_ids = [tokenizer.encoder[t] for t in specials]
    tokenizer.unique_no_split_tokens = sorted(specials)
    for name in ("bos", "eos", "unk", "pad"):
        setattr(tokenizer, name + "_token_id", tokenizer.encoder[getattr(tokenizer, name + "_token")])
    tokenizer.prepare_for_tokenization = lambda text, **kwargs: (text, kwargs)
    # The old public decode only converts tensors to lists before calling _decode.
    tokenizer.decode = lambda ids, **kwargs: tokenizer._decode(list(ids), **kwargs)
    return tokenizer


def author_tokenizer(tokenizer_root=None):
    """Current class with explicit historical decode options, audited independently."""
    from transformers import BlenderbotSmallTokenizer
    folder = Path(tokenizer_root or VENDOR / "tokenizer")
    return BlenderbotSmallTokenizer(vocab_file=str(folder / "vocab.json"), merges_file=str(folder / "merges.txt"))


def encode(tokenizer, text):
    return tokenizer.convert_tokens_to_ids(tokenizer.tokenize(norm(text)))


def decode(tokenizer, ids):
    return tokenizer.decode(ids, **DECODE_OPTIONS)


def visible_history(dialog, target_index, tokenizer, budget=HISTORY_TOKENS):
    """Build the exact token suffix and retain construction-origin boundaries.

    Literal __end__ tokens inside source text remain utterance tokens. Only EOS
    tokens inserted by concatenation are separators; the IDs alone cannot tell.
    """
    if target_index <= 0 or target_index > len(dialog) or budget <= 0:
        raise ValueError("A target requires a nonempty observed prefix and a positive budget")
    joined, origins, tokenized = [], [], []
    for index, message in enumerate(dialog[:target_index]):
        ids = encode(tokenizer, message["text"])
        tokenized.append(ids)
        joined.extend(ids)
        origins.extend(("utterance", index, offset) for offset in range(len(ids)))
        joined.append(tokenizer.eos_token_id)
        origins.append(("separator", index, None))
    joined, origins = joined[:-1], origins[:-1]
    offset = max(0, len(joined) - budget)
    kept_ids, kept_origins = joined[offset:], origins[offset:]
    turns, spans = [], []
    for (kind, source_index), grouped in itertools.groupby(enumerate(kept_origins), key=lambda item: item[1][:2]):
        group = list(grouped)
        start, stop = group[0][0], group[-1][0] + 1
        source_offsets = [item[1][2] for item in group]
        span = {"kind": kind, "source_message_index": source_index, "source_turn_id": f"t{source_index}",
                "history_token_start": start, "history_token_stop": stop,
                "utterance_token_start": source_offsets[0],
                "utterance_token_stop": source_offsets[-1] + 1 if kind == "utterance" else None}
        spans.append(span)
        if kind == "utterance":
            turns.append({"id": f"t{source_index}", "speaker": {"usr": "user", "sys": "supporter"}[dialog[source_index]["speaker"]],
                          "text": decode(tokenizer, kept_ids[start:stop])})
    if not turns or not any(turn["text"].strip() for turn in turns):
        raise ValueError("Visible author history has no readable tokens")
    first = next(span for span in spans if span["kind"] == "utterance")
    return turns, {
        "author_history_token_ids": kept_ids,
        "author_history_token_ids_sha256": digest(kept_ids),
        "author_original_history_token_ids_sha256": digest(joined),
        "history_token_spans": spans,
        "history_tokens": len(kept_ids), "original_history_tokens": len(joined),
        "history_truncation": {"truncated": bool(offset), "dropped_tokens": offset,
                               "dropped_messages": first["source_message_index"],
                               "clipped_first_message_tokens": first["utterance_token_start"]},
    }


def build_dialogue(row, source, tokenizer):
    queries, references = [], []
    dialog = row["dialog"]
    for index, message in enumerate(dialog):
        if index == 0 or message["speaker"] != "sys":
            continue
        turns, history = visible_history(dialog, index, tokenizer)
        identifier = f"{PROTOCOL}/{source['source_dialogue_id']}/{index}"
        prefix = [{"id": f"t{i}", "speaker": {"usr": "user", "sys": "supporter"}[m["speaker"]],
                   "text": m["text"]} for i, m in enumerate(dialog[:index])]
        query = {
            "id": identifier, "query_id": identifier, "protocol": PROTOCOL,
            "source_dialogue_id": source["source_dialogue_id"], "source": "ESConv", "split": "valid", "cohort": "valid",
            "source_row": source["source_row"], "target_message_index": index, "target_turn_id": f"t{index}",
            "endpoint_turn_id": f"t{index - 1}", "previous_speaker": prefix[-1]["speaker"],
            "history_has_user": any(m["speaker"] == "usr" for m in dialog[:index]),
            "near_duplicate_group": source["near_duplicate_group"],
            "near_duplicate_group_members": source["near_duplicate_group_members"],
            "excluded_candidate_source_ids": source["excluded_candidate_source_ids"],
            "original_input_prefix_sha256": digest(prefix), "turns": turns,
            "history_sha256": digest(turns), "visible_turns_sha256": digest(turns),
            "rendered_history_sha256": sha256(render_turns(turns).encode()).hexdigest(), **history,
        }
        response_ids = encode(tokenizer, message["text"])
        author_reference = decode(tokenizer, response_ids)
        references.append({"query_id": identifier, "source_dialogue_id": source["source_dialogue_id"],
                           "source_row": source["source_row"], "target_message_index": index,
                           "target_turn_id": f"t{index}", "reference_message_path": ["dialog", index, "text"],
                           "history_sha256": query["history_sha256"], "reference_raw": message["text"],
                           "reference_norm": norm(message["text"]), "reference_author_token_ids": response_ids,
                           "reference_author_token_ids_sha256": digest(response_ids),
                           "reference_author_decoded": author_reference, "reference": author_reference,
                           "reference_sha256": digest(author_reference),
                           "reference_token_count": len(response_ids), "reference_exceeds_training_40_token_limit": len(response_ids) > 40})
        queries.append(query)
    return queries, references


def upstream_oracle(raw_path, tokenizer):
    """Run author's exact convert/featurize/get_infer_batch bodies, without torch."""
    names = ["InputFeatures", "featurize", "convert_data_to_inputs", "convert_inputs_to_features", "get_infer_batch"]
    ns = _definitions(VENDOR / "esconv/inputters/vanilla.py", names)
    ns["_norm"] = _definitions(VENDOR / "esconv/inputters/inputter_utils.py", ["_norm"])["_norm"]
    ns["tqdm"] = SimpleNamespace(tqdm=lambda iterable, **kwargs: iterable)
    ns["prepare_infer_batch"] = lambda features, toker: features
    for features, posts, references, sample_ids in ns["get_infer_batch"](
        str(raw_path), tokenizer, infer_batch_size=16, max_input_length=160, max_decoder_input_length=40,
    ):
        yield from zip(features, posts, references, sample_ids, strict=True)


def audit_oracle(raw_path, queries, references, tokenizer_root=None):
    old_tokenizer = historical_tokenizer(tokenizer_root)
    rows = read_jsonl(raw_path)
    target_positions = [(line_index, i) for line_index, row in enumerate(rows)
                        for i, message in enumerate(row["dialog"]) if i > 0 and message["speaker"] == "sys"]
    audited = []
    old_outputs = list(upstream_oracle(raw_path, old_tokenizer))
    if len(old_outputs) != len(queries) or len(target_positions) != len(queries):
        raise ValueError("Independent upstream target enumeration differs")
    for query, reference, oracle, (sample_id, index) in zip(queries, references, old_outputs, target_positions, strict=True):
        features, post, decoded_reference, observed_sample_id = oracle
        expected_key = f"{PROTOCOL}/{query['source_dialogue_id']}/{index}"
        response = encode(old_tokenizer, rows[sample_id]["dialog"][index]["text"])
        if (query["id"] != expected_key or query["source_row"] != sample_id + 1
                or observed_sample_id != sample_id or query["target_message_index"] != index
                or query["author_history_token_ids"] != features.input_ids
                or reference["reference_author_token_ids"] != response
                or reference["reference_author_decoded"] != decoded_reference
                or features.labels != (response + [old_tokenizer.eos_token_id])[:40]):
            raise ValueError(f"Independent author oracle differs: {query['id']}")
        # Audit readable reconstruction independently of its construction: every
        # retained source fragment must decode from its explicit source range.
        expected_turns, covered = [], []
        for span in query["history_token_spans"]:
            start, stop = span["history_token_start"], span["history_token_stop"]
            source_index = span["source_message_index"]
            if source_index >= index or start != len(covered) or stop <= start:
                raise ValueError(f"Invalid retained-token origin span: {query['id']}")
            message = rows[sample_id]["dialog"][source_index]
            if span["kind"] == "utterance":
                source_ids = encode(old_tokenizer, message["text"])
                piece = source_ids[span["utterance_token_start"]:span["utterance_token_stop"]]
                expected_turns.append({"id": f"t{source_index}",
                                       "speaker": {"usr": "user", "sys": "supporter"}[message["speaker"]],
                                       "text": decode(old_tokenizer, piece)})
            elif span["kind"] == "separator":
                piece = [old_tokenizer.eos_token_id]
            else:
                raise ValueError(f"Invalid retained-token origin kind: {query['id']}")
            if piece != features.input_ids[start:stop]:
                raise ValueError(f"Retained-token origin differs: {query['id']}")
            covered.extend(piece)
        if covered != features.input_ids or expected_turns != query["turns"]:
            raise ValueError(f"Author-visible readable fragments differ: {query['id']}")
        audited.append({"query_id": query["id"], "source_dialogue_id": query["source_dialogue_id"],
                        "sample_id": sample_id, "target_message_index": index,
                        "history_token_ids_sha256": digest(features.input_ids),
                        "reference_author_token_ids_sha256": digest(response),
                        "reference_author_decoded_sha256": digest(decoded_reference),
                        "author_post_sha256": digest(post), "training_labels_tokens": len(features.labels),
                        "reference_tokens": len(response), "passed": True})
    examples = {}
    criteria = {
        "consecutive_supporter": lambda q, r: q["previous_speaker"] == "supporter",
        "no_user_history": lambda q, r: not q["history_has_user"],
        "long_history": lambda q, r: q["history_truncation"]["truncated"],
        "untruncated_history": lambda q, r: not q["history_truncation"]["truncated"],
        "long_reference": lambda q, r: r["reference_token_count"] > 40,
        "contractions_punctuation": lambda q, r: "'" in r["reference_raw"] and any(c in r["reference_raw"] for c in "!?,."),
        "unknown_token": lambda q, r: old_tokenizer.unk_token_id in r["reference_author_token_ids"],
    }
    for label, predicate in criteria.items():
        match = next(((q, r) for q, r in zip(queries, references, strict=True) if predicate(q, r)), None)
        if match:
            query, reference = match
            examples[label] = {"query_id": query["id"], "turns": query["turns"],
                               "history_token_ids": query["author_history_token_ids"],
                               "history_token_spans": query["history_token_spans"],
                               "reference_raw": reference["reference_raw"],
                               "reference_author_decoded": reference["reference_author_decoded"],
                               "reference_token_count": reference["reference_token_count"]}
    return audited, {"passed": True, "targets_compared": len(audited), "examples": examples,
                     "oracle": "Unmodified fixed upstream function bodies plus Transformers 4.9.2 tokenization/decode method bodies; independent source enumeration.",
                     "decode_options": DECODE_OPTIONS, "training_label_limit": 40, "evaluation_reference_limit": None}


def _source_map(standard_root, raw_rows):
    frozen = read_json(standard_root / "source_manifest.json")
    if file_hash(standard_root / "queries.jsonl") != frozen["queries"]["sha256"]:
        raise ValueError("Frozen standard queries fingerprint differs")
    sources = {}
    fields = ("source_dialogue_id", "source_row", "raw_dialogue_sha256", "near_duplicate_group",
              "near_duplicate_group_members", "excluded_candidate_source_ids")
    for case in read_jsonl(standard_root / "queries.jsonl"):
        if case["cohort"] != "valid":
            continue
        source = {name: case[name] for name in fields}
        if case["source_row"] in sources and source != sources[case["source_row"]]:
            raise ValueError("Standard source exclusions or source identity are inconsistent")
        sources[case["source_row"]] = source
    if set(sources) != set(range(1, len(raw_rows) + 1)):
        raise ValueError("Standard source map does not cover the exact valid sources")
    for line, row in enumerate(raw_rows, 1):
        if raw_hash(row["dialog"]) != sources[line]["raw_dialogue_sha256"]:
            raise ValueError(f"Source row differs from frozen standard source map: {line}")
    return sources, frozen


def prepare(root=DEFAULT_RUN, *, raw_path=DEFAULT_RAW, standard_root=DEFAULT_STANDARD, tokenizer_root=None):
    root, raw_path, standard_root = map(Path, (root, raw_path, standard_root))
    protected = [standard_root, REPOSITORY / "experiments/support-fit-pilot-v1",
                 REPOSITORY / "experiments/support-fit-v2", REPOSITORY / "experiments/ambivalence-pilot-20261117",
                 REPOSITORY / "experiments/support-fit-care-kernel-audit-v1",
                 REPOSITORY.parent / "评测协议核查_20261119"]
    if any(root.resolve().is_relative_to(path.resolve()) for path in protected):
        raise ValueError("The author-compatible task must be outside protected frozen input directories")
    provenance = read_json(VENDOR / "provenance.json")
    for record in provenance["files"]:
        if file_hash(VENDOR / record["path"]) != record["sha256"]:
            raise ValueError(f"Vendored author/oracle source differs: {record['path']}")
    rows = read_jsonl(raw_path)
    source_map, frozen = _source_map(standard_root, rows)
    valid_file = next(item for item in frozen["esconv"]["files"] if Path(item["path"]).name == "valid.txt")
    if file_hash(raw_path) != valid_file["sha256"]:
        raise ValueError("Raw valid input fingerprint differs from frozen standard input")
    for name in ("train_library", "fixed_index"):
        if file_hash(frozen[name]["path"]) != frozen[name]["sha256"]:
            raise ValueError(f"Frozen {name} fingerprint differs")
    tokenizer = author_tokenizer(tokenizer_root)
    queries, references = [], []
    for line, row in enumerate(rows, 1):
        qq, rr = build_dialogue(row, source_map[line], tokenizer)
        queries.extend(qq)
        references.extend(rr)
    counts = Counter(q["previous_speaker"] for q in queries)
    coverage = {"source_dialogues": len(rows), "targets": len(queries),
                "previous_speaker": dict(counts), "no_user_history": sum(not q["history_has_user"] for q in queries),
                "truncated_histories": sum(q["history_truncation"]["truncated"] for q in queries),
                "references_over_40_tokens": sum(r["reference_token_count"] > 40 for r in references),
                "unique_target_keys": len({q["id"] for q in queries}),
                "common_sources_with_block2156": len({q["source_dialogue_id"] for q in queries})}
    if (len(rows) != 195 or len(queries) != 2621 or coverage["unique_target_keys"] != 2621
            or counts != {"user": 2156, "supporter": 465} or coverage["no_user_history"] != 5
            or coverage["truncated_histories"] != 1769):
        raise ValueError(f"Unexpected author-compatible valid coverage: {coverage}")
    audits, audit_summary = audit_oracle(raw_path, queries, references, tokenizer_root)
    for name, values in (("queries.jsonl", queries), ("references.jsonl", references), ("oracle-audit.jsonl", audits)):
        freeze_jsonl(root / name, values)
    freeze_json(root / "oracle-audit.json", audit_summary)
    import transformers
    manifest = {"version": VERSION, "protocol": PROTOCOL, "author_commit": AUTHOR_COMMIT,
                "source": {"path": str(raw_path.resolve()), "sha256": file_hash(raw_path)},
                "standard_source_manifest": {"path": str((standard_root / 'source_manifest.json').resolve()),
                                             "sha256": file_hash(standard_root / 'source_manifest.json')},
                "standard_queries_sha256": file_hash(standard_root / "queries.jsonl"),
                "train_library": frozen["train_library"], "fixed_index": frozen["fixed_index"],
                "author_sources": {"path": str(VENDOR.resolve()), "provenance_sha256": file_hash(VENDOR / "provenance.json")},
                "tokenizer": {"class": "BlenderbotSmallTokenizer", "runtime_transformers": transformers.__version__,
                              "author_transformers": "4.9.2", "decode_options": DECODE_OPTIONS,
                              "files": [{"path": str((Path(tokenizer_root or VENDOR / 'tokenizer') / name).resolve()),
                                         "sha256": file_hash(Path(tokenizer_root or VENDOR / 'tokenizer') / name)}
                                        for name in ("config.json", "vocab.json", "merges.txt")]},
                "history": {"max_author_encoder_tokens": HISTORY_TOKENS,
                            "rule": "tokenize(_norm(message))->ids, append EOS per observed utterance, concatenate, remove final EOS, take last160; decode retained source fragments with original roles",
                            "origin_mapping": "history_token_spans uses construction origins, including separators, never literal special-token ID splitting"},
                "reference": "Complete individual response token IDs decoded with explicit Transformers4.9.2 defaults; no40-token truncation",
                "query_reference_separation": "queries.jsonl has observed history and source keys only; load_cases never reads references.jsonl",
                "coverage": coverage, "oracle": {"all_targets_passed": True, "targets": len(audits)},
                "artifacts": {name: {"path": str((root / name).resolve()), "sha256": file_hash(root / name)}
                              for name in ("queries.jsonl", "references.jsonl", "oracle-audit.jsonl", "oracle-audit.json")}}
    freeze_json(root / "data-manifest.json", manifest)
    return manifest


def load_cases(root=DEFAULT_RUN):
    """Read verified historical queries only; never open author references."""
    root = Path(root)
    manifest = read_json(root / "data-manifest.json")
    if file_hash(root / "queries.jsonl") != manifest["artifacts"]["queries.jsonl"]["sha256"]:
        raise ValueError("Frozen author-compatible queries fingerprint differs")
    rows = read_jsonl(root / "queries.jsonl")
    if len(rows) != manifest["coverage"]["targets"] or len({q["id"] for q in rows}) != len(rows):
        raise ValueError("Frozen author-compatible target coverage differs")
    for row in rows:
        if digest(row["turns"]) != row["history_sha256"] or any("reference" in key for key in row):
            raise ValueError(f"Invalid historical query: {row['id']}")
    return rows


def verify(root=DEFAULT_RUN):
    """Read-only artifact, alignment, and independent author-oracle verification."""
    root = Path(root)
    manifest = read_json(root / "data-manifest.json")
    for name, record in manifest["artifacts"].items():
        if file_hash(root / name) != record["sha256"]:
            raise ValueError(f"Frozen author-compatible artifact differs: {name}")
    if file_hash(manifest["source"]["path"]) != manifest["source"]["sha256"]:
        raise ValueError("Frozen author-compatible raw input differs")
    for record in read_json(VENDOR / "provenance.json")["files"]:
        if file_hash(VENDOR / record["path"]) != record["sha256"]:
            raise ValueError(f"Vendored author/oracle source differs: {record['path']}")
    cases = load_cases(root)
    refs = read_jsonl(root / "references.jsonl")
    if len(refs) != len(cases) or len({r["query_id"] for r in refs}) != len(cases):
        raise ValueError("Frozen author reference coverage differs")
    for case, reference in zip(cases, refs, strict=True):
        if (reference["query_id"] != case["id"] or reference["source_dialogue_id"] != case["source_dialogue_id"]
                or reference["history_sha256"] != case["history_sha256"]
                or digest(reference["reference_author_decoded"]) != reference["reference_sha256"]
                or reference["reference"] != reference["reference_author_decoded"]):
            raise ValueError(f"Frozen author reference alignment differs: {case['id']}")
    _, summary = audit_oracle(Path(manifest["source"]["path"]), cases, refs)
    return {"passed": True, "targets": len(cases), "author_oracle_targets": summary["targets_compared"],
            "coverage": manifest["coverage"], "artifact_hashes_checked": len(manifest["artifacts"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--raw", type=Path, default=DEFAULT_RAW)
    parser.add_argument("--standard", type=Path, default=DEFAULT_STANDARD)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    result = verify(args.run) if args.verify else prepare(args.run, raw_path=args.raw, standard_root=args.standard)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
