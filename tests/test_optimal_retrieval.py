import hashlib
import json

import numpy as np
import pytest

from acr.io import digest
from acr.optimal.projections import MissingEvidence, _parse_check, _parse_verified_condition, check_pool, parse_projection, project, projection_prompt
from acr.optimal.retrieval import METHODS, apply_checks, interleave, run_retrieval


class Tokenizer:
    def encode(self, text, **kwargs):
        return list(text)

    def decode(self, ids, **kwargs):
        return "".join(ids)


class Embedder:
    cache_signature = "fixture-byte-bag-v1"

    def encode(self, texts, query=False):
        vectors = np.zeros((len(texts), 40), np.float32)
        for i, text in enumerate(texts):
            for word in text.split():
                j = hashlib.sha256(word.encode()).digest()[0] % 40
                vectors[i, j] += 1
        vectors /= np.linalg.norm(vectors, axis=1)[:, None]
        return vectors, [False] * len(texts)


class Engine:
    tokenizer = Tokenizer()

    def __init__(self):
        self.calls = {}

    def infer(self, phase, inputs, *, max_tokens, cache_namespace):
        assert max_tokens > 64
        outputs = {}
        for key, messages in inputs.items():
            payload = json.loads(messages[1]["content"])
            request = digest([messages, cache_namespace, max_tokens])
            self.calls[request] = messages
            if "actions" in payload:
                obj = {"conditions": [{"action_index": 0, "condition": "car", "quote": payload["actions"][0]["quote"]}]}
            elif "current_user_turns" in payload:
                quote = payload["historical_reply"]
                conflict = "drive" in quote and "no car" in payload["current_user_turns"][-1]["text"]
                obj = {"refusal": None, "prerequisite_state": "conflict" if conflict else "not_applicable", "prerequisite": None}
                if conflict:
                    obj["prerequisite"] = _entry()
            elif "final_historical_reply" in payload:
                reply = payload["final_historical_reply"]
                obj = {"text": reply[:100]}
                if cache_namespace.endswith("/support"):
                    kind = "recommended_action" if "drive" in reply else "emotional_support"
                    obj["target"] = None
                    obj["actions"] = [{"description": "drive" if kind == "recommended_action" else "listen",
                                       "quote": reply, "kind": kind, "role": "main",
                                       "prerequisite": "car" if kind == "recommended_action" else ""}]
                elif cache_namespace.endswith("/generic"):
                    obj["anchor"] = reply[:100]
            else:
                turn = payload["history"][-1]
                obj = {"text": turn["text"]}
                if cache_namespace.endswith("/support"):
                    obj.update(request=[], concern=[], refusal=[], condition=[])
                    if turn["text"] != "hello":
                        obj["concern"] = [{"turn_id": "t2", "quote": turn["text"]}]
                    else:
                        obj["text"] = ""
                elif cache_namespace.endswith("/generic"):
                    obj["anchor"] = turn["text"]
            outputs[key] = {"raw": json.dumps(obj), "cache_key": request}
        return outputs


def _entry(**changes):
    return {"condition_index": 0, "turn_id": "t2", "user_quote": "no car", **changes}


def verified_doc(action, example):
    projected = {"status": "ok", "actions": [action]}
    verified = _parse_verified_condition(json.dumps({"conditions": [{"action_index": 0, "condition": "car",
                                                                     "quote": action["quote"]}]}), (example, projected))
    return {**projected, "verified_conditions": verified}


def _case(text="I have no car"):
    return {"id": "current", "source_dialogue_id": "same", "excluded_candidate_source_ids": ["near"],
            "turns": [{"id": "t1", "speaker": "supporter", "text": "Try a car"},
                      {"id": "t2", "speaker": "user", "text": text}], "reference": "PRIVATE_HELDOUT"}


def test_literally_ground_both_sides_and_require_necessary_core_action():
    case = _case()
    example = {"reply": "drive now"}
    action = {"description": "drive", "role": "main", "kind": "recommended_action",
              "quote": "drive now", "prerequisite": "car"}
    task = case, example, verified_doc(action, example)
    for changes in ({"turn_id": "t1"}, {"turn_id": "future"}, {"user_quote": "no job"}, {"condition_index": 1}):
        with pytest.raises(MissingEvidence):
            _parse_check(json.dumps({"refusal": None, "prerequisite_state": "conflict", "prerequisite": _entry(**changes)}), task)
    obj = _parse_check(json.dumps({"refusal": None, "prerequisite_state": "conflict", "prerequisite": _entry()}), task)
    assert obj["prerequisite"] and obj["prerequisite_evidence"]["case_quote"] == "drive now"


def test_projection_evidence_and_64_tokens():
    example = {"id": "many", "turns": [], "reply": "a" * 100}
    projected = project([example], "document", "support", Engine())["many"]
    assert projected["truncated"] and projected["text"] == "a" * 64
    obj = dict(text="wants help", request=[{"turn_id": "t1", "quote": "Try a car"}],
               concern=[], condition=[], refusal=[])
    with pytest.raises(MissingEvidence):
        parse_projection(json.dumps(obj), "query", "support", _case())


def test_failed_document_repaired_then_full_corpus_fallback():
    class Broken(Engine):
        def infer(self, phase, inputs, **kwargs):
            return {k: {"raw": "{}", "cache_key": digest([phase, k])} for k in inputs}

    doc = {"id": "one", "turns": [], "reply": "original reply"}
    for view in ("generic", "support"):
        row = project([doc], "document", view, Broken())["one"]
        assert row["text"] == doc["reply"] and row["status"] == "parse_error"
        assert len(set(row["request_keys"])) == 2


def test_merged_pool_contributes_new_ids_and_conflict_sort_is_stable():
    assert interleave([1, 2, 3], [1, 4, 2], 4) == [1, 4, 2, 3]
    checks = {i: {"refusal": i == 1, "prerequisite": i in (2, 3)} for i in (1, 2, 3, 4)}
    assert apply_checks([1, 2, 3, 4], checks, False) == [2, 3, 4, 1]
    assert apply_checks([1, 2, 3, 4], checks, True) == [4, 1, 2, 3]


def test_complete_retrieval_routes_leakage_and_fallback(tmp_path):
    rows = [{"id": f"{i:02d}", "source_dialogue_id": ("same", "near")[i] if i < 2 else f"s{i}",
             "split": "train", "turns": [], "reply": "drive now" if i == 3 else f"listen to story {i}"}
            for i in range(28)]
    examples = list(reversed(rows))
    cases = [_case(), {**_case("hello"), "id": "greeting"}]
    raw = {c["id"]: {"top20": [{"id": str(i).zfill(2)} for i in range(2, 22)]} for c in cases}
    engine = Engine()
    traces = list(run_retrieval(cases, examples, raw, engine, Embedder(), tmp_path, external=True))
    active, unknown = traces
    assert active["gate_open"] and not unknown["gate_open"]
    assert set(active["top20_by_method"]) == {*METHODS, "cograg"}
    for trace in traces:
        for pool in trace["top20_by_method"].values():
            assert len(set(pool)) == 20 and not {"00", "01"}.intersection(pool)
    for method in METHODS:
        assert unknown["top20_by_method"][method] == unknown["top20_by_method"]["semantic"]
    assert unknown["routes"]["generic_hybrid_unrestricted"]
    base = active["top20_by_method"]["support_hybrid"]
    assert active["top20_by_method"]["refusal"] == base
    assert active["top20_by_method"]["prerequisite"] == [k for k in base if k != "03"] + ["03"]
    assert "PRIVATE_HELDOUT" not in json.dumps(engine.calls)
    assert len(list((tmp_path / "indexes").glob("*/*.npz"))) == 5
    replay = list(run_retrieval(cases, rows, raw, Engine(), Embedder(), tmp_path, external=True))
    assert traces == replay
    with pytest.raises(ValueError, match="blocked"):
        list(run_retrieval([cases[0]], rows, {"current": raw["current"]["top20"][:-1] + ["00"]},
                           Engine(), Embedder(), tmp_path))

def test_state_labels_and_case_action_evidence():
    action = {"description": "drive", "role": "main", "kind": "recommended_action",
              "quote": "drive now", "prerequisite": "car"}
    task = (_case("I have a car"), {"reply": "drive now"}, verified_doc(action, {"reply": "drive now"}))
    observed = _parse_check(json.dumps({"refusal": None, "prerequisite_state": "satisfied",
                                        "prerequisite": _entry(user_quote="have a car")}), task)
    assert observed["prerequisite_status"] == "satisfied" and not observed["prerequisite"]
    assert observed["refusal_status"] == "no_conflict"
    assert observed["core_action_evidence"] == [action]
    no_resource = json.dumps({"refusal": None, "prerequisite_state": "unknown", "prerequisite": None})
    assert _parse_check(no_resource, task)["prerequisite_status"] == "unknown"
    for kind in ("past_experience", "emotional_support"):
        row = _parse_check(no_resource, (*task[:2], {"status": "ok", "actions": [{**action, "kind": kind}], "verified_conditions": []}))
        assert row["prerequisite_status"] == "not_applicable" and not row["has_core_action"]
    assert _parse_check(no_resource, (*task[:2], {"status": "parse_error", "actions": [], "verified_conditions": []}))[
        "prerequisite_status"] == "case_projection_unavailable"
    with pytest.raises(MissingEvidence):
        _parse_check(json.dumps({"refusal": None, "prerequisite_state": "satisfied", "prerequisite": None}), task)


def test_prompt_and_repair_include_literal_json_shape():
    row = {"id": "d", "reply": "call the office", "turns": _case()["turns"]}
    for side in ("document", "query"):
        for view in ("generic", "support", "cbt", "appraisal"):
            system = projection_prompt(side, view, row)[0]["content"]
            parsed = json.loads(system.splitlines()[-1])
            assert "text" in parsed
            if view == "support" and side == "document":
                assert set(parsed["actions"][0]) == {"description", "kind", "role", "quote", "prerequisite"}
                assert not any(parsed["actions"][0].values())

    class RepairEngine(Engine):
        def infer(self, phase, inputs, **kwargs):
            repairing = phase.endswith("/repair")
            if repairing:
                assert '{"text":"","anchor":""}' in next(iter(inputs.values()))[-1]["content"]
            return {k: {"raw": '{"text":"Suggests a call to the office", "anchor":"the office"}' if repairing else '{"summary":"draft"}',
                        "cache_key": digest([phase,k])} for k in inputs}

    assert project([row], "document", "generic", RepairEngine())["d"]["status"] == "repaired"


def test_absent_extracted_premise_preserves_grounded_denial_and_genuine_unknown():
    row = {"status": "ok", "actions": [{"description": "drive", "role": "main", "kind": "recommended_action",
                                         "quote": "drive now", "prerequisite": ""}]}
    task = _case(), {"id": "one", "reply": "drive now"}, row
    engine = Engine()
    denial = check_pool(task[0], [task[1]], {"one": row}, engine)["one"]
    assert denial["prerequisite"] and denial["prerequisite_status"] == "conflict"
    assert len(denial["request_keys"]) == 2
    verification = json.loads(engine.calls[denial["request_keys"][0]][1]["content"])
    assert set(verification) == {"historical_reply", "actions"}
    unknown = check_pool(_case("I am upset"), [task[1]], {"one": row}, engine)["one"]
    assert not unknown["prerequisite"] and unknown["prerequisite_status"] == "unknown"
    assert unknown["request_keys"][0] == denial["request_keys"][0]


def test_test_uses_locked_documents_and_detects_tampering(tmp_path):
    from pathlib import Path
    from acr.io import file_hash, freeze_json
    from acr.optimal.retrieval import verify_bank_files

    class LockedEngine(Engine):
        def infer(self, phase, inputs, **kwargs):
            assert "/document/" not in phase, "held-out queries must never trigger new bank extraction"
            assert "verify-prerequisite" not in phase, "the locked bank must include candidate conditions"
            return super().infer(phase, inputs, **kwargs)

    class ReadOnlyDocuments(Embedder):
        def encode(self, texts, query=False):
            assert query, "test must not re-encode sealed documents"
            return super().encode(texts, query=query)

    rows = [{"id": f"d{i:02}", "source_dialogue_id": f"s{i}", "split": "train", "turns": [],
             "reply": "drive now" if i == 0 else f"listen to story {i}"} for i in range(24)]
    c = _case()
    raw = {c["id"]: [e["id"] for e in rows[:20]]}
    validated = next(run_retrieval([c], rows, raw, Engine(), Embedder(), tmp_path))
    lock = validated["frozen_indexes"]
    heldout = dict(c, split="test")
    with pytest.raises(ValueError, match="requires locked"):
        next(run_retrieval([heldout], rows, raw, LockedEngine(), ReadOnlyDocuments(), tmp_path))
    verify_bank_files(lock)
    rerun = next(run_retrieval([heldout], rows, raw, LockedEngine(), ReadOnlyDocuments(), tmp_path, frozen_indexes=lock))
    assert rerun == validated
    # Archived results remain verifiable, but new retrieval cannot mix old
    # document representations with queries generated under the new contract.
    legacy_receipt = {k: v for k, v in lock["support"].items()
                      if k not in {"manifest_path", "manifest_sha256", "projection_version"}}
    legacy_path = tmp_path / (digest(legacy_receipt) + ".json")
    freeze_json(legacy_path, legacy_receipt)
    legacy_lock = {**lock, "support": {**legacy_receipt, "manifest_path": str(legacy_path),
                                      "manifest_sha256": file_hash(legacy_path)}}
    verify_bank_files(legacy_lock)
    with pytest.raises(ValueError, match="Incompatible projection version"):
        next(run_retrieval([c], rows, raw, LockedEngine(), ReadOnlyDocuments(), tmp_path,
                           frozen_indexes=legacy_lock))
    with pytest.raises(ValueError, match="Corpus"):
        next(run_retrieval([heldout], [{**rows[0], "reply": "altered"}, *rows[1:]], raw, LockedEngine(),
                           ReadOnlyDocuments(), tmp_path, frozen_indexes=lock))
    different = ReadOnlyDocuments()
    different.cache_signature = "different GPU"
    with pytest.raises(ValueError, match="encoder runtime"):
        next(run_retrieval([heldout], rows, raw, LockedEngine(), different, tmp_path, frozen_indexes=lock))
    for field in ("path", "projections", "manifest_path"):
        path = Path(lock["support"][field])
        original = path.read_bytes()
        path.write_bytes(original + b" ")
        with pytest.raises(ValueError, match="checksum|Manifest"):
            verify_bank_files(lock)
        path.write_bytes(original)
