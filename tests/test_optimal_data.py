from copy import deepcopy

import pytest

from acr.io import file_hash, freeze_json, freeze_jsonl
from acr.optimal import data
from acr.support_fit.standard_data import build_valid_dialogue


class Tokenizer:
    def encode(self, text, **kwargs):
        return list(text)


def dialogue(split="train"):
    return {"id": "esconv_1", "source": "ESConv", "split": split, "source_row": 1,
            "raw_dialogue_sha256": "hash", "turns": [
                {"speaker": "user", "id": "t0", "text": "I need to think."},
                {"speaker": "supporter", "id": "t1", "text": "Let's hear what happened."},
                {"speaker": "supporter", "id": "t2", "text": "Take your time."}]}


@pytest.mark.parametrize(("split", "cohort"), [("train", "dev"), ("valid", "valid"), ("test", "test")])
def test_target_block_split_and_visible_information(split, cohort):
    source = dialogue(split)
    args = ("g", ["esconv_1", "esconv_8"], ["esconv_1", "esconv_8"], Tokenizer(), 3072, {"path": "source.txt"})
    query, ref = build_valid_dialogue(source, *args, cohort=cohort)
    assert len(query) == len(ref) == 1
    assert query[0]["cohort"] == ref[0]["cohort"] == cohort
    assert query[0]["split"] == ref[0]["split"] == split
    assert query[0]["excluded_candidate_source_ids"] == ["esconv_1", "esconv_8"]
    assert ref[0]["reference"] == "Let's hear what happened.\nTake your time."
    changed = deepcopy(source)
    changed["turns"][1]["text"] = "deliberately altered future text"
    next_query, next_ref = build_valid_dialogue(changed, *args, cohort=cohort)
    assert query == next_query and ref[0]["reference"] != next_ref[0]["reference"]


def test_load_cases_does_not_open_references(tmp_path):
    root = tmp_path / "data/valid"
    query = [{"id": "q", "source_dialogue_id": "source", "turns": []}]
    query_path = root / "queries.jsonl"
    freeze_jsonl(query_path, query)
    freeze_json(root / "manifest.json", {"split": "valid", "source_manifest_sha256": data.SOURCE_SHA,
                                         "artifacts": {"queries.jsonl": file_hash(query_path)}})
    assert data.load_cases(tmp_path, "valid") == query
    (root / "references.jsonl").write_text("invalid reference bytes", encoding="utf-8")
    assert data.load_cases(tmp_path, "valid") == query
    query_path.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="fingerprint"):
        data.load_cases(tmp_path, "valid")


def test_dev_sampling_distinct_and_reproducible():
    rows = [{"id": f"q{n}", "source_dialogue_id": f"d{n // 2}", "length": n} for n in range(256)]
    draw = lambda pool: data._stratified(pool, 64, "dev", lambda row: row["length"], distinct_sources=True)
    sample = draw(rows)
    assert sample == draw(reversed(rows))
    assert len({row["source_dialogue_id"] for row in sample}) == 64
    assert [sum(row["length"] // 64 == k for row in sample) for k in range(4)] == [16] * 4
    with pytest.raises(ValueError, match="Insufficient"):
        draw(rows[:64])


def test_split_source_linking_only_opens_requested_split(tmp_path, monkeypatch):
    row = {"dialog": [{"text": "hello", "speaker": "usr"}]}
    raw = tmp_path / "train.txt"
    freeze_jsonl(raw, [row])
    library = [{"source_dialogue_id": "q", "raw_dialogue_sha256": data.legacy.raw_hash(row["dialog"])}]
    frozen = {"esconv": {"files": [{"path": str(raw), "sha256": file_hash(raw)}],
                         "official_counts": {"train": 1}}}
    monkeypatch.setattr(data.legacy, "load_esconv", lambda *args: pytest.fail("opened all-split canonical file"))
    sources = data._development_sources("train", library, frozen)
    assert sources["q"]["source_row"] == 1
    assert sources["q"]["turns"] == [{"id": "t0", "speaker": "user", "text": "hello"}]


def test_dev_groups_only_use_train_dialogues_without_opening_legacy_mixed_text(tmp_path, monkeypatch):
    train = {"esconv_1": dialogue()}
    monkeypatch.setattr(data, "_checked", lambda path, sha: path)
    monkeypatch.setattr(data, "_source_manifest", lambda: {})
    monkeypatch.setattr(data, "_valid_sources", lambda frozen: [])
    monkeypatch.setattr(data, "load_library", lambda: [{"source_dialogue_id": "esconv_1"}])
    monkeypatch.setattr(data, "_development_sources", lambda split, library, frozen: train)
    monkeypatch.setattr(data.legacy, "prior_exposure", lambda *args, **kwargs: pytest.fail("read mixed legacy text"))
    monkeypatch.setattr(data.legacy, "load_esconv", lambda *args: pytest.fail("read mixed canonical text"))
    def check_groups(sources, historic_texts):
        assert sources is train and historic_texts == []
        raise RuntimeError("checked official training input")
    monkeypatch.setattr(data.legacy, "source_groups", check_groups)
    with pytest.raises(RuntimeError, match="checked official training"):
        data.prepare(tmp_path, "dev")


@pytest.mark.parametrize("entry", [data.prepare, data.load_cases, data.load_references])
def test_test_data_apis_require_matching_validation_lock_before_reading(tmp_path, monkeypatch, entry):
    from acr.optimal import __main__ as cli

    def forbidden(*args, **kwargs):
        pytest.fail("unlocked access attempted to load source text or query/reference manifests")
    monkeypatch.setattr(data, "_source_manifest", forbidden)
    monkeypatch.setattr(data, "read_json", forbidden)
    with pytest.raises(ValueError, match="lock-test"):
        entry(tmp_path, "test")
    freeze_json(tmp_path / "test-lock.json", {"run": "other"})
    monkeypatch.setattr(data, "read_json", lambda path: {"run": "other"}
                        if path == tmp_path / "test-lock.json" else forbidden())
    monkeypatch.setattr(cli, "test_lock", lambda run: {"run": "expected"})
    with pytest.raises(ValueError, match="lock-test"):
        entry(tmp_path, "test")


def test_archived_transport_authenticates_actual_prompt_and_raw_response(tmp_path):
    from acr.support_fit.profile_runner import identity

    class ChatTokenizer:
        def apply_chat_template(self, messages, **kwargs):
            return list(messages[0]["content"].encode())

    manifest = {"cache_sha256": {}, "checkpoint": {"sha256": "weights", "files": {}},
                "request_signature": {"hardware": {"gpu": "original"}, "runtime": {"torch": "original"}}}
    transport = data._ArchivedTransport(tmp_path, manifest, ChatTokenizer(), {"batch": 2})
    messages = [{"role": "user", "content": "original"}]
    key, request, length = identity(transport, messages, transport.tokenizer, manifest["checkpoint"], 160, "rank")
    path = tmp_path / key[:2] / (key + ".json")
    row = {"request": request, "cache_key": key, "input_tokens": length, "raw": "raw ranked response"}
    freeze_json(path, row)
    manifest["cache_sha256"][key] = file_hash(path)
    assert transport.infer("rank", {"id": messages}, max_tokens=160, cache_namespace="rank") == {"id": row}
    with pytest.raises(ValueError, match="Unrecognized archived request"):
        transport.infer("rank", {"id": [{"role": "user", "content": "changed"}]}, max_tokens=160, cache_namespace="rank")
    path.write_text(path.read_text().replace("raw ranked response", "other"), encoding="utf-8")
    with pytest.raises(ValueError, match="fingerprint"):
        transport.infer("rank", {"id": messages}, max_tokens=160, cache_namespace="rank")


def test_archival_audit_uses_new_production_runner_not_only_saved_rankings(monkeypatch):
    from acr.optimal import runner

    full = data.PROFILE_RUN / "runs/full"
    metrics = {"inputs_sha256": {str(full / n): "sha" for n in ["rankings.jsonl", "replies.jsonl"]},
               "artifact_sha256": {"per_item_metrics.jsonl": "sha"}}
    monkeypatch.setattr(data, "_checked", lambda path, sha: path)
    monkeypatch.setattr(data, "read_json", lambda path: metrics if path.name == "metric-manifest.json" else
                        {"checkpoint": {}, "request_signature": {"runtime": {}}})
    monkeypatch.setattr(data, "_baseline_rows", lambda *args: {"q": {}})
    monkeypatch.setattr(data, "load_valid_pools", lambda: {"q": {"top20": [{"id": "actual-train-case"}]}})
    monkeypatch.setattr(data, "load_library", lambda: [{"id": "actual-train-case", "reply": "training response"}])
    monkeypatch.setattr(runner, "options", lambda: {"batch": 2})

    def broken_runner(cases, traces, examples, transport, tokenizer, config, methods, phase):
        assert traces[0]["top20_by_method"] == {"semantic": ["actual-train-case"]}
        assert examples["actual-train-case"]["reply"] == "training response" and methods == ("semantic",)
        return []

    monkeypatch.setattr(runner, "generate_chunk", broken_runner)
    with pytest.raises(ValueError, match="runner emitted missing"):
        data.replay_baseline([{"id": "q", "source_dialogue_id": "s"}], [{"query_id": "q"}], Tokenizer())
