from copy import deepcopy

import pytest

from acr.io import digest, freeze_json, freeze_jsonl
from acr.runtime import render_turns
from acr.support_fit.data import load_cases as load_pilot_cases
from acr.support_fit.standard_data import (
    _smoke_selection,
    align_pilot_prefix,
    build_valid_dialogue,
    following_reference,
    freeze_visible_history,
    message_blocks,
    reference_entry,
    rendered_hash,
)


class CharacterTokenizer:
    def encode(self, text, **kwargs):
        return list(text)

    def decode(self, tokens, **kwargs):
        return "".join(tokens)


def source(*messages):
    return {
        "id": "esconv_0", "source": "ESConv", "split": "valid", "source_row": 7,
        "raw_dialogue_sha256": "raw hash", "strategies": ["private strategy"] * len(messages),
        "turns": [{"id": f"t{index}", "speaker": role, "text": text}
                  for index, (role, text) in enumerate(messages)],
    }


def recorded_case(item, endpoint):
    turns = item["turns"][:endpoint + 1]
    return {
        "id": "parent-id-is-not-used-to-guess-the-endpoint",
        "cohort": "pilot", "source_dialogue_id": item["id"], "source": item["source"],
        "split": item["split"], "source_row": item["source_row"], "turns": turns,
        "endpoint_turn_id": turns[-1]["id"], "visible_turns_sha256": digest(turns),
        "rendered_history_sha256": rendered_hash(turns), "raw_dialogue_sha256": item["raw_dialogue_sha256"],
    }


def test_pilot_references_use_the_immediate_contiguous_block():
    item = source(("user", "a"), ("user", "b"), ("supporter", "First.\n"),
                  ("supporter", "Second."), ("user", "last"))
    fingerprint = {"path": "valid.txt", "sha256": "file hash"}
    cases = [recorded_case(item, endpoint) for endpoint in (0, 1, 4)]
    before, eligible, terminal = [
        reference_entry(case, item, align_pilot_prefix(case, item), fingerprint) for case in cases
    ]
    assert before["next_turn_id"] == "t1"
    assert before["exclusion_reason"] == "next_turn_is_user"
    assert before["eligible"] is False
    assert before["reference"] is None
    assert eligible["eligible"] is True
    assert eligible["reference"] == "First.\n\nSecond."
    assert eligible["reference_first_message"] == "First.\n"
    assert eligible["reference_turn_ids"] == ["t2", "t3"]
    assert eligible["reference_message_paths"] == [["dialog", 2, "text"], ["dialog", 3, "text"]]
    assert eligible["original_input_prefix_sha256"] == cases[1]["visible_turns_sha256"]
    assert terminal["exclusion_reason"] == "terminal"
    assert terminal["next_turn_id"] is None
    assert terminal["reference"] is None
    assert terminal["reference_first_message"] is None
    assert terminal["reference_turn_ids"] == []


def test_pilot_alignment_checks_the_source_row_and_complete_exact_prefix():
    item = source(("user", "same endpoint"), ("supporter", "past reply"),
                  ("user", "same endpoint"), ("supporter", "future reply"))
    case = recorded_case(item, 2)
    assert align_pilot_prefix(case, item) == 2
    with pytest.raises(ValueError, match="source_row"):
        align_pilot_prefix({**case, "source_row": 8}, item)
    changed = deepcopy(case)
    changed["turns"][1]["text"] = "past  reply"
    changed["visible_turns_sha256"] = digest(changed["turns"])
    changed["rendered_history_sha256"] = rendered_hash(changed["turns"])
    with pytest.raises(ValueError, match="exact endpoint prefix"):
        align_pilot_prefix(changed, item)


def test_valid_enumerates_each_completed_user_block_without_future_turns(tmp_path):
    item = source(("supporter", "opening"), ("user", "first part"), ("user", "second part"),
                  ("supporter", "first reference"), ("supporter", "reference continuation"),
                  ("user", "next round"), ("supporter", "second reference"), ("user", "unanswered"))
    cases, refs = build_valid_dialogue(item, "group", [item["id"]], [item["id"]], CharacterTokenizer(),
                                      400, {"path": "valid.txt", "sha256": "file hash"})
    assert [case["id"] for case in cases] == ["esconv_0_t2", "esconv_0_t5"]
    assert [ref["query_id"] for ref in refs] == [case["id"] for case in cases]
    assert [case["turns"] for case in cases] == [item["turns"][:3], item["turns"][:6]]
    assert [case["current_user_block_turn_ids"] for case in cases] == [["t1", "t2"], ["t5"]]
    assert [ref["reference_turn_ids"] for ref in refs] == [["t3", "t4"], ["t6"]]
    assert all("strategies" not in case and "reference" not in case for case in cases)
    for case, ref in zip(cases, refs, strict=True):
        assert case["visible_turns_sha256"] == ref["visible_turns_sha256"]
        assert ref["reference"] not in render_turns(case["turns"])
    freeze_jsonl(tmp_path / "queries.jsonl", cases)
    freeze_json(tmp_path / "source_manifest.json", {"queries_content_sha256": digest(cases)})
    with pytest.raises(ValueError, match="source-group-disjoint"):
        load_pilot_cases(tmp_path)


def test_history_suffix_retains_recent_complete_blocks():
    turns = source(("user", "old"), ("supporter", "old support part 1"),
                   ("supporter", "old support part 2"), ("user", "new part 1"), ("user", "new part 2"))["turns"]
    budget = len(render_turns(turns[2:]))
    visible, audit = freeze_visible_history(turns, message_blocks(turns), CharacterTokenizer(), budget)
    assert visible == turns[3:]
    assert audit["history_tokens"] == len(render_turns(visible)) <= budget
    assert audit["history_truncation"] == {"dropped_messages": 3, "clipped_first_message_tokens": 0}


def test_overbudget_current_block_preserves_token_suffix_and_recent_messages():
    turns = source(("supporter", "opening"), ("user", "1234567890"), ("user", "last"))["turns"]
    expected = [{**turns[1], "text": "890"}, turns[2]]
    budget = len(render_turns(expected))
    visible, audit = freeze_visible_history(turns, message_blocks(turns), CharacterTokenizer(), budget)
    assert visible == expected
    assert audit["history_tokens"] == budget
    assert audit["history_truncation"] == {"dropped_messages": 1, "clipped_first_message_tokens": 7}
    assert following_reference(turns, 2) == ([], "terminal")


def test_smoke_uses_new_histories_and_covers_the_longest_eligible_query():
    cases = [{"id": f"query-{i}", "source_dialogue_id": f"source-{i if i != 30 else 0}",
              "visible_turns_sha256": f"history-{i}", "history_tokens": i} for i in range(32)]
    parent_histories = {"history-1", "history-31"}
    selected = _smoke_selection(cases, 999, parent_histories)
    chosen = {case["id"]: case for case in cases if case["id"] in selected}
    assert len(chosen) == len({case["source_dialogue_id"] for case in chosen.values()}) == 24
    assert {case["visible_turns_sha256"] for case in chosen.values()}.isdisjoint(parent_histories)
    assert len({case["history_tokens"] // 8 for case in chosen.values()}) == 4
    assert all(sum(case["history_tokens"] // 8 == index for case in chosen.values()) == 6 for index in range(4))
    assert "query-30" in chosen
    assert _smoke_selection(list(reversed(cases)), 999, parent_histories) == selected
