import json

import pytest

from acr.support_fit.ranking_v2 import finish_rank, parse_rank, rank_batch

ORDER = list("ABCDEFGH")


def result(order=ORDER, reasons=None):
    data = {"ranking": order}
    if reasons is not None:
        data["reasons"] = reasons
    return json.dumps(data)


@pytest.mark.parametrize("reasons", [None, [], [""] * 8, ["one two three four five six seven eight nine ten eleven"] * 8])
def test_invalid_reasons_leave_decision_intact(reasons):
    order = list(reversed(ORDER))
    record = parse_rank(result(order, reasons))
    assert record["ranking_valid"] and record["ranking"] == order
    assert not record["reasons_valid"] and record["reasons_errors"]
    assert not record["ranking_errors"]


def test_reasons_are_attached_to_slots_in_model_order():
    order = list(reversed(ORDER))
    parsed = parse_rank(result(order, [f"Evidence for {slot}" for slot in order]))
    assert parsed["reasons_valid"]
    assert parsed["reasons"]["H"] == "Evidence for H"
    assert parsed["reasons"]["A"] == "Evidence for A"


@pytest.mark.parametrize("raw,failure", [
    ('{"ranking":["A","B"', "json"),
    ('{"reasons":[]}', "ranking"),
    (result(list("ABCDEFGA")), "ranking"),
    (result(list("ABCDEFGX")), "ranking"),
    (result(ORDER[:-1]), "ranking"),
    ('{"ranking":"A","ranking":["A","B","C","D","E","F","G","H"]}', "ranking"),
])
def test_invalid_rank_is_not_guessed(raw, failure):
    parsed = parse_rank(raw)
    assert parsed["rank_failure"] == failure
    assert not parsed["ranking_valid"] and parsed["ranking"] is None


def test_batch_retries_only_rank_failure_and_archival_repair_cannot_override_existing_permutation():
    class Engine:
        def __init__(self):
            self.calls = []

        def infer(self, phase, payload, **opts):
            self.calls.append((phase, set(payload), opts))
            raws = {"valid": result(), "invalid": "{broken"} if len(self.calls) == 1 else {
                "invalid": result(ORDER[::-1], []),
            }
            return {key: {"raw": raws[key], "cache_key": phase + key, "truncated": False} for key in payload}

    engine = Engine()
    prompts = {key: (lambda **kwargs: [{"role": "user", "content": str(kwargs)}]) for key in ("valid", "invalid")}
    decisions = rank_batch(engine, "rank", "v2/rank", prompts, 160)
    assert engine.calls[1][1] == {"invalid"}
    assert engine.calls[1][2]["cache_namespace"] == "v2/rank/repair"
    assert not decisions["valid"]["fallback"] and decisions["valid"]["repair_request"] is None
    assert not decisions["invalid"]["fallback"] and decisions["invalid"]["final"]["ranking"] == ORDER[::-1]
    with pytest.raises(ValueError, match="already-valid"):
        finish_rank({"raw": result(), "cache_key": "first", "truncated": False},
                    {"raw": result(ORDER[::-1]), "cache_key": "repair", "truncated": False})
    archived = finish_rank({"raw": result(), "cache_key": "first", "truncated": False},
                           {"raw": result(ORDER[::-1]), "cache_key": "repair", "truncated": False}, archival=True)
    assert archived["final"]["ranking"] == ORDER
