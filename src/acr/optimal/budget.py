"""Frozen sampling, deadline and allocation for the ten-hour validation pilot."""

from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
import math
import time

from ..data import random_key
from ..io import digest


SEED = 20261120
BLOCK = 16
TIERS = ((10150, 256), (4096, 256), (2048, 256), (2048, 192), (1024, 128), (512, 64))
RESERVE = 4500
MARGIN = 1.30


class BudgetStop(RuntimeError):
    """Stop at a safe point with the completion ledger intact."""


@dataclass
class Deadline:
    stop_epoch: int
    nominal_epoch: int
    reserve: float = RESERVE
    wall: object = time.time
    mono: object = time.monotonic
    absolute_origin: float = field(init=False)
    monotonic_origin: float = field(init=False)

    def __post_init__(self):
        self.absolute_origin = self.wall()
        self.monotonic_origin = self.mono()

    def remaining(self, inference=True):
        limit = min(self.nominal_epoch, self.stop_epoch - self.reserve) if inference else self.stop_epoch
        return min(limit - self.wall(), limit - self.absolute_origin - (self.mono() - self.monotonic_origin))

    def require(self, stage, seconds=0, inference=True):
        if seconds < 0 or not math.isfinite(seconds):
            raise ValueError("Invalid budget bound")
        if self.remaining(inference) <= seconds:
            raise BudgetStop(f"{stage}: remaining {self.remaining(inference):.1f}s, required {seconds:.1f}s")


def calibration_order(cases):
    """The frozen development manifest orders its four length strata consecutively."""
    if len(cases) != 64 or len({r["source_dialogue_id"] for r in cases}) != 64:
        raise ValueError("Expected the 64 frozen distinct development dialogues")
    quartiles = [cases[i:i + 16] for i in range(0, 64, 16)]
    if any(max(r["history_tokens"] for r in a) > min(r["history_tokens"] for r in b)
           for a, b in zip(quartiles, quartiles[1:])):
        raise ValueError("Frozen development query strata are out of order")
    return [row for group in zip(*quartiles, strict=True) for row in group]


def validation_order(cases):
    cases = list(cases)
    groups = defaultdict(list)
    for case in cases:
        if case["split"] != "valid" or "reference" in case or "reply" in case:
            raise ValueError("Validation selection needs only official valid prefixes")
        groups[case["source_dialogue_id"]].append(case)
    if len({row["id"] for row in cases}) != len(cases) or any(len(r) < 2 for r in groups.values()):
        raise ValueError("Validation needs distinct queries and at least two targets per source")
    selected, audit = [], []
    for source in sorted(groups, key=lambda s: random_key(SEED, "budget-valid-dialogue", s)):
        ordered = sorted(groups[source], key=lambda r: int(r["endpoint_turn_id"][1:]))
        split = len(ordered) // 2
        for half, part in enumerate((ordered[:split], ordered[split:])):
            row = min(part, key=lambda r: random_key(SEED, f"budget-valid-half:{source}:{half}", r["id"]))
            selected.append(row)
            audit.append({"id": row["id"], "source_dialogue_id": source, "half": ["early", "late"][half],
                          "position": ordered.index(row) + 1, "source_targets": len(ordered),
                          "endpoint_turn_id": row["endpoint_turn_id"], "history_tokens": row["history_tokens"],
                          "visible_turns_sha256": digest(row["turns"])})
    return selected, audit


def library_order(library):
    """Interleave four length strata; round-robin seeded dialogue queues within each stratum."""
    length = lambda row: sum(len(t["text"]) for t in row["turns"]) + len(row["reply"])
    if len({r["id"] for r in library}) != len(library) or any(r["split"] != "train" for r in library):
        raise ValueError("The case bank must contain only unique train cases")
    ordered = sorted(enumerate(library), key=lambda p: (length(p[1]), p[1]["id"]))
    strata, bounds = [], []
    for q in range(4):
        group = ordered[q * len(ordered) // 4:(q + 1) * len(ordered) // 4]
        bounds.append({"quartile": q + 1, "minimum": length(group[0][1]), "maximum": length(group[-1][1]),
                       "count": len(group)})
        sources = defaultdict(list)
        for i, row in group:
            sources[row["source_dialogue_id"]].append((i, row))
        source_order = sorted(sources, key=lambda s: random_key(SEED, f"budget-library-source:{q}", s))
        queues = deque(deque(sorted(sources[s], key=lambda p: random_key(SEED, f"budget-library-row:{q}", p[1]["id"])))
                       for s in source_order)
        stratum = deque()
        while queues:
            queue = queues.popleft()
            i, row = queue.popleft()
            stratum.append({"id": row["id"], "source_dialogue_id": row["source_dialogue_id"],
                            "original_index_row": i, "quartile": q + 1, "length_chars": length(row)})
            if queue:
                queues.append(queue)
        strata.append(stratum)
    output = []
    while any(strata):
        output.extend(group.popleft() for group in strata if group)
    return output, bounds


def cohort_summary(ids):
    counts = Counter(row["source_dialogue_id"] for row in ids)
    return {"sources": len(counts), "count": len(ids), "per_source_count": dict(sorted(counts.items())),
            "ordered_ids_sha256": digest([row["id"] for row in ids])}
