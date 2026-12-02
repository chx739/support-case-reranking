"""Recompute the published swap-diagnostic counts from paired candidate scores."""

import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def direction_result(row, epsilon):
    if not row["expected_score"] or not row["other_score"]:
        return "unavailable"
    scores = [float(row[name]) for name in ("expected_score", "other_score")]
    if not all(math.isfinite(score) for score in scores):
        raise ValueError("Non-finite candidate score")
    margin = scores[0] - scores[1]
    if abs(margin) <= epsilon:
        return "tie"
    return "correct" if margin > 0 else "wrong"


def summarize(episodes, epsilon):
    patterns = Counter()
    correct = 0
    fallback = 0
    for rows in episodes.values():
        if len(rows) != 2:
            raise ValueError("Every scenario must have two requests")
        first, second = rows
        if (first["query"] == second["query"] or first["expected"] == first["other"]
                or first["expected"] != second["other"] or first["other"] != second["expected"]):
            raise ValueError("Invalid request swap")
        outcomes = [direction_result(row, epsilon) for row in rows]
        correct += outcomes.count("correct")
        fallback += any(row["used_fallback"] == "1" for row in rows)
        if "unavailable" in outcomes:
            patterns["unavailable"] += 1
        elif "tie" in outcomes:
            patterns["tie"] += 1
        elif outcomes[0] != outcomes[1]:
            patterns["same_selection"] += 1
        elif outcomes[0] == "correct":
            patterns["bidirectional"] += 1
        else:
            patterns["reversed"] += 1
    return {
        "scenarios": len(episodes),
        "directions": 2 * len(episodes),
        "bidirectional": patterns["bidirectional"],
        "correct_directions": correct,
        "patterns": dict(patterns),
        "fallback_scenarios": fallback,
    }


def main():
    formal = ROOT / "formal"
    frozen = json.loads((formal / "metrics.json").read_text())
    epsilon = json.loads((ROOT / "protocol.json").read_text())["tie_epsilon"]
    groups = defaultdict(lambda: defaultdict(list))
    with (formal / "direction_scores.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            groups[row["mode"], row["method"]][row["scenario"]].append(row)
    expected = {(mode, method) for mode in ("strict", "operational", "lexical")
                for method in frozen[mode]}
    if groups.keys() != expected:
        raise ValueError("Unexpected or missing scoring method")
    for (mode, method), episodes in sorted(groups.items()):
        counts = summarize(episodes, epsilon)
        if counts != frozen[mode][method]:
            raise ValueError(f"Mismatch for {mode} / {method}: {counts}")
        print(f"{mode:12} {method:8} {counts['bidirectional']:2}/{counts['scenarios']} "
              f"both correct, {counts['correct_directions']:2}/{counts['directions']} directions correct")


if __name__ == "__main__":
    main()
