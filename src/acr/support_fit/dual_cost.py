"""Rebuild Qwen baseline costs from content-addressed records and attempt ledgers."""

import argparse
from collections import Counter
from pathlib import Path
import time

from ..io import freeze_json, read_json
from .dual_runner import ROOT, METHODS, _attempt_summary, _cache_path, _load_plan, validated_cache


def generation_cost(root):
    entries, _ = _load_plan(root)
    old = {row["cache_key"] for row in read_json(root / "cache-seed.json")["records"]}
    counts = {method: Counter() for method in METHODS}
    seen, new_batches = set(), {}
    for entry in entries:
        key, method = entry["cache_key"], entry["method"]
        row = validated_cache(_cache_path(root, key), key, entry["request"])
        values = counts[method]
        values["logical_targets"] += 1
        values["logical_old_cache_eligible"] += key in old
        values["logical_output_truncated"] += bool(row["truncated"])
        values["logical_output_tokens"] += row["output_tokens"]
        if key in seen:
            values["logical_shared"] += 1
        else:
            origin = "old_cache_unique" if key in old else "new_unique"
            values[origin] += 1
            values[origin + "_input_tokens"] += row["input_tokens"]
            values[origin + "_output_tokens"] += row["output_tokens"]
            if key not in old:
                # Split a batch equally among the requests that actually ran in it.
                # Summing these shares recovers measured total generation batch time.
                values["new_generation_batch_seconds_allocated"] += row["batch_wall_s"] / row["batch_size"]
                new_batches[row["batch_key"]] = row["batch_wall_s"]
        seen.add(key)
    fields = ("logical_targets", "logical_old_cache_eligible", "old_cache_unique", "new_unique",
              "logical_shared", "logical_output_truncated", "logical_output_tokens",
              "old_cache_unique_input_tokens", "old_cache_unique_output_tokens",
              "new_unique_input_tokens", "new_unique_output_tokens", "new_generation_batch_seconds_allocated")
    attempts = _attempt_summary(root)
    failed = [row for row in attempts if row["failed"]]
    unfinished = [row for row in attempts if not row["finished"] and not row["failed"]]
    if unfinished:
        raise ValueError("Cost audit cannot certify an unfinished attempt; inspect ledgers")
    completed_keys = []
    for attempt in attempts:
        start = read_json(root / attempt["path"] / "started.json")
        if attempt["finished"] and attempt["failed"]:
            raise ValueError("An attempt has contradictory success and failure outcomes")
        if attempt["finished"]:
            if attempt["finished"]["new_requests"] != len(start["missing_before"]):
                raise ValueError("Successful attempt count differs from its missing-request allocation")
            completed_keys.extend(start["missing_before"])
        else:
            saved = attempt["failed"]["completed_new_requests"]
            if not set(saved).issubset(start["missing_before"]):
                raise ValueError("Failed attempt recorded completions outside its allocation")
            if not set(attempt["failed"]["remaining"]).issubset(seen):
                raise ValueError("A failed attempt has not been fully recovered")
            completed_keys.extend(saved)
    if len(set(completed_keys)) != len(completed_keys) or set(completed_keys) != seen - old:
        raise ValueError("Actual completed-request ledger does not match unique non-old cache requests")
    result = {
        "methods": {method: {field: values[field] for field in fields} for method, values in counts.items()},
        "unique_requests": len(seen), "old_cache_unique_requests": len(old),
        "actual_new_generation_requests": len(completed_keys),
        "generation_batch_seconds": sum(new_batches.values()),
        "recorded_execution_attempts": len(attempts), "failed_attempts": len(failed),
        "recovered_failed_attempts": len(failed),
        "cache_only_attempts": sum(row["finished"]["new_requests"] == 0 for row in attempts if row["finished"]),
        "attempts": attempts,
        "timing_definition": "Measured model.generate batch seconds, split equally among actual batch members; model loading and cache IO excluded",
        "old_eligibility_definition": "Logical old-cache eligibility can overlap logical_shared; unique origin categories partition logical_targets",
    }
    if failed:
        result["failed_execution_accounting"] = (
            "Completed cache records, including records saved before a failure, are counted exactly once. "
            "A failed execution may have performed unsaved model work that its ledger cannot measure."
        )
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, default=ROOT)
    cli.add_argument("--save", action="store_true")
    args = cli.parse_args()
    result = generation_cost(args.run)
    if args.save:
        stable = {key: value for key, value in result.items() if key not in {
            "recorded_execution_attempts", "failed_attempts", "recovered_failed_attempts",
            "cache_only_attempts", "failed_execution_accounting", "attempts"}}
        freeze_json(args.run / "generation-cost.json", stable)
        freeze_json(args.run / "verification" / f"cost-{time.time_ns()}.json", result)
    import json

    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
