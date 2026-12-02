"""Bind independent review files to the exact blind packets which reviewers saw."""

import argparse
from pathlib import Path

from ..io import file_hash, freeze_json, read_jsonl
from .evaluation import VERSION


def freeze_submission(final_packet, output, *, reviewer, model, run_id, inputs, adjudicator=False):
    """Permit early subpackets only when their displayed packets exactly match the final scope."""
    final_packet, output = Path(final_packet), Path(output)
    final_rows = read_jsonl(final_packet)
    final = {packet["packet_id"]: packet for packet in final_rows}
    if len(final) != len(final_rows):
        raise ValueError("Duplicate packet identifiers in final scope")
    files = {}
    reviewed_parts = []
    for scope, labels in inputs:
        scope, labels = Path(scope), Path(labels)
        if labels.resolve().parent != output.resolve().parent or labels.name in files:
            raise ValueError("Each original review file must be unique and adjacent to its submission manifest")
        scoped = read_jsonl(scope)
        if any(packet != final.get(packet["packet_id"]) for packet in scoped):
            raise ValueError(f"Review scope content differs from final blind bytes: {scope}")
        allowed = {item["item_id"] for packet in scoped for item in packet["items"]}
        for row in read_jsonl(labels):
            if row.get("item_id") not in allowed:
                raise ValueError(f"Review item not visible in assigned scope: {row.get('item_id')}")
        files[labels.name] = file_hash(labels)
        reviewed_parts.append({"path": str(scope), "sha256": file_hash(scope),
                               "review_file": labels.name, "packets": len(scoped)})
    value = {
        "schema_version": VERSION, "reviewer_id": reviewer, "model_id": model, "run_id": run_id,
        "package_sha256": file_hash(final_packet), "blind_to_methods": True,
        "blind_to_other_reviews": not adjudicator, "files": files, "scoped_packets": reviewed_parts,
    }
    freeze_json(output, value)
    return value


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--package", required=True, type=Path)
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--reviewer", required=True)
    cli.add_argument("--model", required=True)
    cli.add_argument("--run-id", required=True)
    cli.add_argument("--part", nargs=2, metavar=("BLIND_JSONL", "REVIEW_JSONL"), action="append", required=True)
    cli.add_argument("--adjudicator", action="store_true")
    args = cli.parse_args()
    freeze_submission(args.package, args.output, reviewer=args.reviewer, model=args.model,
                      run_id=args.run_id, inputs=args.part, adjudicator=args.adjudicator)


if __name__ == "__main__":
    main()
