"""Shared, blinded downstream pipeline and exact-request inference transport."""

from functools import partial
from pathlib import Path
import time

import numpy as np

from ..io import digest, freeze_json, read_json
from ..pipeline import generation_request
from ..retrieval import display_example
from ..runtime import local_tokenizer, model_fingerprint, render_turns
from ..support_fit.data import presentation
from ..support_fit.dual_runner import NAMESPACE
from ..support_fit.profile_prompts import profile_rank_prompt
from ..support_fit.profile_runner import RANK, identity
from ..support_fit.ranking_v2 import rank_batch
from .cache import ResponseCache, ResponseEngine, archive_sources


CORE = ("semantic", "support", "generic_hybrid", "support_hybrid", "refusal", "prerequisite")
SEED = 20261117  # Original A-H assignment; shared by every arm.
REPO = Path(__file__).resolve().parents[3]
EXPERIMENTS = REPO / "experiments"
PROFILE = EXPERIMENTS / "support-profile-rerank-v1"
STANDARD = EXPERIMENTS / "support-fit-standard-eval-v1"


def options():
    archive = STANDARD / "protocol.json"
    if archive.is_file():
        return read_json(archive)["inference"]
    return read_json(Path(__file__).with_name("inference-config.json"))


class Transport:
    """Validate requests on import, share cache across arms and record unique GPU work."""

    def __init__(self, run, scope, models, device):
        config = options()
        self.run = Path(run)
        self.scope = scope
        self.engine = ResponseEngine(self.run / "inference", models, config, device, warmup=False)
        self.cache = ResponseCache(self.engine.root)
        self.tokenizer = local_tokenizer(models / config["generator"])
        self.checkpoint = model_fingerprint(models / config["generator"])
        expected = read_json(STANDARD / "model-manifest.json")
        if self.checkpoint["sha256"] != expected["generator"]["sha256"]:
            raise ValueError("Qwen differs from the frozen comparison checkpoint")
        if model_fingerprint(models / config["retriever"])["sha256"] != expected["retriever"]["sha256"]:
            raise ValueError("BGE differs from the frozen comparison checkpoint")
        self.engine._hardware()
        pinned = read_json(STANDARD / "environment-manifest.json")["packages"]
        if any(pinned.get(k) != v for k, v in self.engine.runtime.items()):
            raise ValueError("Inference environment differs from the historical protocol")
        self.cost = []
        # The CLI holds the exclusive run writer before constructing this object.
        for marker in sorted((self.run / "cost/pending").glob("*.json")):
            self._settle(marker)

    def _settle(self, marker):
        journal = read_json(marker)
        attempt = self.run / journal["attempt"]
        if "allocation" in journal:
            freeze_json(attempt / "allocation.json", journal["allocation"])
        destination = attempt / "finished.json"
        if not destination.exists():
            allocation = read_json(attempt / "allocation.json")
            records = {}
            for key in allocation["missing"]:
                if hasattr(self, "cache"):
                    record = self.cache.get(key)
                    if record is not None:
                        records[key] = record
                    continue
                path = self.run / "inference/cache" / key[:2] / (key + ".json")
                if path.exists():
                    row = read_json(path)
                    if row["cache_key"] != key or digest(row["request"]) != key:
                        raise ValueError("Corrupt newly persisted inference record")
                    records[key] = row
            batches = {r["batch_key"]: r["batch_wall_s"] for r in records.values()}
            freeze_json(destination, {"persisted_keys": sorted(records),
                        "batch_seconds": sum(batches.values()), "input_tokens": sum(
                            r["input_tokens"] for r in records.values()), "output_tokens": sum(
                            r["output_tokens"] for r in records.values())})
        marker.unlink()

    def infer(self, phase, inputs, *, max_tokens, cache_namespace):
        if not inputs:
            return {}
        start = time.monotonic()
        requests, keys, lengths = {}, {}, {}
        for label, messages in inputs.items():
            key, request, lengths_for_request = identity(self.engine, messages, self.tokenizer, self.checkpoint,
                                                        max_tokens, cache_namespace)
            requests[key] = request
            keys[label] = key
            lengths[key] = lengths_for_request
        imported, missing = set(), set()
        for key, request in requests.items():
            if self.cache.get(key, request, lengths[key]) is not None:
                continue
            if cache_namespace in (NAMESPACE, RANK, RANK + "/repair"):
                if self.cache.import_archive(archive_sources(EXPERIMENTS, key), key, request, lengths[key]):
                    imported.add(key)
            if key not in imported:
                missing.add(key)
        # Scope and request digest make retries deterministic even with shared caches.
        phase_key = f"{self.scope}/{phase}/{digest(list(keys.items()))}"
        attempt = self.run / "cost/requests" / phase_key / str(time.time_ns())
        allocation = {"phase": phase, "logical": len(inputs), "missing": sorted(missing),
                      "imports": sorted(imported), "local_hits": sorted(set(requests) - missing - imported)}
        marker = self.run / "cost/pending" / (digest(str(attempt)) + ".json")
        # This is the first durable cost record. One atomic publication makes
        # even a stop before writing the allocation discoverable on restart.
        freeze_json(marker, {"attempt": str(attempt.relative_to(self.run)), "allocation": allocation})
        freeze_json(attempt / "allocation.json", allocation)
        try:
            output = self.engine.infer(phase_key, inputs, max_tokens=max_tokens, cache_namespace=cache_namespace)
        finally:
            self._settle(marker)
        if set(output) != set(inputs):
            raise ValueError(f"Incomplete inference phase: {phase}")
        unique = {}
        for label, row in output.items():
            key = keys[label]
            if key not in unique and row != self.cache.get(key, requests[key], lengths[key]):
                raise ValueError("Inference record differs from the requested input")
            unique[key] = row
        executed = [unique[key] for key in missing]
        batches = {row["batch_key"]: row["batch_wall_s"] for row in executed}
        self.cost.append({
            "phase": phase, "logical": len(inputs), "unique": len(unique), "imported": len(imported),
            "executed": len(missing), "local_hits": len(unique) - len(imported) - len(missing),
            "input_tokens": sum(row["input_tokens"] for row in executed),
            "output_tokens": sum(row["output_tokens"] for row in executed),
            "batch_seconds": sum(batches.values()), "wall_seconds": time.monotonic() - start,
            "peak_allocated_bytes": max((row["peak_allocated_bytes"] for row in executed), default=0),
        })
        return output


def raw_rankings(cases, examples, vectors, embedder):
    """Score each query against all permitted train rows, blocking sources before the cutoff."""
    if len(examples) != len(vectors) or [x["id"] for x in examples] != sorted({x["id"] for x in examples}):
        raise ValueError("Raw vectors require one row per distinct case, sorted by case ID")
    by_query = {}
    queries, _ = embedder.encode([render_turns(x["turns"], ids=False) for x in cases], query=True)
    for case, vector in zip(cases, queries, strict=True):
        scores = vectors @ vector
        blocked = {case["source_dialogue_id"], *case["excluded_candidate_source_ids"]}
        order = np.argsort(-scores, kind="stable")
        selected = []
        for index in order:
            row = examples[int(index)]
            if row["source_dialogue_id"] not in blocked:
                selected.append({"id": row["id"], "source_dialogue_id": row["source_dialogue_id"],
                                 "bge_score": float(scores[index])})
                if len(selected) == 20:
                    break
        if len(selected) != 20:
            raise ValueError("Fewer than twenty eligible train cases")
        by_query[case["id"]] = {"top20": selected}
    return by_query


def generate_chunk(cases, traces, examples, transport, tokenizer, config, methods, phase):
    """Rank blinded sets of eight and generate using exactly the ordered three restored IDs."""
    prompts, slots, pools, displays = {}, {}, {}, {}
    if len(cases) != len(traces):
        raise ValueError("Missing traces")
    for case, trace in zip(cases, traces, strict=True):
        if trace["id"] != case["id"] or trace["source_dialogue_id"] != case["source_dialogue_id"]:
            raise ValueError("Query and retrieval trace do not agree")
        blocked = {case["source_dialogue_id"], *case["excluded_candidate_source_ids"]}
        baseline = trace["top20_by_method"]["semantic"][:8]
        # Reproduce the archived baseline display. Apply that same permutation of
        # rank POSITIONS to every arm, so changing an arm's order changes its prompt.
        if case.get("source") == "controlled":
            # Every counterfactual sibling shares one slot-to-position map, even
            # if the user's change legitimately changes the semantic retrieval order.
            blinded = presentation(SEED, case["source_dialogue_id"], [{"id": str(i)} for i in range(8)])
            positions = {r["slot"]: int(r["candidate_id"]) for r in blinded}
        else:
            blinded = presentation(SEED, case["id"], [{"id": i} for i in baseline])
            positions = {r["slot"]: baseline.index(r["candidate_id"]) for r in blinded}
        for method in methods:
            ids = trace["top20_by_method"][method]
            if len(ids) != 20 or len(set(ids)) != 20 or any(examples[i]["source_dialogue_id"] in blocked for i in ids):
                raise ValueError("Ineligible, missing, or repeated retrieved case")
            label = f"{method}/{case['id']}"
            cards = []
            for identifier in ids[:8]:
                if identifier not in displays:
                    text, tokens, clipped = display_example(examples[identifier], tokenizer,
                                                            (config["example_tokens"] - 48) // 3)
                    displays[identifier] = {"id": identifier, "display": text, "display_tokens": tokens,
                                            "display_truncated": clipped}
                cards.append(displays[identifier])
            slots[label] = {slot: cards[index]["id"] for slot, index in positions.items()}
            payload = [{"id": slot, "display": displays[i]["display"]} for slot, i in slots[label].items()]
            prompts[label] = partial(profile_rank_prompt, case["turns"], payload)
            pools[label] = ids[:8]
    rankings = rank_batch(transport, phase + "/rank", RANK, prompts, config["rank_tokens"])
    outputs, requests = {}, {}
    for case in cases:
        for method in methods:
            label = f"{method}/{case['id']}"
            rank = rankings[label]
            ordered = pools[label] if rank["fallback"] else [slots[label][s] for s in rank["final"]["ranking"]]
            chosen = [displays[i] for i in ordered[:3]]
            messages, meta = generation_request(case, chosen, "B", tokenizer, config)
            requests[label] = messages
            outputs[label] = {
                "id": case["id"], "source_dialogue_id": case["source_dialogue_id"], "method": method,
                "history_sha256": digest(case["turns"]), "top8": pools[label], "slots": slots[label],
                "ranking": ordered, "top3": ordered[:3], "rank_fallback": rank["fallback"],
                "rank_request": rank["first_request"], "rank_repair": rank["repair_request"],
                "rank_status": rank["parse_status"],
                "messages_sha256": digest(messages),
                "display_sha256": digest([c["display"] for c in chosen]),
                "display_truncated": [c["display_truncated"] for c in chosen], **meta,
            }
    generated = transport.infer(phase + "/generate", requests, max_tokens=config["reply_tokens"],
                                cache_namespace=NAMESPACE)
    for label, output in outputs.items():
        row = generated[label]
        if row["status"] != "ok" or not row["raw"].strip():
            raise ValueError(f"Empty generated reply: {label}")
        output.update(request_key=row["cache_key"], reply=row["raw"], reply_tokens=row["output_tokens"],
                      truncated=row["truncated"])
    return list(outputs.values())
