"""Use natural request durations to choose a fixed bank and validation prefix."""

from collections import defaultdict
from itertools import chain
import math
from statistics import median
import time

from ..io import freeze_json, read_json
from . import budget
from .cache import ResponseCache
from .projections import PROJECTION_VERSION


DOC = ("project/document/generic", "project/document/support")
QUERY = ("project/query/generic", "project/query/support", "compatibility", "rank", "generate")
PREMISE_VERIFICATION = "compatibility/verify-prerequisite"


def is_document_stage(phase):
    return phase.startswith("project/document/") or phase.removesuffix("/repair") == PREMISE_VERIFICATION


def phase_name(phase):
    if phase.startswith("project/"):
        label = "/".join(phase.split("/")[:3])
    elif phase.startswith(PREMISE_VERIFICATION + "/"):
        label = PREMISE_VERIFICATION
    elif phase.startswith("compatibility/"):
        label = "compatibility"
    elif "/rank" in phase:
        label = "rank"
    elif phase.endswith("/generate"):
        label = "generate"
    else:
        raise ValueError(f"Unrecognized request phase {phase}")
    return label + ("/repair" if phase.endswith("/repair") else "")


def _quantile(nums, p):
    return sorted(nums)[min(len(nums) - 1, math.ceil(len(nums) * p) - 1)]


def calibrations(root):
    captures = sorted((root / "cost/calibration").rglob("*.json"))
    if not captures:
        raise ValueError("Run natural calibration first")
    trials = [read_json(p) for p in captures]
    if any(t.get("projection_version") != PROJECTION_VERSION for t in trials):
        raise ValueError("Recalibrate with the current projection and prerequisite protocol in a fresh run")
    return trials


def measured_requests(root):
    """Recover live response timings even if the former CLI died after inference."""
    cache = ResponseCache(root / "inference")
    output = defaultdict(lambda: {"batches": {}, "new_keys": set(), "seen_units": {}, "namespaces": set()})
    attempts = root / "cost/requests/calibration"
    for p in sorted(attempts.rglob("allocation.json")):
        finished = p.with_name("finished.json")
        if not finished.exists():
            continue
        allocation = read_json(p)
        dest = output[phase_name(allocation["phase"])]
        dest["seen_units"].setdefault(p.parent.parent, allocation)
        for key in read_json(finished)["persisted_keys"]:
            if key in dest["new_keys"]:
                continue
            dest["new_keys"].add(key)
            row = cache.get(key)
            dest["namespaces"].add(row["request"]["cache_namespace"])
            work = dest["batches"].setdefault(row["batch_key"], {"seconds": row["batch_wall_s"],
                "size": row["batch_size"], "max_input_tokens": 0})
            work["max_input_tokens"] = max(work["max_input_tokens"], row["input_tokens"])
    aggregate = {}
    for name, phase in output.items():
        batches = list(phase["batches"].values())
        if not batches:
            continue
        rates = [b["seconds"] / b["size"] for b in batches]
        long = sorted(batches, key=lambda r: r["max_input_tokens"])[len(batches) * 3 // 4:]
        conservative = max(_quantile(rates, .90), _quantile([b["seconds"] / b["size"] for b in long], .75))
        aggregate[name] = {
            "timed_batches": len(batches), "new_requests": len(phase["new_keys"]),
            "logical_requests": sum(e["logical"] for e in phase["seen_units"].values()),
            "median_seconds_per_request": median(rates), "slow_seconds_per_request": conservative,
            "slow_batch_seconds": _quantile([b["seconds"] for b in batches], .95),
            "namespaces": sorted(phase["namespaces"]),
            "gpu_batch_seconds": sum(b["seconds"] for b in batches),
            "input_token_range": [min(b["max_input_tokens"] for b in batches), max(b["max_input_tokens"] for b in batches)],
        }
    return aggregate


def extension_needed(trials, measurements):
    n = max(row["queries"] for row in trials)
    if n == 64:
        return None
    online = [measurements.get(stage, {}) for stage in QUERY]
    if any(r.get("timed_batches", 0) < 6 for r in online):
        return 2 * n
    # A long natural tail needs another 16 or 32 dialogues before extrapolation.
    if any(r["slow_seconds_per_request"] > 2.75 * r["median_seconds_per_request"] for r in online):
        return 2 * n
    return None


def closeout_seconds(trials, queries):
    slow = max(row["scoring_wall_seconds"] / row["queries"] for row in trials)
    return math.ceil(2 * budget.MARGIN * slow * queries) + 600


def forecast(root, trials, measurements, clock, *, save=True):
    missing = set((*DOC, *QUERY)) - measurements.keys()
    if missing:
        raise ValueError(f"Cannot estimate untimed stages: {sorted(missing)}")
    # No credit for unknown archive hits. Expected planner credits only an
    # observed within-query structural deduplication rate, with a wider cold column.
    largest = max(trials, key=lambda row: row["queries"])
    staged = defaultdict(list)
    for trial in trials:
        for record in trial["requests"]:
            phase = phase_name(record["phase"])
            # Expanded calibration cohorts reuse the first cohort's frozen bank.
            if is_document_stage(phase) or trial is largest:
                staged[phase].append(record)

    def ratio(stage):
        rows = staged[stage]
        return min(1., 1.1 * sum(r["unique"] for r in rows) / sum(r["logical"] for r in rows)) if rows else 1.

    def followups(parent, phase, n):
        first = sum(r["logical"] for r in staged[parent])
        extra = sum(r["logical"] for r in staged[phase])
        if not first and is_document_stage(parent):
            # A restarted calibration may have only the durable request ledger.
            first = measurements.get(parent, {}).get("logical_requests", 0)
            extra = measurements.get(phase, {}).get("logical_requests", 0)
        # Allow one additional event when estimating sparse repairs or verifications.
        return math.ceil(n * min(1, (extra + 1) / first)) if first else math.ceil(n * .10)

    def per_second(stage):
        if stage in measurements:
            return measurements[stage]["slow_seconds_per_request"]
        if stage.endswith("/repair"):
            return 1.5 * per_second(stage.removesuffix("/repair"))
        if stage == PREMISE_VERIFICATION:
            return measurements["compatibility"]["slow_seconds_per_request"]
        raise ValueError(f"Missing calibration for {stage}")

    embeds = list(chain.from_iterable(r["embeddings"] for r in trials))
    embed_query = max((r["seconds"] / r["texts"] for r in embeds if r["query"]), default=.25)
    embed_docs = max((r["seconds"] / r["texts"] for r in embeds if not r["query"]), default=.12)
    index_boot = max(r["initialization_seconds"] + r["index_load_seconds"] for r in trials) + 60
    reserve = max(budget.RESERVE, closeout_seconds(trials, 256))
    cutoff = min(clock.nominal_epoch, clock.stop_epoch - reserve)
    remaining = max(0, cutoff - time.time())
    stages = {}
    for docs, queries in budget.TIERS:
        logical = {**dict.fromkeys(DOC, docs), **dict.fromkeys(QUERY[:2], queries),
                   "compatibility": 20 * queries, "rank": 6 * queries, "generate": 6 * queries}
        # The user's context never enters these requests. Verify each actionable
        # document once when materializing the support view of the case bank.
        logical[PREMISE_VERIFICATION] = followups("project/document/support", PREMISE_VERIFICATION, docs)
        for stage in (*DOC, *QUERY[:-1], PREMISE_VERIFICATION):
            logical[stage + "/repair"] = followups(stage, stage + "/repair", logical[stage])
        details = {}
        for stage, n in logical.items():
            planned = math.ceil(n * ratio(stage))
            details[stage] = {"cold_requests": n, "planned_requests": planned,
                              "cold_seconds": n * per_second(stage), "planned_seconds": planned * per_second(stage)}
        embedding = 2 * docs * embed_docs + 3 * queries * embed_query
        # Includes request serialization, journals, locks, checkpoint bookends,
        # bank open/build, and atomic block publication. GPU work appears only above.
        observed_gpu = sum(r["batch_seconds"] for r in largest["requests"])
        observed_embed = sum(r["seconds"] for r in largest["embeddings"])
        residual = max(0., largest["model_seconds"] - largest["index_load_seconds"]
                       - largest["initialization_seconds"] - observed_gpu - observed_embed)
        io = index_boot + 4 * math.ceil(docs / 64) + max(40., residual) * (queries / largest["queries"])
        cold = budget.MARGIN * (sum(v["cold_seconds"] for v in details.values()) + embedding + io)
        planned = budget.MARGIN * (sum(v["planned_seconds"] for v in details.values()) + embedding + io)
        stages[f"{docs}x{queries}"] = {"documents": docs, "queries": queries, "details": details,
            "embedding_seconds": embedding, "io_and_initialization_seconds": io, "cold_inference_seconds": cold,
            "planned_inference_seconds": planned, "cold_to_delivery_seconds": cold + reserve,
            "planned_to_delivery_seconds": planned + reserve, "fits_conservative_cold": cold <= remaining}
    selected = next((v for v in stages.values() if v["fits_conservative_cold"]), None)
    out = {"time_epoch": time.time(), "inference_cutoff_epoch": cutoff, "inference_seconds_available": remaining,
           "time_used_before_forecast_seconds": time.time() - (clock.stop_epoch - 36000),
           "reserve_seconds": reserve, "measured": measurements, "tiers": stages,
           "extension_queries": extension_needed(trials, measurements),
           "selected": [selected["documents"], selected["queries"]] if selected else None}
    if save:
        freeze_json(root / "cost/forecasts" / f"{time.time_ns()}.json", out)
    return out
