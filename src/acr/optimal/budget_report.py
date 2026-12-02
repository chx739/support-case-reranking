"""Close out only the complete prefix, reproduce metrics, and account for actual work."""

from collections import defaultdict
import math
from statistics import fmean
import time

from ..io import digest, file_hash, freeze_json, freeze_jsonl, freeze_text, read_json, read_jsonl
from . import budget, budget_cost, data, evaluation, retrieval
from .cache import ResponseCache
from .runner import CORE


METRICS = ("BLEU-2", "BLEU-4", "ROUGE-L", "BERT17", "Distinct-2", "Len")


def timed_score(output, refs, replies, traces, cases, device, *, split, cache=None):
    measurements = []
    scorer = evaluation.bert.score

    def timed_bert(*args, **kwargs):
        since = time.monotonic()
        scores, state = scorer(*args, **kwargs)
        measurements.append({k: v for k, v in state.items() if k != "_item_length_audits"}
                            | {"call_wall_seconds": time.monotonic() - since})
        return scores, state

    evaluation.bert.score = timed_bert
    start = time.monotonic()
    try:
        result = evaluation.score_run(output, refs, replies, traces, cases=cases, methods=CORE,
                                      split=split, device=device, cache=cache)
    finally:
        evaluation.bert.score = scorer
    elapsed = time.monotonic() - start
    return result, {"wall_seconds": elapsed, "bert": measurements, "usage": result["score_usage"],
                    "other_scoring_seconds": elapsed - sum(m["call_wall_seconds"] for m in measurements)}


def resource_account(root):
    by_stage = defaultdict(lambda: {"units": {}, "new": {}, "batches": {}, "attempts": 0})
    response_cache = ResponseCache(root / "inference")
    scopes = (("calibration", "calibration"), ("valid", "valid"))
    for code, folder in scopes:
        for path in sorted((root / "cost/requests" / folder).rglob("allocation.json")):
            allocation = read_json(path)
            stage = code + "/" + budget_cost.phase_name(allocation["phase"])
            work = by_stage[stage]
            work["attempts"] += 1
            unit = work["units"].setdefault(path.parent.parent, allocation)
            if unit["logical"] != allocation["logical"]:
                raise ValueError("An attempt changed its logical size")
            finished = path.with_name("finished.json")
            persisted = read_json(finished)["persisted_keys"] if finished.exists() else [
                key for key in allocation["missing"] if response_cache.get(key) is not None]
            for key in persisted:
                if key in work["new"]:
                    continue
                if key not in allocation["missing"]:
                    raise ValueError("Completed request did not belong to the allocation")
                record = response_cache.get(key)
                work["new"][key] = (record["input_tokens"], record["output_tokens"], record["peak_allocated_bytes"])
                work["batches"][record["batch_key"]] = record["batch_wall_s"]
    result = {}
    for stage, work in by_stage.items():
        units = list(work["units"].values())
        logical = sum(r["logical"] for r in units)
        imports = sum(len(r["imports"]) for r in units)
        local_hits = sum(len(r["local_hits"]) for r in units)
        misses = sum(len(r["missing"]) for r in units)
        result[stage] = {"logical": logical, "unique_request_positions": imports + local_hits + misses,
                         "deduplicated_logical": logical - imports - local_hits - misses, "historical_hits": imports,
                         "local_hits": local_hits, "missing_at_first_attempt": misses, "actual_added": len(work["new"]),
                         "attempts": work["attempts"], "gpu_batch_seconds": sum(work["batches"].values()),
                         "peak_allocated_bytes": max((v[2] for v in work["new"].values()), default=0),
                         "input_tokens": sum(v[0] for v in work["new"].values()),
                         "output_tokens": sum(v[1] for v in work["new"].values())}
    return result


def _artifact_receipt(root, paths):
    return {str(p.relative_to(root)): file_hash(p) for p in paths}


def audit_metrics(scored, cases):
    winners = [r for r in scored["tables"] if r["protocol"] == "valid/full"]
    if (len(winners) != 6 or {r["method"] for r in winners} != set(CORE)
            or any(r["N_queries"] != len(cases) or r["N_dialogues"] != len(cases) // 2
                   or not all(math.isfinite(r[m]) for m in METRICS) for r in winners)):
        raise ValueError("The natural metric table does not cover the complete shared grid")
    intervals = [r for r in scored["intervals"] if r["scope"] == "valid/full"
                 and r["metric"] == "BERT17" and tuple(r["comparison"].split("-")) in evaluation.PRIMARY]
    if len(intervals) != 2 or any(r["confidence"] != .95 or r["bootstrap_draws"] != 10000
                                 or r["bootstrap_seed"] != 20261117 for r in intervals):
        raise ValueError("Missing predeclared 95% primary comparisons")
    return winners, intervals


def score_recomputed(root, score_dir, refs, replies, traces, cases, device, deadline):
    receipt_path = root / "score-recomputed.json"
    prefix_sha = file_hash(root / "scoring-prefix.json")
    manifest_path = score_dir / "score-manifest.json"
    if receipt_path.exists():
        receipt = read_json(receipt_path)
        if (receipt["prefix_sha256"] != prefix_sha or receipt["manifest_sha256"] != file_hash(manifest_path)
                or receipt["replay"]["usage"]["new_pairs"]):
            raise ValueError("Restored score receipt differs from its frozen prefix or manifest")
    else:
        first_path = root / "score-first.json"
        trials = budget_cost.calibrations(root)
        bound = budget_cost.closeout_seconds(trials, len(cases))
        if first_path.exists():
            first_receipt = read_json(first_path)
            if first_receipt["prefix_sha256"] != prefix_sha or first_receipt["manifest_sha256"] != file_hash(manifest_path):
                raise ValueError("First scoring receipt differs from its frozen prefix")
            first = first_receipt["timing"]
            deadline.require("cached score recomputation", max(180, bound - first["wall_seconds"]), False)
            scored, replay = timed_score(score_dir, refs, replies, traces, cases, device, split="valid")
        else:
            deadline.require("scoring and verified recomputation", bound, False)
            initial, first = timed_score(score_dir, refs, replies, traces, cases, device, split="valid")
            freeze_json(first_path, {"prefix_sha256": prefix_sha, "manifest_sha256": file_hash(manifest_path), "timing": first})
            scored, replay = timed_score(score_dir, refs, replies, traces, cases, device, split="valid")
            if initial["manifest"] != scored["manifest"]:
                raise ValueError("Score recomputation changed a frozen result")
        if replay["usage"]["new_pairs"]:
            raise ValueError("Score recomputation introduced new model work")
        rows, intervals = audit_metrics(scored, cases)
        receipt = {"prefix_sha256": prefix_sha, "manifest_sha256": file_hash(manifest_path),
                   "first": first, "replay": replay, "rows": rows, "intervals": intervals}
        freeze_json(receipt_path, receipt)
    score_manifest = read_json(manifest_path)
    if any(file_hash(score_dir / artifact) != sha for artifact, sha in score_manifest["artifacts"].items()):
        raise ValueError("A scored reporting artifact checksum changed")
    return receipt["rows"], receipt["intervals"], receipt["first"], receipt["replay"]


def engineering_report(root, reason, forecast=None, *, queries=0, library=None):
    deadline = read_json(root / "deadline.json")
    report = root / "report.md"
    elapsed = time.time() - deadline["t0_epoch"]
    _write_report(report, [
        "# 社会支持最优匹配案例检索 · 十小时预实验",
        "",
        f"本次交付工程结果。{reason}。"
        f"已完成 {queries // 16} 个六组验证区块，{queries} 轮、{queries * 6} 条完整逻辑回复。未形成方法比较。",
        f"冻结库规模 {library}。完成的区块留在 blocks/，未评分样本与局部区块未进入指标表。" if library else
        "本轮未进入冻结验证推理阶段。",
        f"从持久化开始时间起已用 {elapsed / 60:.1f} 分钟。",
        "",
        "校准与成本见 [cost](cost/)，执行状态见 [operator-status.log](operator-status.log)。"
        if forecast else "执行状态见 [operator-status.log](operator-status.log)。",
    ])
    return report


def _write_report(path, lines):
    freeze_text(path, "\n".join(lines) + "\n")
    print(f"Report {path}", flush=True)


def closeout(args, reason):
    from .budget_run import FORMAL, block_inputs, clock, promote_completed, selection

    root = args.run
    if (root / "report.md").exists():
        return
    start = time.monotonic()
    plan, frozen, bank = selection(root)
    deadline = clock(root, plan["forecast"]["reserve_seconds"])
    allowed = {r["id"]: r["source_dialogue_id"] for r in bank}
    if not (root / "scoring-prefix.json").exists():
        promote_completed(root, frozen, allowed)
    traces, replies = block_inputs(root, frozen, allowed, ResponseCache(root / "inference"))
    n = len(traces)
    if not n:
        return engineering_report(root, reason or "没有完成整个验证区块", plan["forecast"])
    cases = frozen[:n]
    if n % budget.BLOCK or len(replies) != len(CORE) * n:
        raise ValueError("Only complete dialogue blocks can enter the table")
    prefix = root / "scoring-prefix.json"
    frozen_prefix = {"ids": [r["id"] for r in cases], "blocks": [file_hash(root / "blocks" / f"{i:03d}" /
                     "complete.json") for i in range(n // budget.BLOCK)]}
    if prefix.exists():
        saved_prefix = read_json(prefix)
        if saved_prefix["prefix"] != frozen_prefix:
            raise ValueError("Complete validation prefix changed after scoring began")
        reason = saved_prefix["reason"]
    else:
        freeze_json(prefix, {"prefix": frozen_prefix, "reason": reason})
    retrieval.verify_bank_files(traces[0]["frozen_indexes"])
    if any(t["frozen_indexes"] != traces[0]["frozen_indexes"] for t in traces):
        raise ValueError("Mixed document banks in the paired grid")
    refs_by_id = {r["query_id"]: r for r in data.load_references(FORMAL, "valid")}
    refs = [refs_by_id[r["id"]] for r in cases]
    freeze_jsonl(root / "scoring-input/references.jsonl", refs)
    freeze_jsonl(root / "runs/valid/traces.jsonl", traces)
    freeze_jsonl(root / "runs/valid/replies.jsonl", replies)
    score_dir = root / "runs/valid/scores"
    try:
        rows, intervals, first, replay = score_recomputed(root, score_dir, refs, replies, traces, cases, args.device, deadline)
    except budget.BudgetStop as exc:
        return engineering_report(root, str(exc), plan["forecast"], queries=n, library=len(bank))
    health = read_json(score_dir / "natural-summary.json")
    scored_constraints = read_json(score_dir / "subsets.json")["explicit_constraint"]["query_ids"]
    known_resources = {r["id"] for r in read_jsonl(root / "design/explicit-constraint-ids.jsonl")}
    if set(scored_constraints) != known_resources.intersection(r["id"] for r in cases):
        raise ValueError("Resource subset changed between selection and scoring")
    comparisons = {}
    for name in ("generic", "support"):
        overlaps = []
        for trace in traces:
            a_ids, other = set(trace["routes"]["semantic"]), set(trace["routes"][name])
            if other:
                overlaps.append(len(a_ids & other) / len(a_ids | other))
        comparisons[name] = {"queries": len(overlaps), "mean_top20_jaccard": fmean(overlaps) if overlaps else None}
    rank_fallback = {m: sum(bool(r["rank_fallback"]) for r in replies if r["method"] == m) for m in CORE}
    resource = resource_account(root)
    deadline_record = read_json(root / "deadline.json")
    elapsed = time.time() - deadline_record["t0_epoch"]
    deadline.require("report publication", 10, False)
    resource_path = root / "time-resources.json"
    score_sha = file_hash(score_dir / "score-manifest.json")
    if resource_path.exists():
        saved = read_json(resource_path)
        if saved["score_manifest_sha256"] != score_sha or saved["stages"] != resource:
            raise ValueError("The existing time and score receipts do not identify this run")
        elapsed, first = saved["wall_seconds_to_closeout"], saved["scoring"]
    else:
        freeze_json(resource_path, {
            "wall_seconds_to_closeout": elapsed, "closeout_wall_seconds": time.monotonic() - start,
            "scoring": first, "scoring_recompute": replay, "stages": resource,
            "total_generator_gpu_batch_seconds": sum(r["gpu_batch_seconds"] for r in resource.values()),
            "run_start_epoch": deadline_record["t0_epoch"], "split": "valid", "score_manifest_sha256": score_sha,
        })
    completion_path = root / "completion.json"
    if completion_path.exists():
        reason = read_json(completion_path)["stop_reason"]
    completion = {
        "planned": plan["target"], "actual_library": len(bank), "completed_dialogues": n // 2,
        "completed_queries": n, "logical_replies": len(replies), "budget_truncated": n < len(frozen),
        "remaining_queries": [r["id"] for r in frozen[n:]], "stop_reason": reason,
        "query_ids_sha256": digest([c["id"] for c in cases]), "generic_and_support_top20": comparisons,
        "named_constraints": len(scored_constraints),
        "ranking_fallback": rank_fallback, "paired_scores": intervals, "score_recompute_new_pairs": replay["usage"]["new_pairs"],
        "blocks": [{"index": i, "queries": [r["id"] for r in cases[i*16:i*16+16]],
                    "sha256": file_hash(root / "blocks" / f"{i:03d}" / "complete.json")} for i in range(n // 16)],
        "partial_directories": sorted(p.name for p in (root / "partial").glob("[0-9][0-9][0-9]")),
        "artifacts": _artifact_receipt(root, [root / "design/selection.json", root / "bank/document-bank.json",
            root / "scoring-input/references.jsonl", root / "runs/valid/traces.jsonl", root / "runs/valid/replies.jsonl",
            score_dir / "score-manifest.json", root / "score-recomputed.json", root / "time-resources.json"]),
    }
    freeze_json(completion_path, completion)
    lines = report_lines(plan, completion, rows, intervals, health, first, elapsed)
    _write_report(root / "report.md", lines)


def report_lines(plan, status, rows, intervals, health, first, elapsed):
    queries = status["completed_queries"]
    lib = status["actual_library"]
    scope = "完整案例库 valid 配对预实验" if lib == 10150 else "受限案例库 valid 配对预实验"
    lines = ["# 社会支持最优匹配案例检索 · 十小时预实验", "",
             f"{scope}。计划 {plan['target'][0]:,} 个案例 × {plan['target'][1]:,} 轮。"
             f"实际库 {lib:,} 个案例，{status['completed_dialogues']} 段对话，{queries} 轮，"
             f"完整逻辑回复 6 × {queries} = {status['logical_replies']:,}。"
             f"预算截断{'是' if status['budget_truncated'] else '否'}。截至收尾墙钟 {elapsed/3600:.2f} 小时。",
             "", "## 生成指标", "",
             "| 方法 | BLEU-2 | BLEU-4 | ROUGE-L | BERTScore-F1 L17 | Distinct-2 | Len |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    lines.extend("| " + row["method_name"] + " | " + " | ".join(f"{row[m]:.4f}" for m in METRICS) + " |" for row in rows)
    lines += ["", "## 两项预设 BERT17 比较", "",
              "| 比较 | 差值 | 95% 区间 |", "|---|---:|---:|"]
    for row in intervals:
        name = " 减 ".join(evaluation.METHOD_NAMES[m] for m in row["comparison"].split("-"))
        lines.append(f"| {name} | {row['difference']:+.5f} | [{row['ci_low']:+.5f}, {row['ci_high']:+.5f}] |")
    lines += ["", "按来源对话聚类做 10,000 次配对 bootstrap，种子 20261117。"
              "BERT17 使用 RoBERTa-large FP32 和 slow tokenizer，关闭 IDF 与基线缩放。"
              "除 Len 外均乘 100。BLEU 按语料重算。", ""]
    if queries < 64:
        lines += ["完整验证不足 64 轮，以上仅用于工程复核，不判断方法胜负。", ""]
    else:
        for row in intervals:
            left, right = [evaluation.METHOD_NAMES[m] for m in row["comparison"].split("-")]
            direction = "跨零，方向存在不确定性" if row["ci_low"] <= 0 <= row["ci_high"] else (
                "在本次抽样范围内完全高于零" if row["ci_low"] > 0 else "在本次抽样范围内完全低于零")
            lines.append(f"- {left} 相对 {right} 的区间{direction}。")
    named = status["named_constraints"]
    constraint_note = "当前规则下不可估计不可行建议自然发生率。" if not named else "子集详情见评分目录。"
    lines += ["", "## 检索轨迹", "",
              f"共用查询开关打开 {health['query_rates']['gate_open']['numerator']}/{queries} 轮。"
              f"自然明确资源限制子集 {named}/{queries}。{constraint_note}全量生成分母保留。", ""]
    for view, other in status["generic_and_support_top20"].items():
        overlap = other["mean_top20_jaccard"]
        lines.append(f"- {view} 与原文 Top20 的平均 Jaccard 为 "
                     + (f"{overlap:.3f}（{other['queries']} 轮）" if overlap is not None else "不可估计") + "。")
    lines += ["", "| 方法 | 原 BGE Top20 外进入展示8 | 原 BGE Top20 外进入最终3 | 检索回退 | 重排回退 | 有序前三变化 | 请求变化 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for m in CORE:
        h = health["per_method"][m]
        counts = [h[k]["numerator"] for k in ("new_in_top8", "new_in_top3", "fallback")]
        counts += [status["ranking_fallback"][m], h["changed_members"]["numerator"] + h["only_reordered"]["numerator"],
                   h["changed_request"]["numerator"]]
        lines.append(f"| {evaluation.METHOD_NAMES[m]} | " + " | ".join(f"{v}/{queries}" for v in counts) + " |")
    lines += ["", "前三和请求的比较以原文组为基准，拒绝核对组比较支持双路，前提核对组比较仅拒绝。"
              "两项 BERT17 差值分别对应表示增量与同池核对增量。结论限于本次抽中对话的早、晚目标与当前案例库，"
              "真实用户获益和独立测试集效果仍需额外证据。", "",
              f"首次评分计 {first['usage']['distinct_text_pairs']:,} 个唯一文本对，新增 {first['usage']['new_pairs']:,} 对。"
              "评分复算的新增文本对为 0。逐阶段时间、缓存命中、token 和显存见 [time-resources.json](time-resources.json)。",
              "", "[选档与冻结清单](design/selection.json) · [区块与复算账](completion.json) · "
              "[生成指标](runs/valid/scores/generation-metrics.csv) · [配对区间](runs/valid/scores/paired-intervals.csv) · "
              "[逐轮轨迹](runs/valid/traces.jsonl) · [回复](runs/valid/replies.jsonl)"]
    return lines
