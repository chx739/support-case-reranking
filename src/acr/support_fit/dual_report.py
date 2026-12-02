"""Build the two-protocol report from completed, independently verified artifacts."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path

from ..io import read_json, read_jsonl
from .dual_valid import ROOT, verify, write_summary

NAMES = {
    "N0": "无检索", "B": "BGE 直接选例", "D": "通用 LLM 直接重排",
    "P": "心理学原则直接重排", "G": "通用分步重排", "M": "心理学分步重排",
}
METRICS = ("BLEU-2", "BLEU-4", "ROUGE-L", "BERT17", "Distinct-1", "Distinct-2", "Len")


def csv_rows(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def main_table(directory, *, historical=False):
    old = defaultdict(list)
    if historical:
        for row in read_jsonl(directory / "per_item_metrics.jsonl"):
            old[row["method"]].append(row["BERT24"])
    columns = ["方法", *METRICS]
    if historical:
        columns.append("历史 BERT24")
    text = "| " + " | ".join(columns) + " |\n| --- |" + " ---: |" * (len(columns) - 1) + "\n"
    for row in csv_rows(directory / "generation_metrics.csv"):
        values = [float(row[field]) for field in METRICS]
        if historical:
            values.append(sum(old[row["method"]]) / len(old[row["method"]]))
        text += "| " + NAMES[row["method"]] + " | " + " | ".join(f"{value:.6f}" for value in values) + " |\n"
    return text


def interval_table(directory):
    text = "| 对比（前者减后者） | 指标 | 差值 | 95% 下界 | 95% 上界 |\n| --- | --- | ---: | ---: | ---: |\n"
    for row in csv_rows(directory / "paired_differences.csv"):
        first, second = row["comparison"].split("-")
        values = [float(row[field]) for field in ("difference", "ci95_low", "ci95_high")]
        text += f"| {NAMES[first]} − {NAMES[second]} | {row['metric']} | "
        text += " | ".join(f"{value:.6f}" for value in values) + " |\n"
    return text


def report(root):
    validation = verify(root)
    if read_json(root / "verification/acceptance.json") != validation:
        raise ValueError("Save current complete acceptance evidence before regenerating the report.")
    block = root / "block2156/metrics"
    utterance = root / "utterance2621/metrics"
    block_manifest = read_json(block / "metric-manifest.json")
    utterance_manifest = read_json(utterance / "metric-manifest.json")
    data = read_json(root / "utterance2621/data-manifest.json")
    cost = read_json(root / "utterance2621/generation-cost.json")
    control = block_manifest["provenance"]["BERTScore"]["verification"]["control_correct_and_shifted"]
    score_state = utterance_manifest["provenance"]["BERTScore"]
    initial = read_json(root / "verification/initial-state.json")
    methods = cost["methods"]
    text = f"""本轮使用作者扩展版 ESConv 的 1,300 对话发布版，沿用 910/195/195 划分中的 195 个 valid 源对话。原冻结提交为 `{initial['expected_baseline']}`。两套协议共用这些来源，分别定义目标、历史窗口和参考。实施要求、原始状态和指纹见 [protocol.json](protocol.json)、[source-manifest.json](source-manifest.json)、[environment-manifest.json](environment-manifest.json) 与 [verification](verification)。复跑命令见 [README](README.md)。

完整支持回复块任务有 2,156 轮，每组 2,156 条，六组共 12,936 条。它复用原六组已生成回复和原 3,072 个 Qwen token 历史预算，参考保持紧随用户轮的完整支持者消息块、原顺序与换行。参考含 1/2/3/4 条消息的轮数为 1,738/379/36/3。各组预测保持原标准实验的版本身份。

本表 BERT17 从指定审计 CSV 导入。按方法、查询、来源对话、预测和参考两个文本哈希逐条核验 12,936 项，原文件字节 SHA-256 也与约定值一致。此路径新增回复生成和第 17 层全量评分调用均为 0。历史 BERT24 由原逐例文件按相同键和文本哈希核对。审计中 64 例正确参考及循环错配参考的第 17 层均值为 {control[0]:.6f} / {control[1]:.6f}，本次保留这份已算结果的来源签名。

两张主表使用相同的小写 NLTK 英文分词、COCO/NLGEval corpus BLEU-2/4、无词干 β=1.2 的 ROUGE-L，以及逐回复全部合法窗口的 Distinct-1/2。BLEU、ROUGE、BERT 和 Distinct 均乘以 100，Len 单位是同一分词下每条回复的 token 数。BERTScore 为 FP32 RoBERTa-large slow tokenizer，基础配置 24 层，实际评分 encoder 17 层，无 IDF、基线缩放及多层聚合。

"""
    text += main_table(block, historical=True)
    text += """
完整支持回复块的配对差以原五组对比为准，每项区间各自计算，未作多重比较校正。每次重采样抽取 195 个来源簇，保留来源下的全部轮次及抽中次数。BLEU 在抽样语料上重新求 corpus 分数，其他两项求按轮加权平均。重采样 10,000 次，种子为 20261117，区间为百分位 95%。

"""
    text += interval_table(block)
    text += """
完整支持回复块的逐例指标、主表、配对区间和指纹见 [block2156/metrics](block2156/metrics)。第 17 层与历史第 24 层的差异描述这批相同文本在换层后的得分变化。外部论文的精确预测、参考和运行配置仍需独立绑定，本轮结果未完成 CARE、AG-CTR² 或 ACL 2021 原始 1,053 对话协议的复现。

作者扩展版目标、参考及历史窗口兼容的本项目 Qwen 双基线任务有 2,621 个单条支持者发言目标。每个非首位 sys 消息独立成目标，紧跟用户的有 2,156 个，紧跟支持者的有 465 个，其中 5 个此前完全没有用户消息。两组各有 2,621 条成功非空预测，共 5,242 个唯一方法与目标键。

历史按作者空白规整与 BlenderbotSmall 编码，逐消息添加 EOS 后连接，移除最后一个分隔符并取最后 160 个作者 token。1,769 条历史被截断，可读输入保留原说话者及左侧消息片段。两组的当前对话和 BGE 查询使用同一可见文本。参考使用完整目标 token 的 Transformers 4.9.2 兼容解码，明确设置 cleanup=True、skip_special_tokens=False。超过训练 40-token 上限的 277 条参考完整保留。

原始作者函数与历史 tokenizer 函数体对全部 2,621 个目标的 ID、历史后缀、可见片段及解码参考逐条对照通过。查询与参考分开落盘，检索和生成入口仅读取已观测历史。Qwen 权重、模板、中性提示、BF16、greedy/SDPA/左填充和 256-token 输出上限沿用项目冻结设置。BGE 重用 10,150 条 train-only 案例及索引，top-20 检索、top-8 展示和前三示例的处理沿用原实现。作者原模型及采样解码仍需另行复现。

"""
    text += main_table(utterance)
    text += """
本协议仅比较 BGE 减无检索，同样按 195 个来源簇配对重采样 10,000 次。逐例指标、两组主表、区间与评分 manifest 见 [utterance2621/metrics](utterance2621/metrics)。

"""
    text += interval_table(utterance)
    text += f"""
两套表的目标粒度、当前可见历史和参考表面文本同时变化。表间差异无法单独归因于 token 窗口、参考长度或方法本身。Distinct 与 Len 描述输出形态，参考匹配指标也无法直接判断用户得到的支持是否更好。

生成计划有 5,242 个方法级输出、{cost['unique_requests']:,} 个不同完整请求。{cost['old_cache_unique_requests']} 个不同请求精确命中旧缓存，对应 {sum(row['logical_old_cache_eligible'] for row in methods.values())} 个可复用逻辑项。重复逻辑项共享这些请求的输出。实际新增生成请求为 {cost['actual_new_generation_requests']:,}，计入 smoke，按完整请求去重。模型 warmup 生成调用为 0。第二次恢复从已有缓存返回全部结果，新增生成请求为 0，相关逐次执行记录位于 [utterance2621/runtime/attempts](utterance2621/runtime/attempts)。

| 方法 | 成功输出 | 旧缓存独立请求 | 本轮独立新请求 | 共享逻辑项 | 达输出上限 |
| --- | ---: | ---: | ---: | ---: | ---: |
"""
    for method in ("N0", "B"):
        row = methods[method]
        text += f"| {NAMES[method]} | {row['logical_targets']} | {row['old_cache_unique']} | {row['new_unique']} | {row['logical_shared']} | {row['logical_output_truncated']} |\n"
    text += f"""
上述来源类别按首次拥有者计数，共同构成全部逻辑输出。具备旧缓存身份的重复项已计入共享列。生成缓存核对完整消息、有序展示、chat token 哈希、checkpoint、模板、命名空间、解码与实际环境。模型生成批次总耗时为 {cost['generation_batch_seconds']:.3f} 秒，按实际批次成员均分归属，各阶段加载、I/O 和总墙钟另存。

新协议评分共有 {score_state['requested_items']:,} 项，第 17 层精确旧分数可复用逻辑项为 {score_state['block_score_eligible_items']}，对应 {score_state['block_score_eligible_pairs']} 个已核验的不同文本对，实际新增评分文本对为 {score_state['unique_new_pairs']:,}。评分键同时包含模型与 scorer 签名、预测文本、评测参考文本。第二次评分恢复新增模型评分调用为 0。输入长度、512-token 截断标记和计数均保存到逐例结果与评分 manifest。评分首次启动时沙箱无法访问 CUDA，已在实际计分前退出；随后使用可见 GPU 完成评分，保留此前精确导入的缓存，并单独记录尝试及来源。

全量评分覆盖分别为 {validation['independently_verified_method_items']['block2156']:,} 和 {validation['independently_verified_method_items']['utterance2621']:,} 项，无重复、漏配、非有限分数或静默跳过。独立验收从逐例结果重建均值，从预测与参考重建 COCO corpus BLEU、完整窗口 Distinct 和 token 长度。原始输入树与 AUDIT 共 {validation['preservation']['total_files']:,} 个文件的完整指纹仍一致。原第 24 层默认入口及既有测试保持原行为。

已通过的测试命令和输出见 [verification/regression-tests.txt](verification/regression-tests.txt)。作者 oracle 对照、独立目标重数、train-only 候选连接、smoke、完整请求缓存、评分导入及恢复证据保存在 [verification](verification)。最终验收见 [verification/acceptance.json](verification/acceptance.json)。可复跑命令支持数据冻结、分数导入、smoke、全量双基线、评分、汇总及只读核验。

"""
    if data["coverage"]["targets"] != 2621:
        raise ValueError("Actual coverage differs from the author-compatible valid protocol.")
    write_summary(root / "report.md", text)
    return text


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, default=ROOT)
    args = cli.parse_args()
    report(args.run)
    print(args.run / "report.md")


if __name__ == "__main__":
    main()
