# Support-case reranking for emotional support dialogue

本项目研究如何从主题相近的历史案例中，为当前用户选出支持方式合适的示例。当前假设是：将求助者原话与历史回复实际提供的帮助逐例匹配，可以改善示例选择。**截至 2026-12-02，显式正向匹配重排器处于方法设计阶段。** 已完成的数值来自早期基线、档案消融、混合召回预实验和请求交换诊断。

**给接手的研究者或 LLM**：先读[研究现状与方法草稿](RESEARCH_STATUS.zh-CN.md)。它包括心理学依据、方法公式、已完成实验、负结果、缺少的证据和下一轮对照。单独传递这份文档也可以理解当前任务。

| 查什么 | 从哪里开始 |
| --- | --- |
| 2,156 轮的六组基线，以及 2,621 个目标的另一种评分协议 | [ESConv 双协议](experiments/esconv-dual-valid-v1/report.md) |
| PAL、SPIN、CARE、AG-CTR² 式用户表示在同一重排器上的表现 | [档案对照](experiments/support-profile-rerank-v1/runs/full/metrics/report.md) |
| 单卡用时、双路召回和冲突降权的效果 | [192 轮预实验](experiments/optimal-matching-retrieval-10h-v1/report.md) |
| 固定案例、交换用户请求时，排名能否随之翻转 | [24 题诊断](experiments/support-request-swap-v1/report.md) |
| 哪些历史代码可运行、哪些需要自行准备模型或数据 | [代码与运行说明](docs/CODE_SNAPSHOT.md) |

### 在本地核对结果

从新仓库根目录运行，无需模型、GPU 或 ESConv 对话：

```sh
python3 experiments/support-request-swap-v1/replay.py
```

该命令从冻结的逐题数值复算请求交换诊断。完整生成实验使用 Qwen2.5-7B-Instruct、BGE-large-en-v1.5 和仅含训练案例的索引。仓内提供经过筛选的研究代码和汇总结果。原始对话、逐轮模型输入输出、权重和本地推理缓存需按各自来源与权限另行准备。既有指标文件保留原实验标识，报告和现状文档提供了可读的方法全名。

**English summary.** This repository accompanies a study of exemplar selection for retrieval-augmented emotional support dialogue. It documents completed ESConv baselines and a proposed reranker that compares the user's expressed support goal with the action a candidate response actually performs. The central experiment isolates positive need–action matching while retaining conflict penalties. As of the handoff, independent test results for that proposal are pending.
