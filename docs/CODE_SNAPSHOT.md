# 代码与复现范围

本仓库以原项目 [`chx739/ambivalence-support-retrieval`](https://github.com/chx739/ambivalence-support-retrieval) 的研究工作树为来源。它包含已经运行的实验方法、基线和评分代码。同一批候选上显式计算“正向需求与支持行为匹配”是下一轮提案。历史实现的 `apply_checks` 仅负责在核对到拒绝或行动前提冲突后改变次序。研究者应先区分两者，再解释汇总表。

| 入口 | 适用场景 |
| --- | --- |
| [methods.py](../src/acr/support_fit/methods.py) 和 [ranking_v2.py](../src/acr/support_fit/ranking_v2.py) | 通用与心理学提示、固定候选排序和合法排列检查。 |
| [profile_prompts.py](../src/acr/support_fit/profile_prompts.py) 和 [profile_runner.py](../src/acr/support_fit/profile_runner.py) | 无档案、PAL、SPIN、CARE、AG-CTR² 式文本表示的对照。 |
| [projections.py](../src/acr/optimal/projections.py) 和 [retrieval.py](../src/acr/optimal/retrieval.py) | 从用户话语提取有引文的请求和限制，从历史回复提取支持动作，执行已跑过的召回、拒绝与前提检查。 |
| [pipeline.py](../src/acr/pipeline.py) 和 [optimal/runner.py](../src/acr/optimal/runner.py) | 冻结生成模板、封装候选、组装请求和复用缓存。 |
| [dual_data.py](../src/acr/support_fit/dual_data.py)、[dual_metrics.py](../src/acr/support_fit/dual_metrics.py) 和 [dual_bertscore.py](../src/acr/support_fit/dual_bertscore.py) | 已对齐的 ESConv 两套 valid 目标及指标。`standard_metrics.py` 保留较早的口径，不能把该文件默认生成的 BERT 分数写成第 17 层结果。 |
| [diagnostics.py](../src/acr/optimal/diagnostics.py) | 受控的支持请求和行动资源诊断。固定合成案例可用来读懂控制变量。基于训练语料的检查在本地核对原始证据。 |

## 可直接运行的 CPU 回归

在 Linux、Python 3.11 或 3.12 的新虚拟环境中，于仓库根目录执行。依赖安装完成后，以下检查无需网络、GPU、ESConv 原文或模型下载。测试使用合成对话、临时小索引和模拟推理器。

```bash
python -m pip install -e '.[test]'
python -m pytest -q tests
python -m acr.optimal --help
```

`test_optimal_cache.py` 的一个集成测试需要历史私有缓存，在缺少该目录的普通克隆中会明确跳过。优先了解最优匹配的原话证据、动作及限制检查，可以只运行 `python -m pytest -q tests/test_optimal_support_spans.py tests/test_optimal_action_binding.py`。这些检查验证代码行为；历史生成分数见仓库中的实验表。

## 数据、模型与历史重算

源数据来自 [ESConv 作者仓库](https://github.com/thu-coai/Emotional-Support-Conversation)。全部自然对话和生成回复、个人标注、模型权重、嵌入索引及推理缓存保存在研究主机。已有比较使用 Qwen2.5-7B-Instruct、BGE-large-en-v1.5，部分流程还需要 Meta-Llama-3.1-8B-Instruct；主表使用 RoBERTa-large 的第 17 层 BERTScore。原始推理软件栈和指标覆盖依赖分别列在 [pyproject.toml](../pyproject.toml) 和 [指标依赖锁](../requirements-standard-metrics.lock)。覆盖锁适用于已安装基础推理栈的 Python 3.11/Linux x86_64 环境，其中 `--no-deps` 安装方式不能替代完整环境。

[paths.py](../src/acr/paths.py) 从环境变量定位不同机器的资产。默认根是仓库的 `local-assets/`。`ACR_CARE` 指向本机 CARE 资源目录，`ACR_MODELS` 指向包含各模型子目录的模型根，`ACR_ESCONV` 指向含 `ESConv.json` 及 `train.txt`、`valid.txt`、`test.txt` 的数据根。复算历史实验还可能用到 `ACR_PRIOR_RAG`（训练样例库与冻结索引）、`ACR_PRIOR_CARE`（历史样例暴露清单）、`ACR_METRIC_AUDIT`（第 17 层逐条分数对应的独立校验包）及相应实验目录下的冻结协议、非公开运行清单和引用。只取得公开数据和模型可以重新开展实验；要逐字节验证旧运行仍须取得与原校验值匹配的上述文件。历史清单中的绝对调用路径和代码散列记录的是原工作树。不同主机和移植代码应生成自己的新运行标识，保留旧的计算结果及来源说明。

## 移植改动和来源

本次导出保留了与支持重排、历史提示对照和评分有关的模块，移除了早期矛盾案例筛查的命令行流程。语料和模型路径改为环境可配置。训练动作锚点在源码中以训练样本 ID、字串偏移及 SHA-256 存储，拥有对应训练库时可以恢复原样核对。第 17 层评分器的历史路径签名通过同一字符串的 SHA-256 作等价校验。模拟小库测试使用临时索引；缺少标准实验目录时，`optimal.runner.options()` 读取打包的同一组[推理参数](../src/acr/optimal/inference-config.json)。

作者兼容输入处理器和分词资产的出处、版本与文件指纹见 [ESConv 与 Transformers 来源清单](../third_party/esconv-author-compat/provenance.json)。ESConv 随附 CC BY-NC 4.0，Transformers 源文件随附 Apache 2.0；上游样例脚本中保留了其作者发布的原始命令。COCO 指标内核、各自的许可，以及 NLTK 英文分句资源的上游与指纹见 [指标来源清单](../src/acr/support_fit/vendor/esconv_coco/PROVENANCE.json) 和 [Punkt 来源](../src/acr/support_fit/resources/nltk_data/PUNKT-SOURCE.txt)。
