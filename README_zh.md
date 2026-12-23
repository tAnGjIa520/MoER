<p align="center">
  <img src="assets/banner.png" alt="MoER — Routers Route Routers: 开源 MoE 内部路由器天然是一个外部大模型路由器" width="100%">
</p>

<p align="center">
  <strong>Jia Tang</strong><sup>1,†</sup> &nbsp; <strong>Xinda Lv</strong><sup>1,2</sup><br>
  <sup>1</sup> Shanghai Artificial Intelligence Laboratory &nbsp; <sup>2</sup> Harbin Institute of Technology<br>
  <sup>†</sup> <code>tangjia@pjlab.org.cn</code>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.18311"><img src="https://img.shields.io/badge/arXiv-2612.18311-B31B1B?style=flat-square&logo=arxiv&logoColor=white" alt="arXiv"></a>
  <a href="https://arxiv.org/pdf/2612.18311"><img src="https://img.shields.io/badge/Paper-PDF-0F766E?style=flat-square" alt="Paper PDF"></a>
  <a href="https://github.com/tAnGjIa520/MoER"><img src="https://img.shields.io/badge/Code-GitHub-181717?style=flat-square&logo=github" alt="GitHub"></a>
  <a href="benchmarks/openspec940/README.md"><img src="https://img.shields.io/badge/Benchmark-OpenSpec--940-0F766E?style=flat-square" alt="OpenSpec-940"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue?style=flat-square" alt="MIT License"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+"></a>
</p>

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp; <strong>简体中文</strong>
</p>

## MoER · 八划分实验

**[复现指南](reproduce.md) · [正文图表](reproduce.md#main-paper) · [附录图表](reproduce.md#appendix) · [表 2/5/7–11 审计与复算报告](logs/audit7_report.md) · [原始运行日志节选](logs/runs/) · [查看逐题输出](logs/sample/first_20.jsonl) · [v1.1.0 实验记录](https://github.com/tAnGjIa520/MoER/releases/tag/v1.1.0) · [v1.2.0 审计轨迹包](https://github.com/tAnGjIa520/MoER/releases/tag/v1.2.0)**

MoER 读取冻结 MoE 的专家路由分布，预测各个候选模型在当前问题上的表现，再根据回答的可信度决定是否调用备用模型。可以独立运行，也可以为已有路由器增加检索或验证步骤。

### 从一条真实记录开始

仓库包含 OpenSpec 的五折 ID 预测和路由日志。安装后即可离线回放，无需 GPU 或 API 密钥。

```bash
git clone https://github.com/tAnGjIa520/MoER.git
cd MoER
python -m pip install -e ".[dev]"
python scripts/reproduce.py --cost external --logs --output out/openspec.json
```

全量回放覆盖四个基准的 4 个 ID 和 4 个 OOD 划分，共 44 折。按需下载并校验文件，结果包含逐划分指标及等权均值。

```bash
python scripts/reproduce.py --cost external --split all --download --logs --jobs 4 --output out/all.json
```

### 修订稿表 1 · 外部模型调用成本

| Method | AIQ ↑ | S@BS ↑ | Sav95 ↑ | Reach |
|---|---:|---:|---:|---:|
| Best-Single | — | 78.11 | — | — |
| Query only · Emb-4B (RBF) | 74.64 | 77.48 | 59.68 | 8/8 |
| Draft-4 Dense | 75.64 | 77.58 | 69.21 | 8/8 |
| 12 predictive routers · Base | 72.11 | 76.89 | 39.92 | 93/96 |
| ↳ + MoER retrieval | 75.51 | 78.09 | 68.82 | 96/96 |
| LLM Router | 66.60 | 72.05 | 7.08 | 5/8 |
| ↳ + MoER verification | 72.87 | 79.11 | 51.02 | 8/8 |
| Arch-Router-1.5B | 72.67 | 75.67 | 63.71 | 6/8 |
| ↳ + MoER verification | 75.80 | 80.03 | 72.02 | 8/8 |
| MoER Step 1 | 75.77 | 78.38 | 71.81 | 8/8 |
| MoER Single-MoE · T=3 | 77.77 | 80.31 | 82.53 | 8/8 |
| **MoER Multi-MoE · T=3** | **78.32** | **80.79** | **85.34** | **8/8** |

**85.34%** 是 Multi-MoE 在八个测试划分上达到最佳单模型 95% 得分时，分别计算外部调用成本节省率后的等权平均。首答、备用调用和最终舍弃的回答全部计费。OpenSpec 用活跃计算量估算成本，另外三个基准用美元计价。该指标来自回顾性前沿，不能直接预测上线账单。

AIQ 衡量预算区间内的平均得分，S@BS 衡量同预算得分。Sav95 仅在能达到目标的划分上取平均，Reach 给出可达数。两种生成式路由器采用成本感知扩展。表中 Query only 是 RBF 版本，逐题回放还提供无需训练的检索对照。

[计入本地验证](results/eight_split/verification_costs.csv)后，Multi-MoE 的节省率为 77.99%，再计查询处理为 75.73%。[预先选择策略](results/eight_split/frozen_costs.csv)并计入验证成本时，只有 2/8 个划分达到 95% 得分目标。历史命令默认使用旧版验证费率，复现新版主表请显式指定 `--cost external`。

- [检索插件](moer/retrieval.py)将冻结路由器的预测与相似历史查询的表现融合。12 个配置的平均 AIQ 各提高 1.76–4.46 pp，逐划分 90/96 个单元提升。
- [验证插件](moer/retrieval.py)保留首选模型，低置信度时调用训练折中最好的其他模型，平局保留首答。
- [独立级联](moer/cascade.py)最多调用三个模型。Multi-MoE 在八个划分上均超过同成本的最佳单模型，平均提高 2.68 pp。

[新版逐划分结果](results/eight_split/external_only.csv) · [新版回放记录](logs/replay/external.log) · [历史回放](logs/replay/) · [OpenSpec 原始回答](benchmarks/openspec940/openspec_worker_answers.jsonl)

### 版本和复现范围

新版采用 RouterBench-36,481 和 SPROUT-Full。旧版 [arXiv v1](https://arxiv.org/abs/2612.18311v1) 的七划分结果和消融由 `python scripts/reproduce_tables.py` 从归档 JSON 读取。针对历史版表 2、5、7、8、9、10、11 的来源标注与可选 `v1.2.0` 逐题轨迹复算，可运行 `python scripts/verify_audit7_tables.py --table all`（或附加 `--download --data out/audit7_data`），详见 [`logs/audit7_report.md`](logs/audit7_report.md) 与 [`results/audit7/`](results/audit7/)。新版 [reproduce.md](reproduce.md) 介绍逐题复算、OpenSpec 特征重拟合和未覆盖的实验。

### 使用自己的数据和回调接入插件

```python
from moer import RetrievalPlugin, verification_plugin

# Q contains the flattened square roots of prefill and draft routing probabilities.
# Each column of Y, C and base_oof corresponds to one candidate model.
plugin = RetrievalPlugin().fit(Q_train, Y_train, C_train, base_oof)
quality, cost = plugin.predict(Q_test, base_test)

# answer(model_id) returns text. verify(model_id, text) returns a probability.
model, text, trace = verification_plugin(
    first_model, Y_train, answer, verify, threshold=0.83
)
```

### 提取任意数据集的冻结 MoE `mlp.gate` 路由特征

```bash
# 提取查询侧 Prompt S0 + 8-token 短草稿 Sk 路由分布（零外部调用）
python scripts/extract_routing_features.py \
    --mode query \
    --model Qwen/Qwen3-30B-A3B-Instruct-2507 \
    --input benchmarks/openspec940/openspec_1000_prompts.jsonl \
    --output out/query_qwen3_30b.npz \
    --draft-tokens 8

# 单次无解码 Prefill 提取外部回答路由分布（body_mean + end_16）
python scripts/extract_routing_features.py \
    --mode response \
    --model Qwen/Qwen3-30B-A3B-Instruct-2507 \
    --input benchmarks/openspec940/openspec_worker_answers.jsonl \
    --output out/resp_qwen3_30b.npz
```

---

<a id="reproduce"></a>
## 📦 OpenSpec-940 基准数据集

我们在 [`benchmarks/openspec940/`](benchmarks/openspec940/README.md) 中完整开源了 **OpenSpec-940** 路由基准及可复现清单：
- **940 道评测题**（5 大领域各 188 题：数学、代码、科学、中文、逻辑与约束遵循）+ **60 道预留探针题**，由固定随机种子 `42` 从锁定版本哈希的公开数据集构建；
- **100% 确定性二值验证器**（1,000/1,000 标准答案全通过；3,000 组负样本 0 误判）；
- 包含全部 5 个开源候选模型（`Llama-3.1-8B`、`Mistral-Nemo-12B`、`Gemma-3-27B`、`GLM-4.7-Flash`、`LFM2-24B-A2B`）的完整回答文本、真实对错矩阵 `Y` 与活跃 FLOPs 成本矩阵 `C`。

---

## 📝 引用

下列条目对应 arXiv v1 原始预印本。

```bibtex
@article{tang2026moer,
  title   = {Routers Route Routers: Your MoE's Internal Router Is Secretly an External LLM Router},
  author  = {Tang, Jia},
  journal = {arXiv preprint arXiv:2612.18311},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.18311}
}
```

## 📄 开源协议

本项目代码采用 [MIT License](LICENSE) 开源；`benchmarks/openspec940/` 中的上游子数据集遵循各自原数据集许可协议（GSM8K、MATH-500、MBPP、HumanEval、MMLU、ARC-Challenge 与 C-Eval）。
