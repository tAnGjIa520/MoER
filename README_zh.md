<p align="center">
  <img src="assets/banner.png" alt="MoER — Routers Route Routers: 开源 MoE 内部路由器天然是一个外部大模型路由器" width="100%">
</p>

<p align="center">
  <strong>唐嘉（Jia Tang）</strong><sup>&dagger;</sup> &nbsp;&middot;&nbsp; 上海人工智能实验室（Shanghai AI Laboratory） &nbsp;&middot;&nbsp; <code>tangjia@pjlab.org.cn</code>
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

<p align="center">
  <a href="#highlights">核心亮点</a> &bull;
  <a href="#method">方法总览</a> &bull;
  <a href="#results">主要结果</a> &bull;
  <a href="#quickstart">快速上手</a> &bull;
  <a href="#reproduce">论文复现</a> &bull;
  <a href="#openspec">OpenSpec-940 基准</a> &bull;
  <a href="#citation">引用</a>
</p>

---

> **最新动态（2026-12）：** 论文已发布于 arXiv：[**arXiv:2612.18311**](https://arxiv.org/abs/2612.18311)（[PDF 原文](https://arxiv.org/pdf/2612.18311)）。

> **一句话总结（TL;DR）：** 现成的开源稀疏混合专家（MoE）大模型内部，原本用于为 token 分配专家的冻结路由器（`mlp.gate`）天然编码了经过万亿 token 预训练打磨的细粒度能力信号，可直接作为强大的**外部黑盒大模型路由器与无解码回答验证器**——全程**无需外部文本嵌入、无需读取高维稠密隐状态、也无需自回归裁判解码**。

<a id="highlights"></a>
## ✨ 核心亮点

仅探针式读取本地冻结 MoE 骨干模型（`Qwen3-30B-A3B`、`Gemma-4-26B-A4B`）的 `mlp.gate` 路由分布，我们在**四大路由基准（7 个 ID/OOD 评测设置）**上发现了三条跨架构一致的规律：

1. **查询侧细粒度能力几何（Obs. 1）：** 冻结 MoE 路由器按求解所需的推理能力而非表面主题组织查询——在 `Code` 领域内部，它对 MBPP 与 HumanEval 子任务的轮廓系数（Silhouette）达到 2,560 维 `Qwen3-Embedding-4B` 的 **$7.2\times$**（$0.72$ vs. $0.10$）。
2. **跨模型深层正确性对齐（Obs. 2）：** 将外部模型生成的候选回答送入 MoE 做**单次无解码前向（Prefill）**，在 70%–84% 深层处路由熵显著下降；不同外部模型给出的**正确回答**在该深层频段呈现高度一致的路由分布（跨查询 15NN-AUC 超越 `Resp Emb-4B` **$+8.31$\,pp**，而特征宽度小 $20\times$）。
3. **可剥离的模型风格偏置（Obs. 3）：** 原始回答路由分布同时编码了作答模型的身份/写作风格；只需减去各模型在训练折上的平均路由向量（$z(x, y_m) - \bar{z}_m$），即可将线性模型身份识别率压至随机水平（$16\%$–$20\%$），同时提升正确性聚类与跨领域 OOD 路由精度。

<p align="center">
  <img src="assets/fig3_obs1_obs3.png" width="96%" alt="Obs 1 查询几何与 Obs 3 风格去偏">
</p>

基于上述三条发现，我们提出 **MoER**（*MoE-as-a-Router*）：
- **即插即用 MoE 路由插件（`0-Emb`）：** 直接替换 **12 个 2024–2026 先进路由器**（含 RouteLLM、GraphRouter、UniRoute、EquiRouter 等）的文本嵌入模块，实现 **12/12 全面提升**：成本–分数曲线面积（AIQ）提升 `+1.13` 至 `+2.78` pp，95% 最佳单模型质量下的成本节省（Sav95%）提升 `+10.2` 至 `+22.5` pp。
- **独立 MoER 三跳级联框架：** 融合**无训练查询检索**（Step 1）、**零标注风格去偏与 ZCA 白化**（Step 2a）、**零调优超参单核验证器**（Step 2b）与**渐进式三跳升级 $A{\to}B{\to}C$**（Step 3）——验证 AUROC 达 **$84.95\%$**（超训练态 `Emb-4B` $+14.4$\,pp），在**全部 7/7 评测设置**上超越最佳单模型（`78.38%` Score@BS），并在达到 95% 最佳单模型性能时平均节省 **$77.3\%$ 端到端成本**（`Emb-4B` 为 $60.8\%$，最高节省 $91.6\%$）。
- **53×–70× 验证加速与零标注新模型接入：** 在单卡 GPU 上单次无解码验证仅需 **$68$–$100$\,ms**（Batch 16 降至 $21$–$30$\,ms）；借助同行锚定的 **0-Label LOMO**，仅需新模型的无标注探针回答即可在未见模型（Gemma-3-27B、GPT-4）上恢复 **$87.2\%$** 的有监督路由增益。

---

<a id="method"></a>
## 🧩 方法总览

<p align="center">
  <img src="assets/fig2_framework.png" width="98%" alt="MoER 框架总览图">
</p>

MoER 的全部阶段共享同一个在冻结 `mlp.gate` 空间内构建的训练折离线路由库（**Offline Routing Bank**）$\mathcal{M}_{\text{train}}$：

- **MoE 路由插件（§4.1）：** 在不改动现有预测式路由器结构的前提下，提取冻结 MoE 读题（$\mathbf{g}_0^{(\ell)}$）、生成短草稿（$\mathbf{g}_k^{(\ell)}$）以及“读题到解题”偏移（$\Delta\mathbf{g}^{(\ell)}$）的 Hellinger 路由特征，直接替代文本嵌入。
- **独立 MoER 三跳级联（§4.2，Algorithm 1）：**
  - **Step 1（无训练查询检索）：** 拼接 MoE 深半层（50%–100%）提示词与短草稿的 Hellinger 向量，经零标注坐标中心化与逆标准差缩放 $\sigma_{\text{tr}}^{-0.8}$ 后（Eq. 4a），通过 Nadaraya–Watson 核检索估计各候选模型的质量与成本（Eq. 4b），按 Eq. (3) 派发首个模型 $m_1$；高置信度样本（$\hat{p}_{m_1}^{(0)} \ge \tau_{\text{skip}}$）直接返回、跳过验证。
  - **Step 2（去风格单核回答验证）：** 将返回的回答送入冻结 MoE 做单次无解码 Prefill，提取深层（52%–94%）`body + end_16` 路由向量，减去对应模型的均值并做零标注 ZCA 白化（Eq. 5），再用零调优超参的闭式单核验证器打分（Eq. 6）：
    $$K_j = \bigl(1 + e^{-\gamma_q \|q - q_j\|_2}\bigr)\,e^{-\gamma_r \|\tilde{z} - \tilde{z}_j\|_2}, \qquad \hat{P}(x, m, y_m) = \mathrm{clip}_{[0,1]}\!\Bigl(\bar{r}_m + \sum\nolimits_j \alpha_j K_j\Bigr).$$
  - **Step 3（渐进三跳级联 $A{\to}B{\to}C$）：** 若当前已调用模型集合 $\mathcal{A}$ 中的最高验证分达到阈值 $\theta_h$ 则停止返回；否则按逐步放松的成本权重 $\lambda_{h+1}$ 选择备选模型 $m_{h+1}^* \notin \mathcal{A}$（Eq. 7），最多调用 $T=3$ 次并返回验证得分最高的回答。
- **零标注新模型接入（§4.3）：** 在已有评分的历史同行模型上学习零截距岭回归 $f_\Delta$，将回答路由向量差 $\Delta z_{m'}$ 映射为得分差，从而无需任何新模型人工/自动标注即可估计新模型得分（Eq. 8）并接入路由。

---

<a id="results"></a>
## 📊 主要实验结果

### 1. 四大基准 7 组设置成本–分数前沿对比（计入外部调用与验证成本 $C_{\text{ext+ver}}$）

| 方法 | VerAUC (%) | AIQ (%) | OOD AIQ (%) | Score@BS (%) | Sav95% (%) | 超越 BS 折数 |
|---|---:|---:|---:|---:|---:|---:|
| **Best-Single（固定单模型参考）** | — | — | — | 75.23 | 0.0 | — |
| 10 个主流路由器均值（Base, `Emb-4B`） | — | 69.32 | 65.97 | 74.40 | 39.0 | — |
| &emsp;+ **MoE Plug-In（`0-Emb` 替换）** | — | **71.66** | **69.20** | **74.78** | **57.7** | — |
| UniRoute (`ICLR'26`) $\to$ **+ MoE Plug-In** | — | 70.32 $\to$ **72.39** | — | 75.28 $\to$ 74.94 | 45.9 $\to$ **62.1** | — |
| EquiRouter (`NeurIPS'26`, local) $\to$ **+ MoE Plug-In** | — | 71.38 $\to$ **72.51** | — | 75.44 $\to$ 75.03 | 54.4 $\to$ **64.5** | — |
| Query-Only（`Emb-4B`） | 66.61 | 72.32 | 69.19 | 75.07 | 62.3 | 3/7 |
| Draft-4 Dense（10,240 维 `Qwen3-30B-A3B` 隐状态） | — | 73.41 | 70.77 | 75.34 | 75.2 | — |
| FrugalGPT（`TMLR'24`, `Emb-4B`, $T{=}3$） | 69.46 | 70.10 | 68.42 | 75.41 | 44.5 | 7/7 |
| AutoMix（`NeurIPS'24`, POMDP, `Emb-4B`, $T{=}3$） | 68.69 | 69.81 | 68.06 | 75.32 | 42.4 | 7/7 |
| Cheap-First（MoER 验证，$T{=}3$） | 83.70 | 72.77 | 70.82 | 77.53 | 67.6 | 6/7 |
| Cascade Routing（`Emb-4B`, $T{=}3$） | 70.53 | 72.60 | 69.48 | 75.78 | 63.5 | 3/7 |
| **MoER（Single-MoE, `0-HP`, $T{=}3$）** | 83.70 | 74.87 | **72.47** | 77.94 | 79.7 | 6/7 |
| **MoER（Multi-MoE, `0-HP`, $T{=}3$）** | **84.95** | **75.01** | 72.40 | **78.38** | **79.8** | **7/7** |

<p align="center">
  <img src="assets/fig5_pareto.png" width="96%" alt="成本分数 Pareto 前沿曲线">
</p>

### 2. 验证器家族谱系与核心消融（7 组设置均值，$C_{\text{ext+ver}}$, $T{=}3$）

| 消融 / 验证器变体 | VerAUC (%) | AIQ (%) | OOD AIQ (%) | Score@BS (%) | Sav95% (%) | $\ge$ BS |
|---|---:|---:|---:|---:|---:|---:|
| `Emb-4B`（同款 0-HP 单核，$T{=}3$） | 67.53 | 72.06 | 68.95 | 75.24 | 60.9 | 3/7 |
| 仅 MoER Step 1（零训练查询路由，$T{=}1$） | 67.94 | 73.22 | 70.71 | 75.75 | 71.6 | 4/7 |
| Multi-MoE 去除结尾 token（仅保留 `body`） | 83.62 | 74.55 | 71.94 | 77.82 | 80.2 | 7/7 |
| Multi-MoE 去除 ZCA 白化 | 84.38 | 74.67 | 72.00 | 78.19 | 78.9 | 6/7 |
| **MoER-NW**（100% 零训练，仅 1 超参，Single-MoE） | 79.07 | 74.33 | 71.59 | 77.43 | 78.5 | 5/7 |
| **MoER-NCA**（单线性矩阵 $V$，Multi-MoE） | 83.57 | 74.87 | 72.02 | 77.97 | **80.5** | 6/7 |
| **MoER-Linear**（默认逻辑回归 $C{=}1$，Multi-MoE） | 84.42 | 74.91 | 72.23 | 78.25 | 79.5 | 7/7 |
| **MoER（Multi-MoE, 0-HP 单核，$T{=}3$）** | **84.95** | **75.01** | **72.40** | **78.38** | 79.8 | **7/7** |

---

<a id="quickstart"></a>
## 🚀 快速上手

### 环境安装

```bash
git clone https://github.com/tAnGjIa520/MoER.git
cd MoER
pip install -e ".[dev]"
# 可选：若需在 GPU 上实时提取冻结 MoE 的 mlp.gate 特征
# pip install -e ".[gpu]"
```

### 运行 2 秒端到端示例与单元测试

```bash
pytest -v tests/
python scripts/demo_quickstart.py
```

### 最小 Python API 调用

```python
from moer import OfflineRoutingBank, SingleKernelVerifier, MoERCascade, evaluate_cascade_grid

# 1. 在训练折内构建共享离线路由库 Offline Routing Bank（Eqs. 4a & 5）
bank = OfflineRoutingBank.build(
    p_prompt_tr, p_draft_tr,
    resp_body_list_tr=[resp_body_qwen_tr, resp_body_gemma_tr],
    resp_end16_list_tr=[resp_end16_qwen_tr, resp_end16_gemma_tr],
    grades_tr=Y_tr,
    costs_tr=C_tr,
    verify_costs_tr=V_tr,
)

# 2. 闭式拟合零调优超参单核验证器（Eq. 6）
verifier = SingleKernelVerifier(m_landmarks=1600).fit(
    bank.z_train_list, bank.grades, q_train=bank.q_train
)

# 3. 执行独立 MoER 三跳级联路由（Algorithm 1 & Eq. 7）
cascade = MoERCascade(bank, verifier)
q_te, p_step1, c_step1 = cascade.predict_step1(p_prompt_te, p_draft_te)
p_verify = cascade.verify_batch(q_te, [resp_body_qwen_te, resp_body_gemma_te], [resp_end16_qwen_te, resp_end16_gemma_te])

metrics = evaluate_cascade_grid(p_step1, c_step1, p_verify, Y_te, C_te, V_te, bank.verify_costs_hat, max_hops=3)
print(f"VerAUC={metrics['ver_auc']:.2f}% | AIQ={metrics['aiq']:.2f}% | Score@BS={metrics['score_at_bs']:.2f}% | Sav95%={metrics['sav95']:.1f}%")
```

### 提取任意数据集的冻结 MoE `mlp.gate` 路由特征

```bash
# 提取查询侧 Prompt S0 + 4-token 短草稿 Sk 路由分布（零外部调用）
python scripts/extract_routing_features.py \
    --mode query \
    --model Qwen/Qwen3-30B-A3B-Instruct-2507 \
    --input benchmarks/openspec940/openspec_1000_prompts.jsonl \
    --output out/query_qwen3_30b.npz \
    --draft-tokens 4

# 单次无解码 Prefill 提取外部回答路由分布（body_mean + end_16）
python scripts/extract_routing_features.py \
    --mode response \
    --model Qwen/Qwen3-30B-A3B-Instruct-2507 \
    --input benchmarks/openspec940/openspec_worker_answers.jsonl \
    --output out/resp_qwen3_30b.npz
```

---

<a id="reproduce"></a>
## 🔬 一键复现论文图表

仓库已在 `results/` 下打包了论文全部核心表格与图表的实跑验证 JSON（总计 `<5 MB`，无需下载数十 GB 原始缓存即可直接核验）：

```bash
# 打印并核对论文 Tables 1、2 及附录核心统计表
python scripts/reproduce_tables.py

# 从 results/ 直接重绘论文 PDF / PNG 图表至 figures_out/
python scripts/reproduce_figures.py
```

每张论文表格（Tables 1–15）与图片（Figures 1–8）对应的脚本与数据文件详见 [experiments/README.md](experiments/README.md)。

---

<a id="openspec"></a>
## 📦 OpenSpec-940 基准数据集

我们在 [`benchmarks/openspec940/`](benchmarks/openspec940/README.md) 中完整开源了 **OpenSpec-940** 路由基准及可复现清单：
- **940 道评测题**（5 大领域各 188 题：数学、代码、科学、中文、逻辑与约束遵循）+ **60 道预留探针题**，由固定随机种子 `42` 从锁定版本哈希的公开数据集构建；
- **100% 确定性二值验证器**（1,000/1,000 标准答案全通过；3,000 组负样本 0 误判）；
- 包含全部 5 个开源候选模型（`Llama-3.1-8B`、`Mistral-Nemo-12B`、`Gemma-3-27B`、`GLM-4.7-Flash`、`LFM2-24B-A2B`）的完整回答文本、真实对错矩阵 `Y` 与活跃 FLOPs 成本矩阵 `C`。

---

## 📁 仓库目录结构

```text
MoER/
├── assets/                        # 封面 Hero 卡片与论文核心图示
├── moer/                          # 独立、干净的 MoER 核心 Python 包
│   ├── bank.py                    # 离线路由库、Hellinger 几何、IDF 查询编码与 ZCA 风格去偏
│   ├── cascade.py                 # Step 1 无训练检索、0-HP 单核验证器与三跳级联（Algorithm 1）
│   ├── extractor.py               # 冻结 MoE `mlp.gate` 前向 Hook 特征提取器（PyTorch / Transformers）
│   ├── plugin.py                  # MoE 路由插件（0-Emb CKA 加权 + SVD + Jensen 成本头）
│   ├── lomo.py                    # 零标注新模型接入 0-Label LOMO（Eq. 8）
│   └── metrics.py                 # Pareto 前沿、AIQ、Score@BS、Sav95%、VerAUC 与 Bootstrap CI
├── benchmarks/openspec940/        # OpenSpec-940 任务、5 模型回答、标签、确定性验证器与版本清单
├── experiments/                   # 脱敏后的论文实验与绘图脚本（映射见 experiments/README.md）
├── results/                       # 支撑论文全部图表的验证 JSON 汇总
├── scripts/                       # 快速示例、CLI 特征提取、一键复现表格与图表脚本
└── tests/                         # 覆盖核心公式与不变性的单元测试
```

---

<a id="citation"></a>
## 📝 引用

如果 **MoER** 或 **OpenSpec-940** 对你的研究有所帮助，欢迎引用：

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
