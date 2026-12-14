<p align="center">
  <img src="assets/banner.png" alt="MoER — Routers Route Routers: Your MoE's Internal Router Is Secretly an External LLM Router" width="100%">
</p>

<p align="center">
  <strong>Jia Tang</strong><sup>&dagger;</sup> &nbsp;&middot;&nbsp; Shanghai Artificial Intelligence Laboratory &nbsp;&middot;&nbsp; <code>tangjia@pjlab.org.cn</code>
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
  <strong>English</strong> &nbsp;|&nbsp; <a href="README_zh.md">简体中文</a>
</p>

<p align="center">
  <a href="#-highlights">Highlights</a> &bull;
  <a href="#-method-overview">Method</a> &bull;
  <a href="#-main-results">Results</a> &bull;
  <a href="#-quick-start">Quick Start</a> &bull;
  <a href="#-reproducing-paper-results">Reproduce</a> &bull;
  <a href="#-openspec-940-benchmark">OpenSpec-940</a> &bull;
  <a href="#-citation">Citation</a>
</p>

---

> **News (2026-12):** Our paper is now live on arXiv: [**arXiv:2612.18311**](https://arxiv.org/abs/2612.18311) ([PDF](https://arxiv.org/pdf/2612.18311)).

> **TL;DR:** Off-the-shelf sparse Mixture-of-Experts (MoE) LLMs already contain compact, pretraining-grounded internal routers (`mlp.gate`) that double as powerful **external black-box LLM routers and decode-free answer verifiers**—requiring **no external text embeddings, no wide dense hidden states, and no autoregressive judge decoding**.

## ✨ Highlights

Probing only the frozen `mlp.gate` routing distributions of local sparse MoE backbones (`Qwen3-30B-A3B`, `Gemma-4-26B-A4B`) across **four routing benchmarks (7 ID/OOD settings)** uncovers three consistent properties:

1. **Fine-Grained Query Capability Geometry (Obs. 1):** Frozen MoE routing patterns organize queries by execution demands rather than surface topic—separating MBPP vs. HumanEval within Code at **$7.2\times$ higher silhouette** ($0.72$ vs. $0.10$) than 2,560d `Qwen3-Embedding-4B`.
2. **Cross-Model Deep Correctness Alignment (Obs. 2):** Passing a completed external answer through **one decode-free prefill pass** reveals sharp routing specialization at 70%–84% depth, where correct answers from *different* external LLMs align tightly ($+8.31$\,pp cross-query 15NN-AUC over `Resp Emb-4B` at $20\times$ smaller width).
3. **Removable Stylistic Bias (Obs. 3):** Raw response routing patterns encode author-model identity; subtracting each answering model's training-fold mean ($z(x, y_m) - \bar{z}_m$) collapses identity probes to chance ($16\%$–$20\%$) while boosting correctness clustering and OOD routing.

<p align="center">
  <img src="assets/fig3_obs1_obs3.png" width="96%" alt="Obs 1 Query Geometry and Obs 3 Style Debiasing">
</p>

Building directly on these three findings, **MoER** delivers:
- **Drop-In MoE-Router Plug-In (`0-Emb`):** Replaces text embeddings in **12 state-of-the-art routers (2024–2026)**—improving **12/12** in cost–score area (`+1.13` to `+2.78` pp AIQ) and cost savings (`+10.2` to `+22.5` pp Sav95%).
- **Standalone MoER 3-Hop Cascade:** Combines **training-free query retrieval** (Step 1), **zero-label style debiasing + ZCA whitening** (Step 2a), a **zero-tuned-hyperparameter single-kernel verifier** (Step 2b), and **progressive $A{\to}B{\to}C$ escalation** (Step 3)—reaching **$84.95\%$ VerAUC** ($+14.4$\,pp over trained `Emb-4B`), beating Best-Single on **all 7/7 splits** (`78.38%` Score@BS), and saving **$77.3\%$ end-to-end cost** at 95% Best-Single quality.
- **53×–70× Faster Verification & Zero-Label Onboarding:** Decode-free single-pass verification takes **$68$–$100$\,ms** at batch 1 ($21$–$30$\,ms at batch 16) on a single GPU, and peer-anchored **0-Label LOMO** recovers **$87.2\%$** of the supervised routing gain for unseen newcomers (Gemma-3-27B & GPT-4) using **zero newcomer grades**.

---

## 🧩 Method Overview

<p align="center">
  <img src="assets/fig2_framework.png" width="98%" alt="MoER Framework Overview">
</p>

All stages query a single fold-internal **Offline Routing Bank** $\mathcal{M}_{\text{train}}$ indexed strictly in frozen `mlp.gate` space:

- **MoE-Router Plug-In (§4.1):** Extracts Hellinger prompt ($\mathbf{g}_0^{(\ell)}$), short-draft ($\mathbf{g}_k^{(\ell)}$), and read-to-solve shift ($\Delta\mathbf{g}^{(\ell)}$) patterns to directly replace text embeddings in any predictive router.
- **Standalone MoER 3-Hop Cascade (§4.2, Algorithm 1):**
  - **Step 1 (Training-Free Query Retrieval):** Deep-half Hellinger prompt+draft vector with zero-label IDF scaling $\sigma_{\text{tr}}^{-0.8}$ (Eq. 4a) drives Nadaraya–Watson retrieval over $\mathcal{M}_{\text{train}}$ (Eq. 4b) to select $m_1$ (Eq. 3) and bypass verification when confident ($\hat{p}_{m_1}^{(0)} \ge \tau_{\text{skip}}$).
  - **Step 2 (Style-Debiased Kernel Verification):** One decode-free prefill extracts deep 52%–94% `body + end_16` Hellinger patterns, applies per-model mean centering and zero-label ZCA whitening (Eq. 5), and scores correctness via a closed-form parameter-free single kernel (Eq. 6):
    $$K_j = \bigl(1 + e^{-\gamma_q \|q - q_j\|_2}\bigr)\,e^{-\gamma_r \|\tilde{z} - \tilde{z}_j\|_2}, \qquad \hat{P}(x, m, y_m) = \mathrm{clip}_{[0,1]}\!\Bigl(\bar{r}_m + \sum\nolimits_j \alpha_j K_j\Bigr).$$
  - **Step 3 (Progressive 3-Hop Cascade):** Stops once $\max_{m \in \mathcal{A}} P_m \ge \theta_h$; otherwise selects backup $m_{h+1}^* \notin \mathcal{A}$ with decreasing cost weight $\lambda_{h+1}$ (Eq. 7) up to $T=3$ external calls.
- **Zero-Label New-Model Onboarding (§4.3):** Maps pairwise routing vector differences $\Delta z_{m'}$ between unlabeled newcomer probes and graded peers through a zero-intercept ridge predictor $f_\Delta$ to estimate newcomer grades without any newcomer labels (Eq. 8).

---

## 📊 Main Results

### 1. Seven-Split Cost–Score Frontiers (4 Benchmarks: 4 ID + 3 OOD, Charging $C_{\text{ext+ver}}$)

| Method | VerAUC (%) | AIQ (%) | OOD AIQ (%) | Score@BS (%) | Sav95% (%) | Splits $\ge$ BS |
|---|---:|---:|---:|---:|---:|---:|
| **Best-Single (Fixed Reference)** | — | — | — | 75.23 | 0.0 | — |
| 10-Router Mean (Base, `Emb-4B`) | — | 69.32 | 65.97 | 74.40 | 39.0 | — |
| &emsp;+ **MoE Plug-In (`0-Emb`)** | — | **71.66** | **69.20** | **74.78** | **57.7** | — |
| UniRoute (`ICLR'26`) $\to$ **+ MoE Plug-In** | — | 70.32 $\to$ **72.39** | — | 75.28 $\to$ 74.94 | 45.9 $\to$ **62.1** | — |
| EquiRouter (`NeurIPS'26`, local) $\to$ **+ MoE Plug-In** | — | 71.38 $\to$ **72.51** | — | 75.44 $\to$ 75.03 | 54.4 $\to$ **64.5** | — |
| Query-Only (`Emb-4B`) | 66.61 | 72.32 | 69.19 | 75.07 | 62.3 | 3/7 |
| Draft-4 Dense (10,240d `Qwen3-30B-A3B`) | — | 73.41 | 70.77 | 75.34 | 75.2 | — |
| FrugalGPT (`TMLR'24`, `Emb-4B`, $T{=}3$) | 69.46 | 70.10 | 68.42 | 75.41 | 44.5 | 7/7 |
| AutoMix (`NeurIPS'24`, POMDP, `Emb-4B`, $T{=}3$) | 68.69 | 69.81 | 68.06 | 75.32 | 42.4 | 7/7 |
| Cheap-First (MoER Ver., $T{=}3$) | 83.70 | 72.77 | 70.82 | 77.53 | 67.6 | 6/7 |
| Cascade Routing (`Emb-4B`, $T{=}3$) | 70.53 | 72.60 | 69.48 | 75.78 | 63.5 | 3/7 |
| **MoER (Single-MoE, `0-HP`, $T{=}3$)** | 83.70 | 74.87 | **72.47** | 77.94 | 79.7 | 6/7 |
| **MoER (Multi-MoE, `0-HP`, $T{=}3$)** | **84.95** | **75.01** | 72.40 | **78.38** | **79.8** | **7/7** |

<p align="center">
  <img src="assets/fig5_pareto.png" width="96%" alt="Retrospective Cost-Score Pareto Frontiers">
</p>

### 2. Verifier Family Spectrum & Key Ablations (7-Split Mean, $C_{\text{ext+ver}}$, $T{=}3$)

| Variant | VerAUC (%) | AIQ (%) | OOD AIQ (%) | Score@BS (%) | Sav95% (%) | $\ge$ BS |
|---|---:|---:|---:|---:|---:|---:|
| `Emb-4B` (0-HP Kernel, $T{=}3$) | 67.53 | 72.06 | 68.95 | 75.24 | 60.9 | 3/7 |
| MoER Step 1 Only (0-Train, $T{=}1$) | 67.94 | 73.22 | 70.71 | 75.75 | 71.6 | 4/7 |
| Multi-MoE w/o ending tokens (`body` only) | 83.62 | 74.55 | 71.94 | 77.82 | 80.2 | 7/7 |
| Multi-MoE w/o ZCA Whitening | 84.38 | 74.67 | 72.00 | 78.19 | 78.9 | 6/7 |
| **MoER-NW** (100% Training-Free, 1 HP, Single-MoE) | 79.07 | 74.33 | 71.59 | 77.43 | 78.5 | 5/7 |
| **MoER-NCA** (Single Matrix $V$, Multi-MoE) | 83.57 | 74.87 | 72.02 | 77.97 | **80.5** | 6/7 |
| **MoER-Linear** ($C{=}1$, 0 HP, Multi-MoE) | 84.42 | 74.91 | 72.23 | 78.25 | 79.5 | 7/7 |
| **MoER (Multi-MoE, 0-HP Single-Kernel, $T{=}3$)** | **84.95** | **75.01** | **72.40** | **78.38** | 79.8 | **7/7** |

---

## 🚀 Quick Start

### Installation

```bash
git clone https://github.com/tAnGjIa520/MoER.git
cd MoER
pip install -e ".[dev]"
# Optional: install GPU feature extraction dependencies
# pip install -e ".[gpu]"
```

### Run the 2-Second End-to-End Demo & Unit Tests

```bash
pytest -v tests/
python scripts/demo_quickstart.py
```

### Minimal Python API

```python
from moer import OfflineRoutingBank, SingleKernelVerifier, MoERCascade, evaluate_cascade_grid

# 1. Build fold-internal Offline Routing Bank (Eqs. 4a & 5)
bank = OfflineRoutingBank.build(
    p_prompt_tr, p_draft_tr,
    resp_body_list_tr=[resp_body_qwen_tr, resp_body_gemma_tr],
    resp_end16_list_tr=[resp_end16_qwen_tr, resp_end16_gemma_tr],
    grades_tr=Y_tr,
    costs_tr=C_tr,
    verify_costs_tr=V_tr,
)

# 2. Fit zero-tuned-hyperparameter single-kernel verifier (Eq. 6)
verifier = SingleKernelVerifier(m_landmarks=1600).fit(
    bank.z_train_list, bank.grades, q_train=bank.q_train
)

# 3. Run Standalone MoER 3-Hop Cascade (Algorithm 1 & Eq. 7)
cascade = MoERCascade(bank, verifier)
q_te, p_step1, c_step1 = cascade.predict_step1(p_prompt_te, p_draft_te)
p_verify = cascade.verify_batch(q_te, [resp_body_qwen_te, resp_body_gemma_te], [resp_end16_qwen_te, resp_end16_gemma_te])

metrics = evaluate_cascade_grid(p_step1, c_step1, p_verify, Y_te, C_te, V_te, bank.verify_costs_hat, max_hops=3)
print(f"VerAUC={metrics['ver_auc']:.2f}% | AIQ={metrics['aiq']:.2f}% | Score@BS={metrics['score_at_bs']:.2f}% | Sav95%={metrics['sav95']:.1f}%")
```

### Extracting Frozen MoE `mlp.gate` Routing Features

```bash
# Query-side prefill S0 + short draft Sk (zero external calls)
python scripts/extract_routing_features.py \
    --mode query \
    --model Qwen/Qwen3-30B-A3B-Instruct-2507 \
    --input benchmarks/openspec940/openspec_1000_prompts.jsonl \
    --output out/query_qwen3_30b.npz \
    --draft-tokens 4

# Decode-free single-pass response routing (body_mean + end_16)
python scripts/extract_routing_features.py \
    --mode response \
    --model Qwen/Qwen3-30B-A3B-Instruct-2507 \
    --input benchmarks/openspec940/openspec_worker_answers.jsonl \
    --output out/resp_qwen3_30b.npz
```

---

## 🔬 Reproducing Paper Results

Every verified summary JSON backing the paper's tables and figures is bundled in `results/` (`<5 MB` total, zero giant binary blobs):

```bash
# Verify & print Tables 1, 2, and Appendix summaries directly from results/
python scripts/reproduce_tables.py

# Regenerate paper figures (PDF + PNG) into figures_out/
python scripts/reproduce_figures.py
```

See [experiments/README.md](experiments/README.md) for the complete mapping from every paper table (Tables 1–15) and figure (Figures 1–8) to its exact script and JSON artifact.

---

## 📦 OpenSpec-940 Benchmark

We release the full **OpenSpec-940** benchmark and reproducibility manifest under [`benchmarks/openspec940/`](benchmarks/openspec940/README.md):
- **940 evaluation queries** (`188 × 5` domains: Math, Code, Science, Chinese, Logic/Constraint) + **60 reserved pilot probes**, built with deterministic seed `42` from pinned HuggingFace dataset commits.
- **100% deterministic binary verifiers** (`1,000/1,000` reference passes; `0/3,000` negative-control passes).
- Complete 5-model candidate responses (`Llama-3.1-8B`, `Mistral-Nemo-12B`, `Gemma-3-27B`, `GLM-4.7-Flash`, `LFM2-24B-A2B`), ground-truth labels `Y`, and active-FLOPs cost matrix `C`.

---

## 📁 Repository Structure

```text
MoER/
├── assets/                        # Hero cover banner & paper figure previews
├── moer/                          # Clean, self-contained MoER Python library
│   ├── bank.py                    # Offline Routing Bank, Hellinger geometry, IDF query encoder & ZCA debiasing
│   ├── cascade.py                 # Step 1 NW retrieval, 0-HP Single-Kernel verifier & 3-Hop Cascade (Alg. 1)
│   ├── extractor.py               # Frozen MoE `mlp.gate` hook extractor (PyTorch / Transformers)
│   ├── plugin.py                  # MoE-Router Plug-In (`0-Emb` CKA + SVD + Jensen cost head)
│   ├── lomo.py                    # Zero-Label LOMO newcomer onboarding (Eq. 8)
│   └── metrics.py                 # Pareto frontier, AIQ, Score@BS, Sav95%, VerAUC, paired bootstrap CI
├── benchmarks/openspec940/        # OpenSpec-940 tasks, 5-model answers, labels, verifiers & manifest
├── experiments/                   # Sanitized paper experiment & figure scripts (see experiments/README.md)
├── results/                       # Verified JSON results backing all paper tables & figures
├── scripts/                       # Quickstart demo, CLI extractor, table & figure reproduction scripts
└── tests/                         # Unit tests verifying every equation and invariant
```

---

## 📝 Citation

If you find **MoER** or **OpenSpec-940** useful in your research, please consider citing our work:

```bibtex
@article{tang2026moer,
  title   = {Routers Route Routers: Your MoE's Internal Router Is Secretly an External LLM Router},
  author  = {Tang, Jia},
  journal = {arXiv preprint arXiv:2612.18311},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.18311}
}
```

## 📄 License

This codebase is released under the [MIT License](LICENSE). Benchmark subsets in `benchmarks/openspec940/` remain subject to their respective upstream dataset licenses (GSM8K, MATH-500, MBPP, HumanEval, MMLU, ARC-Challenge, and C-Eval).
