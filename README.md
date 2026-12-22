<p align="center">
  <img src="assets/banner.png" alt="MoER — Routers Route Routers: Your MoE's Internal Router Is Secretly an External LLM Router" width="100%">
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
  <strong>English</strong> &nbsp;|&nbsp; <a href="README_zh.md">简体中文</a>
</p>

## MoER 1.1 · Eight-split experiments

**[Reproduction guide](reproduce.md) · [Main paper](reproduce.md#main-paper) · [Appendix](reproduce.md#appendix) · [Tables 2/5/7–11 audit report](logs/audit7_report.md) · [Original run excerpts](logs/runs/) · [Inspect individual outputs](logs/sample/first_20.jsonl) · [v1.1.0 traces](https://github.com/tAnGjIa520/MoER/releases/tag/v1.1.0) · [v1.2.0 audit traces](https://github.com/tAnGjIa520/MoER/releases/tag/v1.2.0)**

MoER reads the expert activations of a frozen mixture-of-experts model to estimate how well each candidate will answer a query. It can verify a returned answer and call a backup when confidence is low. Use the standalone cascade or add retrieval and verification to existing routers.

### Start with a real prediction

The repository bundles five folds of held-out OpenSpec ID predictions and router logs. After installation, replay them offline on CPU without API keys.

```bash
git clone https://github.com/tAnGjIa520/MoER.git
cd MoER
python -m pip install -e ".[dev]"
python scripts/reproduce.py --logs --output out/openspec.json
```

Replay all 44 folds across four benchmarks, each with ID and OOD splits. This command fetches the required archives, checks their hashes and produces per-split metrics and equal-weight means.

```bash
python scripts/reproduce.py --split all --download --logs --jobs 4 --output out/all.json
```

### Eight-split results

| Method | AIQ ↑ | S@BS ↑ | Sav95 ↑ | Reach |
|---|---:|---:|---:|---:|
| Best-Single | — | 78.11 | — | — |
| Query only · Emb-4B | 74.26 | 77.56 | 52.98 | 8/8 |
| Draft-4 Dense | 75.64 | 77.58 | 69.21 | 8/8 |
| 12 predictive routers · Base | 72.11 | 76.89 | 39.92 | 93/96 |
| ↳ + MoER retrieval | 75.51 | 78.09 | 68.82 | 96/96 |
| LLM Router | 66.60 | 72.05 | 7.1 | 5/8 |
| ↳ + MoER verification | 72.51 | 78.95 | 48.7 | 8/8 |
| Arch-Router-1.5B | 72.67 | 75.67 | 63.7 | 6/8 |
| ↳ + MoER verification | 75.56 | 80.00 | 70.6 | 8/8 |
| MoER Step 1 | 75.77 | 78.38 | 71.81 | 8/8 |
| MoER Single-MoE · T=3 | 77.50 | 80.30 | 80.70 | 8/8 |
| **MoER Multi-MoE · T=3** | **77.71** | **80.75** | **81.68** | **8/8** |

All scores are percentages on retrospective frontiers charging generation and verification. AIQ averages quality across budgets. S@BS measures quality at Best-Single cost. Sav95 averages savings where 95% of Best-Single quality is reachable. Reach counts those cases. Generative rows use cost-aware extensions. With a validation-selected 100% budget target, Multi-MoE spent 104.47% of Best-Single cost on average.

- [Retrieval](moer/retrieval.py) blends frozen router scores with outcomes of neighboring queries. Mean AIQ improves by 1.76–4.46 pp for all 12 configurations, with gains in 90 of 96 individual cells.
- [Verification](moer/retrieval.py) preserves the first choice. At low confidence it asks the highest-scoring alternative on the training fold. Ties retain the first answer.
- [Standalone routing](moer/cascade.py) makes up to three calls. Multi-MoE beats Best-Single at matched cost on eight splits by 2.64 pp on average.

[Split tables](results/eight_split/) · [Replay outputs](logs/replay/) · [Original OpenSpec answers](benchmarks/openspec940/openspec_worker_answers.jsonl)

### Versions and reproduction scope

This release uses RouterBench-36,481 and SPROUT-Full. For the seven-split [arXiv v1](https://arxiv.org/abs/2612.18311v1) results and ablations, `python scripts/reproduce_tables.py` reads historical JSON summaries. For Tables 2, 5, 7, 8, 9, 10, and 11 provenance and optional `v1.2.0` per-query trace recomputation, run `python scripts/verify_audit7_tables.py --table all` (or add `--download --data out/audit7_data`) and see [`logs/audit7_report.md`](logs/audit7_report.md) and [`results/audit7/`](results/audit7/). See [reproduce.md](reproduce.md) for per-query replay, refitting from OpenSpec expert traces, and coverage limits.

### Plug-in API with your own arrays and callbacks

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

### Extracting Frozen MoE `mlp.gate` Routing Features

```bash
# Query-side prefill S0 + short draft Sk (zero external calls)
python scripts/extract_routing_features.py \
    --mode query \
    --model Qwen/Qwen3-30B-A3B-Instruct-2507 \
    --input benchmarks/openspec940/openspec_1000_prompts.jsonl \
    --output out/query_qwen3_30b.npz \
    --draft-tokens 8

# Decode-free single-pass response routing (body_mean + end_16)
python scripts/extract_routing_features.py \
    --mode response \
    --model Qwen/Qwen3-30B-A3B-Instruct-2507 \
    --input benchmarks/openspec940/openspec_worker_answers.jsonl \
    --output out/resp_qwen3_30b.npz
```

---

## 📦 OpenSpec-940 Benchmark

We release the full **OpenSpec-940** benchmark and reproducibility manifest under [`benchmarks/openspec940/`](benchmarks/openspec940/README.md):
- **940 evaluation queries** (`188 × 5` domains: Math, Code, Science, Chinese, Logic/Constraint) + **60 reserved pilot probes**, built with deterministic seed `42` from pinned HuggingFace dataset commits.
- **100% deterministic binary verifiers** (`1,000/1,000` reference passes; `0/3,000` negative-control passes).
- Complete 5-model candidate responses (`Llama-3.1-8B`, `Mistral-Nemo-12B`, `Gemma-3-27B`, `GLM-4.7-Flash`, `LFM2-24B-A2B`), ground-truth labels `Y`, and active-FLOPs cost matrix `C`.

---

## 📝 Citation

The following entry cites the original arXiv v1 preprint.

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
