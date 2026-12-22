# Reproducing MoER 1.1

[Original run excerpts](logs/runs/) · [First 20 routing decisions](logs/sample/first_20.jsonl) · [OpenSpec answers](benchmarks/openspec940/openspec_worker_answers.jsonl) · [Eight-split tables](results/eight_split/) · [Downloadable traces](https://github.com/tAnGjIa520/MoER/releases/tag/v1.1.0)

The **eight-split study** extends the seven-split [arXiv v1](https://arxiv.org/abs/2612.18311v1). For the fastest check, clone this repository and run the bundled OpenSpec example offline after installation. To audit a particular choice, join its fold and test index to the numeric archive. To check how the verifier itself was built, refit on frozen OpenSpec expert traces.

中文快速入口：先看[原始运行日志节选](logs/runs/)和[逐题输出](logs/sample/first_20.jsonl)。安装后运行第一组命令即可离线复算 OpenSpec ID。第二组命令下载八划分记录并核对全部选模。第三组从冻结路由特征重新拟合，无需 GPU 或 API 密钥。文末列出旧版和新版的差别及未覆盖的实验。

## 1. Offline example

Use Python 3.10 or newer. Run from the repository root. The example uses all 940 held-out ID predictions across five folds.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m pytest -q
python scripts/reproduce.py --logs --output out/openspec.json
```

Expected Multi-MoE values are **74.42 AIQ, 77.98 S@BS, 92.82 Sav95 and 91.27 VerAUC**. The command checks file size and SHA-256, validates 6,580 selections and computes the metrics before reading the reference tables. It exits with an error on missing data, a digest mismatch or a metric discrepancy above 0.01 percentage points. [Expected console output for all splits](logs/replay/check.log).

## 2. Replay the eight splits

```bash
python scripts/reproduce.py --split all --download --logs --jobs 4 --output out/all.json
python scripts/reproduce.py --split rb36k_OOD --section predictive --output out/routers.json
```

Use fewer workers on memory-constrained hosts. The first command caches about 96 MB in `out/data/`. The second reuses that cache. To run without network access, place the [release files](https://github.com/tAnGjIa520/MoER/releases/tag/v1.1.0) in a directory and pass `--data DIR` without `--download`. Bundled sample files are used when absent from DIR. Check the [manifest](logs/assets.json) when mirroring files.

| Split prefix | ID rows | OOD rows | ID / OOD folds | Candidate models |
|---|---:|---:|---:|---:|
| `openspec` | 940 | 940 | 5 / 5 | 5 |
| `rb36k` | 36,481 | 36,481 | 5 / 8 | 6 |
| `xrb` | 3,729 | 8,217 | 1 / 13 | 6 |
| `sprout_full` | 6,637 | 6,637 | 1 / 6 | 6 |

Append `_ID` or `_OOD` to a prefix. The 100,062 evaluation rows include repeated questions across settings. SPROUT-Full uses the official test set. OOD pools the held-out predictions within each benchmark. The eight splits get equal weight.

| Section | Computation | Reference |
|---|---|---|
| `query` | Sweep model selection for Emb-4B, Draft-4 Dense and MoER Step 1 | [Draft-4](results/eight_split/per_split_8split.csv) and [cascade](results/eight_split/main_scale_up_cascade.csv) |
| `predictive` | Replay 12 frozen routers and the retrieval plug-in | [192 per-router rows](results/eight_split/predictive.csv) |
| `generative` | Sweep backup thresholds for LLM Router and Arch-Router. Also evaluate saved frozen policies at 50% and 100% targets | [Frontiers](results/eight_split/table_retrospective_per_split_8split.csv) and [frozen policies](results/eight_split/table_frozen_per_split_8split.csv) |
| `cascade` | Recompute Single and Multi T=3 frontiers, billed verification and mean within-model VerAUC | [Cascade](results/eight_split/main_scale_up_cascade.csv) |

In JSON, each `methods` vector contains AIQ, S@BS, Sav95 and, for the two cascades, VerAUC. A missing Sav95 means the target was unreachable. The mean excludes unreachable cases and reports coverage. Frozen vectors contain score and realized cost as a percentage of Best-Single cost. All displayed metrics use percentage units.

**Expected cross-checks.** Predictive mean AIQ increases from 72.11 to 75.51, with 12/12 router means improving and 90/96 individual cells improving. Multi-MoE achieves 77.71 AIQ, 80.75 S@BS, 81.68 Sav95 and 85.59 VerAUC. Best-Single averages 78.11.

**Cost interpretation.** Retrospective AIQ integrates the interpolated score over budgets from the cheapest fixed model to Best-Single. S@BS evaluates that curve at Best-Single cost. Sav95 measures the savings at 95% of Best-Single quality. Generation and verification are charged here. The generative extensions use flat endpoint extrapolation for uncovered budgets. Consult the zero-left and coverage columns in the frontier CSV. LLM Router uses five cost preferences. Arch-Router maps the same intent output to 61 cost policies. These extensions are specific to this study. The 81.68% saving is retrospective. With a validation-selected 100% target, Multi-MoE realized 104.47% cost on average in the [separate deployment evaluation](results/eight_split/main_scale_up_prospective.csv).

## 3. Refit from the OpenSpec routing bank

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/refit_openspec.py --download
python scripts/refit_retrieval.py --download
python scripts/refit_openspec.py --split openspec_OOD --download
python scripts/refit_retrieval.py --split openspec_OOD --download
```

The first script reconstructs the query vector from prefill and draft distributions, checks it against the cached vector, then fits the response whitening and landmark kernel separately inside each of five training folds. The second fits quality blending and cost shrinkage on training-fold out-of-fold base scores for all 12 routers. This step uses training grades. Each script compares held-out predictions with the release archive. For the numerical reconstruction we used Python 3.10, NumPy 2.2.6, SciPy 1.15.3 and scikit-learn 1.7.2. Linear algebra libraries can affect the final decimals.

- `openspec_gates.npz` contains 940 IDs, Qwen prefill and draft-8 routing probabilities, the draft lengths, the cached query representation and both backbones' body and final-16 response routing statistics. The response tensors have axes query, candidate, layer and expert. This adds about 180 MB.
- `openspec_base_oof.npz` contains 12 × 752 × 5 training scores per fold in ascending training-index order, adding about 3 MB. It lets you refit the plug-in without retraining base routers.
- The public [feature extractor](scripts/extract_routing_features.py) supports new inputs. Its output depends on checkpoint, precision, template and decoding choices. The refit commands start from archived frozen statistics, so they require no model weights.

## Inspect one decision

```python
import gzip, json
import numpy as np
from pathlib import Path

sample = Path("logs/sample")
with gzip.open(sample / "openspec_ID.jsonl.gz", "rt") as stream:
    row = json.loads(next(stream))
with np.load(sample / "openspec_ID.npz", allow_pickle=False) as bank:
    i, = np.flatnonzero((bank["fold_ids"] == row["fold"]) &
                        (bank["te_idx"] == row["te_idx"]))
    m = row["selection"]
    print(row["raw_output"], bank["models"][m], bank["Y_te"][i, m], bank["C_te"][i, m])
```

Each JSONL record carries the original fold, test index, routing mode, operating-point index, raw output and zero-based selected model. The release includes 700,434 decisions. We retained model IDs and short intent strings. We withheld 556 free-form or noncanonical strings, marked `null`, while preserving their selected indices. The log check validates the index join and every saved selection. It does not regenerate the text or reparse missing strings.

## Evidence and limits

- [Run logs](logs/runs/) retain selected lines of the original runs. Machine paths, device identifiers, process details, private prompts and unrelated output are excluded. [Source digests](logs/source_sha256.json) fingerprint the original files where available. The public excerpts and archives have different bytes. [Replay outputs](logs/replay/) were generated later.
- Each split NPZ contains `te_idx`, `fold_ids`, model and router names, quality `Y_te`, realized cost `C_te`, per-router `base_p` and `plugin_p`, cost forecasts, first and backup choices, verifier arrays and frozen outcomes. Router tensors use router × row × model. OpenSpec costs use active-compute units. The other three benchmarks use estimated serving cost. The script normalizes within each split.
- For RouterBench and SPROUT, cascade fields come from archived fold predictions. For OpenSpec and xRouteBench, `p`, `h`, `Single_*` and `Multi_*` are reconstructed from archived features. The historical query-only candidate grid inside these frontiers used 70 positive penalties for OpenSpec and xRouteBench and 180 for RouterBench and SPROUT, plus zero. Draft-4 and the predictive comparisons use 180 positive penalties.
- The code replays the methods listed above. The CSVs also contain other published controls. Retraining every baseline, rerunning every upstream model, independently grading third-party outputs and regenerating all appendix experiments are outside this replay. No third-party benchmark prompt or candidate-answer texts are added to the eight-split archives.
- **Known discrepancy in v1 Figure 2.** The illustrated answers to `os-faffccb4e3899c7e8e3f` are in the OpenSpec logs. The two printed verifier scores 0.66 and 0.91 could not be traced to this run. The reconstructed ID Single-MoE scores are approximately 0.8114 and 0.9757. The illustrative scores are excluded from all calculations.
- For the [historical seven-split experiment map](experiments/README.md), `python scripts/reproduce_tables.py` reads archived summaries. Table 2 still uses RouterBench-2K and SPROUT-Hard ID. The eight-split replay is distinct from that evaluation.
