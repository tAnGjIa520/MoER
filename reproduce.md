# Reproducing MoER by figure and table

[Main paper](#main-paper) · [Appendix](#appendix) · [Evidence and limits](#evidence-and-limits) · [Tables 2/5/7–11 audit report](logs/audit7_report.md) · [Original run excerpts](logs/runs/) · [First 20 decisions](logs/sample/first_20.jsonl) · [v1.1.0 traces](https://github.com/tAnGjIa520/MoER/releases/tag/v1.1.0) · [v1.2.0 audit traces](https://github.com/tAnGjIa520/MoER/releases/tag/v1.2.0)

This guide uses the figure and table numbers of the extended revision. For **Table 1**, pass `--cost external` with the current code and the v1.1.0 traces. **Legacy** entries preserve the earlier protocols and their audit records. The [arXiv v1](https://arxiv.org/abs/2612.18311v1) paper has different numbering and evaluation sets. For a first check, go to [Table 1](#table-1) and run the offline example.

中文导航按修订稿中图表出现的顺序排列。先看[正文](#main-paper)，再看[附录](#appendix)。[表 1](#table-1) 可从逐题记录复算主要结果，[表 2](#table-2) 和[表 8](#table-8) 提供八划分消融汇总，另保留历史七划分审计，[表 14](#table-14) 单列验证集选参后的实际开销。每项都注明了公开材料能支持的核验范围。

| Section | In reading order |
|---|---|
| Main paper | [Fig. 1](#figure-1) · [Fig. 3](#figure-3) · [Fig. 4](#figure-4) · [Fig. 5](#figure-5) · [Table 1](#table-1) · [Table 2](#table-2) · [Fig. 6](#figure-6) |
| Appendix | [Table 3](#table-3) · [Table 4](#table-4) · [Table 5](#table-5) · [Fig. 7](#figure-7) · [Fig. 8](#figure-8) · [Table 6](#table-6) · [Table 7](#table-7) · [Table 8](#table-8) · [Table 9](#table-9) · [Table 10](#table-10) · [Table 11](#table-11) · [Table 12](#table-12) · [Table 13](#table-13) · [Table 14](#table-14) · [Table 15](#table-15) · [Table 16](#table-16) |

## Setup

Run all commands from the repository root with Python 3.10 or newer. The snippets use a POSIX shell. No GPU or API key is needed for the checks below.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m pytest -q
```

**Replay** computes metrics from saved predictions. **Refit** estimates parameters again from archived features and training grades. **Summary** reads or aggregates saved results. **Redraw** renders a plot from those results. **Partial** identifies missing inputs or unresolved discrepancies.

For **historical Tables 2, 5, 7, 8, 9, 10, and 11**, the `v1.2.0` audit supplement adds compact sanitized records under [`results/audit7/`](results/audit7/), a SHA-256 manifest ([`logs/audit7_assets.json`](logs/audit7_assets.json), [`logs/audit7_SHA256SUMS`](logs/audit7_SHA256SUMS)), an [audit report](logs/audit7_report.md), and [`scripts/verify_audit7_tables.py`](scripts/verify_audit7_tables.py). Every cell uses one of four provenance labels: `original_log`, `recomputed_from_archived_features`, `summary_only`, or `billing_assumption`. Release `v1.1.0` is untouched; optional full trace recomputation downloads four `.tar.gz` archives (`48.16 MB` compressed) from **`v1.2.0`**.

## Main paper

### Figure 1

**Routing paradigms · Diagram.** Compare the initial model choice, answer verification and escalation in [retrieval](moer/retrieval.py), [the verification bank](moer/bank.py) and [the cascade](moer/cascade.py). There is no statistic to recompute. The [teaser renderer](experiments/plotting/render_fig1_teaser_page1.py) draws an earlier design.

### Figure 3

**Query separation, neighbor agreement and model style · Summary.**

- **a–b**. Select the OpenSpec rows with `pca64_cos_fig3_exact` in the [silhouette audit](results/eight_split/xrb_code_dedup_60perclass_20seed.csv). The MBPP / HumanEval scores are **0.1005** for Emb-4B and **0.7201** for prefill routing. These use cosine distance after centering and PCA to 64 dimensions. The 2D t-SNE coordinates are for display. The xRouteBench Code rows are a separate check.
- **c–d**. The [neighbor audit](results/table1_crossquery_audit.json) stores nearest-five agreement, farthest-five agreement and 15-neighbor AUROC in that order. Keep the answering model fixed across queries. Use `q_moe_s0` for prefill and `q_moe_s04` for the short draft.
- **e–f**. In the [style audit](results/obs3_fast_verified.json), compare `hel` with `hel_ds` for the same scout. The [plotting source](experiments/plotting/plot_obs1_obs3_combined.py) also needs unreleased feature caches to regenerate the scatter plots.

```bash
grep '^OpenSpec.*pca64_cos_fig3_exact' results/eight_split/xrb_code_dedup_60perclass_20seed.csv
python - <<'PY'
import json
from statistics import mean
rows = json.load(open("results/table1_crossquery_audit.json"))
for name, r in rows.items():
    print(name, r["q_emb"], r["q_moe_s0"], r["q_moe_s04"])
print("Response AUROC gain (pp)", mean(r["r_moe"][2] - r["r_emb"][2] for r in rows.values()))
s = json.load(open("results/obs3_fast_verified.json"))["openspec"]["scouts"]["qwen3_30b_a3b"]
for key in ("hel", "hel_ds"):
    print(key, s["modes"][key])
PY
```

### Figure 4

**Layer depth and cross-model correctness · Partial.** Panel **a** needs token-level entropy. The released response averages cannot recover it. Inspect the 128-query pair comparisons for **b** in the [response audit](results/audit_resp_obs23_lomo_pairwise.json). For **c**, read the [layer curves](results/obs2_layer_curves.json) with both the target query and answering model excluded. The raw response embedding reference is about **72.20%**. The [full renderer](experiments/plotting/plot_obs2_resp_capability.py) requires additional research caches.

```bash
python - <<'PY'
import json
pairs = json.load(open("results/audit_resp_obs23_lomo_pairwise.json"))["part_c_openspec_obs2"]
for name, r in pairs.items():
    if "mlp.gate" in name:
        print(name, r["c11"], r["c10"], r["c00"])
curves = json.load(open("results/obs2_layer_curves.json"))["openspec"]
print("Emb-4B", curves["emb_resp_raw"]["db_mac"])
for model in ("qwen3_30b_a3b", "gemma4_26b_a4b"):
    print(model, max(curves[model]["db_mac"]))
PY
```

### Figure 5

**Cost–score frontiers · Redraw.** Use the [seven-split curves](results/occam_final_paper_results.json) and the [Avengers-Pro comparison](results/avengers_pro_pareto_curves.json). Panels a–d show OpenSpec OOD, RouterBench-2K ID, xRouteBench OOD and SPROUT-Hard ID, respectively. The horizontal axis measures generation and verification costs relative to Best-Single.

```bash
python experiments/plotting/plot_sec5_experiments.py
```

Open `figures_out/fig_exp2_pareto.pdf`. The same command writes Figure 6 and an additional historical plug-in plot.

### Table 1

**Main results · Eight splits · Replay and OpenSpec refit.** First check the bundled OpenSpec ID sample offline. It covers 940 held-out predictions across five folds.

```bash
python scripts/reproduce.py --cost external --logs --output out/openspec.json
```

Expect **75.80 AIQ, 78.09 S@BS, 92.82 Sav95 and 91.27 VerAUC** for Multi-MoE. The command checks file size and SHA-256, validates 6,580 selections and computes metrics before reading the reference tables. Missing inputs, digest mismatches or metric discrepancies above 0.01 percentage points cause an error.

#### Replay all eight splits

```bash
python scripts/reproduce.py --cost external --split all --download --logs --jobs 4 --output out/all.json
python scripts/reproduce.py --cost external --split rb36k_OOD --section predictive --output out/routers.json
```

The first command caches about 96 MB in `out/data/`. Reduce `--jobs` on smaller machines. The second reuses that cache. For offline use, put the [release files](https://github.com/tAnGjIa520/MoER/releases/tag/v1.1.0) in a directory and pass `--data DIR` without `--download`. The loader falls back to bundled sample files. See [Table 4](#table-4) for split names and [the recorded console output](logs/replay/external.log) for a complete check.

| Table block | Replay section and expected result | Source |
|---|---|---|
| Best-Single and query-only | `query` gives Best-Single **78.11** and Draft-4 Dense **75.64 AIQ**. The replay's `Query only` is `QueryOnly_Emb4B_0Train_T1` at **74.26**. The printed Emb-4B row uses `QueryOnly_Emb4B_RBF_T1` at **74.64**, available as a summary. | [Draft-4](results/eight_split/per_split_8split.csv) · [Both Emb-4B variants](results/eight_split/main_scale_up_cascade.csv) |
| Predictive routers | `predictive` replays all 12 base routers and retrieval variants. Mean AIQ goes from **72.11 to 75.51**. All 12 router means and 90 of 96 cells improve. The Jensen control is outside this replay. | [192 rows](results/eight_split/predictive.csv) · [Controls](results/eight_split/main_scale_up_12router_plugin.csv) |
| Generative routers | `generative` replays the fixed first choices and sweeps backup thresholds. AIQ rises from **66.60 to 72.87** for LLM Router and **72.67 to 75.80** for Arch-Router. | [Verified arms](results/eight_split/external_only.csv) · [Unverified baselines](results/eight_split/table_retrospective_per_split_8split.csv) |
| Cascades | `cascade` replays the two standalone cascades. Multi-MoE T=3 gives **78.32 AIQ, 80.79 S@BS, 85.34 Sav95 and 85.59 VerAUC**. The other cascading baselines are summaries. | [External-only results](results/eight_split/external_only.csv) |

In `out/all.json`, `per_split` and `mean` store each setting and the aggregate. The `methods` vectors contain AIQ, S@BS, Sav95 and, for the two cascades, VerAUC. AIQ integrates the interpolated score from the cheapest fixed model to Best-Single. S@BS evaluates the frontier at Best-Single cost. Sav95 averages savings where 95% of Best-Single quality is reachable. Check coverage alongside the mean.

LLM Router uses five cost preferences. Arch-Router maps the same intent to 61 cost policies. These study-specific extensions use flat endpoint extrapolation for uncovered budgets. The [historical coverage CSV](results/eight_split/table_retrospective_macro_8split.csv) also reports zero-left estimates for the earlier billing protocol. In [external_only.csv](results/eight_split/external_only.csv), `llm` and `arch` include the verification plug-in. The `Single` and `Multi` rows use up to three calls.

#### Cost and averaging conventions

- `--cost external` counts every external candidate call, even if its answer is discarded. It excludes local query processing and verification, and sets the estimated verification fee to zero when ranking backups. The verifier still selects answers. Each split uses either the OpenSpec active-FLOPs proxy or USD. Normalize within a split before averaging across splits.
- The retrospective frontiers use test outcomes to score policies and interpolate between evaluated budgets. The 85.34% figure averages savings across all eight splits. Use `mean.methods` for full precision and `mean.display_sav95` for the printed savings, which round each split to two decimals before averaging reachable splits. For Arch-Router without the plug-in this gives 63.71 over six splits, compared with 63.72 when rounding only at the end.
- `--cost legacy` (the backward-compatible default) uses the original assumed verification rates. It reproduces **77.71 / 80.75 / 81.68** for Multi-MoE and includes archived frozen decisions. The external mode leaves `frozen` empty because the stored policies used different fees.
- The revised [verification overhead](results/eight_split/verification_costs.csv) and [frozen policies](results/eight_split/frozen_costs.csv) use measured H200 fees on the USD benchmarks. See [Table 10](#table-10) and [Table 14](#table-14) for those separate analyses.

#### Check the Jensen control from archived summaries

Use the two [Table 7](#table-7) archives for OpenSpec and xRouteBench. Take the other four settings from the [expanded benchmarks](results/eight_split/main_scale_up_12router_plugin.csv). Exclude the extra OOD macro rows. Average reachable savings within each split before averaging the eight splits. Expect **73.43 AIQ, 76.92 S@BS and 50.79 Sav95**.

```bash
python - <<'PY'
import csv, json
from statistics import mean
files = ("moer_capmap_v3_10router_plugin_results", "sota_2026_bases_plugin_results")
archives = [json.load(open(f"results/{name}.json")) for name in files]
values = []
for b in ("openspec", "xrb"):
    for regime in ("ID", "OOD"):
        rows = [r["ctrl_emb_jenc"] for d in archives
                for r in d[b]["splits"][regime]["routers"].values()]
        assert len(rows) == 12
        values.append([mean(r[k] for r in rows if r[k] is not None)
                       for k in ("aiq_bs", "acc_at_bs_cost", "save_95bs")])
for r in csv.DictReader(open("results/eight_split/main_scale_up_12router_plugin.csv")):
    if r["condition"] == "Ctrl_Emb4B_JenC" and not r["split"].endswith("_macro"):
        values.append([float(r[k]) for k in ("aiq_bs", "acc_at_bs_cost", "save_95bs_mean")])
assert len(values) == 8
print([round(mean(col), 2) for col in zip(*values)])
PY
```

#### Refit the OpenSpec components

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

### Table 2

**Current eight-split ablations · Summary.** [Split metrics](results/eight_split/ablation_by_split.json) use the external-call protocol. The following snippet aggregates the seven rows of Table 2 in order. The same file contains the extended ablations in Table 8. Full refitting requires additional feature caches.

```bash
python - <<'PYTHON'
import json
from decimal import Decimal, ROUND_HALF_UP
rows = json.load(open("results/eight_split/ablation_by_split.json"), parse_float=Decimal)
assert len(rows) == 8
for name in ("CheapFirst", "BodyOnly3", "NoZCA3", "Single2", "Multi2", "Single3", "Multi3"):
    values = [r[name] for r in rows.values()]
    cols = ("ver_auc", "aiq_bs", "acc_at_bs_cost", "sav95")
    print(name, *[(sum(v[k] for v in values) / len(values)).quantize(
        Decimal(".01"), rounding=ROUND_HALF_UP) for k in cols])
PYTHON
```

**Legacy key ablations · Seven-split (`tab:exp-ablation`) · `recomputed_from_archived_features`.** This table retains RouterBench-2K and SPROUT-Hard ID only (`42/42` folds: `openspec` 5+5, `rb2k_full6` 5+8, `sprout_hard` 5 ID, `xrb` 1+13; `Qwen3.6-35B-A3B` is not shown in Tables 2, 8, 9, or 10). Check the compact diff table offline or pass `--download` to fetch `audit7_occam_per_query_traces.tar.gz` (`23.13 MB`) from [`v1.2.0`](https://github.com/tAnGjIa520/MoER/releases/tag/v1.2.0) and recompute VerAUC directly from `per_query_traces/*.npz`.

```bash
python scripts/verify_audit7_tables.py --table 2
python scripts/verify_audit7_tables.py --table 2 --download --data out/audit7_data
python scripts/reproduce_tables.py
```

Look for **75.01 AIQ, 78.38 S@BS, 79.8 Sav95 and 84.95 VerAUC** for Multi-MoE T=3 (4/7 rows match `0.00` exact against [`results/occam_final_paper_results.json`](results/occam_final_paper_results.json) and the paper). Preserved verbatim tiny diffs in [`table02_exp_ablation_diff.csv`](results/audit7/tables02_08_09_10_occam/table02_exp_ablation_diff.csv): `CheapFirst_Occam_1MoE` (`Sav95 67.3 vs 67.6`, `-0.3 pp`), `MoER_MultiMoE_O2_NoZCA` (`AIQ 74.65 vs 74.67`, `OOD 71.95 vs 72.00`, `Sav95 77.9 vs 78.9`, `-1.0 pp`), and `MoER_SingleMoE_O2` (`OOD 72.48 vs 72.47`, `S@BS 77.93 vs 77.94`). `scripts/reproduce_tables.py` prints the historical JSON summary. *(The revision labels Table 2 `tab:exp-ablation`, not `tab:cascade-ablation`.)*

### Figure 6

**Onboarding, readouts and latency · Redraw.** Generate `figures_out/fig_exp3_lomo_controls.pdf` with the same script as Figure 5.

```bash
python experiments/plotting/plot_sec5_experiments.py
```

| Panel | Inputs and check |
|---|---|
| a | [Newcomer results](results/moer_lomo_v2_results.json) underlie the four settings in [Table 11](#table-11). |
| b | [Same-forward readouts](results/qwen3_30b_standalone_internals_eval.json) give overall and OOD verifier AUROC in [Table 16](#table-16). |
| c | [Timing traces](results/sprint11a_latency.json) give batch-one solo timings in [Table 5](#table-5). |

## Appendix

### Table 3

**Related work · Literature comparison.** Check each row against the cited method's inputs, supervision and decision stage. The MoER row maps to [retrieval](moer/retrieval.py), [verification](moer/bank.py) and [escalation](moer/cascade.py). This is a qualitative classification with no numerical run.

### Table 4

**Benchmark specifications · Archive inspection.** Append `_ID` or `_OOD` to a prefix for `--split`. The [manifest](logs/assets.json) lists filenames, byte counts and checksums. The snippet lists candidate names and counts held-out rows and folds for each available archive. It covers OpenSpec ID offline and all eight settings after the [full download](#replay-all-eight-splits).

```bash
python - <<'PY'
import numpy as np
from pathlib import Path
for b in ("openspec", "rb36k", "xrb", "sprout_full"):
    for regime in ("ID", "OOD"):
        name = f"{b}_{regime}.npz"
        p = Path("out/data") / name
        if not p.exists():
            p = Path("logs/sample") / name
        if not p.exists():
            print(name, "not downloaded")
            continue
        with np.load(p, allow_pickle=False) as z:
            print(name, len(z["te_idx"]), len(set(z["fold_ids"])), z["models"].tolist())
PY
```

| Split prefix | ID rows | OOD rows | ID / OOD folds | Candidate models |
|---|---:|---:|---:|---:|
| `openspec` | 940 | 940 | 5 / 5 | 5 |
| `rb36k` | 36,481 | 36,481 | 5 / 8 | 6 |
| `xrb` | 3,729 | 8,217 | 1 / 13 | 6 |
| `sprout_full` | 6,637 | 6,637 | 1 / 6 | 6 |

The **100,062 evaluation rows across 44 folds** include repeated questions across settings. SPROUT-Full has 43,965 usable rows, of which 6,637 form the official test set. Within each benchmark, OOD pools held-out predictions. The eight split means receive equal weight. The Prefix-4 pool is separate and uses five RouterBench models.

### Table 5

**Revised verification charges.** The [H200 measurements](results/eight_split/h200_timing.csv) use random-arrival batches of 16. Read `end_to_end_no_cpu_ms_per_ans_mean` for the three USD benchmarks averaged equally. The Emb-4B, Qwen3 and co-resident dual verifier take 12.55, 30.50 and 65.29 ms per answer. Convert milliseconds to USD by multiplying by 3.50 / 3,600,000. Table 1 excludes these fees.

**Legacy measured workloads (`tab:app-workloads`) · `original_log` (8 rows) + `billing_assumption` (3 rows).** Sanitized raw timing excerpts and the full provenance ledger live under [`results/audit7/table05_workloads_latency/`](results/audit7/table05_workloads_latency/) (`phase3_latency_excerpt.json`, `sprint11a_latency_excerpt.json`, `layer2_2prefix_reference.json`, and `table05_provenance_and_diff.csv`).

```bash
python scripts/verify_audit7_tables.py --table 5
```

- **Top 4 & bottom 4 rows (`original_log`)**: match the original RouterBench-64 (`phase3/latency.json`, SHA-256 `1c63dd79...`) and OpenSpec-32 (`sprint11a_latency.json`, SHA-256 `d5317cb7...`, historical GPU log) timings to **`0.0` 1-dp diff** (`9.8/22.5, 15.3/43.4, 25.3/184.1, 35.2/328.4 ms`; `20.9/29.8, 99.6/68.4, 299.5/231.9 ms, 10.5/9.6 s`). Top-4 `calc_usd_x1e5` in the CSV uses 1-dp-rounded `paper_b16_ms`; raw `e2e_ms` at `$3.50/hr` yields `0.9524 / 1.4859 / 2.4639 / 3.4202` (identical 2-dp paper USD: `0.95 / 1.49 / 2.46 / 3.42`).
- **Middle 3 rows (`billing_assumption`)**: **`6.0 ms`** (Emb-4B 64-tok solo verifier), **`10.3 ms`** (Qwen3-30B-A3B 1024-tok solo), and **`10.3 + 10.8 = 21.1 ms`** (Multi-MoE solo) have **no recoverable raw benchmark timing logs**. They are hardcoded billing constants (`$3.50/3600` per second) in the legacy cascade scripts; one legacy code comment overclaimed `"exact measured H200 10.8 ms"` without an underlying timing JSON. The four-stream `decisive2` rows supply the pair timings in [Table 13](#table-13).

### Figure 7

**Current depth results · Summary.** Use the [split metrics](results/eight_split/ablation_by_split.json) with keys Single1–4 and Multi1–4.

**Legacy hop depth and verifier comparisons · Redraw.** Render `figures_out/fig_app_multihop_occam.pdf` from the [seven-split suite](results/occam_final_paper_results.json). Compare T=1 through T=4 in a–b and the verifier families from [Table 8](#table-8) in c.

```bash
python experiments/plotting/plot_fig_app_occam_multihop.py
```

### Figure 8

**Backbone scaling · Redraw.** Render `figures_out/fig_exp_scaling.pdf` from the [scaling results](results/model_scaling_results.json). Use active parameters on the horizontal axis. The query, controlled verification and cascade panels use different measurements. [Table 15](#table-15) explains the comparison.

```bash
python experiments/plotting/plot_model_scaling.py
```

### Table 6

**Implementation settings · Configuration check.** Read `config` in the [historical suite](results/occam_final_paper_results.json) and [extra baselines](results/extra_cascading_baselines_results.json). Inspect the [replay code](moer/replay.py) for the released inference rules. The original training launchers have additional dependencies described in the [historical script map](experiments/README.md).

```bash
python - <<'PY'
import json
for run in ("occam_final_paper_results", "extra_cascading_baselines_results"):
    print(run, json.load(open(f"results/{run}.json"))["config"])
PY
```

### Table 7

**Historical plug-in and Prefix-4 (`tab:exp-plugin`) · Mixed: `original_log` + `recomputed_from_archived_features` + `summary_only`.** Compact diffs and macro tables live under [`results/audit7/table07_plugin_12router_prefix4/`](results/audit7/table07_plugin_12router_prefix4/), reusing [`results/grand_slam_results.json`](results/grand_slam_results.json) (SHA-256 `3b9e7580...`). Optional `--download` fetches `audit7_table07_per_query_12router.tar.gz` (`8.97 MB`, 5 split NPZs) and `audit7_table07_retained_plain_swap_base.tar.gz` (`15.12 MB`, 84 retained NPZs) from [`v1.2.0`](https://github.com/tAnGjIa520/MoER/releases/tag/v1.2.0).

```bash
python scripts/verify_audit7_tables.py --table 7
python scripts/verify_audit7_tables.py --table 7 --download --data out/audit7_data
```

- **Left block (12 predictive routers × 7 splits = 84 cells; Table 1 evaluates a different retrieval plug-in)**: `84/84` retained `plain_swap/base` NPZs (`original_log`, `81/84` exact `0.00 pp`, 3 `CARROT / HybridLLM` cells `0.01–0.06 pp`); **`60/84`** full `Base/Ctrl/0-Emb` cells recomputed (`openspec`, `xrb`, `sprout_hard`: deterministic routers match `0.00–0.05 pp`; stochastic/KMeans drift preserved verbatim in [`table07_left_84cells_diff.csv`](results/audit7/table07_plugin_12router_prefix4/table07_left_84cells_diff.csv) — `RouterDC` max `-1.09/+0.72 pp`, `UniRoute` max `+0.91/+0.84 pp`, `Avengers-Pro (raw)` max `+0.61 pp`); **`24/84`** (`rb2k_full6` Ctrl/0-Emb) are **`summary_only`** (multi-GB local-only `phase3` shards). Note: revision prose cites `Sav95%` gains of `+10.2..+22.5 pp`, while subtracting printed rounded Table 7 cells gives `+10.1..+22.4 pp`.
- **Right block (Prefix-4, 60 configs, `45,638` unique queries = `940 + 36,481 + 8,217`; split eval sum `55,779`)**: historical summary matches `grand_slam_results.json` `0.00 pp` (`Emb-4B +0.45`, `Dense-7B +1.79`, `MoE-4 +2.40`, **`58/60` wins**). OpenSpec replay (**`20/60`** configs in [`table07_right_prefix4_openspec_recomp_diff.csv`](results/audit7/table07_plugin_12router_prefix4/table07_right_prefix4_openspec_recomp_diff.csv)) matches `0.00–0.11 pp` on 8/10 deterministic routers (`JiSi openspec_id d25 +0.21`), while `RouterDC openspec_ood` recomputes to **`+2.66 pp`** vs historical `-0.21 pp` (20/20 vs 19/20 wins) and `RouterBench MLP` shifts `-1.07` (`emb4`) / `-0.75` (`moe4`). The remaining **`40/60`** (`rb36k`/`xrb`) configs are **`summary_only`** (local-only ~5.2 GB Prefix-4 caches).

### Table 8

**Current eight-split ablations · Summary.** Use the [Table 2 snippet](#table-2) with additional keys `Emb3`, `Single1`, `NoQuery`, `NoModelCenter`, `UnitBW`, `NW`, `NCA` and `Linear`. For OOD AIQ, average the four splits containing `_OOD`.

**Legacy full ablations (`tab:app-ablation`) · Seven-split · `recomputed_from_archived_features`.** Rebuilt from the same 42/42 per-query traces as [Table 2](#table-2). See [`table08_app_ablation_diff.csv`](results/audit7/tables02_08_09_10_occam/table08_app_ablation_diff.csv).

```bash
python scripts/verify_audit7_tables.py --table 8
python scripts/verify_audit7_tables.py --table 8 --download --data out/audit7_data
```

**11/15 rows match `0.00` exact**; the same three tiny diffs from [Table 2](#table-2) appear plus `MoER_MultiMoE_O3_Linear` (`VerAUC 84.45 vs 84.42`, `+0.03 pp`; `AIQ 74.90 vs 74.91`, `-0.01 pp`). All 15 rows' VerAUCs recomputed from `per_query_traces/*.npz` (2-dp per split before 7-split mean) match the delivered CSV to `0.000000 pp`.

### Table 9

**Frozen policies and paired intervals (`tab:app-prospective`) · Seven-split · `recomputed_from_archived_features`.** Offline checks inspect [`table09_app_prospective_diff.csv`](results/audit7/tables02_08_09_10_occam/table09_app_prospective_diff.csv), [`table09_app_prospective_macro.csv`](results/audit7/tables02_08_09_10_occam/table09_app_prospective_macro.csv), and [`table09_paired_bootstrap_cis.json`](results/audit7/tables02_08_09_10_occam/table09_paired_bootstrap_cis.json). Passing `--download --data out/audit7_data` recomputes all frozen scores and all **126 paired bootstrap 95% CIs** (`2,000` resamples, `seed=42`) directly from `prosp__*` arrays in `audit7_occam_per_query_traces.tar.gz` (`v1.2.0`).

```bash
python scripts/verify_audit7_tables.py --table 9
python scripts/verify_audit7_tables.py --table 9 --download --data out/audit7_data
```

- **12/14 rows match `0.00` exact** and **`t95` macro matches exact** (`1M 68.54%@11.4% 3/7`, `MM 68.46%@11.5% 2/7`, `Emb_RBF 68.73%@15.9% 3/7`). From-scratch float64 recomputation matches delivered CSV metrics to `0.000000 pp` and **125/126** bootstrap CIs to `0.00` (1 IEEE-754 exact-half tie: `100bs rb2k_full6_ID MM vs_BestSingle` upper `1.955000002` rounds to `1.96` vs JSON `1.95`).
- **Verbatim boundary flips**: `50bs sprout_hard_ID 1M` gives `83.52%@48.6%` vs `83.55%@49.2%` (`esc2/esc3 74.4/28.1` vs `75.8/28.4`, `Adap_vs_Rand [2.24, 1.82, 2.70]` vs `[2.21, 1.80, 2.65]`), shifting the `50bs 1M` macro row to `76.3702%@57.34%` (`e2=56.67`, `e3=22.92`, `d_bs=+1.1351`, `d_emb=+2.4131`) vs paper `57.4%`, `56.9/23.0`, `+1.14`, `+2.42`. `100bs xrb_OOD 1M` gives `77.92` vs `77.93` (`vs_BS [0.57, 0.02, 1.12]` vs `[0.58, 0.02, 1.13]`, `Adap_vs_Rand [2.05, 1.74, 2.38]` vs `[2.07, 1.75, 2.39]`). Negative CIs vs Best-Single (`rb2k_full6_OOD`, `xrb_ID 50bs`, `xrb_OOD 50bs`) and non-significant `openspec_OOD 100bs Adap_vs_Rand [-0.13, +0.94]` are preserved verbatim. For eight-split deployment results, see [Table 14](#table-14).

### Table 10

**Revised eight-split comparison.** For Multi-MoE the [measured-cost summary](results/eight_split/verification_costs.csv) gives 77.99% savings with verification and 75.73% with both verification and query processing. Panel B uses [the eight-split summaries](results/eight_split/ablation_by_split.json) including `Emb64` and `MoE64`.

**Legacy end-to-end costs and attribution (`tab:app-cend`) · Seven-split · `recomputed_from_archived_features`.** Compact tables live in [`table10_panelA_cend_diff.csv`](results/audit7/tables02_08_09_10_occam/table10_panelA_cend_diff.csv) and [`table10_panelB_controls_diff.csv`](results/audit7/tables02_08_09_10_occam/table10_panelB_controls_diff.csv).

```bash
python scripts/verify_audit7_tables.py --table 10
python scripts/verify_audit7_tables.py --table 10 --download --data out/audit7_data
```

- **Panel A (`C_end`)**: `0.0%` exact across all 7 splits + `MEAN_7` (**`60.8%` Emb-4B Query-Only, `77.2%` Single-MoE, `77.3%` Multi-MoE**; prose `59.4%` matches `Emb4B_Occam_O2_T3` `C_end`), and `frac_ans_gt_64tok_pct` matches `57.5, 33.5, 51.7, 45.1, 92.1`. **Forensic catch #1**: the printed `Break-Even C_q` column displays **`MoER_SingleMoE_O2_T3` (`1M`)** (`9.7x–188.7x`), not `Multi-MoE` (`9.9x–188.7x`). Note: the CSV's `breakeven_note` states `"matches occam 1M exactly"`, though `xrb_ID` is **`247 ms`** recomputed vs **`246 ms`** in `occam_final_paper_results.json` (`+1 ms` rounding). `Emb4B_v2_QueryOnly` has no saved prediction array inside `per_query_traces/*.npz`.
- **Panel B (64-tok & Query-Only controls)**: **Forensic catch #2**: the printed `Emb-4B (64-tok, 2560d)` row corresponds to **`Ctrl64_Emb4B_Diff`** (`VerAUC 70.37 vs 70.36`, `AIQ 73.33`, `S@BS 75.90`, `Sav95 74.1`), **not** `Ctrl64_Emb4B_Resp` (`68.98`, `73.33`, `76.02`, `74.0`). Both rows are retained verbatim. Passing `--data` recomputes Panel B VerAUCs and `ans_tok > 64` fractions directly from the `v1.2.0` traces.

### Table 11

**Leave-one-model-out onboarding (`tab:app-lomo`) · Four splits · `recomputed_from_archived_features` + `summary_only` (RB-2K `Dense Blend`).** Compact summaries live under [`results/audit7/table11_lomo_onboarding/`](results/audit7/table11_lomo_onboarding/); passing `--download` fetches `audit7_table11_per_query.tar.gz` (`0.95 MB`, 6 NPZs) from [`v1.2.0`](https://github.com/tAnGjIa520/MoER/releases/tag/v1.2.0) to recompute all held-out accuracies and recovery rates from per-query arrays.

```bash
python scripts/verify_audit7_tables.py --table 11
python scripts/verify_audit7_tables.py --table 11 --download --data out/audit7_data
```

- **OpenSpec ID/OOD (Gemma-3-27B)**: **8/8 columns exact `0.00 pp`** (including `Dense Blend 70.74%` ID / `68.19%` OOD, `cal_au 96.10%/96.08%`).
- **RB-2K Full-6 ID/OOD (GPT-4)**: **7/8 columns recomputed** (`NoNew`, `Alw-New`, `Sup.`, `Peer-Mean`, `Emb Blend`, `MoER Peer` exact `0.00 pp`; `MoER Blend` `-0.05 pp` on ID `70.93 vs 70.98` and OOD `67.92 vs 67.97`, preserved verbatim). `Dense Blend` is **`summary_only`** (requires local-only `3.0 GB` `rb2k_dense_solo_*.npz`).
- **Recovery rate & rounding note**: Unrounded `MEAN_4` gives `NoNew=63.3268`, `Alw=72.3472`, `Sup=71.5579`, `Peer-Mean=63.4040`, `EmbB=63.5556`, `MoER_B=69.6042`, `MoER_P=70.5096`, pooled recovery **`87.27%`** (paper **`87.2%`**), and mean-of-ratios **`91.90%`** (paper `91.9%`). Mixing 2-dp-rounded `MoER_Peer` with unrounded `no_new`/`sup_acc` produced `openspec_ID` `106.5%` (unrounded `106.38% -> 106.4%`) and `rb2k_full6_ID` `76.5%` (unrounded `76.56% -> 76.6%`). [Figure 6a](#figure-6) plots the individual settings.

### Table 12

**High-budget pairwise verification · Partial.** Inspect the OpenSpec subset of the [pairwise audit](results/audit_resp_obs23_lomo_pairwise.json). These rows cover dual-order verification of the top two answers after all candidates have generated.

```bash
python - <<'PY'
import json
pairs = json.load(open("results/audit_resp_obs23_lomo_pairwise.json"))["part_f2_pairwise"]
for split in ("ID", "OOD"):
    print(split, pairs[split]["qwen36_35b_a3b"]["mlp_gate"])
PY
```

Expect **80.43% ID** and **78.72% OOD**. The released audit lacks the other three split records needed to reconstruct the **80.99%** five-split mean.

### Table 13

**Matched-backbone controls · Partial.** Use [the same pairwise audit](results/audit_resp_obs23_lomo_pairwise.json) for gate and dense accuracy. Read batch-one `decisive2` with four streams and `judge` in the [timing traces](results/sprint11a_latency.json).

```bash
python - <<'PY'
import json
pairs = json.load(open("results/audit_resp_obs23_lomo_pairwise.json"))["part_f2_pairwise"]
times = json.load(open("results/sprint11a_latency.json"))["models"]
for model, data in times.items():
    for split, row in pairs.items():
        print(model, split, row[model]["mlp_gate"], row[model]["full_8L_dense"])
    for r in data["rows"]:
        if r["batch"] == 1 and (r["mode"] == "judge" or r["streams"] == 4):
            print(model, r["mode"], r["mean_ms"])
PY
```

The archived audit does not expose all judge and one-token `lm_head` accuracy records.

### Table 14

**Revised standalone deployment · Summary.** In the [frozen policy results](results/eight_split/frozen_costs.csv), filter to `MoER_MultiMoE_T3` and `100bs`. With the updated verifier costs the realized score is **80.31% at 103.88%** of Best-Single cost. The separate `t95` policy reaches the quality threshold on 2/8 splits. These policies were selected before testing.

**Legacy operating points and frozen deployment · Eight splits · Replay and summaries.** The [original operating points](results/eight_split/table1_4rows_ready.csv) use `separate_original_single_point` with `NoPlugin`. For the two budget targets, compare the [frozen generative rows](results/eight_split/table_frozen_macro_8split.csv) with [standalone deployment](results/eight_split/main_scale_up_prospective.csv).

```bash
python scripts/reproduce.py --split all --section generative --download --output out/generative.json
grep 'MEAN_8.*100bs.*MoER_MultiMoE_T3' results/eight_split/main_scale_up_prospective.csv
```

The `frozen` vectors recompute score and realized cost from stored cost-aware generative outcomes at 50% and 100% targets. The command does not select policies again. [Per-split records](results/eight_split/table_frozen_per_split_8split.csv) show where a target was exceeded. Standalone Multi-MoE T=3 is a summary here. At the 100% target it achieved **80.45% score at 104.47% of Best-Single cost**.

### Table 15

**Backbone scaling · Four-split summary.** In the [scaling archive](results/model_scaling_results.json), average OpenSpec and RouterBench-2K Full-6 ID and OOD equally. `track_b1_controlled` fixes the Emb-4B prior. `track_b2_native_e2e` contains the native cascades. Check the FP16 Emb-4B 64-token row below or redraw [Figure 8](#figure-8).

```bash
python - <<'PY'
import json
from statistics import mean
b = json.load(open("results/model_scaling_results.json"))["benchmarks"]
rows = [s["track_b1_controlled"]["qwen3_emb_4b_fp16_r64"]
        for bench in b.values() for s in bench["splits"].values()]
print(mean(r["pure_ver_auroc"] for r in rows))
PY
```

The four-split mean verifier AUROC is about **66.21%**.

### Table 16

**Standalone internal signals · Four-split summary.** Compare the six signals from the same Qwen3 forward pass in the [readout archive](results/qwen3_30b_standalone_internals_eval.json). The final embedding references come from [Table 15](#table-15).

```bash
python - <<'PY'
import json
from statistics import mean
b = json.load(open("results/qwen3_30b_standalone_internals_eval.json"))["benchmarks"]
for signal in b["openspec"]["splits"]["ID"]:
    rows = [s[signal] for bench in b.values() for s in bench["splits"].values()]
    print(signal, [mean(r[k] for r in rows) for k in ("pure_ver_auroc", "aiq_bs", "aiq_bs_zerocost")])
PY
```

For `moe_gate_full`, check **80.97% VerAUC** and **71.76 AIQ**. [Figure 6b](#figure-6) visualizes this experiment.

## Evidence and limits

### Inspect one decision

After setup, run this snippet against the bundled sample.

```bash
python - <<'PY'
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
PY
```

Each JSONL record carries the original fold, test index, routing mode, operating-point index, raw output and zero-based selected model. The release includes 700,434 decisions. We retained model IDs and short intent strings. We withheld 556 free-form or noncanonical strings, marked `null`, while preserving their selected indices. The log check validates the index join and every saved selection. It does not regenerate the text or reparse missing strings.

### Provenance and coverage

- [Run logs](logs/runs/) retain selected lines of the original runs. Machine paths, device identifiers, process details, private prompts and unrelated output are excluded. [Source digests](logs/source_sha256.json) fingerprint the original files where available. The public excerpts and archives have different bytes. [Replay outputs](logs/replay/) were generated later.
- Each split NPZ contains `te_idx`, `fold_ids`, model and router names, quality `Y_te`, realized cost `C_te`, per-router `base_p` and `plugin_p`, cost forecasts, first and backup choices, verifier arrays and frozen outcomes. Router tensors use router × row × model. OpenSpec costs use active-compute units. The other three benchmarks use estimated serving cost. The script normalizes within each split.
- For RouterBench and SPROUT, cascade fields come from archived fold predictions. For OpenSpec and xRouteBench, `p`, `h`, `Single_*` and `Multi_*` are reconstructed from archived features. The historical query-only candidate grid inside these frontiers used 70 positive penalties for OpenSpec and xRouteBench and 180 for RouterBench and SPROUT, plus zero. Draft-4 and the predictive comparisons use 180 positive penalties.
- The code replays the [Table 1](#table-1) methods identified as replayable. The CSVs also contain other published controls. Retraining every baseline, rerunning every upstream model, independently grading third-party outputs and regenerating all appendix experiments are outside this replay. No third-party benchmark prompt or candidate-answer texts are added to the eight-split archives.
- See [the historical script map](experiments/README.md) for the earlier numbering. Use [Table 1](#table-1) for the eight-split comparison.
