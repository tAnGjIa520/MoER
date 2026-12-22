# Reproducing MoER 1.1 by figure and table

[Main paper](#main-paper) · [Appendix](#appendix) · [Evidence and limits](#evidence-and-limits) · [Original run excerpts](logs/runs/) · [First 20 decisions](logs/sample/first_20.jsonl) · [Download traces](https://github.com/tAnGjIa520/MoER/releases/tag/v1.1.0)

This guide follows the **revision with eight splits in Table 1**, in PDF reading order. The [arXiv v1](https://arxiv.org/abs/2612.18311v1) paper has different numbering and evaluation sets. For a first check, go to [Table 1](#table-1) and run the offline example.

中文导航按修订稿中图表出现的顺序排列。先看[正文](#main-paper)，再看[附录](#appendix)。[表 1](#table-1) 可从逐题记录复算主要结果，[表 2](#table-2) 沿用原七划分消融，[表 14](#table-14) 单列验证集选参后的实际开销。每项都注明了公开材料能支持的核验范围。

| Section | In reading order |
|---|---|
| Main paper | [Fig. 1](#figure-1) · [Fig. 2](#figure-2) · [Fig. 3](#figure-3) · [Fig. 4](#figure-4) · [Fig. 5](#figure-5) · [Table 1](#table-1) · [Table 2](#table-2) · [Fig. 6](#figure-6) |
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

## Main paper

### Figure 1

**Routing paradigms · Diagram.** Compare the initial model choice, answer verification and escalation in [retrieval](moer/retrieval.py), [the verification bank](moer/bank.py) and [the cascade](moer/cascade.py). There is no statistic to recompute. The [teaser renderer](experiments/plotting/render_fig1_teaser_page1.py) draws an earlier design.

### Figure 2

**Worked example · Partial.** Find the candle question in the [OpenSpec answer log](benchmarks/openspec940/openspec_worker_answers.jsonl). Join it to the [bundled prediction archive](logs/sample/openspec_ID.npz) by fold and test index. The archive stores predictions in fold order.

```bash
python - <<'PY'
import json
import numpy as np

with open("benchmarks/openspec940/openspec_worker_answers.jsonl") as f:
    answers = {r["model_idx"]: r["response_text"] for r in map(json.loads, f)
               if r["query_id"] == "os-faffccb4e3899c7e8e3f"}
with np.load("logs/sample/openspec_ID.npz", allow_pickle=False) as z:
    i, = np.flatnonzero((z["fold_ids"] == 0) & (z["te_idx"] == 3))
    for m in (4, 3):
        print(z["models"][m], answers[m], z["Y_te"][i, m], z["Single_z"][i, m])
PY
```

LFM2 answered **`$3`** and GLM answered **`$12`**. The reconstructed Single-MoE scores are **0.8114** and **0.9757**. We could not trace the illustration's **0.66** and **0.91** to this run. The archived answers alone cannot establish the exact escalation sequence. The printed scores are excluded from the metrics.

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
python scripts/reproduce.py --logs --output out/openspec.json
```

Expect **74.42 AIQ, 77.98 S@BS, 92.82 Sav95 and 91.27 VerAUC** for Multi-MoE. The command checks file size and SHA-256, validates 6,580 selections and computes metrics before reading the reference tables. Missing inputs, digest mismatches or metric discrepancies above 0.01 percentage points cause an error.

#### Replay all eight splits

```bash
python scripts/reproduce.py --split all --download --logs --jobs 4 --output out/all.json
python scripts/reproduce.py --split rb36k_OOD --section predictive --output out/routers.json
```

The first command caches about 96 MB in `out/data/`. Reduce `--jobs` on smaller machines. The second reuses that cache. For offline use, put the [release files](https://github.com/tAnGjIa520/MoER/releases/tag/v1.1.0) in a directory and pass `--data DIR` without `--download`. The loader falls back to bundled sample files. See [Table 4](#table-4) for split names and [the recorded console output](logs/replay/check.log) for a complete check.

| Table block | Replay section and expected result | Source |
|---|---|---|
| Best-Single and query-only | `query` gives Best-Single **78.11** and Draft-4 Dense **75.64 AIQ**. The replay's `Query only` is `QueryOnly_Emb4B_0Train_T1` at **74.26**. The printed Emb-4B row uses `QueryOnly_Emb4B_RBF_T1` at **74.64**, available as a summary. | [Draft-4](results/eight_split/per_split_8split.csv) · [Both Emb-4B variants](results/eight_split/main_scale_up_cascade.csv) |
| Predictive routers | `predictive` replays all 12 base routers and retrieval variants. Mean AIQ goes from **72.11 to 75.51**. All 12 router means and 90 of 96 cells improve. Seven routers appear individually. The Jensen control is outside this replay. | [192 rows](results/eight_split/predictive.csv) · [Controls](results/eight_split/main_scale_up_12router_plugin.csv) |
| Generative routers | `generative` sweeps backup thresholds. AIQ goes from **66.60 to 72.51** for LLM Router and **72.67 to 75.56** for Arch-Router. | [Per split](results/eight_split/table_retrospective_per_split_8split.csv) · [Coverage](results/eight_split/table_retrospective_macro_8split.csv) |
| Cascades | `cascade` recomputes generation and verification charges and mean within-model VerAUC. Multi-MoE T=3 gives **77.71 AIQ, 80.75 S@BS, 81.68 Sav95 and 85.59 VerAUC**. Other cascade baselines are available as summaries. | [Cascade rows](results/eight_split/main_scale_up_cascade.csv) |

In `out/all.json`, `per_split` and `mean` store each setting and the aggregate. The `methods` vectors contain AIQ, S@BS, Sav95 and, for the two cascades, VerAUC. AIQ integrates the interpolated score from the cheapest fixed model to Best-Single. S@BS evaluates the frontier at Best-Single cost. Sav95 averages savings where 95% of Best-Single quality is reachable. Check coverage alongside the mean.

LLM Router uses five cost preferences. Arch-Router maps the same intent to 61 cost policies. These study-specific extensions use flat endpoint extrapolation for uncovered budgets. The coverage CSV also reports zero-left estimates. The generative summary rounds savings to one decimal before display. For example, LLM Router gives 7.08 in the replay and 7.10 in the table. Compare **81.68% retrospective savings** with the validation-selected operating points in [Table 14](#table-14).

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

**Key ablations · Seven-split summary.** This table retains RouterBench-2K and SPROUT-Hard ID only. Use the [historical suite](results/occam_final_paper_results.json) and compare the T=3 rows with their ablations. The reader prints the T=2 and T=3 references in its historical Table 1 block and the variants in its following block.

```bash
python scripts/reproduce_tables.py
```

Look for **75.01 AIQ, 78.38 S@BS, 79.8 Sav95 and 84.95 VerAUC** for Multi-MoE T=3. Removing ending tokens gives **74.55 AIQ**. [Table 8](#table-8) lists the other comparisons. This command reads archived evaluations without refitting the ablations.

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

**Measured workloads · Partial.** The [timing archive](results/sprint11a_latency.json) includes 32 OpenSpec cases per backbone. Inspect `mean_ms` with the batch and stream count. The [suite configuration](results/occam_final_paper_results.json) records billing inputs for the query and solo verifier stages. It cannot recover all original RouterBench timing samples.

```bash
python - <<'PY'
import json
for model, data in json.load(open("results/sprint11a_latency.json"))["models"].items():
    for r in data["rows"]:
        print(model, r["mode"], r["batch"], r["streams"], round(r["mean_ms"], 1))
cfg = json.load(open("results/occam_final_paper_results.json"))["config"]
print(cfg["cq_moer_usd_h200_ms"], cfg["cq_emb_usd_h200_ms"], cfg["scout_costs"])
PY
```

Batch-one solo means are **99.6 ms** for Qwen3.6 and **68.4 ms** for Gemma-4. The four-stream `decisive2` rows supply the pair timings in [Table 13](#table-13).

### Figure 7

**Hop depth and verifier comparisons · Redraw.** Render `figures_out/fig_app_multihop_occam.pdf` from the [seven-split suite](results/occam_final_paper_results.json). Compare T=1 through T=4 in a–b and the verifier families from [Table 8](#table-8) in c.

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

**Historical plug-in and Prefix-4 · Summary.** For the left block, average each router over seven settings in the [first ten routers](results/moer_capmap_v3_10router_plugin_results.json) and [two additional routers](results/sota_2026_bases_plugin_results.json). The `0-Emb` column uses `plugin_m1_v3_0emb`. Table 1 evaluates a different retrieval plug-in. The right block uses [Prefix-4](results/grand_slam_results.json) on ten routers and six settings.

```bash
python - <<'PY'
import json
from statistics import mean
for file in ("moer_capmap_v3_10router_plugin_results", "sota_2026_bases_plugin_results"):
    data = json.load(open(f"results/{file}.json"))
    splits = [s["routers"] for b in data.values() for s in b["splits"].values()]
    assert len(splits) == 7
    for name in splits[0]:
        for arm in ("base", "ctrl_emb_jenc", "plugin_m1_v3_0emb"):
            rows = [s[name][arm] for s in splits]
            savings = [r["save_95bs"] for r in rows if r["save_95bs"] is not None]
            print(name, arm, round(mean(r["aiq_bs"] for r in rows), 2),
                  round(mean(r["macro_auroc"] for r in rows), 2),
                  round(mean(savings), 2) if savings else None, f"{len(savings)}/7")
p = json.load(open("results/grand_slam_results.json"))["global_60_summary"]
print(p["pfx_moe_wins"], p["total_configs"], p["pfx_moe_mean_delta_pp"])
PY
```

The last column gives Sav95 coverage. Unreachable savings are excluded from the mean. Expect **58/60** Prefix-4 wins and a mean gain of **2.40 pp**. Small rounding differences can arise when averaging the stored per-split values.

### Table 8

**Full ablations · Seven-split summary.** Extract the `cascade_macro` entries in the [suite](results/occam_final_paper_results.json). Use `per_split` for individual settings. This prints the available T=1, cheap-first, T=2 and T=3 controls, including the variants shown in [Table 2](#table-2).

```bash
python - <<'PY'
import json
rows = json.load(open("results/occam_final_paper_results.json"))["cascade_macro"]
fields = ("ver_auc", "aiq_bs", "ood_aiq_bs", "acc_at_bs_cost", "sav95_mean", "ge_bs_n")
for method, policies in rows.items():
    for policy in ("T1", "CheapFirst_T3", "ProgConf_T2", "ProgConf_T3"):
        if policy in policies:
            print(method, policy, *(policies[policy][k] for k in fields))
PY
```

### Table 9

**Frozen policies and paired intervals · Seven-split summary.** Read `prospective` for each split in the [historical suite](results/occam_final_paper_results.json). This retrieves the saved bootstrap intervals. Repeating the bootstrap requires the original per-example outcomes.

```bash
python - <<'PY'
import json
d = json.load(open("results/occam_final_paper_results.json"))
for split, row in d["per_split"].items():
    for target in ("50bs", "100bs"):
        p = row["prospective"][target]
        name = "MoER_SingleMoE_O2_T3"
        print(split, target, p["methods"][name], p["paired_cis"][name])
PY
```

For OpenSpec ID at the 50% target, the estimated gain over Best-Single is **3.72 pp** with a **[1.28, 6.06]** interval. For eight-split deployment results, go to [Table 14](#table-14).

### Table 10

**End-to-end costs and attribution · Seven-split summary.** Panel A uses `cend_macro` in the [suite](results/occam_final_paper_results.json). Read break-even query overhead from the Single-MoE entry. Panel B uses `ctrl64_macro` for matched token budgets and `cascade_macro` for query-only variants.

```bash
python - <<'PY'
import json
d = json.load(open("results/occam_final_paper_results.json"))
for key in ("Emb4B_v2_QueryOnly", "MoER_SingleMoE_O2_T3", "MoER_MultiMoE_O2_T3"):
    print(key, d["cend_macro"][key]["sav95_cend_mean"])
for name, row in d["ctrl64_macro"]["T3"].items():
    print(name, row["ver_auc"], row["aiq_bs"], row["acc_at_bs_cost"], row["sav95_mean"])
PY
```

Including query cost gives **60.8%, 77.2% and 77.3%** savings, respectively.

### Table 11

**Leave-one-model-out onboarding · Four-split summary.** Use [the newcomer study](results/moer_lomo_v2_results.json) for Gemma-3-27B on OpenSpec and GPT-4 on RouterBench-2K Full-6. Graded peers remain available. The newcomer contributes unlabeled probes. Divide the pooled peer gain by the pooled supervised gain.

```bash
python - <<'PY'
import json
d = json.load(open("results/moer_lomo_v2_results.json"))
rows = [d[b]["splits"][s] for b in ("openspec", "rb2k_full6") for s in ("ID", "OOD")]
peer = sum(r["methods"]["MoE_2Fam_v2_Peer"]["strongest_acc"] - r["no_new_strongest"] for r in rows)
sup = sum(r["oracle"] - r["no_new_strongest"] for r in rows)
print(f"{100 * peer / sup:.1f}%")
PY
```

Expected recovery is **87.2%**. [Figure 6a](#figure-6) shows the individual settings.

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

**Original operating points and frozen deployment · Eight splits · Replay and summaries.** The [original operating points](results/eight_split/table1_4rows_ready.csv) use `separate_original_single_point` with `NoPlugin`. For the two budget targets, compare the [frozen generative rows](results/eight_split/table_frozen_macro_8split.csv) with [standalone deployment](results/eight_split/main_scale_up_prospective.csv).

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
- See [Figure 2](#figure-2) for the unresolved example scores and [the historical script map](experiments/README.md) for the earlier numbering. Use [Table 1](#table-1) for the eight-split comparison.
