# Historical seven-split scripts

The numbering below follows the earlier paper. For the revision, use the [main paper](../reproduce.md#main-paper) and [appendix](../reproduce.md#appendix) guides. The older training scripts in this directory reference research utilities and caches outside this repository. The bundled JSON readers cover archived results.

| Paper Artifact | Verified Result JSON (`results/`) | Script (`experiments/`) |
|---|---|---|
| **Figure 1** (Paradigm Teaser) | — | `plotting/render_fig1_teaser_page1.py` |
| **Figure 2** (MoER Architecture) | — | `plotting/render_fig2_moer_framework_v2.py` |
| **Figure 3** (Obs. 1 Geometry, Cross-Query $K$NN & Obs. 3 Debiasing) | `obs3_fast_verified.json`, `table1_crossquery_audit.json` | `plotting/plot_obs1_obs3_combined.py`, `analysis/run_audit_query_table1_step1_e2e_cascade.py` |
| **Figure 4** (Obs. 2 Deep Specialization & Alignment) | `obs2_layer_curves.json` | `plotting/plot_obs2_resp_capability.py` |
| **Figure 5** (Cost–Score Pareto Frontiers) | `occam_final_paper_results.json`, `avengers_pro_pareto_curves.json` | `plotting/plot_sec5_experiments.py` |
| **Table 1** (Main 7-Split Cost–Score Frontiers) | `occam_final_paper_results.json`, `extra_cascading_baselines_results.json`, `moer_capmap_v3_10router_plugin_results.json`, `sota_2026_bases_plugin_results.json` | `cascade/run_occam_final_paper_suite.py`, `cascade/run_extra_cascading_baselines.py`, `plugin/run_moer_capmap_v3_10router_plugin.py`, `plugin/run_2026_sota_bases_plugin.py` |
| **Table 2 & Appendix Table 8** (Ablations & Verifiers) | `occam_final_paper_results.json` | `cascade/run_occam_final_paper_suite.py` |
| **Figure 6** (LOMO, Readout Controls, Live Latency) | `moer_lomo_v2_results.json`, `qwen3_30b_standalone_internals_eval.json`, `sprint11a_latency.json` | `plotting/plot_sec5_experiments.py` |
| **Appendix Figure 7** (Multi-Hop Scaling $T=1{\to}4$) | `occam_final_paper_results.json` | `plotting/plot_fig_app_occam_multihop.py` |
| **Appendix Table 5** (Measured Workloads & Timing) | `sprint11a_latency.json` | `analysis/benchmark_h200_latency.py` |
| **Appendix Table 7** (12-Router Plug-In + Prefix-4) | `moer_capmap_v3_10router_plugin_results.json`, `sota_2026_bases_plugin_results.json` | `plugin/run_moer_capmap_v3_10router_plugin.py`, `plugin/run_2026_sota_bases_plugin.py` |
| **Appendix Tables 9 & 10** (Prospective CI & $C_{\text{end}}$) | `occam_final_paper_results.json`, `prospective_and_ci_audit.json` | `cascade/run_occam_final_paper_suite.py` |
| **Appendix Table 11** (Zero-Label LOMO Onboarding) | `moer_lomo_v2_results.json`, `lomo_anchored_onboarding_5bench.json` | `analysis/test_lomo_anchored_breakthrough.py`, `analysis/run_audit_resp_obs23_lomo_pairwise.py` |
| **Appendix Figure 8 & Table 14** (Backbone Scaling Law) | `model_scaling_results.json` | `analysis/run_model_scaling_eval.py`, `plotting/plot_model_scaling.py` |
| **Appendix Table 15** (Standalone Internal Signals) | `qwen3_30b_standalone_internals_eval.json` | `analysis/run_qwen3_30b_standalone_internals_eval.py` |

## Reproducing Tables & Figures Without Raw Feature Caches

Read historical summaries and render selected figures from the archived JSON files. See the [Figure 2 caveat](../reproduce.md#figure-2) before using the illustration.

```bash
python scripts/reproduce_tables.py
python scripts/reproduce_figures.py
```

To re-extract raw `mlp.gate` features from scratch on OpenSpec-940, RouterBench, xRouteBench, or SPROUT-Hard, use `scripts/extract_routing_features.py` with the corresponding HuggingFace checkpoints (`Qwen/Qwen3-30B-A3B-Instruct-2507`, `google/gemma-4-26b-a4b-it`, etc.).
