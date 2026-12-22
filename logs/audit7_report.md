# Audit & Recomputation Report — Tables 2, 5, 7, 8, 9, 10, 11 (`v1.2.0`)

This report documents the provenance, verification coverage, exact discrepancies, and sanitization checks for the `v1.2.0` audit supplement covering **Tables 2, 5, 7, 8, 9, 10, and 11** of the eight-split revision (`arXiv:2612.18311`). Release **`v1.1.0` is untouched**; all new large per-query binary traces are published separately under GitHub Release **`v1.2.0`**.

> **Privacy & Sanitization Notice**: Compact summaries in `results/audit7/` and all four `.tar.gz` archives in `v1.2.0` contain numeric predictions, labels, costs, policy configs, and sanitized latency excerpts only. Local paths, cluster storage paths, hostnames, usernames, credentials, internal IPs, raw prompt/response texts, and restricted third-party contents are excluded. Every `.npz` loads with `allow_pickle=False`, zero `object` dtypes, and zero non-finite entries in released traces.

## 1. Provenance Taxonomy

| Label | Meaning |
|---|---|
| `original_log` | Retained historical raw timing or prediction archive |
| `recomputed_from_archived_features` | Deterministically rebuilt on CPU (`CUDA_VISIBLE_DEVICES=""`, `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`) from archived features, labels, and repository scripts |
| `summary_only` | Historical aggregated JSON summary retained verbatim; raw per-query trace unavailable or depends on multi-GB local-only feature caches not included in `v1.2.0` |
| `billing_assumption` | Hardcoded timing/cost constant in evaluation code with **no** recoverable raw benchmark timing log |

## 2. Release Scope & Exact Asset Sizes

The upstream audited staging package contained 210 manifested files (`61,386,794` B / `58.54 MB`, SHA-256 `590e900930303a97a252e451ea13d2f6bc3d4c6f48f855bb803173dfd0285a22`). Exact directory sizes from that manifest are:

| Upstream directory | Manifest size (MB) | Published location |
|---|---:|---|
| `tables02_08_09_10_occam/` | 32.52 | Summaries in `results/audit7/tables02_08_09_10_occam/`; 88 trace files in `v1.2.0` `audit7_occam_per_query_traces.tar.gz` (`24,249,027` B) |
| `table07_plugin_12router_prefix4/` | 24.98 | Summaries in `results/audit7/table07_plugin_12router_prefix4/` (reusing existing `results/grand_slam_results.json`, SHA-256 `3b9e7580...`); 5 NPZs in `audit7_table07_per_query_12router.tar.gz` (`9,403,482` B) and 84 NPZs in `audit7_table07_retained_plain_swap_base.tar.gz` (`15,849,954` B) |
| `table11_lomo_onboarding/` | 0.97 | Summaries in `results/audit7/table11_lomo_onboarding/`; 6 NPZs in `audit7_table11_per_query.tar.gz` (`999,950` B) |
| `table05_workloads_latency/` | 0.06 | All 5 compact CSV/JSON excerpts in `results/audit7/table05_workloads_latency/` |

*(Earlier draft notes quoted rounded `du` estimates of 37/12/1.2 MB; the exact byte-verified sizes above supersede them. Total `v1.2.0` compressed release download is `50,502,413` B / `48.16 MB` across 4 deterministic `.tar.gz` archives.)*

## 3. Environment Metadata

- **CPU Recomputation Environment**: Linux x86_64 CPU-only (`CUDA_VISIBLE_DEVICES=""`, `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, single-threaded BLAS), zero GPU execution, zero paid API calls.
- **Release Packaging & Verification**: `scripts/verify_audit7_tables.py` (Python 3.10+, NumPy, SciPy, scikit-learn) and `tests/test_audit7_verifier.py` (`pytest`).
- **Source Digests (unchanged)**: `results/grand_slam_results.json` (`3b9e758003906bc1dd0737cb4d3f2c2c2f97e433a19d8691eab098d63c404a66`), `results/phase3/latency.json` (`1c63dd79...`), `results/phase3/latency_layer2_2prefix.json` (`b60a95de...`), `results/sprint11a_latency.json` (`d5317cb7...`).
- **Upstream `Qwen3.6-35B-A3B` feature archive note**: Both underlying archives passed byte-count and integrity verification (`openspec_full_qwen36_35b_a3b.npz`: `313,084,823` B, `fd467281...bd6cde`, 0 non-finite; `rb2k_full_qwen36_35b_a3b.npz`: `757,620,436` B, `bbd2815b...938ae`, `102,400` non-finite in 4 window arrays + `3,600` in `router_stats` = 10 empty responses). In the revision PDF, `Qwen3.6-35B-A3B` is **not** shown in Tables 2, 8, 9, or 10 (it appears in Tables 5, 12, 13, 15, the `MoE_2Fam_v2_*` feature vector of Table 11, and the bonus `MoER_MultiMoE_Q36G4_O2` key in `results/occam_final_paper_results.json`).

## 4. Per-Table Verification Summary & Verbatim Discrepancies

### Table 2 (`tab:exp-ablation`) & Table 8 (`tab:app-ablation`)
- **Provenance**: `recomputed_from_archived_features` (42/42 folds: `openspec` 5+5, `rb2k_full6` 5+8, `sprout_hard` 5 ID, `xrb` 1+13; 0 duplicate test indices, 0 non-finite values).
- **Exact match**: Table 2 **4/7 rows** and Table 8 **11/15 rows** match `results/occam_final_paper_results.json` and the paper to `0.00`. Recomputed VerAUC from `per_query_traces/*.npz` (rounding per split to 2 dp before 7-split mean) matches delivered CSVs to `0.000000`. Step 1 T1 raw frontiers match `0.00` (`73.22/75.75/71.6`, `73.06/75.59/69.1`, `71.93/74.79/59.3`).
- **Verbatim tiny discrepancies preserved**:
  - `CheapFirst_Occam_1MoE` (`CheapFirst_T3`): `Sav95 = 67.3%` vs `67.6%` (`-0.3 pp`).
  - `MoER_MultiMoE_O2_NoZCA` (`ProgConf_T3`): `AIQ = 74.65` vs `74.67` (`-0.02`), `OOD = 71.95` vs `72.00` (`-0.05`), `Sav95 = 77.9%` vs `78.9%` (`-1.0 pp`).
  - `MoER_SingleMoE_O2` (`ProgConf_T3`): `OOD = 72.48` vs `72.47` (`+0.01`), `S@BS = 77.93` vs `77.94` (`-0.01`).
  - `MoER_MultiMoE_O3_Linear` (`ProgConf_T3`, Table 8 only): `VerAUC = 84.45` vs `84.42` (`+0.03`), `AIQ = 74.90` vs `74.91` (`-0.01`).
- *(Note: the revision labels Table 2 as `tab:exp-ablation`, not `tab:cascade-ablation`.)*

### Table 5 (`tab:app-workloads`)
- **Provenance**: `original_log` (top 4 + bottom 4 rows) + **`billing_assumption`** (middle 3 rows).
- **Top 4 & bottom 4 rows (`original_log`)**: Match `phase3_latency_excerpt.json` and `sprint11a_latency_excerpt.json` (historical GPU timing log, 32 OpenSpec queries) to **`0.0` 1-dp diff** (`9.8/22.5, 15.3/43.4, 25.3/184.1, 35.2/328.4 ms`; `20.9/29.8, 99.6/68.4, 299.5/231.9 ms, 10.5/9.6 s`).
- **USD rounding note (Audit Note D)**: `calc_usd_x1e5` in `table05_provenance_and_diff.csv` for the top 4 rows uses 1-dp-rounded `paper_b16_ms` (`9.8/15.3/25.3/35.2`). Using raw `e2e_ms` yields `0.9524 / 1.4859 / 2.4639 / 3.4202` (`×10⁻⁵` USD at `$3.50/hr`), which rounds to the same 2-dp paper USD (`0.95 / 1.49 / 2.46 / 3.42`).
- **Middle 3 rows (`billing_assumption`)**: **`6.0 ms`** (Emb-4B 64-tok solo verifier), **`10.3 ms`** (Qwen3-30B-A3B 1024-tok solo), and **`10.3 + 10.8 = 21.1 ms`** (Multi-MoE solo) have **zero recoverable raw benchmark timing logs**. They are hardcoded billing constants (`$3.50/3600` per second) in the legacy cascade scripts. One legacy code comment overclaimed `"exact measured H200 10.8 ms"`; that claim is **not** backed by any raw timing JSON.

### Table 7 (`tab:exp-plugin`)
- **Provenance**: Mixed — `original_log` (`84/84` retained `plain_swap/base` NPZs) + `recomputed_from_archived_features` (`60/84` left cells, `20/60` right OpenSpec configs) + `summary_only` (`24/84` `rb2k_full6` Ctrl/0-Emb cells, `40/60` `rb36k`/`xrb` Prefix-4 configs requiring multi-GB local-only feature caches).
- **Left block (12 predictive routers, 7 splits)**:
  - `84/84` retained `plain_swap/base` NPZs load with `allow_pickle=False`; `81/84` match `0.00 pp` exact and 3 `CARROT / HybridLLM` cells differ by `0.01–0.06 pp`.
  - `60/84` full `Base/Ctrl/0-Emb` recomputed (`openspec`, `xrb`, `sprout_hard`): deterministic routers match within `0.00–0.05 pp`; stochastic/KMeans routers exhibit platform/RNG drift preserved verbatim (`RouterDC` max `-1.09 / +0.72 pp`, `UniRoute` max `+0.91 / +0.84 pp`, `Avengers-Pro (raw)` max `+0.61 pp`).
  - **Prose rounding note (Audit Note E)**: The revision prose cites Table 7 `Sav95%` gains as `+10.2..+22.5 pp`, whereas subtracting the printed rounded Table 7 values gives `+10.1..+22.4 pp`.
- **Right block (Prefix-4, 60 configs, `45,638` unique queries = `940 + 36,481 + 8,217`; split eval sum = `55,779`)**:
  - Historical summary matches `results/grand_slam_results.json` to `0.00 pp` (`Emb-4B +0.45`, `Dense-7B +1.79`, `MoE-4 +2.40`, `58/60` wins).
  - OpenSpec replay (`20/60` configs): 8/10 deterministic routers match within `0.00–0.11 pp` (`JiSi openspec_id d25 +0.21`); `RouterDC openspec_ood` recomputes to **`+2.66 pp`** vs historical `-0.21 pp` (changing OpenSpec wins from `19/20` to `20/20`), and `RouterBench MLP` differs (`-1.07` `emb4`, `-0.75` `moe4`). All diffs preserved verbatim.

### Table 9 (`tab:app-prospective`)
- **Provenance**: `recomputed_from_archived_features` (all 3 regimes × 7 splits × 2 MoER arms = 42 cells, exact `2,000`-resample `seed=42` paired bootstrap CIs from `per_query_traces/*.npz`).
- **Exact match**: **12/14 rows exact `0.00`**; `t95` macro exact (`1M 68.54%@11.4% 3/7`, `MM 68.46%@11.5% 2/7`, `Emb_RBF 68.73%@15.9% 3/7`). Independent float64 recomputation matches delivered CSV metrics to `0.000000` and **`125/126`** paired bootstrap 95% CIs to `0.00` exact (1 IEEE-754 half-way rounding tie: `100bs rb2k_full6_ID MM vs_BestSingle` upper bound `1.955000002` rounds to `1.96` vs JSON `1.95`).
- **Verbatim boundary flips & macro shift (Audit Note F)**:
  - `50bs sprout_hard_ID 1M`: `83.52%@48.6%` vs `83.55%@49.2%` (`esc2/esc3 = 74.4/28.1` vs `75.8/28.4`, `Adap_vs_Rand = [2.24, 1.82, 2.70]` vs `[2.21, 1.80, 2.65]`). Consequently, the `50bs 1M` macro row is `76.3702%@57.34%` (`e2=56.67`, `e3=22.92`, `d_bs=+1.1351`, `d_emb=+2.4131`) vs paper `57.4%`, `56.9/23.0`, `+1.14`, `+2.42`.
  - `100bs xrb_OOD 1M`: `77.92` vs `77.93` (`vs_BS [0.57, 0.02, 1.12]` vs `[0.58, 0.02, 1.13]`, `Adap_vs_Rand [2.05, 1.74, 2.38]` vs `[2.07, 1.75, 2.39]`).
  - Negative CIs vs Best-Single (`rb2k_full6_OOD` `50bs/100bs`, `xrb_ID` `50bs`, `xrb_OOD` `50bs`) and non-significant `openspec_OOD 100bs Adap_vs_Rand` (`[-0.13, +0.94]`) are preserved verbatim.

### Table 10 (`tab:app-cend`)
- **Provenance**: `recomputed_from_archived_features`.
- **Panel A (`C_end` & break-even `C_q`)**: Matches `0.0%` exact across all 7 splits + `MEAN_7` (`Emb-4B Query-Only 60.8%`, `1M 77.2%`, `MM 77.3%`; prose `59.4%` corresponds to `Emb4B_Occam_O2_T3` `C_end`). `frac_ans_gt_64tok_pct` matches exact (`57.5, 33.5, 51.7, 45.1, 92.1`).
  - **Forensic catch #1**: The printed `Break-Even C_q` column displays **`MoER_SingleMoE_O2_T3` (`1M`)** (`9.7x–188.7x`), not `Multi-MoE` (`9.9x–188.7x`).
  - **CSV note correction (Audit Note B)**: `table10_panelA_cend_diff.csv`'s `breakeven_note` states `"matches occam 1M exactly"`, though `xrb_ID` is **`247 ms`** recomputed vs **`246 ms`** in `occam_final_paper_results.json` (`+1 ms` rounding). Also note `Emb4B_v2_QueryOnly` has no saved prediction array inside `per_query_traces/*.npz` (it is recomputed from `emb4b.npy` + `Y/C`).
- **Panel B (Matched 64-tok & Query-Only controls)**:
  - **Forensic catch #2**: The printed `Emb-4B (64-tok, 2560d)` row corresponds to **`Ctrl64_Emb4B_Diff`** (`VerAUC 70.37` vs `70.36`, `AIQ 73.33`, `S@BS 75.90`, `Sav95 74.1`), **not** `Ctrl64_Emb4B_Resp` (`68.98`, `73.33`, `76.02`, `74.0`). Both rows are retained in `table10_panelB_controls_diff.csv`.

### Table 11 (`tab:app-lomo`)
- **Provenance**: `recomputed_from_archived_features` (OpenSpec ID/OOD **8/8 cols**, RB-2K ID/OOD **7/8 cols**) + `summary_only` (RB-2K ID/OOD `Dense Blend`, which requires a 3.0 GB local-only `rb2k_dense_solo_*.npz` cache).
- **Exact match**: Independent recomputation from `per_query/*.npz` matches `0.00 pp` on `NoNew`, `Alw-New`, `Sup.`, `Peer-Mean` (`f_Delta = 0`), `Emb Blend`, `MoER Peer`, and OpenSpec `Dense Blend` (`70.74%` ID / `68.19%` OOD, `cal_au` `96.10%` / `96.08%`).
- **Unrounded `MEAN_4`**: `NoNew=63.3268`, `Alw=72.3472`, `Sup=71.5579`, `Peer-Mean=63.4040`, `EmbB=63.5556`, `MoER_B=69.6042`, `MoER_P=70.5096`; pooled recovery = **`87.27%`** (paper `87.2%`), mean-of-ratios = **`91.90%`** (paper `91.9%`).
- **Verbatim diffs & rounding note (Audit Note C)**: `rb2k_full6` `MoER Blend` is `-0.05 pp` on both ID (`70.93` vs `70.98`) and OOD (`67.92` vs `67.97`). `audit7_build_table11.py` mixed 2-dp-rounded `MoER_Peer` with unrounded `no_new`/`sup_acc`, yielding `openspec_ID` `Rec. = 106.5%` (fully unrounded `106.38% -> 106.4%`) and `rb2k_full6_ID` `Rec. = 76.5%` (fully unrounded `76.56% -> 76.6%`).

## 5. Known Audit Notes (A–F, Preserved Verbatim)

- **A**: Built cleanly on `release/MoER` `c62a2eb` (omitting the Figure 2 walkthrough from `reproduce.md`). Large binary dirs live in new GitHub Release **`v1.2.0`** (`v1.1.0` untouched); exact upstream manifest dir sizes are `32.52 / 24.98 / 0.97 / 0.06 MB`.
- **B**: Table 10A CSV `breakeven_note` says `"matches occam 1M exactly"` despite `xrb_ID` `247 ms` vs `246 ms` (`+1 ms`); `Emb4B_v2_QueryOnly` has no saved prediction array inside `per_query_traces/*.npz`.
- **C**: Table 11 mixed 2-dp vs unrounded `Rec.` rounding: `openspec_ID` `106.5%` (unrounded `106.38% -> 106.4%`), `rb2k_full6_ID` `76.5%` (unrounded `76.56% -> 76.6%`).
- **D**: Table 5 top-4 `calc_usd_x1e5` uses 1-dp `paper_b16_ms`; raw `e2e_ms` gives `0.9524/1.4859/2.4639/3.4202` (same 2-dp USD).
- **E**: Revision prose cites Table 7 `Sav95%` gains `+10.2..+22.5 pp`, while subtracting printed rounded Table 7 cells gives `+10.1..+22.4 pp`.
- **F**: Table 9 `50bs 1M` macro row (`76.3702%@57.34%`, `e2=56.67`, `e3=22.92`, `d_bs=+1.1351`, `d_emb=+2.4131`) reflects `sprout_hard_ID` `-0.03/-0.6%` vs paper `57.4%`, `56.9/23.0`, `+1.14`, `+2.42`.
