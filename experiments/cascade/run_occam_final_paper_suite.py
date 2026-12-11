#!/usr/bin/env python3
"""Authoritative, 100% Reproducible, Leak-Free, Multi-Core Experiment Suite for the
Occam's Razor MoER Paper (`paper/main.tex` Tables 2, 3, 9, 10, 11 & Figures 5, 7).

Locked Occam's Razor Global Recipe (ONE recipe across all 7 splits, ZERO per-split tuning!):
  - Step 1 (Obs. 1, 100% Training-Free):
      Deep-half (50%-100%) `Qwen3-30B-A3B` Hellinger query routing S0+Sk with 0-label IDF
      scaling (`idf=0.80`) + full-bank Nadaraya-Watson retrieval (`tau_q=0.08`) -> P_s1, C_s1
      (also evaluates `0-IDF Plain Q` as ablation).
  - Step 2a (Obs. 3, 100% Training-Free, 0 HPs):
      `F2_BodyEnd` = equal 1:1 concat of deep `[52%, 94%)` `body_mean` and `end_16` in
      Hellinger space `sqrt(p)` -> per-model training-fold mean centering `x - mu_m` ->
      single 0-label ZCA whitening `(Cov_tr + mean(evals)*I)^{-1/2}` -> unit norm `z_tilde`.
  - Step 2b (Obs. 2, `#HP=0` Closed-Form Single-Kernel Similarity Verifier `O2`):
      `K((x,y_m),(x_j,y_{j,m_j})) = (1 + exp(-gamma_q * ||q - q_j||_2)) * exp(-gamma_r * ||z - z_j||_2)`
      with `gamma_q = 1 / median(||q - q'||_2)`, `gamma_r = 1 / median(||z - z'||_2)`,
      `lam = 1.0`, `m_land = 1600`.
      * Single-MoE: `Qwen3-30B-A3B` (reused from Step 1 — 1 local model, 3.0B / 10.3ms billing)
      * Multi-MoE:  `Qwen3-30B-A3B + Gemma-4-26B-A4B` (2 local models, 7.0B / 21.1ms billing)
  - Step 3 (Zero-Training `A -> B -> C` Progressive 3-Hop Cascade `ProgConf_T3`):
      Exact realized billing `C_ext+ver` for every model called & verified.

Produces:
  1. Table 2 & Figure 5: Complete 7-split retrospective frontiers (`C_ext+ver`) + Pareto curves
  2. Table 3 & Figure 7: Component/debiasing ablations, Occam verifier family spectrum
     (O0 NW / O1 NCA / O2 Single-Kernel / O3 Linear), and asymmetric T=1->2->3->4 progression
  3. Table 9 (`tab:app-prospective`): Strict leak-free prospective frozen policies (50%-BS,
     100%-BS, Target-95%) + 2,000-query-bootstrap 95% paired CIs + rate-matched random stopping
  4. Table 10 (`tab:app-cend`): End-to-end `C_end` Sav95% & break-even `C_q` audit +
     7-split Matched 64-Token Verifier Control under the exact same 0-HP `O2` kernel
  5. Table 11 (`tab:app-lomo` supplement): Zero-label LOMO check for Occam `O2` & `O0`

Saves complete verified JSON to `results/expert_mapping/occam_final_paper_results.json`.
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import gc
import json
import multiprocessing as mp
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
import torch

torch.set_num_threads(1)
warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "experiments/openspec", ROOT / "experiments/motivation", ROOT / "experiments/expert_mapping"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import fast_multicore_cascade as fmc
import run_route2_progressive_cascade as r2
import run_occams_razor_moer as orm
from probe_moer_v3_breakthrough import jensen_corrected_cost_pred, rbf_kernel_oof_and_test
from run_moer_capmap_v3_10router_plugin import platt_oof_and_test

FAST_CACHE = Path("/tmp/moer_fast_cache")
EXTRA_CACHE = Path("/tmp/moer_verauc_extra")
V2_PRED_CACHE = Path("/tmp/route2_preds_v2")
OUT_PATH = ROOT / "results/expert_mapping/occam_final_paper_results.json"

BENCHMARKS = ["openspec", "rb2k_full6", "xrb", "sprout_hard"]
SPLITS_ORDER = [
    ("openspec", "ID"), ("openspec", "OOD"),
    ("rb2k_full6", "ID"), ("rb2k_full6", "OOD"),
    ("xrb", "ID"), ("xrb", "OOD"),
    ("sprout_hard", "ID"),
]
H200_USD_PER_SEC = 3.50 / 3600.0

GLOBAL_CONFIG = {
    "step1_tau_q": 0.08,
    "step1_idf_pow": 0.80,
    "step2a_deep_band": [0.52, 0.94],
    "step2a_zca_gamma": 0.50,
    "step2a_zca_reg_frac": 1.00,
    "step2a_zca_max_dim": 320,
    "step2b_o2_gamma_q": "1/median(d_q)",
    "step2b_o2_gamma_r": "1/median(d_r)",
    "step2b_o2_lam": 1.0,
    "step2b_o2_m_land": 1600,
    "o0_K": 32,
    "o0_self_tune": True,
    "o1_rank": 128,
    "o1_reg": 1e-3,
    "o1_tau": 0.08,
    "o1_K": 32,
    "o1_steps": 220,
    "o3_C": 1.0,
    "bootstrap_resamples": 2000,
    "bootstrap_seed": 42,
    "h200_usd_per_sec": H200_USD_PER_SEC,
    "cq_moer_openspec_flops": 144.0,
    "cq_emb_openspec_flops": 160.0,
    "cq_moer_usd_h200_ms": 25.3,
    "cq_emb_usd_h200_ms": 9.8,
    "billing_consistent_with": "compute_scout_cost_matrix / fast_multicore_cascade.compute_custom_scout_cost",
    "scout_costs": {k: list(v) for k, v in fmc.SCOUT_COSTS.items()},
}


def worker_init() -> None:
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[v] = "1"
    torch.set_num_threads(1)
    warnings.filterwarnings("ignore")


# =============================================================================
# REPRESENTATION HELPERS (EXACT OCCAM STEP 2a + ABLATIONS + 64-TOK LOADER)
# =============================================================================
def zca_chunked_from_mmap_flex(
    paths_and_slices: list[tuple[Path, int, int]],
    tr: np.ndarray,
    te: np.ndarray,
    M: int,
    max_dim: int = 320,
    per_model_center: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact bit-faithful match to `orm.zca_chunked_from_mmap`, with toggle `per_model_center`
    for the Obs. 3 centering ablation (`per_model_center=False` subtracts global mean over tr*M).
    """
    mmaps = [np.load(p, mmap_mode="r") for p, _, _ in paths_and_slices]
    dims = [(hi - lo) * mm.shape[-1] for mm, (_, lo, hi) in zip(mmaps, paths_and_slices)]
    D = sum(dims)
    N_tr, N_te = len(tr), len(te)

    def _load_chunk(idx: np.ndarray) -> np.ndarray:
        nq = len(idx)
        parts = []
        for mm, (_, lo, hi) in zip(mmaps, paths_and_slices):
            arr = np.asarray(mm[idx, :, lo:hi, :], dtype=np.float32)
            parts.append(np.sqrt(np.maximum(arr, np.float32(0.0))).reshape(nq, M, -1))
        return parts[0] if len(parts) == 1 else np.concatenate(parts, axis=-1)

    mu = np.zeros((1, M, D), dtype=np.float64)
    for s in range(0, N_tr, 1024):
        e = min(N_tr, s + 1024)
        mu += _load_chunk(tr[s:e]).sum(axis=0, keepdims=True, dtype=np.float64)
    mu = (mu / max(N_tr, 1)).astype(np.float32)
    if not per_model_center:
        mu = mu.mean(axis=1, keepdims=True).astype(np.float32)  # (1, 1, D) global mean only!

    max_q = max(1, 4500 // M)
    sub_pos = np.arange(N_tr) if N_tr <= max_q else np.linspace(0, N_tr - 1, max_q, dtype=int)
    sub_x = (_load_chunk(tr[sub_pos]) - mu).reshape(len(sub_pos) * M, D)
    evals, vecs = orm.fast_top_pca(sub_x, max_dim)
    del sub_x
    k = len(evals)
    delta = max(float(evals.mean()), 1e-8)
    proj = (vecs * np.power(evals + delta, -0.5).astype(np.float32)[None, :]).astype(np.float32)

    Zt = np.empty((N_tr, M, k), dtype=np.float32)
    for s in range(0, N_tr, 1024):
        e = min(N_tr, s + 1024)
        xc = (_load_chunk(tr[s:e]) - mu).reshape((e - s) * M, D)
        Zt[s:e] = orm.l2n(xc @ proj).reshape(e - s, M, k)
    Ze = np.empty((N_te, M, k), dtype=np.float32)
    for s in range(0, N_te, 1024):
        e = min(N_te, s + 1024)
        xc = (_load_chunk(te[s:e]) - mu).reshape((e - s) * M, D)
        Ze[s:e] = orm.l2n(xc @ proj).reshape(e - s, M, k)
    return Zt, Ze


def run_o2_nozca_chunked(
    scout_path_lists: list[list[tuple[Path, int, int]]],
    tr: np.ndarray,
    te: np.ndarray,
    Y_tr: np.ndarray,
    Qt: np.ndarray,
    Qe: np.ndarray,
    m_land: int = 1600,
) -> np.ndarray:
    """Exact bit-faithful `O2_QR_Med` ablation WITHOUT ZCA whitening:
    Hellinger `sqrt(p)` -> per-model centering `x - mu_m` -> unit L2 norm -> exact O2_QR_Med!
    Computes landmark cosine similarities in memory-safe chunks (<150 MB RAM even on xrb).
    """
    N_tr, M = Y_tr.shape
    N_te = len(te)
    n_obs, n_te_obs = N_tr * M, N_te * M

    rng = np.random.default_rng(42)
    m_u = min(m_land, n_obs)
    if n_obs <= m_u:
        land = np.arange(n_obs)
    else:
        per_m = m_u // M
        land = np.sort(np.concatenate([rng.choice(N_tr, size=min(per_m, N_tr), replace=False) * M + m for m in range(M)]))
    m_u = len(land)
    land_q, land_m = land // M, land % M

    sz_tr = np.zeros((n_obs, m_u), dtype=np.float32)
    sz_te = np.zeros((n_te_obs, m_u), dtype=np.float32)
    inv_s = np.float32(1.0 / len(scout_path_lists))

    for paths_and_slices in scout_path_lists:
        mmaps = [np.load(p, mmap_mode="r") for p, _, _ in paths_and_slices]
        D = sum((hi - lo) * mm.shape[-1] for mm, (_, lo, hi) in zip(mmaps, paths_and_slices))

        def _load_chunk(idx: np.ndarray) -> np.ndarray:
            nq = len(idx)
            parts = []
            for mm, (_, lo, hi) in zip(mmaps, paths_and_slices):
                arr = np.asarray(mm[idx, :, lo:hi, :], dtype=np.float32)
                parts.append(np.sqrt(np.maximum(arr, np.float32(0.0))).reshape(nq, M, -1))
            return parts[0] if len(parts) == 1 else np.concatenate(parts, axis=-1)

        mu = np.zeros((1, M, D), dtype=np.float64)
        for s in range(0, N_tr, 1024):
            e = min(N_tr, s + 1024)
            mu += _load_chunk(tr[s:e]).sum(axis=0, keepdims=True, dtype=np.float64)
        mu = (mu / max(N_tr, 1)).astype(np.float32)

        # Build landmark matrix ZL (m_u, D) in chunks of unique queries
        ZL = np.empty((m_u, D), dtype=np.float32)
        uniq_q, inv_q = np.unique(land_q, return_inverse=True)
        for s in range(0, len(uniq_q), 512):
            e = min(len(uniq_q), s + 512)
            xc = orm.l2n(_load_chunk(tr[uniq_q[s:e]]) - mu)  # (b, M, D)
            mask_l = (inv_q >= s) & (inv_q < e)
            pos_l = np.flatnonzero(mask_l)
            ZL[pos_l] = xc[inv_q[pos_l] - s, land_m[pos_l]]

        for s in range(0, N_tr, 512):
            e = min(N_tr, s + 512)
            xc = orm.l2n(_load_chunk(tr[s:e]) - mu).reshape((e - s) * M, D)
            sz_tr[s * M : e * M] += inv_s * (xc @ ZL.T)
        for s in range(0, N_te, 512):
            e = min(N_te, s + 512)
            xc = orm.l2n(_load_chunk(te[s:e]) - mu).reshape((e - s) * M, D)
            sz_te[s * M : e * M] += inv_s * (xc @ ZL.T)
        del ZL

    dr_tr = np.sqrt(np.maximum(np.float32(2.0) - np.float32(2.0) * sz_tr, np.float32(0.0)))
    dr_te = np.sqrt(np.maximum(np.float32(2.0) - np.float32(2.0) * sz_te, np.float32(0.0)))
    del sz_tr, sz_te

    dr_ll = dr_tr[land, :]
    med_r = float(np.median(dr_ll[dr_ll > 1e-4])) if np.any(dr_ll > 1e-4) else 1.0
    QL = Qt[land_q]
    dq_tr = np.sqrt(np.maximum(np.float32(2.0) - np.float32(2.0) * (Qt @ QL.T), np.float32(0.0)))
    dq_te = np.sqrt(np.maximum(np.float32(2.0) - np.float32(2.0) * (Qe @ QL.T), np.float32(0.0)))
    dq_ll = dq_tr[land_q, :]
    med_q = float(np.median(dq_ll[dq_ll > 1e-4])) if np.any(dq_ll > 1e-4) else 1.0

    gr, gq, lam = 1.0 / med_r, 1.0 / med_q, 1.0
    K_tr = (np.float32(1.0) + np.repeat(np.exp(np.float32(-gq) * dq_tr), M, axis=0)) * np.exp(np.float32(-gr) * dr_tr)
    K_te = (np.float32(1.0) + np.repeat(np.exp(np.float32(-gq) * dq_te), M, axis=0)) * np.exp(np.float32(-gr) * dr_te)
    del dr_tr, dr_te, dq_tr, dq_te

    K_LL = K_tr[land, :].astype(np.float64)
    K_LL = 0.5 * (K_LL + K_LL.T)
    r_bar_m = Y_tr.mean(axis=0, keepdims=True)
    y_c = (Y_tr - r_bar_m).reshape(n_obs).astype(np.float64)
    G = np.zeros((m_u, m_u), dtype=np.float64)
    b_c = np.zeros(m_u, dtype=np.float64)
    for s0 in range(0, n_obs, 4096):
        e0 = min(n_obs, s0 + 4096)
        K64 = K_tr[s0:e0].astype(np.float64)
        G += K64.T @ K64
        b_c += K64.T @ y_c[s0:e0]
    G = 0.5 * (G + G.T)
    I_m = np.eye(m_u, dtype=np.float64)
    A_sym = 0.5 * ((G + lam * K_LL) + (G + lam * K_LL).T)
    a_full = None
    for jit in (1e-3, 1e-2, 1e-1, 1.0):
        try:
            a_full = cho_solve(cho_factor(A_sym + jit * I_m, overwrite_a=False), b_c)
            break
        except np.linalg.LinAlgError:
            continue
    if a_full is None:
        a_full = np.linalg.lstsq(A_sym + 1e-2 * I_m, b_c, rcond=None)[0]
    return np.clip((K_te @ a_full.astype(np.float32)).astype(np.float64).reshape(N_te, M) + r_bar_m, 0.0, 1.0)


def load_matched_64tok_moe_hellinger(tag: str, N: int, M: int) -> tuple[np.ndarray, np.ndarray]:
    """Load exact 64-token 4-layer MoE routing Hellinger coordinates (verified corr=1.0000 alignment).
    Returns (all_4l (N, M, 512), deep_3l (N, M, 384)).
    """
    if tag == "openspec":
        keep = ~np.load(ROOT / "results/openspec/labels.npz")["probe"].astype(bool)
        z = np.load(ROOT / "results/openspec/features/openspec_qwen3_30b_a3b.npz")
        r64 = z["route_64"].reshape(1000, 5, 4, 128)[keep]
    elif tag == "rb2k_full6":
        z = np.load(ROOT / "results/phase3/worker_answers/routerbench_qwen3_30b_a3b.npz")
        r64 = z["route_64"].reshape(2000, 6, 4, 128)
    elif tag == "xrb":
        z = np.load(ROOT / "results/xroutebench/features/xrb_prefix_qwen3_30b_a3b.npz")
        r64 = z["route_64"].reshape(N, M, 4, 128)
    elif tag == "sprout_hard":
        lab = np.load(ROOT / "results/sprout/labels.npz", allow_pickle=True)
        ds = lab["datasets"].astype(str)
        keep_ds = {
            "TIGER-Lab/MMLU-Pro",
            "Idavidrein/gpqa/gpqa_extended",
            "TAUR-Lab/MuSR",
            "TAUR-Lab/MuSR/object_placements",
            "TAUR-Lab/MuSR/team_allocation",
            "lighteval/MATH/all",
            "lighteval/MATH/all/test",
        }
        mask = np.isin(ds, list(keep_ds))
        z = np.load(ROOT / "results/sprout/features/sprout_prefix_qwen3_30b_a3b.npz")
        r64 = z["route_64"].reshape(len(ds), M, 4, 128)[mask]
    else:
        raise ValueError(tag)
    r64 = np.maximum(np.nan_to_num(r64.astype(np.float32), nan=0.0), 0.0)
    r64 /= np.maximum(r64.sum(axis=-1, keepdims=True), 1e-9)
    h64 = np.sqrt(r64).astype(np.float32)
    return h64.reshape(N, M, -1), h64[:, :, 1:, :].reshape(N, M, -1)


def jensen_oof_and_test(lc_oof: np.ndarray, lc_te: np.ndarray, C_tr: np.ndarray, c_sc: float) -> tuple[np.ndarray, np.ndarray]:
    c_te = jensen_corrected_cost_pred(lc_oof, lc_te, C_tr, c_sc)
    N_tr, M = C_tr.shape
    c_oof = np.zeros((N_tr, M), dtype=np.float64)
    q_folds = np.arange(N_tr) % 5
    for fk in range(5):
        va = q_folds == fk
        c_oof[va] = jensen_corrected_cost_pred(lc_oof[~va], lc_oof[va], C_tr[~va], c_sc)
    return c_oof, c_te


# =============================================================================
# CASCADE SWEEPS (EXACT T=1, T=2, T=3, T=4 + CHEAP-FIRST + PARETO CURVE EXPORT)
# =============================================================================
def evaluate_pareto_with_curve(
    points: list[tuple[float, float, float]],
    c_lo: float,
    c_bs: float,
    bs_acc: float,
    max_curve_pts: int = 100,
) -> dict[str, Any]:
    """Exact paper Pareto envelope evaluator + compact upper-envelope curve points for Figure 5."""
    pts = sorted(points, key=lambda x: (x[0], -x[1]))
    env, ba = [], -1e9
    for c, a, cl in pts:
        if a > ba + 1e-9:
            env.append((float(c), float(a), float(cl)))
            ba = a
    ec = np.array([p[0] for p in env], dtype=np.float64)
    ea = np.array([p[1] for p in env], dtype=np.float64)
    ecl = np.array([p[2] for p in env], dtype=np.float64)
    grid = np.linspace(c_lo, c_bs, 500)
    aiq = float(np.trapezoid(np.interp(grid, ec, ea, left=ea[0], right=ea[-1]), grid) / max(c_bs - c_lo, 1e-12))
    acc_bs = float(np.interp(c_bs, ec, ea, left=ea[0], right=ea[-1]))
    c50 = float(np.interp(0.5 * c_bs, ec, ecl, left=ecl[0], right=ecl[-1]))
    cbs = float(np.interp(c_bs, ec, ecl, left=ecl[0], right=ecl[-1]))

    def sav_at(frac: float) -> float | None:
        tgt = frac * bs_acc
        if ea[-1] < tgt:
            return None
        c_req = ec[0] if ea[0] >= tgt else float(np.interp(tgt, ea, ec))
        return round((1.0 - c_req / c_bs) * 100.0, 2)

    # Compact downsampled upper-envelope curve: [cost_pct_bs, acc_pct, avg_calls]
    if len(env) <= max_curve_pts:
        sel = env
    else:
        ix = np.unique(np.linspace(0, len(env) - 1, max_curve_pts, dtype=int))
        sel = [env[i] for i in ix]
    curve = [[round(c / c_bs * 100.0, 3), round(a, 3), round(cl, 3)] for c, a, cl in sel]

    return {
        "aiq_bs": round(aiq, 2),
        "acc_at_bs_cost": round(acc_bs, 2),
        "max_acc": round(float(ea[-1]), 2),
        "sav95": sav_at(0.95),
        "sav98": sav_at(0.98),
        "sav100": sav_at(1.00),
        "calls_at_50bs": round(c50, 2),
        "calls_at_bs": round(cbs, 2),
        "max_calls": round(float(ecl[-1]), 2),
        "ge_bs": bool(acc_bs >= bs_acc - 1e-9),
        "min_c": float(ec[0]),
        "max_c": float(ec[-1]),
        "curve": curve,
    }


def aiq_on_common_interval(curve: list[list[float]], lo_pct: float, hi_pct: float = 100.0) -> float:
    xs = np.array([p[0] for p in curve], dtype=np.float64)
    ys = np.array([p[1] for p in curve], dtype=np.float64)
    grid = np.linspace(lo_pct, hi_pct, 400)
    return round(float(np.trapezoid(np.interp(grid, xs, ys, left=ys[0], right=ys[-1]), grid) / max(hi_pct - lo_pct, 1e-12)), 2)


def sweep_progconf_t4(
    Y_ev: np.ndarray,
    C_ev: np.ndarray,
    C_ver: np.ndarray,
    P_s1: np.ndarray,
    C_hat: np.ndarray,
    P_ver: np.ndarray,
    V_hat: np.ndarray,
    max_calls: int = 4,
) -> dict[int, list[tuple[float, float, float]]]:
    """Pure Confidence-Threshold Progressive Tier Cascade (T=2, 3, 4).
    BIT-IDENTICAL to `r2.sweep_progconf(..., max_calls=3)` for T=2 and T=3, and cleanly
    nested for T=4 (`m4 = argmax(P_s1 - 0.0225*lam2*CV_hat)`, `th3 = th1 * r2^2`)!
    """
    N, M = Y_ev.shape
    T = min(max_calls, M)
    idx = np.arange(N)
    CV_hat = C_hat + V_hat
    c_scale = max(float(np.median(C_ev.mean(0))), 1e-9)
    pre = r2.sweep_pre_route(Y_ev, C_ev, P_s1, C_hat)
    all_pts = {t: list(pre) for t in range(2, T + 1)}

    lam1_grid = np.concatenate([[0.0], np.geomspace(5e-3 / c_scale, 25.0 / c_scale, 12)])
    th1_grid = (0.45, 0.58, 0.68, 0.76, 0.83, 0.89, 0.94, 0.98)
    r2_grid = (0.60, 0.80, 0.95)
    skip_grid = (0.88, 0.96, 1.01)

    for lam1 in lam1_grid:
        m1 = (P_s1 - lam1 * C_hat).argmax(axis=1)
        for frac in (0.0, 0.15, 0.40, 0.80):
            lam2 = lam1 * frac
            ladder = np.zeros((T, N), dtype=np.int64)
            called = np.zeros((N, M), dtype=bool)
            ladder[0] = m1
            called[idx, m1] = True
            m2 = np.where(called, -1e18, P_s1 - lam2 * CV_hat).argmax(axis=1)
            ladder[1] = m2
            called[idx, m2] = True
            if T >= 3:
                m3 = np.where(called, -1e18, P_s1 - (0.15 * lam2) * CV_hat).argmax(axis=1)
                ladder[2] = m3
                called[idx, m3] = True
            if T >= 4:
                m4 = np.where(called, -1e18, P_s1 - (0.0225 * lam2) * CV_hat).argmax(axis=1)
                ladder[3] = m4

            y_l = Y_ev[idx[None, :], ladder]
            c_l = C_ev[idx[None, :], ladder]
            v_l = C_ver[idx[None, :], ladder]
            p_l = P_ver[idx[None, :], ladder]
            ps1_0 = P_s1[idx, ladder[0]]

            bp = np.zeros((T, N), dtype=np.float64)
            by = np.zeros((T, N), dtype=np.float64)
            cc = np.zeros((T, N), dtype=np.float64)
            bp[0], by[0], cc[0] = p_l[0], y_l[0], c_l[0] + v_l[0]
            for s in range(1, T):
                better = p_l[s] > bp[s - 1]
                bp[s] = np.where(better, p_l[s], bp[s - 1])
                by[s] = np.where(better, y_l[s], by[s - 1])
                cc[s] = cc[s - 1] + c_l[s] + v_l[s]

            for th1 in th1_grid:
                e1 = bp[0] < th1
                c2 = np.where(e1, cc[1], cc[0])
                y2 = np.where(e1, by[1], by[0])
                n2 = 1.0 + e1.astype(np.float64)
                for ts in skip_grid:
                    ver = ps1_0 < ts
                    pt2 = (float(np.where(ver, c2, c_l[0]).mean()),
                           float(np.where(ver, y2, y_l[0]).mean() * 100.0),
                           float(np.where(ver, n2, 1.0).mean()))
                    for t in range(2, T + 1):
                        all_pts[t].append(pt2)
                if T >= 3 and e1.any():
                    for r2_v in r2_grid:
                        e2 = e1 & (bp[1] < (th1 * r2_v))
                        c3 = np.where(e2, cc[2], c2)
                        y3 = np.where(e2, by[2], y2)
                        n3 = n2 + e2.astype(np.float64)
                        for ts in skip_grid:
                            ver = ps1_0 < ts
                            pt3 = (float(np.where(ver, c3, c_l[0]).mean()),
                                   float(np.where(ver, y3, y_l[0]).mean() * 100.0),
                                   float(np.where(ver, n3, 1.0).mean()))
                            all_pts[3].append(pt3)
                            if T >= 4:
                                all_pts[4].append(pt3)
                        if T >= 4 and e2.any():
                            e3 = e2 & (bp[2] < (th1 * r2_v * r2_v))
                            c4 = np.where(e3, cc[3], c3)
                            y4 = np.where(e3, by[3], y3)
                            n4 = n3 + e3.astype(np.float64)
                            for ts in skip_grid:
                                ver = ps1_0 < ts
                                pt4 = (float(np.where(ver, c4, c_l[0]).mean()),
                                       float(np.where(ver, y4, y_l[0]).mean() * 100.0),
                                       float(np.where(ver, n4, 1.0).mean()))
                                all_pts[4].append(pt4)
    return all_pts


def sweep_cheap_first_t2_t3(
    Y_ev: np.ndarray,
    C_ev: np.ndarray,
    C_scout: np.ndarray,
    P_ver: np.ndarray,
    ch_idx: int,
    bs_idx: int,
) -> tuple[list[tuple[float, float, float]], list[tuple[float, float, float]]]:
    """Fixed query-independent Cheap-First -> Strong (T=2) and Cheap-First -> Mid -> Strong (T=3)
    using exact realized billing `C_ext+ver` and zero Step-1 query routing!
    """
    M = Y_ev.shape[1]
    y1, c1_raw, v1, p1 = Y_ev[:, ch_idx], C_ev[:, ch_idx], C_scout[:, ch_idx], P_ver[:, ch_idx]
    c1 = c1_raw + v1
    y_bs, c_bs, v_bs, p_bs = Y_ev[:, bs_idx], C_ev[:, bs_idx], C_scout[:, bs_idx], P_ver[:, bs_idx]

    # T=2: exact `sweep_legacy_cheap_first` (ch_idx -> bs_idx)
    y2_bs = np.where(p_bs > p1, y_bs, y1)
    c2_bs = c1 + c_bs + v_bs
    pts_t2 = [(float(c1_raw.mean()), float(y1.mean() * 100.0), 1.0)]
    for q in np.linspace(0.05, 1.0, 20):
        thr = float(np.quantile(p1, q))
        esc = p1 <= thr
        pts_t2.append((float(np.where(esc, c2_bs, c1).mean()), float(np.where(esc, y2_bs, y1).mean() * 100.0), 1.0 + float(esc.mean())))

    # T=3: fixed query-independent progressive ladder (ch_idx -> mid_idx -> bs_idx)
    pts_t3 = list(pts_t2)
    m_costs = C_ev.mean(axis=0)
    th1_grid = tuple(np.unique(np.concatenate([
        np.array([0.30, 0.45, 0.58, 0.68, 0.76, 0.83, 0.89, 0.94, 0.98, 1.01]),
        np.quantile(p1, np.linspace(0.10, 1.00, 10)),
    ])))
    for mid_idx in range(M):
        if mid_idx in (ch_idx, bs_idx) or m_costs[mid_idx] > m_costs[bs_idx] + 1e-12:
            continue
        y2, c2, v2, p2 = Y_ev[:, mid_idx], C_ev[:, mid_idx], C_scout[:, mid_idx], P_ver[:, mid_idx]
        bp2 = np.where(p2 > p1, p2, p1)
        by2 = np.where(p2 > p1, y2, y1)
        cc2 = c1 + c2 + v2
        by3 = np.where(p_bs > bp2, y_bs, by2)
        cc3 = cc2 + c_bs + v_bs
        for th1 in th1_grid:
            e1 = p1 < th1
            c_h2 = np.where(e1, cc2, c1)
            y_h2 = np.where(e1, by2, y1)
            n_h2 = 1.0 + e1.astype(np.float64)
            pts_t3.append((float(c_h2.mean()), float(y_h2.mean() * 100.0), float(n_h2.mean())))
            if e1.any():
                for r2_v in (0.60, 0.80, 0.95, 1.00):
                    e2 = e1 & (bp2 < (th1 * r2_v))
                    pts_t3.append((
                        float(np.where(e2, cc3, c_h2).mean()),
                        float(np.where(e2, by3, y_h2).mean() * 100.0),
                        float((n_h2 + e2.astype(np.float64)).mean()),
                    ))
    return pts_t2, pts_t3


# =============================================================================
# STRICT LEAK-FREE PROSPECTIVE POLICY SELECTION + RATE-MATCHED RANDOM STOPPING
# =============================================================================
def eval_frozen_policy_full(
    Y: np.ndarray,
    C: np.ndarray,
    C_ver: np.ndarray,
    P_s1: np.ndarray,
    C_hat: np.ndarray,
    P_ver: np.ndarray | None,
    V_hat: np.ndarray | None,
    policy: tuple,
) -> dict[str, np.ndarray]:
    """Evaluate a SINGLE frozen policy tuple on held-out `te` with 100% causal billing,
    returning adaptive, rate-matched random stopping, Always-2, and Always-3 vectors!
    """
    N, M = Y.shape
    idx = np.arange(N)
    kind = policy[0]
    z0 = np.zeros(N, dtype=np.float64)

    if kind == "pre":
        lam1 = policy[1]
        m1 = (P_s1 - lam1 * C_hat).argmax(axis=1)
        y1, c1 = Y[idx, m1], C[idx, m1]
        return {
            "y": y1, "c": c1, "calls": np.ones(N, dtype=np.float64),
            "ver": z0, "esc2": z0, "esc3": z0,
            "rand_y": y1.copy(), "rand_c": c1.copy(),
            "alw2_y": y1.copy(), "alw2_c": c1.copy(),
            "alw3_y": y1.copy(), "alw3_c": c1.copy(),
        }

    assert P_ver is not None and V_hat is not None
    CV_hat = C_hat + V_hat

    if kind == "progconf":
        _, lam1, frac, th1, r2_v, tau_skip = policy
        m1 = (P_s1 - lam1 * C_hat).argmax(axis=1)
        called = np.zeros((N, M), dtype=bool)
        called[idx, m1] = True
        lam2 = lam1 * frac
        m2 = np.where(called, -1e18, P_s1 - lam2 * CV_hat).argmax(axis=1)
        called[idx, m2] = True
        m3 = np.where(called, -1e18, P_s1 - (0.15 * lam2) * CV_hat).argmax(axis=1)

        y1, c1, v1, p1 = Y[idx, m1], C[idx, m1], C_ver[idx, m1], P_ver[idx, m1]
        y2, c2, v2, p2 = Y[idx, m2], C[idx, m2], C_ver[idx, m2], P_ver[idx, m2]
        y3, c3, v3, p3 = Y[idx, m3], C[idx, m3], C_ver[idx, m3], P_ver[idx, m3]

        bp2 = np.where(p2 > p1, p2, p1)
        by2 = np.where(p2 > p1, y2, y1)
        cc2 = c1 + v1 + c2 + v2
        by3 = np.where(p3 > bp2, y3, by2)
        cc3 = cc2 + c3 + v3

        ver = P_s1[idx, m1] < tau_skip
        e1 = ver & (p1 < th1)
        e2 = (e1 & (bp2 < (th1 * r2_v))) if r2_v > 0.0 else np.zeros(N, dtype=bool)

        y_out = np.where(e2, by3, np.where(e1, by2, y1))
        c_out = np.where(e2, cc3, np.where(e1, cc2, np.where(ver, c1 + v1, c1)))
        calls = 1.0 + e1.astype(np.float64) + e2.astype(np.float64)

        # Exact analytical query-independent rate-matched random stopping (strictly favorable to random: 0 ver fee on 1-call!)
        p_e1 = float(e1.mean())
        p_e2 = float(e2.mean())
        rand_y = (1.0 - p_e1) * y1 + (p_e1 - p_e2) * by2 + p_e2 * by3
        rand_c = (1.0 - p_e1) * c1 + (p_e1 - p_e2) * cc2 + p_e2 * cc3
        return {
            "y": y_out, "c": c_out, "calls": calls,
            "ver": ver.astype(np.float64), "esc2": e1.astype(np.float64), "esc3": e2.astype(np.float64),
            "rand_y": rand_y, "rand_c": rand_c,
            "alw2_y": by2, "alw2_c": cc2,
            "alw3_y": by3, "alw3_c": cc3,
        }

    if kind == "dyn":
        _, s1_mode, s1_val, lam2, gam, th2, tau_skip = policy
        if s1_mode == "util":
            m1 = (P_s1 - s1_val * C_hat).argmax(axis=1)
        else:
            p_max = P_s1.max(axis=1, keepdims=True)
            m1 = np.where(P_s1 >= (p_max - s1_val), -C_hat, -1e18 + P_s1).argmax(axis=1)
        p1_s1, p1_v = P_s1[idx, m1], P_ver[idx, m1]
        y1, c1, v1 = Y[idx, m1], C[idx, m1], C_ver[idx, m1]

        u_wc1 = P_s1 - lam2 * CV_hat
        u_wc1[idx, m1] = -1e18
        ver = (u_wc1.max(axis=1) > 0.0) & (p1_s1 < tau_skip)

        u2 = (1.0 - p1_v)[:, None] * P_s1 - lam2 * CV_hat
        u2[idx, m1] = -1e18
        m2 = u2.argmax(axis=1)
        e1 = ver & (u2[idx, m2] > 0.0)

        p2_v, y2 = P_ver[idx, m2], Y[idx, m2]
        bp2 = np.where(p2_v > p1_v, p2_v, p1_v)
        by2 = np.where(p2_v > p1_v, y2, y1)
        cc2 = c1 + v1 + C[idx, m2] + C_ver[idx, m2]

        u3 = (1.0 - bp2)[:, None] * P_s1 - (lam2 * gam) * CV_hat
        u3[idx, m1] = -1e18
        u3[idx, m2] = -1e18
        m3 = u3.argmax(axis=1)
        e2 = (e1 & (bp2 < th2) & (u3[idx, m3] > 0.0)) if th2 > 0.0 else np.zeros(N, dtype=bool)
        p3_v, y3 = P_ver[idx, m3], Y[idx, m3]
        by3 = np.where(p3_v > bp2, y3, by2)
        cc3 = cc2 + C[idx, m3] + C_ver[idx, m3]

        y_out = np.where(e2, by3, np.where(e1, by2, y1))
        c_out = np.where(e2, cc3, np.where(e1, cc2, np.where(ver, c1 + v1, c1)))
        calls = 1.0 + e1.astype(np.float64) + e2.astype(np.float64)

        p_e1 = float(e1.mean())
        p_e2 = float(e2.mean())
        rand_y = (1.0 - p_e1) * y1 + (p_e1 - p_e2) * by2 + p_e2 * by3
        rand_c = (1.0 - p_e1) * c1 + (p_e1 - p_e2) * cc2 + p_e2 * cc3
        return {
            "y": y_out, "c": c_out, "calls": calls,
            "ver": ver.astype(np.float64), "esc2": e1.astype(np.float64), "esc3": e2.astype(np.float64),
            "rand_y": rand_y, "rand_c": rand_c,
            "alw2_y": by2, "alw2_c": cc2,
            "alw3_y": by3, "alw3_c": cc3,
        }

    raise ValueError(f"Unknown policy kind: {kind}")


def select_prospective_policies_all3(
    Y_tr: np.ndarray,
    C_tr: np.ndarray,
    C_ver_tr: np.ndarray,
    P_s1_oof: np.ndarray,
    C_hat_oof: np.ndarray,
    P_ver_oof: np.ndarray | None,
    V_hat_tr: np.ndarray | None,
    family: str,
) -> dict[str, tuple]:
    """Strictly leak-free fold-internal policy selection on training-fold OOF/LOO for:
      - `50bs`:  maximize score subject to cost <= 0.50 * c_bs_tr
      - `100bs`: maximize score subject to cost <= 1.00 * c_bs_tr
      - `t95`:   minimize cost subject to score >= 0.95 * a_bs_tr (exact unbuffered protocol!)
    """
    N_tr, M = Y_tr.shape
    idx = np.arange(N_tr)
    m_accs = Y_tr.mean(0) * 100.0
    m_costs = C_tr.mean(0)
    bs_tr = int(np.argmax(m_accs))
    a_bs_tr = float(m_accs[bs_tr])
    c_bs_tr = float(m_costs[bs_tr])
    c_scale = max(float(np.median(m_costs)), 1e-9)

    cand: list[tuple[tuple, float, float]] = []
    # Always include T=1 pre-routing points
    for l1 in np.concatenate([[0.0], np.geomspace(1e-3 / c_scale, 60.0 / c_scale, 70)]):
        m1 = (P_s1_oof - l1 * C_hat_oof).argmax(axis=1)
        cand.append((("pre", float(l1)), float(C_tr[idx, m1].mean()), float(Y_tr[idx, m1].mean() * 100.0)))

    if family == "progconf_t3" and P_ver_oof is not None and V_hat_tr is not None:
        CV_hat = C_hat_oof + V_hat_tr
        lam1_grid = np.concatenate([[0.0], np.geomspace(5e-3 / c_scale, 25.0 / c_scale, 12)])
        th1_grid = (0.45, 0.58, 0.68, 0.76, 0.83, 0.89, 0.94, 0.98)
        r2_grid = (0.60, 0.80, 0.95)
        skip_grid = (0.88, 0.96, 1.01)
        for l1 in lam1_grid:
            m1 = (P_s1_oof - l1 * C_hat_oof).argmax(axis=1)
            ps1_0 = P_s1_oof[idx, m1]
            y1, c1, v1, p1 = Y_tr[idx, m1], C_tr[idx, m1], C_ver_tr[idx, m1], P_ver_oof[idx, m1]
            cc1 = c1 + v1
            for frac in (0.0, 0.15, 0.40, 0.80):
                called = np.zeros((N_tr, M), dtype=bool)
                called[idx, m1] = True
                lam2 = l1 * frac
                m2 = np.where(called, -1e18, P_s1_oof - lam2 * CV_hat).argmax(axis=1)
                called[idx, m2] = True
                m3 = np.where(called, -1e18, P_s1_oof - (0.15 * lam2) * CV_hat).argmax(axis=1)

                y2, c2, v2, p2 = Y_tr[idx, m2], C_tr[idx, m2], C_ver_tr[idx, m2], P_ver_oof[idx, m2]
                y3, c3, v3, p3 = Y_tr[idx, m3], C_tr[idx, m3], C_ver_tr[idx, m3], P_ver_oof[idx, m3]
                bp2 = np.where(p2 > p1, p2, p1)
                by2 = np.where(p2 > p1, y2, y1)
                cc2 = cc1 + c2 + v2
                by3 = np.where(p3 > bp2, y3, by2)
                cc3 = cc2 + c3 + v3

                for th1 in th1_grid:
                    e1_raw = p1 < th1
                    c_h2 = np.where(e1_raw, cc2, cc1)
                    y_h2 = np.where(e1_raw, by2, y1)
                    for ts in skip_grid:
                        ver = ps1_0 < ts
                        cand.append((
                            ("progconf", float(l1), float(frac), float(th1), 0.0, float(ts)),
                            float(np.where(ver, c_h2, c1).mean()),
                            float(np.where(ver, y_h2, y1).mean() * 100.0),
                        ))
                    if e1_raw.any():
                        for r2_v in r2_grid:
                            e2_raw = e1_raw & (bp2 < (th1 * r2_v))
                            c_h3 = np.where(e2_raw, cc3, c_h2)
                            y_h3 = np.where(e2_raw, by3, y_h2)
                            for ts in skip_grid:
                                ver = ps1_0 < ts
                                cand.append((
                                    ("progconf", float(l1), float(frac), float(th1), float(r2_v), float(ts)),
                                    float(np.where(ver, c_h3, c1).mean()),
                                    float(np.where(ver, y_h3, y1).mean() * 100.0),
                                ))

    elif family in ("eu_t2", "dyn_t3") and P_ver_oof is not None and V_hat_tr is not None:
        CV_hat = C_hat_oof + V_hat_tr
        lam1_grid = np.concatenate([[0.0], np.geomspace(5e-3 / c_scale, 25.0 / c_scale, 14 if family == "eu_t2" else 10)])
        lam2_grid = np.concatenate([[0.0], np.geomspace(1e-3 / c_scale, 60.0 / c_scale, 18 if family == "eu_t2" else 12)])
        s1_specs = [("util", float(l1)) for l1 in lam1_grid]
        if family == "dyn_t3":
            s1_specs += [("gap", g1) for g1 in (0.04, 0.10, 0.20)]
        p_max = P_s1_oof.max(axis=1, keepdims=True)
        for s1_mode, s1_val in s1_specs:
            if s1_mode == "util":
                m1 = (P_s1_oof - s1_val * C_hat_oof).argmax(axis=1)
            else:
                m1 = np.where(P_s1_oof >= (p_max - s1_val), -C_hat_oof, -1e18 + P_s1_oof).argmax(axis=1)
            p1_s1, p1_v = P_s1_oof[idx, m1], P_ver_oof[idx, m1]
            y1, c1, v1 = Y_tr[idx, m1], C_tr[idx, m1], C_ver_tr[idx, m1]
            for l2 in lam2_grid:
                u_wc1 = P_s1_oof - l2 * CV_hat
                u_wc1[idx, m1] = -1e18
                can_ever = u_wc1.max(axis=1) > 0.0
                if not can_ever.any():
                    continue
                u2 = (1.0 - p1_v)[:, None] * P_s1_oof - l2 * CV_hat
                u2[idx, m1] = -1e18
                m2 = u2.argmax(axis=1)
                e1 = can_ever & (u2[idx, m2] > 0.0)
                p2_v, y2 = P_ver_oof[idx, m2], Y_tr[idx, m2]
                bp2 = np.where(e1 & (p2_v > p1_v), p2_v, p1_v)
                by2 = np.where(e1 & (p2_v > p1_v), y2, y1)
                cc2 = np.where(e1, c1 + v1 + C_tr[idx, m2] + C_ver_tr[idx, m2], c1 + v1)
                for ts in (0.88, 0.96, 1.01):
                    ver = can_ever & (p1_s1 < ts)
                    cand.append((
                        ("dyn", s1_mode, s1_val, float(l2), 1.0, 0.0, float(ts)),
                        float(np.where(ver, cc2, c1).mean()),
                        float(np.where(ver, by2, y1).mean() * 100.0),
                    ))
                if family == "dyn_t3" and e1.any():
                    for gam in (0.30, 0.65):
                        u3 = (1.0 - bp2)[:, None] * P_s1_oof - (l2 * gam) * CV_hat
                        u3[idx, m1] = -1e18
                        u3[idx, m2] = -1e18
                        m3 = u3.argmax(axis=1)
                        bu3 = u3[idx, m3]
                        p3_v, y3 = P_ver_oof[idx, m3], Y_tr[idx, m3]
                        c3_add = C_tr[idx, m3] + C_ver_tr[idx, m3]
                        for th2 in (0.50, 0.72):
                            e2 = e1 & (bp2 < th2) & (bu3 > 0.0)
                            by3 = np.where(e2 & (p3_v > bp2), y3, by2)
                            cc3 = np.where(e2, cc2 + c3_add, cc2)
                            for ts in (0.92, 1.01):
                                ver = can_ever & (p1_s1 < ts)
                                cand.append((
                                    ("dyn", s1_mode, s1_val, float(l2), float(gam), float(th2), float(ts)),
                                    float(np.where(ver, cc3, c1).mean()),
                                    float(np.where(ver, by3, y1).mean() * 100.0),
                                ))

    def pick_budget(frac: float) -> tuple:
        feas = [x for x in cand if x[1] <= frac * c_bs_tr]
        if feas:
            return max(feas, key=lambda x: (x[2], -x[1]))[0]
        return min(cand, key=lambda x: x[1])[0]

    feas95 = [x for x in cand if x[2] >= 0.95 * a_bs_tr]
    pol_t95 = min(feas95, key=lambda x: x[1])[0] if feas95 else max(cand, key=lambda x: x[2])[0]
    return {"50bs": pick_budget(0.50), "100bs": pick_budget(1.00), "t95": pol_t95}


def paired_bootstrap_ci(diff_arr: np.ndarray, n_boot: int = 2000, seed: int = 42) -> list[float]:
    rng = np.random.default_rng(seed)
    n = len(diff_arr)
    mean_d = float(diff_arr.mean() * 100.0)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff_arr[idx].mean(axis=1) * 100.0
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [round(mean_d, 2), round(float(lo), 2), round(float(hi), 2)]


# =============================================================================
# PHASE 1: PARALLEL FOLD WORKER (42 FOLDS ACROSS ALL 7 SPLITS)
# =============================================================================
def fold_worker(tag: str, sp: str, fi: int) -> dict[str, Any]:
    fdir, edir = FAST_CACHE / tag, EXTRA_CACHE / tag
    meta = json.loads((fdir / "meta.json").read_text())
    tr = np.asarray(meta["splits"][sp][fi][0], dtype=np.int64)
    te = np.asarray(meta["splits"][sp][fi][1], dtype=np.int64)
    Y = np.asarray(np.load(fdir / "Y.npy", mmap_mode="r"), dtype=np.float64)
    C = np.asarray(np.load(fdir / "C.npy", mmap_mode="r"), dtype=np.float64)
    Y_tr, C_tr, Y_te, C_te = Y[tr], C[tr], Y[te], C[te]
    N, M = Y.shape
    n_tr, n_te = len(tr), len(te)

    # Exact honest realized & ex-ante billing (100% consistent with compute_scout_cost_matrix!)
    ans_tr = np.asarray(np.load(fdir / "qwen3_30b_a3b_ans_tok.npy", mmap_mode="r")[tr], dtype=np.float64)
    ans_te = np.asarray(np.load(fdir / "qwen3_30b_a3b_ans_tok.npy", mmap_mode="r")[te], dtype=np.float64)

    def _cost_pair(ctr: np.ndarray, cte: np.ndarray):
        vtr = np.broadcast_to(ctr.mean(axis=0, keepdims=True), (n_tr, M)).copy()
        vte = np.broadcast_to(ctr.mean(axis=0, keepdims=True), (n_te, M)).copy()
        return ctr, cte, vtr, vte

    c_emb_tr, c_emb_te, v_emb_tr, v_emb_te = _cost_pair(fmc.compute_emb4b_cost(tag, ans_tr), fmc.compute_emb4b_cost(tag, ans_te))
    c_1s3_tr, c_1s3_te, v_1s3_tr, v_1s3_te = _cost_pair(
        fmc.compute_custom_scout_cost(tag, ans_tr, ("qwen3_30b_a3b",)),
        fmc.compute_custom_scout_cost(tag, ans_te, ("qwen3_30b_a3b",)),
    )
    c_2s7_tr, c_2s7_te, v_2s7_tr, v_2s7_te = _cost_pair(
        fmc.compute_custom_scout_cost(tag, ans_tr, ("qwen3_30b_a3b", "gemma4_26b_a4b")),
        fmc.compute_custom_scout_cost(tag, ans_te, ("qwen3_30b_a3b", "gemma4_26b_a4b")),
    )
    c_zero_tr = np.zeros_like(c_emb_tr)
    c_zero_te = np.zeros_like(c_emb_te)

    # -------------------------------------------------------------------------
    # STEP 1 (Obs. 1): 100% Training-Free NW Query Retrieval (+ Emb-4B RBF ref)
    # -------------------------------------------------------------------------
    emb_mm = np.load(fdir / "emb4b.npy", mmap_mode="r")
    qe_tr_raw = np.asarray(emb_mm[tr], dtype=np.float32)
    qe_te_raw = np.asarray(emb_mm[te], dtype=np.float32)
    mu_e = qe_tr_raw.mean(0, keepdims=True)
    Qe_tr, Qe_te = orm.l2n(qe_tr_raw - mu_e), orm.l2n(qe_te_raw - mu_e)
    P_s1_emb_tr, C_s1_emb_tr, P_s1_emb_te, C_s1_emb_te = orm.nw_step1_0train(Qe_tr, Qe_te, Y_tr, C_tr, tau=0.08)

    # Emb-4B RBF query-only reference for strict Table 9 comparison against Table 2's Query-Only (Emb-4B)
    c_sc_tr = max(float(np.median(C_tr)), 1e-9)
    logC_tr = np.log1p(np.maximum(C_tr, 0.0) / c_sc_tr)
    lc_e_oof, lc_e_te = rbf_kernel_oof_and_test([qe_tr_raw], [qe_te_raw], logC_tr, [1.0], n_landmarks=900)
    C_erbf_oof, C_erbf_te = jensen_oof_and_test(lc_e_oof, lc_e_te, C_tr, c_sc_tr)
    pe_rbf_oof_r, pe_rbf_te_r = rbf_kernel_oof_and_test([qe_tr_raw], [qe_te_raw], Y_tr, [1.0], n_landmarks=1000)
    P_erbf_oof, P_erbf_te = platt_oof_and_test(pe_rbf_oof_r, Y_tr, pe_rbf_te_r)

    # MoE Step 1 (Qwen3-30B-A3B deep-half S0 + Sk)
    r0_tr = orm.norm_prob(np.asarray(np.load(fdir / "q3_r0.npy", mmap_mode="r")[tr]))
    r0_te = orm.norm_prob(np.asarray(np.load(fdir / "q3_r0.npy", mmap_mode="r")[te]))
    qdr_key = "q3_r8.npy" if meta["has_q8"] else "q3_r4.npy"
    rk_tr = orm.norm_prob(np.asarray(np.load(fdir / qdr_key, mmap_mode="r")[tr]))
    rk_te = orm.norm_prob(np.asarray(np.load(fdir / qdr_key, mmap_mode="r")[te]))
    lo50 = int(round(r0_tr.shape[1] * 0.50))
    qm_tr_raw = np.hstack([np.sqrt(r0_tr[:, lo50:, :]).reshape(n_tr, -1), np.sqrt(rk_tr[:, lo50:, :]).reshape(n_tr, -1)])
    qm_te_raw = np.hstack([np.sqrt(r0_te[:, lo50:, :]).reshape(n_te, -1), np.sqrt(rk_te[:, lo50:, :]).reshape(n_te, -1)])
    mu_q = qm_tr_raw.mean(0, keepdims=True)
    sd_q = np.maximum(qm_tr_raw.std(0, keepdims=True), np.float32(1e-3))

    # Plain 0-IDF ablation
    Qp_tr, Qp_te = orm.l2n(qm_tr_raw - mu_q), orm.l2n(qm_te_raw - mu_q)
    P_s1_pln_tr, C_s1_pln_tr, P_s1_pln_te, C_s1_pln_te = orm.nw_step1_0train(Qp_tr, Qp_te, Y_tr, C_tr, tau=0.08)

    # Canonical IDF80 Step 1
    Qm_tr = orm.l2n((qm_tr_raw - mu_q) / np.power(sd_q, np.float32(0.80)))
    Qm_te = orm.l2n((qm_te_raw - mu_q) / np.power(sd_q, np.float32(0.80)))
    P_s1_moe_tr, C_s1_moe_tr, P_s1_moe_te, C_s1_moe_te = orm.nw_step1_0train(Qm_tr, Qm_te, Y_tr, C_tr, tau=0.08)
    del r0_tr, r0_te, rk_tr, rk_te, qm_tr_raw, qm_te_raw

    preds: dict[str, np.ndarray] = {}
    oof_store: dict[str, np.ndarray] = {}

    # -------------------------------------------------------------------------
    # EMB-4B OCCAM O2 (#HP=0) + TABLE 10 PANEL B (64-TOK CONTROLS UNDER SAME O2)
    # -------------------------------------------------------------------------
    er_tr = np.asarray(np.load(fdir / "emb4b_resp64.npy", mmap_mode="r")[tr], dtype=np.float32)
    er_te = np.asarray(np.load(fdir / "emb4b_resp64.npy", mmap_mode="r")[te], dtype=np.float32)
    ed_tr = (er_tr - orm.l2n(qe_tr_raw)[:, None, :]).astype(np.float32)
    ed_te = (er_te - orm.l2n(qe_te_raw)[:, None, :]).astype(np.float32)
    Z_eb_d_tr, Z_eb_d_te, _ = orm.zca_dense_clean(ed_tr, ed_te, max_dim=320)
    Z_eb_r_tr, Z_eb_r_te, _ = orm.zca_dense_clean(er_tr, er_te, max_dim=320)
    del er_tr, er_te, ed_tr, ed_te, qe_tr_raw, qe_te_raw

    # Main Emb4B_Occam_O2 (uses Emb-4B Step 1 query Qe)
    oof_eb, pk_eb = orm.run_o2_pure1kernel_bundle(
        [Z_eb_d_tr], [Z_eb_d_te], Y_tr, Qt=Qe_tr, Qe=Qe_te,
        specs=[("Emb4B_Occam_O2", "QR", "median", "median", 1.0, True)],
    )
    preds.update(pk_eb)
    oof_store.update(oof_eb)

    # Table 10 Panel B: Matched 64-tok Emb-4B on fixed MoER Step 1 query Qm + exact same O2_QR_Med!
    _, pk_c64_ed = orm.run_o2_pure1kernel_bundle(
        [Z_eb_d_tr], [Z_eb_d_te], Y_tr, Qt=Qm_tr, Qe=Qm_te,
        specs=[("Ctrl64_Emb4B_Diff", "QR", "median", "median", 1.0, False)],
    )
    _, pk_c64_er = orm.run_o2_pure1kernel_bundle(
        [Z_eb_r_tr], [Z_eb_r_te], Y_tr, Qt=Qm_tr, Qe=Qm_te,
        specs=[("Ctrl64_Emb4B_Resp", "QR", "median", "median", 1.0, False)],
    )
    preds.update(pk_c64_ed)
    preds.update(pk_c64_er)
    del Z_eb_d_tr, Z_eb_d_te, Z_eb_r_tr, Z_eb_r_te

    # Table 10 Panel B: Matched 64-tok 4-layer MoE routing on fixed MoER Step 1 query Qm + exact same O2_QR_Med!
    m64_4l, m64_3l = load_matched_64tok_moe_hellinger(tag, N, M)
    Z_m64_4l_tr, Z_m64_4l_te, _ = orm.zca_dense_clean(m64_4l[tr], m64_4l[te], max_dim=320)
    Z_m64_3l_tr, Z_m64_3l_te, _ = orm.zca_dense_clean(m64_3l[tr], m64_3l[te], max_dim=320)
    del m64_4l, m64_3l
    _, pk_c64_m4 = orm.run_o2_pure1kernel_bundle(
        [Z_m64_4l_tr], [Z_m64_4l_te], Y_tr, Qt=Qm_tr, Qe=Qm_te,
        specs=[("Ctrl64_MoE_4L", "QR", "median", "median", 1.0, False)],
    )
    _, pk_c64_m3 = orm.run_o2_pure1kernel_bundle(
        [Z_m64_3l_tr], [Z_m64_3l_te], Y_tr, Qt=Qm_tr, Qe=Qm_te,
        specs=[("Ctrl64_MoE_3L_Deep", "QR", "median", "median", 1.0, False)],
    )
    preds.update(pk_c64_m4)
    preds.update(pk_c64_m3)
    del Z_m64_4l_tr, Z_m64_4l_te, Z_m64_3l_tr, Z_m64_3l_te
    gc.collect()

    # -------------------------------------------------------------------------
    # STEP 2a: ULTRA-CLEAN F2_BodyEnd + ABLATIONS (F1_Body, w/o Per-Model Center)
    # -------------------------------------------------------------------------
    scout_paths: dict[str, list[tuple[Path, int, int]]] = {}
    reps: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    for sc in ("qwen3_30b_a3b", "gemma4_26b_a4b", "qwen36_35b_a3b"):
        sm = meta["scouts"][sc]
        L, l_base, l_max = sm["L"], sm["l_lo"], sm["l_deep_hi"]
        lo52 = max(l_base, int(round(L * 0.52))) - l_base
        hi94 = min(l_max, max(lo52 + l_base + 1, int(round(L * 0.94)))) - l_base
        bd_p = fdir / f"{sc}_body_deep_p.npy"
        ed_p = edir / f"{sc}_e16_deep_p.npy"
        scout_paths[sc] = [(bd_p, lo52, hi94), (ed_p, lo52, hi94)]

        f2_tr, f2_te = zca_chunked_from_mmap_flex([(bd_p, lo52, hi94), (ed_p, lo52, hi94)], tr, te, M, max_dim=320, per_model_center=True)
        reps[sc] = {"F2": (f2_tr, f2_te)}
        if sc in ("qwen3_30b_a3b", "gemma4_26b_a4b"):
            f1_tr, f1_te = zca_chunked_from_mmap_flex([(bd_p, lo52, hi94)], tr, te, M, max_dim=320, per_model_center=True)
            nm_tr, nm_te = zca_chunked_from_mmap_flex([(bd_p, lo52, hi94), (ed_p, lo52, hi94)], tr, te, M, max_dim=320, per_model_center=False)
            reps[sc]["F1"] = (f1_tr, f1_te)
            reps[sc]["NoMC"] = (nm_tr, nm_te)
        gc.collect()

    # -------------------------------------------------------------------------
    # STEP 2b: MAIN LOCKED O2 + TABLE 3 ABLATIONS + VERIFIER FAMILY SPECTRUM
    # -------------------------------------------------------------------------
    for short, scs in [("SingleMoE", ["qwen3_30b_a3b"]), ("MultiMoE", ["qwen3_30b_a3b", "gemma4_26b_a4b"])]:
        Zt_f2 = [reps[s]["F2"][0] for s in scs]
        Ze_f2 = [reps[s]["F2"][1] for s in scs]
        Zt_f1 = [reps[s]["F1"][0] for s in scs]
        Ze_f1 = [reps[s]["F1"][1] for s in scs]
        Zt_nm = [reps[s]["NoMC"][0] for s in scs]
        Ze_nm = [reps[s]["NoMC"][1] for s in scs]

        # 1) Main Locked O2 (Med, #HP=0, with 5-fold OOF) + w/o Query Factor + Unit BW (all sharing same landmark distances!)
        oof_m, pk_m = orm.run_o2_pure1kernel_bundle(
            Zt_f2, Ze_f2, Y_tr, Qt=Qm_tr, Qe=Qm_te,
            specs=[
                (f"MoER_{short}_O2",             "QR", "median", "median", 1.0, True),
                (f"MoER_{short}_O2_NoQuery",     "R",  "median", None,     1.0, False),
                (f"MoER_{short}_O2_UnitBW",      "QR", 1.0,      1.0,      1.0, False),
            ],
        )
        preds.update(pk_m)
        oof_store.update(oof_m)

        # 2) 0-IDF Plain Q ablation
        _, pk_pq = orm.run_o2_pure1kernel_bundle(
            Zt_f2, Ze_f2, Y_tr, Qt=Qp_tr, Qe=Qp_te,
            specs=[(f"MoER_{short}_O2_PlainQ", "QR", "median", "median", 1.0, False)],
        )
        preds.update(pk_pq)

        # 3) Body Only (w/o end_16) ablation
        _, pk_f1 = orm.run_o2_pure1kernel_bundle(
            Zt_f1, Ze_f1, Y_tr, Qt=Qm_tr, Qe=Qm_te,
            specs=[(f"MoER_{short}_O2_BodyOnly", "QR", "median", "median", 1.0, False)],
        )
        preds.update(pk_f1)

        # 4) w/o Per-Model Centering (global mean only + ZCA) ablation
        _, pk_nm = orm.run_o2_pure1kernel_bundle(
            Zt_nm, Ze_nm, Y_tr, Qt=Qm_tr, Qe=Qm_te,
            specs=[(f"MoER_{short}_O2_NoModelCenter", "QR", "median", "median", 1.0, False)],
        )
        preds.update(pk_nm)

        # 5) w/o ZCA Whitening (per-model centering only, NO ZCA) exact chunked ablation
        preds[f"MoER_{short}_O2_NoZCA"] = run_o2_nozca_chunked(
            [scout_paths[s] for s in scs], tr, te, Y_tr, Qm_tr, Qm_te, m_land=1600,
        )

        # 6) Verifier Family Spectrum on exact same F2 representation: O0 NW, O1 NCA, O3 Linear
        _, preds[f"MoER_{short}_O0_NW"] = orm.run_o0_pure_nw(Zt_f2, Ze_f2, Y_tr, K=32, self_tune=True, mode="5050", need_oof=False)
        _, preds[f"MoER_{short}_O1_NCA"] = orm.run_o1_nca_metric_knn(Zt_f2, Ze_f2, Y_tr, rank=128, tau=0.08, reg=1e-3, K=32, mode="5050", steps=220, need_oof=False)
        _, preds[f"MoER_{short}_O3_Linear"] = orm.run_o3_pure_linear(Zt_f2, Ze_f2, Y_tr, C_reg=1.0, need_oof=False)

    # Completeness: Q36 + G4 O2_QR_Med
    _, pk_q36g4 = orm.run_o2_pure1kernel_bundle(
        [reps["qwen36_35b_a3b"]["F2"][0], reps["gemma4_26b_a4b"]["F2"][0]],
        [reps["qwen36_35b_a3b"]["F2"][1], reps["gemma4_26b_a4b"]["F2"][1]],
        Y_tr, Qt=Qm_tr, Qe=Qm_te,
        specs=[("MoER_MultiMoE_Q36G4_O2", "QR", "median", "median", 1.0, False)],
    )
    preds.update(pk_q36g4)
    del reps
    gc.collect()

    # -------------------------------------------------------------------------
    # TABLE 9: STRICT LEAK-FREE PROSPECTIVE FROZEN POLICY SELECTION & EVAL
    # -------------------------------------------------------------------------
    bs_tr = int(np.argmax(Y_tr.mean(axis=0)))
    prosp: dict[str, dict[str, dict[str, np.ndarray]]] = {
        "BestSingle_tr": {
            reg: {
                "y": Y_te[:, bs_tr].astype(np.float32),
                "c": C_te[:, bs_tr].astype(np.float32),
                "calls": np.ones(n_te, dtype=np.float32),
                "ver": np.zeros(n_te, dtype=np.float32),
                "esc2": np.zeros(n_te, dtype=np.float32),
                "esc3": np.zeros(n_te, dtype=np.float32),
                "rand_y": Y_te[:, bs_tr].astype(np.float32),
                "rand_c": C_te[:, bs_tr].astype(np.float32),
                "alw2_y": Y_te[:, bs_tr].astype(np.float32),
                "alw2_c": C_te[:, bs_tr].astype(np.float32),
                "alw3_y": Y_te[:, bs_tr].astype(np.float32),
                "alw3_c": C_te[:, bs_tr].astype(np.float32),
            }
            for reg in ("50bs", "100bs", "t95")
        }
    }

    prosp_specs = [
        ("QueryOnly_Emb4B_0Train", P_s1_emb_tr, C_s1_emb_tr, P_s1_emb_te, C_s1_emb_te, None, None, c_zero_tr, c_zero_te, None, None, "pre"),
        ("QueryOnly_Emb4B_RBF",    P_erbf_oof,  C_erbf_oof,  P_erbf_te,   C_erbf_te,   None, None, c_zero_tr, c_zero_te, None, None, "pre"),
        ("MoER_Step1_0Train",      P_s1_moe_tr, C_s1_moe_tr, P_s1_moe_te, C_s1_moe_te, None, None, c_zero_tr, c_zero_te, None, None, "pre"),
        ("Emb4B_Occam_O2_T2",      P_s1_emb_tr, C_s1_emb_tr, P_s1_emb_te, C_s1_emb_te, oof_store["Emb4B_Occam_O2"], preds["Emb4B_Occam_O2"], c_emb_tr, c_emb_te, v_emb_tr, v_emb_te, "eu_t2"),
        ("Emb4B_Occam_O2_T3",      P_s1_emb_tr, C_s1_emb_tr, P_s1_emb_te, C_s1_emb_te, oof_store["Emb4B_Occam_O2"], preds["Emb4B_Occam_O2"], c_emb_tr, c_emb_te, v_emb_tr, v_emb_te, "progconf_t3"),
        ("Emb4B_Occam_O2_DynT3",   P_s1_emb_tr, C_s1_emb_tr, P_s1_emb_te, C_s1_emb_te, oof_store["Emb4B_Occam_O2"], preds["Emb4B_Occam_O2"], c_emb_tr, c_emb_te, v_emb_tr, v_emb_te, "dyn_t3"),
        ("MoER_SingleMoE_O2_T2",   P_s1_moe_tr, C_s1_moe_tr, P_s1_moe_te, C_s1_moe_te, oof_store["MoER_SingleMoE_O2"], preds["MoER_SingleMoE_O2"], c_1s3_tr, c_1s3_te, v_1s3_tr, v_1s3_te, "eu_t2"),
        ("MoER_SingleMoE_O2_T3",   P_s1_moe_tr, C_s1_moe_tr, P_s1_moe_te, C_s1_moe_te, oof_store["MoER_SingleMoE_O2"], preds["MoER_SingleMoE_O2"], c_1s3_tr, c_1s3_te, v_1s3_tr, v_1s3_te, "progconf_t3"),
        ("MoER_SingleMoE_O2_DynT3",P_s1_moe_tr, C_s1_moe_tr, P_s1_moe_te, C_s1_moe_te, oof_store["MoER_SingleMoE_O2"], preds["MoER_SingleMoE_O2"], c_1s3_tr, c_1s3_te, v_1s3_tr, v_1s3_te, "dyn_t3"),
        ("MoER_MultiMoE_O2_T2",    P_s1_moe_tr, C_s1_moe_tr, P_s1_moe_te, C_s1_moe_te, oof_store["MoER_MultiMoE_O2"],  preds["MoER_MultiMoE_O2"],  c_2s7_tr, c_2s7_te, v_2s7_tr, v_2s7_te, "eu_t2"),
        ("MoER_MultiMoE_O2_T3",    P_s1_moe_tr, C_s1_moe_tr, P_s1_moe_te, C_s1_moe_te, oof_store["MoER_MultiMoE_O2"],  preds["MoER_MultiMoE_O2"],  c_2s7_tr, c_2s7_te, v_2s7_tr, v_2s7_te, "progconf_t3"),
        ("MoER_MultiMoE_O2_DynT3", P_s1_moe_tr, C_s1_moe_tr, P_s1_moe_te, C_s1_moe_te, oof_store["MoER_MultiMoE_O2"],  preds["MoER_MultiMoE_O2"],  c_2s7_tr, c_2s7_te, v_2s7_tr, v_2s7_te, "dyn_t3"),
    ]
    for pname, ps1_o, cs1_o, ps1_t, cs1_t, pv_o, pv_t, ctr, cte, vtr, vte, fam in prosp_specs:
        pols = select_prospective_policies_all3(Y_tr, C_tr, ctr, ps1_o, cs1_o, pv_o, vtr, fam)
        prosp[pname] = {}
        for reg, pol in pols.items():
            ev_d = eval_frozen_policy_full(Y_te, C_te, cte, ps1_t, cs1_t, pv_t, vte, pol)
            prosp[pname][reg] = {k: v.astype(np.float32) for k, v in ev_d.items()}

    return {
        "te": te,
        "P_s1_emb": P_s1_emb_te.astype(np.float32), "C_s1_emb": C_s1_emb_te.astype(np.float32),
        "P_erbf":   P_erbf_te.astype(np.float32),   "C_erbf":   C_erbf_te.astype(np.float32),
        "P_s1_pln": P_s1_pln_te.astype(np.float32), "C_s1_pln": C_s1_pln_te.astype(np.float32),
        "P_s1_moe": P_s1_moe_te.astype(np.float32), "C_s1_moe": C_s1_moe_te.astype(np.float32),
        "V_emb": v_emb_te.astype(np.float32), "V_1s3": v_1s3_te.astype(np.float32), "V_2s7": v_2s7_te.astype(np.float32),
        "preds": {k: v.astype(np.float32) for k, v in preds.items()},
        "prosp": prosp,
    }


# =============================================================================
# PHASE 2: PARALLEL SPLIT-LEVEL PARETO, CURVES, TABLE 9 CIs & TABLE 10 AUDITS
# =============================================================================
def split_eval_worker(tag: str, sp: str, fouts: list[dict[str, Any]]) -> tuple[str, dict[str, Any]]:
    fdir = FAST_CACHE / tag
    Y = np.asarray(np.load(fdir / "Y.npy", mmap_mode="r"), dtype=np.float64)
    C = np.asarray(np.load(fdir / "C.npy", mmap_mode="r"), dtype=np.float64)
    ans = np.asarray(np.load(fdir / "qwen3_30b_a3b_ans_tok.npy", mmap_mode="r"), dtype=np.float64)

    te_all = np.concatenate([f["te"] for f in fouts])
    Y_ev, C_ev, ans_ev = Y[te_all], C[te_all], ans[te_all]
    m_accs, m_costs = Y_ev.mean(0) * 100.0, C_ev.mean(0)
    bs_idx, ch_idx = int(np.argmax(m_accs)), int(np.argmin(m_costs))
    bs_acc, c_bs, c_lo = float(m_accs[bs_idx]), float(m_costs[bs_idx]), float(m_costs[ch_idx])
    sk = f"{tag}_{sp}"

    split_meta = {
        "n_ev": int(len(te_all)),
        "M": int(Y_ev.shape[1]),
        "best_single_acc": round(bs_acc, 2),
        "cheapest_acc": round(float(m_accs[ch_idx]), 2),
        "oracle_acc": round(float(Y_ev.max(1).mean() * 100.0), 2),
        "c_bs": float(c_bs),
        "c_lo": float(c_lo),
        "c_lo_pct_bs": round(float(c_lo / c_bs * 100.0), 3),
        "frac_ans_gt_64tok_pct": round(float((ans_ev > 64).mean() * 100.0), 1),
    }

    def cat_f(key: str) -> np.ndarray:
        return np.concatenate([f[key] for f in fouts], axis=0).astype(np.float64)

    s1_P = {"emb": cat_f("P_s1_emb"), "erbf": cat_f("P_erbf"), "pln": cat_f("P_s1_pln"), "moe": cat_f("P_s1_moe")}
    s1_C = {"emb": cat_f("C_s1_emb"), "erbf": cat_f("C_erbf"), "pln": cat_f("C_s1_pln"), "moe": cat_f("C_s1_moe")}
    v_hats = {"emb": cat_f("V_emb"), "1s3": cat_f("V_1s3"), "2s7": cat_f("V_2s7")}
    c_vers = {
        "emb": fmc.compute_emb4b_cost(tag, ans_ev),
        "1s3": fmc.compute_custom_scout_cost(tag, ans_ev, ("qwen3_30b_a3b",)),
        "2s7": fmc.compute_custom_scout_cost(tag, ans_ev, ("qwen3_30b_a3b", "gemma4_26b_a4b")),
    }

    # Load exact v2 Emb-4B predictions for Table 2 / Figure 5 / Figure 7 apples-to-apples curves!
    v2_z = np.load(V2_PRED_CACHE / f"v2_{tag}_{sp}.npz")
    s1_P["v2_emb"] = v2_z["P_v2_emb"].astype(np.float64)
    s1_C["v2_emb"] = v2_z["C_v2_emb"].astype(np.float64)

    pred_keys = list(fouts[0]["preds"].keys())
    P_ev_map: dict[str, np.ndarray] = {
        mk: np.concatenate([f["preds"][mk] for f in fouts], axis=0).astype(np.float64) for mk in pred_keys
    }
    P_ev_map["Emb4B_v2_Cascade"] = v2_z["P_v2_emb_ver"].astype(np.float64)

    # VerAUC metrics for every verifier + Step 1 head
    ver_out: dict[str, dict[str, float]] = {
        "Step1_Emb4B_0Train": orm.eval_ver_metrics(Y_ev, s1_P["emb"]),
        "Emb4B_v2_QueryOnly": orm.eval_ver_metrics(Y_ev, s1_P["v2_emb"]),
        "Step1_MoER_0Train":  orm.eval_ver_metrics(Y_ev, s1_P["moe"]),
        "Step1_MoER_PlainQ":  orm.eval_ver_metrics(Y_ev, s1_P["pln"]),
    }
    for mk, pm in P_ev_map.items():
        ver_out[mk] = orm.eval_ver_metrics(Y_ev, pm)

    # -------------------------------------------------------------------------
    # TABLE 2, FIGURE 5, TABLE 3 & FIGURE 7 RETROSPECTIVE FRONTIERS + CURVES
    # -------------------------------------------------------------------------
    casc_out: dict[str, dict[str, Any]] = {}

    def _run_t1(name: str, s1_key: str, ver_key: str):
        pts = r2.sweep_pre_route(Y_ev, C_ev, s1_P[s1_key], s1_C[s1_key])
        ev = evaluate_pareto_with_curve(pts, c_lo, c_bs, bs_acc)
        ev["ver_auc"] = ver_out[ver_key]["ver_auc"]
        casc_out[name] = {"T1": ev}

    _run_t1("Step1_Emb4B_0Train", "emb",    "Step1_Emb4B_0Train")
    _run_t1("Emb4B_v2_QueryOnly", "v2_emb", "Emb4B_v2_QueryOnly")
    _run_t1("Step1_MoER_0Train",  "moe",    "Step1_MoER_0Train")
    _run_t1("Step1_MoER_PlainQ",  "pln",    "Step1_MoER_PlainQ")

    # Cheap-First Cascade (T=2 and T=3) with our new locked O2 Single-MoE Q3 verifier!
    pts_cf2, pts_cf3 = sweep_cheap_first_t2_t3(Y_ev, C_ev, c_vers["1s3"], P_ev_map["MoER_SingleMoE_O2"], ch_idx, bs_idx)
    ev_cf2 = evaluate_pareto_with_curve(pts_cf2, c_lo, c_bs, bs_acc)
    ev_cf3 = evaluate_pareto_with_curve(pts_cf3, c_lo, c_bs, bs_acc)
    ev_cf2["ver_auc"] = ev_cf3["ver_auc"] = ver_out["MoER_SingleMoE_O2"]["ver_auc"]
    casc_out["CheapFirst_Occam_1MoE"] = {"CheapFirst_T2": ev_cf2, "CheapFirst_T3": ev_cf3}

    # Main + Figure 7 methods (full T=2, T=3, T=4 under ProgConf & DynProg_Both + EU_Ind_T2!)
    full_t4_specs = [
        ("Emb4B_Occam_O2",    "Emb4B_Occam_O2",    "emb",    "emb"),
        ("Emb4B_v2_Cascade",  "Emb4B_v2_Cascade",  "v2_emb", "emb"),
        ("MoER_SingleMoE_O2", "MoER_SingleMoE_O2", "moe",    "1s3"),
        ("MoER_MultiMoE_O2",  "MoER_MultiMoE_O2",  "moe",    "2s7"),
    ]
    for cname, pkey, s1_k, ck in full_t4_specs:
        ps1, cs1, pv, cv, vh = s1_P[s1_k], s1_C[s1_k], P_ev_map[pkey], c_vers[ck], v_hats[ck]
        pts_eu2, _ = fmc.sweep_unified_cascade_points_fast(Y_ev, C_ev, cv, ps1, cs1, pv, C_scout_hat=vh)
        pts_pc = sweep_progconf_t4(Y_ev, C_ev, cv, ps1, cs1, pv, vh, max_calls=4)
        pts_dp = r2.sweep_dyn_progeu(Y_ev, C_ev, cv, ps1, cs1, pv, vh, step1_mode="both", max_calls=4)
        vauc = ver_out[pkey]["ver_auc"]
        d_c = {}
        for pol_k, pts in [
            ("EU_Ind_T2",       pts_eu2),
            ("ProgConf_T2",     pts_pc[2]),
            ("ProgConf_T3",     pts_pc[3]),
            ("ProgConf_T4",     pts_pc[4]),
            ("DynProg_Both_T2", pts_dp[2]),
            ("DynProg_Both_T3", pts_dp[3]),
            ("DynProg_Both_T4", pts_dp[4]),
        ]:
            ev = evaluate_pareto_with_curve(pts, c_lo, c_bs, bs_acc)
            ev["ver_auc"] = vauc
            d_c[pol_k] = ev
        casc_out[cname] = d_c

    # Completeness + Table 3 Ablations & Verifier Spectrum + Table 10 Panel B 64-tok controls (T=2 EU_Ind & T=3 ProgConf!)
    t23_specs = [
        ("MoER_MultiMoE_Q36G4_O2",      "MoER_MultiMoE_Q36G4_O2",      "moe", "2s7", True),
        # Single-MoE Ablations & Spectrum
        ("MoER_SingleMoE_O2_NoModelCenter", "MoER_SingleMoE_O2_NoModelCenter", "moe", "1s3", False),
        ("MoER_SingleMoE_O2_NoZCA",         "MoER_SingleMoE_O2_NoZCA",         "moe", "1s3", False),
        ("MoER_SingleMoE_O2_BodyOnly",      "MoER_SingleMoE_O2_BodyOnly",      "moe", "1s3", False),
        ("MoER_SingleMoE_O2_NoQuery",       "MoER_SingleMoE_O2_NoQuery",       "moe", "1s3", False),
        ("MoER_SingleMoE_O2_UnitBW",        "MoER_SingleMoE_O2_UnitBW",        "moe", "1s3", False),
        ("MoER_SingleMoE_O2_PlainQ",        "MoER_SingleMoE_O2_PlainQ",        "pln", "1s3", False),
        ("MoER_SingleMoE_O0_NW",            "MoER_SingleMoE_O0_NW",            "moe", "1s3", False),
        ("MoER_SingleMoE_O1_NCA",           "MoER_SingleMoE_O1_NCA",           "moe", "1s3", False),
        ("MoER_SingleMoE_O3_Linear",        "MoER_SingleMoE_O3_Linear",        "moe", "1s3", False),
        # Multi-MoE Ablations & Spectrum
        ("MoER_MultiMoE_O2_NoModelCenter",  "MoER_MultiMoE_O2_NoModelCenter",  "moe", "2s7", False),
        ("MoER_MultiMoE_O2_NoZCA",          "MoER_MultiMoE_O2_NoZCA",          "moe", "2s7", False),
        ("MoER_MultiMoE_O2_BodyOnly",       "MoER_MultiMoE_O2_BodyOnly",       "moe", "2s7", False),
        ("MoER_MultiMoE_O2_NoQuery",        "MoER_MultiMoE_O2_NoQuery",        "moe", "2s7", False),
        ("MoER_MultiMoE_O2_UnitBW",         "MoER_MultiMoE_O2_UnitBW",         "moe", "2s7", False),
        ("MoER_MultiMoE_O2_PlainQ",         "MoER_MultiMoE_O2_PlainQ",         "pln", "2s7", False),
        ("MoER_MultiMoE_O0_NW",             "MoER_MultiMoE_O0_NW",             "moe", "2s7", False),
        ("MoER_MultiMoE_O1_NCA",            "MoER_MultiMoE_O1_NCA",            "moe", "2s7", False),
        ("MoER_MultiMoE_O3_Linear",         "MoER_MultiMoE_O3_Linear",         "moe", "2s7", False),
        # Table 10 Panel B: Matched 64-tok Verifier Control (fixed MoER Step 1 + exact 64-tok cost `emb` + exact same O2!)
        ("Ctrl64_Emb4B_Diff",               "Ctrl64_Emb4B_Diff",               "moe", "emb", False),
        ("Ctrl64_Emb4B_Resp",               "Ctrl64_Emb4B_Resp",               "moe", "emb", False),
        ("Ctrl64_MoE_4L",                   "Ctrl64_MoE_4L",                   "moe", "emb", False),
        ("Ctrl64_MoE_3L_Deep",              "Ctrl64_MoE_3L_Deep",              "moe", "emb", False),
    ]
    for cname, pkey, s1_k, ck, keep_curve in t23_specs:
        ps1, cs1, pv, cv, vh = s1_P[s1_k], s1_C[s1_k], P_ev_map[pkey], c_vers[ck], v_hats[ck]
        pts_eu2, _ = fmc.sweep_unified_cascade_points_fast(Y_ev, C_ev, cv, ps1, cs1, pv, C_scout_hat=vh)
        pts_pc = sweep_progconf_t4(Y_ev, C_ev, cv, ps1, cs1, pv, vh, max_calls=3)
        ev_t2 = evaluate_pareto_with_curve(pts_eu2, c_lo, c_bs, bs_acc)
        ev_t3 = evaluate_pareto_with_curve(pts_pc[3], c_lo, c_bs, bs_acc)
        vauc = ver_out[pkey]["ver_auc"]
        ev_t2["ver_auc"] = ev_t3["ver_auc"] = vauc
        if not keep_curve and not cname.startswith("Ctrl64_"):
            ev_t2.pop("curve", None)
            ev_t3.pop("curve", None)
        d_c = {"EU_Ind_T2": ev_t2, "ProgConf_T3": ev_t3}
        if cname == "MoER_MultiMoE_Q36G4_O2":
            pts_dp = r2.sweep_dyn_progeu(Y_ev, C_ev, cv, ps1, cs1, pv, vh, step1_mode="both", max_calls=3)
            ev_dp3 = evaluate_pareto_with_curve(pts_dp[3], c_lo, c_bs, bs_acc)
            ev_dp3["ver_auc"] = vauc
            d_c["DynProg_Both_T3"] = ev_dp3
        casc_out[cname] = d_c

    # -------------------------------------------------------------------------
    # TABLE 10 PANEL A: END-TO-END C_end AUDIT & BREAK-EVEN C_q
    # -------------------------------------------------------------------------
    cq_moer = 144.0 if tag == "openspec" else 0.0253 * H200_USD_PER_SEC
    cq_emb = 160.0 if tag == "openspec" else 0.0098 * H200_USD_PER_SEC

    def _cend_stats(sav95_val: float | None, cq: float) -> dict[str, Any]:
        if sav95_val is None:
            return {"sav95_ext_ver": None, "sav95_cend": None, "breakeven_cq_unit": None, "breakeven_mult": None}
        c95 = c_bs * (1.0 - sav95_val / 100.0)
        sav_end = round(100.0 * (1.0 - (c95 + cq) / c_bs), 1)
        be_cq = max(0.0, c_bs - c95)
        out_s = {
            "sav95_ext_ver": round(sav95_val, 1),
            "sav95_cend": sav_end,
            "breakeven_cq_raw": float(be_cq),
            "breakeven_mult": round(float(be_cq / cq), 1),
        }
        if tag == "openspec":
            out_s["breakeven_display"] = f"{be_cq:.0f} FLOPs"
        else:
            out_s["breakeven_h200_ms"] = round(float(be_cq / H200_USD_PER_SEC * 1000.0), 1)
            out_s["breakeven_display"] = f"{out_s['breakeven_h200_ms']:.0f} ms"
        return out_s

    cend_out = {
        "cq_moer_raw": float(cq_moer),
        "cq_emb_raw": float(cq_emb),
        "Emb4B_v2_QueryOnly":      _cend_stats(casc_out["Emb4B_v2_QueryOnly"]["T1"]["sav95"], cq_emb),
        "Step1_Emb4B_0Train":      _cend_stats(casc_out["Step1_Emb4B_0Train"]["T1"]["sav95"], cq_emb),
        "Emb4B_Occam_O2_T3":       _cend_stats(casc_out["Emb4B_Occam_O2"]["ProgConf_T3"]["sav95"], cq_emb),
        "Step1_MoER_0Train":       _cend_stats(casc_out["Step1_MoER_0Train"]["T1"]["sav95"], cq_moer),
        "MoER_SingleMoE_O2_T2":    _cend_stats(casc_out["MoER_SingleMoE_O2"]["EU_Ind_T2"]["sav95"], cq_moer),
        "MoER_SingleMoE_O2_T3":    _cend_stats(casc_out["MoER_SingleMoE_O2"]["ProgConf_T3"]["sav95"], cq_moer),
        "MoER_MultiMoE_O2_T2":     _cend_stats(casc_out["MoER_MultiMoE_O2"]["EU_Ind_T2"]["sav95"], cq_moer),
        "MoER_MultiMoE_O2_T3":     _cend_stats(casc_out["MoER_MultiMoE_O2"]["ProgConf_T3"]["sav95"], cq_moer),
    }

    # -------------------------------------------------------------------------
    # TABLE 10 PANEL B: MATCHED 64-TOKEN CONTROL (COMMON-SUPPORT AIQ INCLUDED)
    # -------------------------------------------------------------------------
    ctrl64_out: dict[str, dict[str, Any]] = {}
    for pol_lbl, pol_k in [("T2", "EU_Ind_T2"), ("T3", "ProgConf_T3")]:
        arms = {
            "Step1_Only":       casc_out["Step1_MoER_0Train"]["T1"],
            "Emb4B_64tok_Diff": casc_out["Ctrl64_Emb4B_Diff"][pol_k],
            "Emb4B_64tok_Resp": casc_out["Ctrl64_Emb4B_Resp"][pol_k],
            "MoE_64tok_4L":     casc_out["Ctrl64_MoE_4L"][pol_k],
            "MoE_64tok_3L":     casc_out["Ctrl64_MoE_3L_Deep"][pol_k],
            "MoE_Full1024_1S":  casc_out["MoER_SingleMoE_O2"][pol_k],
        }
        c_common_lo_pct = max(v["min_c"] / c_bs * 100.0 for v in arms.values())
        ctrl64_out[pol_lbl] = {}
        for aname, ev in arms.items():
            ctrl64_out[pol_lbl][aname] = {
                "ver_auc": ev["ver_auc"],
                "aiq_bs": ev["aiq_bs"],
                "aiq_common": aiq_on_common_interval(ev["curve"], c_common_lo_pct, 100.0),
                "acc_at_bs_cost": ev["acc_at_bs_cost"],
                "sav95": ev["sav95"],
                "ge_bs": ev["ge_bs"],
            }
    # Strip curves from Ctrl64 entries in casc_out to keep JSON clean
    for ck_rm in ("Ctrl64_Emb4B_Diff", "Ctrl64_Emb4B_Resp", "Ctrl64_MoE_4L", "Ctrl64_MoE_3L_Deep"):
        for pk_rm in casc_out[ck_rm]:
            casc_out[ck_rm][pk_rm].pop("curve", None)

    # -------------------------------------------------------------------------
    # TABLE 9: PROSPECTIVE FROZEN POLICIES + 2,000-BOOTSTRAP PAIRED CIs
    # -------------------------------------------------------------------------
    prosp_names = list(fouts[0]["prosp"].keys())
    y_bs_ev = Y_ev[:, bs_idx]
    prosp_out: dict[str, dict[str, Any]] = {}
    for reg in ("50bs", "100bs", "t95"):
        agg_p: dict[str, dict[str, np.ndarray]] = {}
        for pn in prosp_names:
            agg_p[pn] = {
                k: np.concatenate([f["prosp"][pn][reg][k] for f in fouts]).astype(np.float64)
                for k in ("y", "c", "calls", "ver", "esc2", "esc3", "rand_y", "rand_c", "alw2_y", "alw2_c", "alw3_y", "alw3_c")
            }
        reg_d: dict[str, Any] = {"methods": {}, "paired_cis": {}}
        for pn in prosp_names:
            a = agg_p[pn]
            sc = float(a["y"].mean() * 100.0)
            co = float(a["c"].mean())
            reg_d["methods"][pn] = {
                "score": round(sc, 2),
                "cost_pct_bs": round(float(co / c_bs * 100.0), 1),
                "sav_pct": round(float((1.0 - co / c_bs) * 100.0), 1),
                "avg_calls": round(float(a["calls"].mean()), 2),
                "ver_rate": round(float(a["ver"].mean() * 100.0), 1),
                "esc2_rate": round(float(a["esc2"].mean() * 100.0), 1),
                "esc3_rate": round(float(a["esc3"].mean() * 100.0), 1),
                "attains_95bs": bool(sc >= 0.95 * bs_acc - 1e-9),
                "attains_bs": bool(sc >= bs_acc - 1e-9),
                "rand_score": round(float(a["rand_y"].mean() * 100.0), 2),
                "rand_cost_pct_bs": round(float(a["rand_c"].mean() / c_bs * 100.0), 1),
                "alw2_score": round(float(a["alw2_y"].mean() * 100.0), 2),
                "alw2_cost_pct_bs": round(float(a["alw2_c"].mean() / c_bs * 100.0), 1),
                "alw3_score": round(float(a["alw3_y"].mean() * 100.0), 2),
                "alw3_cost_pct_bs": round(float(a["alw3_c"].mean() / c_bs * 100.0), 1),
            }
        # Exact 2,000-query-bootstrap 95% paired CIs (in pp)
        for arm, matched_emb in [
            ("MoER_SingleMoE_O2_T2",    "Emb4B_Occam_O2_T2"),
            ("MoER_SingleMoE_O2_T3",    "Emb4B_Occam_O2_T3"),
            ("MoER_SingleMoE_O2_DynT3", "Emb4B_Occam_O2_DynT3"),
            ("MoER_MultiMoE_O2_T2",     "Emb4B_Occam_O2_T2"),
            ("MoER_MultiMoE_O2_T3",     "Emb4B_Occam_O2_T3"),
            ("MoER_MultiMoE_O2_DynT3",  "Emb4B_Occam_O2_DynT3"),
        ]:
            ya = agg_p[arm]["y"]
            reg_d["paired_cis"][arm] = {
                "vs_BestSingle":       paired_bootstrap_ci(ya - y_bs_ev, 2000, 42),
                "vs_Emb4B_0Train_Q":   paired_bootstrap_ci(ya - agg_p["QueryOnly_Emb4B_0Train"]["y"], 2000, 42),
                "vs_Emb4B_RBF_Q":      paired_bootstrap_ci(ya - agg_p["QueryOnly_Emb4B_RBF"]["y"], 2000, 42),
                "vs_Emb4B_Occam_O2":   paired_bootstrap_ci(ya - agg_p[matched_emb]["y"], 2000, 42),
                "vs_Step1_MoER":       paired_bootstrap_ci(ya - agg_p["MoER_Step1_0Train"]["y"], 2000, 42),
                "Adap_vs_Rand":        paired_bootstrap_ci(ya - agg_p[arm]["rand_y"], 2000, 42),
            }
        prosp_out[reg] = reg_d

    return sk, {
        "split_meta": split_meta,
        "ver": ver_out,
        "cascade": casc_out,
        "cend": cend_out,
        "ctrl64": ctrl64_out,
        "prospective": prosp_out,
    }


# =============================================================================
# BONUS TABLE 11 SUPPLEMENT: ZERO-LABEL LOMO CHECK FOR LOCKED O2_Med & O0_NW
# =============================================================================
def lomo_occam_worker(tag: str, sp: str) -> dict[str, Any]:
    """Zero-Label LOMO newcomer onboarding check using exact locked Occam O2_Med & O0_NW
    on OpenSpec (Gemma-3-27B) and RB-2000 Full-6 (GPT-4).
    Evaluates BOTH online verification AUROC on unseen newcomer AND peer-anchored Eq. (10)
    zero-label Step-1 routing gain recovery!
    """
    fdir, edir = FAST_CACHE / tag, EXTRA_CACHE / tag
    meta = json.loads((fdir / "meta.json").read_text())
    Y = np.asarray(np.load(fdir / "Y.npy", mmap_mode="r"), dtype=np.float64)
    C = np.asarray(np.load(fdir / "C.npy", mmap_mode="r"), dtype=np.float64)
    N, M = Y.shape
    m_new, m_label = (2, "Gemma-3-27B") if tag == "openspec" else (5, "GPT-4")
    seen = [m for m in range(M) if m != m_new]
    S = len(seen)
    folds = meta["splits"][sp]

    emb_q = np.asarray(np.load(fdir / "emb4b.npy", mmap_mode="r"), dtype=np.float32)
    emb_r = np.asarray(np.load(fdir / "emb4b_resp64.npy", mmap_mode="r"), dtype=np.float32)
    emb_d = (emb_r - orm.l2n(emb_q)[:, None, :]).astype(np.float32)

    r0 = orm.norm_prob(np.asarray(np.load(fdir / "q3_r0.npy", mmap_mode="r")))
    qdr_key = "q3_r8.npy" if meta["has_q8"] else "q3_r4.npy"
    rk = orm.norm_prob(np.asarray(np.load(fdir / qdr_key, mmap_mode="r")))
    lo50 = int(round(r0.shape[1] * 0.50))
    qm_raw = np.hstack([np.sqrt(r0[:, lo50:, :]).reshape(N, -1), np.sqrt(rk[:, lo50:, :]).reshape(N, -1)])
    del r0, rk

    f2_raw: dict[str, np.ndarray] = {}
    for sc in ("qwen3_30b_a3b", "gemma4_26b_a4b"):
        sm = meta["scouts"][sc]
        L, l_base, l_max = sm["L"], sm["l_lo"], sm["l_deep_hi"]
        lo52 = max(l_base, int(round(L * 0.52))) - l_base
        hi94 = min(l_max, max(lo52 + l_base + 1, int(round(L * 0.94)))) - l_base
        bd = np.asarray(np.load(fdir / f"{sc}_body_deep_p.npy", mmap_mode="r")[:, :, lo52:hi94, :], dtype=np.float32)
        ed = np.asarray(np.load(edir / f"{sc}_e16_deep_p.npy", mmap_mode="r")[:, :, lo52:hi94, :], dtype=np.float32)
        f2_raw[sc] = np.concatenate([
            np.sqrt(np.maximum(bd, np.float32(0.0))).reshape(N, M, -1),
            np.sqrt(np.maximum(ed, np.float32(0.0))).reshape(N, M, -1),
        ], axis=-1)
        del bd, ed

    te_all = np.concatenate([np.asarray(te, dtype=np.int64) for _, te in folds])
    y_new_ev = (Y[te_all, m_new] >= 0.5).astype(int)
    acc_no_new_l, acc_sup_l, q_folds_prep = [], [], []
    for tr_raw, te_raw in folds:
        tr, te = np.asarray(tr_raw, dtype=np.int64), np.asarray(te_raw, dtype=np.int64)
        muq = qm_raw[tr].mean(0, keepdims=True)
        sdq = np.maximum(qm_raw[tr].std(0, keepdims=True), np.float32(1e-3))
        Qmt = orm.l2n((qm_raw[tr] - muq) / np.power(sdq, np.float32(0.80)))
        Qme = orm.l2n((qm_raw[te] - muq) / np.power(sdq, np.float32(0.80)))
        mue = emb_q[tr].mean(0, keepdims=True)
        Qet, Qee = orm.l2n(emb_q[tr] - mue), orm.l2n(emb_q[te] - mue)
        _, _, P_sup, _ = orm.nw_step1_0train(Qmt, Qme, Y[tr], C[tr], tau=0.08)
        acc_sup_l.append(Y[te][np.arange(len(te)), P_sup.argmax(1)])
        ch_no = np.asarray(seen)[P_sup[:, seen].argmax(1)]
        acc_no_new_l.append(Y[te][np.arange(len(te)), ch_no])
        q_folds_prep.append((tr, te, Qmt, Qme, Qet, Qee))

    no_new_acc = round(float(np.concatenate(acc_no_new_l).mean() * 100.0), 2)
    sup_acc = round(float(np.concatenate(acc_sup_l).mean() * 100.0), 2)

    methods_out: dict[str, dict[str, float]] = {}
    for bname, arr_list, qtype in [
        ("Emb4B_Diff",     [emb_d],                                           "emb"),
        ("SingleMoE_Q3",   [f2_raw["qwen3_30b_a3b"]],                         "moe"),
        ("MultiMoE_Q3+G4", [f2_raw["qwen3_30b_a3b"], f2_raw["gemma4_26b_a4b"]], "moe"),
    ]:
        v_names = ["O0_NW_ST", "O2_R_Med", "O2_QR_Med"]
        te_preds = {vn: [] for vn in v_names}
        cal_aucs = {vn: [] for vn in v_names}
        rt_accs = {vn: [] for vn in v_names}

        for tr, te, Qmt, Qme, Qet, Qee in q_folds_prep:
            N_tr, N_te = len(tr), len(te)
            Qt_u, Qe_u = (Qet, Qee) if qtype == "emb" else (Qmt, Qme)
            Y_seen_tr = Y[tr][:, seen]
            y_seen_f = Y_seen_tr.astype(np.float32).reshape(N_tr * S)
            y_new_tr_b = (Y[tr, m_new] >= 0.5).astype(int)

            # Strictly seen-only 0-label ZCA + zero-label newcomer centering (mu_new from unlabeled tr[:, m_new])
            Zs_tr_l, Zn_tr_l, Zn_te_l = [], [], []
            for arr in arr_list:
                Xs_tr = arr[tr][:, seen]
                Xs_te = arr[te][:, seen]
                Zs_t, _, (_, proj) = orm.zca_dense_clean(Xs_tr, Xs_te, max_dim=320)
                mu_new = arr[tr, m_new].mean(axis=0, keepdims=True).astype(np.float32)
                Zn_t = orm.l2n((arr[tr, m_new].astype(np.float32) - mu_new) @ proj)
                Zn_e = orm.l2n((arr[te, m_new].astype(np.float32) - mu_new) @ proj)
                Zs_tr_l.append(Zs_t)
                Zn_tr_l.append(Zn_t)
                Zn_te_l.append(Zn_e)

            n_obs_s = N_tr * S
            inv_s = np.float32(1.0 / len(Zs_tr_l))
            m_u = min(1600, n_obs_s)
            rng_l = np.random.default_rng(42)
            land = np.arange(n_obs_s) if n_obs_s <= m_u else np.sort(rng_l.choice(n_obs_s, size=m_u, replace=False))
            land_q = land // S

            # Cosine matrices averaged equally across scouts (exact O2 convention!)
            sz_s = np.zeros((n_obs_s, len(land)), dtype=np.float32)
            sz_nte = np.zeros((N_te, len(land)), dtype=np.float32)
            sz_ntr = np.zeros((N_tr, len(land)), dtype=np.float32)
            sr_te_full = np.zeros((N_te, n_obs_s), dtype=np.float32)
            sr_tr_full = np.zeros((N_tr, n_obs_s), dtype=np.float32)
            for Zs, Znt, Zne in zip(Zs_tr_l, Zn_tr_l, Zn_te_l):
                Zsf = Zs.reshape(n_obs_s, -1)
                ZL = Zsf[land]
                sz_s += inv_s * (Zsf @ ZL.T)
                sz_nte += inv_s * (Zne @ ZL.T)
                sz_ntr += inv_s * (Znt @ ZL.T)
                sr_te_full += inv_s * (Zne @ Zsf.T)
                sr_tr_full += inv_s * (Znt @ Zsf.T)

            for i in range(N_tr):
                sr_tr_full[i, i * S : (i + 1) * S] = -1e9

            def _rec(vn: str, p_te_v: np.ndarray, p_cal_tr: np.ndarray):
                te_preds[vn].append(p_te_v)
                if len(np.unique(y_new_tr_b)) == 2:
                    cal_aucs[vn].append(roc_auc_score(y_new_tr_b, p_cal_tr) * 100.0)
                Y_aug = Y[tr].copy()
                Y_aug[:, m_new] = np.clip(p_cal_tr, 0.0, 1.0)
                _, _, P_rt, _ = orm.nw_step1_0train(Qt_u, Qe_u, Y_aug, C[tr], tau=0.08)
                rt_accs[vn].append(Y[te][np.arange(N_te), P_rt.argmax(1)])

            # 1) O0_NW_ST
            _rec("O0_NW_ST", orm.topk_nw_vote(sr_te_full, y_seen_f, 32, self_tune=True), orm.topk_nw_vote(sr_tr_full, y_seen_f, 32, self_tune=True))

            # 2) O2_R_Med & O2_QR_Med (fitted strictly on seen models!)
            dr_s = np.sqrt(np.maximum(np.float32(2.0) - np.float32(2.0) * sz_s, np.float32(0.0)))
            dr_nte = np.sqrt(np.maximum(np.float32(2.0) - np.float32(2.0) * sz_nte, np.float32(0.0)))
            dr_ntr = np.sqrt(np.maximum(np.float32(2.0) - np.float32(2.0) * sz_ntr, np.float32(0.0)))
            dr_ll = dr_s[land, :]
            gr = 1.0 / (float(np.median(dr_ll[dr_ll > 1e-4])) if np.any(dr_ll > 1e-4) else 1.0)

            QL = Qt_u[land_q]
            dq_tr = np.sqrt(np.maximum(np.float32(2.0) - np.float32(2.0) * (Qt_u @ QL.T), np.float32(0.0)))
            dq_te = np.sqrt(np.maximum(np.float32(2.0) - np.float32(2.0) * (Qe_u @ QL.T), np.float32(0.0)))
            dq_ll = dq_tr[land_q, :]
            gq = 1.0 / (float(np.median(dq_ll[dq_ll > 1e-4])) if np.any(dq_ll > 1e-4) else 1.0)

            I_l = np.eye(len(land), dtype=np.float64)
            rb_s = Y_seen_tr.mean(axis=0, keepdims=True)
            yc_s = (Y_seen_tr - rb_s).reshape(n_obs_s).astype(np.float64)
            q_fl = np.arange(N_tr) % 5
            qf_s = np.repeat(q_fl, S)

            def _lomo_solve(A_m, rhs_v):
                A_sym = 0.5 * (A_m + A_m.T)
                for jit in (1e-3, 1e-2, 1e-1, 1.0):
                    try:
                        return cho_solve(cho_factor(A_sym + jit * I_l, overwrite_a=False), rhs_v)
                    except np.linalg.LinAlgError:
                        continue
                return np.linalg.lstsq(A_sym + 1e-2 * I_l, rhs_v, rcond=None)[0]

            for vn, use_q in [("O2_R_Med", False), ("O2_QR_Med", True)]:
                K_s = np.exp(np.float32(-gr) * dr_s)
                K_nte = np.exp(np.float32(-gr) * dr_nte)
                K_ntr = np.exp(np.float32(-gr) * dr_ntr)
                if use_q:
                    K_s = (np.float32(1.0) + np.repeat(np.exp(np.float32(-gq) * dq_tr), S, axis=0)) * K_s
                    K_nte = (np.float32(1.0) + np.exp(np.float32(-gq) * dq_te)) * K_nte
                    K_ntr = (np.float32(1.0) + np.exp(np.float32(-gq) * dq_tr)) * K_ntr
                K_LL = 0.5 * (K_s[land, :].astype(np.float64) + K_s[land, :].astype(np.float64).T)
                K_s64 = K_s.astype(np.float64)
                G_s = 0.5 * ((K_s64.T @ K_s64) + (K_s64.T @ K_s64).T)
                a_s = _lomo_solve(G_s + 1.0 * K_LL, K_s64.T @ yc_s).astype(np.float32)
                p_k_te = np.clip((K_nte @ a_s).astype(np.float64) + float(Y_seen_tr.mean()), 0.0, 1.0)
                p_k_tr = np.zeros(N_tr, dtype=np.float64)
                for fk in range(5):
                    va_q = q_fl == fk
                    va_f = qf_s == fk
                    Kv64 = K_s64[va_f]
                    rb_f = Y_seen_tr[~va_q].mean(axis=0, keepdims=True)
                    yc_f = (Y_seen_tr - rb_f).reshape(n_obs_s).astype(np.float64)
                    a_f = _lomo_solve(G_s - (Kv64.T @ Kv64) + 1.0 * K_LL, K_s64[~va_f].T @ yc_f[~va_f]).astype(np.float32)
                    p_k_tr[va_q] = np.clip((K_ntr[va_q] @ a_f).astype(np.float64) + float(Y_seen_tr[~va_q].mean()), 0.0, 1.0)
                _rec(vn, p_k_te, p_k_tr)

        for vn in v_names:
            te_auc = roc_auc_score(y_new_ev, np.concatenate(te_preds[vn])) * 100.0
            r_acc = float(np.concatenate(rt_accs[vn]).mean() * 100.0)
            gain_rec = (r_acc - no_new_acc) / max(sup_acc - no_new_acc, 1e-6) * 100.0 if sup_acc > no_new_acc else 0.0
            methods_out[f"{bname} | {vn}"] = {
                "online_ver_auroc": round(float(te_auc), 2),
                "probe_cal_auroc": round(float(np.mean(cal_aucs[vn])), 2),
                "route_acc": round(r_acc, 2),
                "gain_recovery_pct": round(float(gain_rec), 1),
            }

    return {
        "tag": tag, "sp": sp, "newcomer": m_label, "m_new": m_new,
        "no_newcomer_acc": no_new_acc, "supervised_tf_acc": sup_acc,
        "methods": methods_out,
    }


# =============================================================================
# MAIN ORCHESTRATOR & MACRO TABLE SUMMARY PRINTER
# =============================================================================
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    t_all = time.time()
    order = {"xrb": 0, "sprout_hard": 1, "rb2k_full6": 2, "openspec": 3}
    fold_specs = []
    for tag in sorted(BENCHMARKS, key=lambda t: order[t]):
        meta = json.loads((FAST_CACHE / tag / "meta.json").read_text())
        for sp in sorted(meta["splits"].keys(), key=lambda s: 0 if s == "OOD" else 1):
            for fi in range(len(meta["splits"][sp])):
                fold_specs.append((tag, sp, fi))
    lomo_specs = [("openspec", "ID"), ("openspec", "OOD"), ("rb2k_full6", "ID"), ("rb2k_full6", "OOD")]

    print(f"[Occam Final Paper Suite] Phase 1: Running {len(fold_specs)} folds + {len(lomo_specs)} LOMO splits on {args.workers} cores...", flush=True)
    ctx = mp.get_context("spawn")
    res_map: dict[tuple[str, str, int], dict] = {}
    lomo_map: dict[tuple[str, str], dict] = {}

    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx, initializer=worker_init) as ex:
        futs = {ex.submit(fold_worker, tag, sp, fi): ("fold", tag, sp, fi) for tag, sp, fi in fold_specs}
        for tag, sp in lomo_specs:
            futs[ex.submit(lomo_occam_worker, tag, sp)] = ("lomo", tag, sp, -1)
        done = 0
        total = len(futs)
        for fut in as_completed(futs):
            kind, tag, sp, fi = futs[fut]
            out = fut.result()
            if kind == "fold":
                res_map[(tag, sp, fi)] = out
            else:
                lomo_map[(tag, sp)] = out
            done += 1
            if done % 4 == 0 or done == total or done <= 3:
                print(f"  Phase 1: {done}/{total} done ({kind}:{tag}:{sp}:{fi}, {time.time() - t_all:.1f}s)", flush=True)

    print(f"[Occam Final Paper Suite] Phase 2: Running 7 split-level Pareto sweeps, curves, C_end & 2000-bootstrap CIs in parallel...", flush=True)
    split_results: dict[str, dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=min(args.workers, len(SPLITS_ORDER)), mp_context=ctx, initializer=worker_init) as ex:
        sfuts = {}
        for tag, sp in SPLITS_ORDER:
            meta = json.loads((FAST_CACHE / tag / "meta.json").read_text())
            fouts = [res_map[(tag, sp, fi)] for fi in range(len(meta["splits"][sp]))]
            sfuts[ex.submit(split_eval_worker, tag, sp, fouts)] = f"{tag}_{sp}"
        for fut in as_completed(sfuts):
            sk, sres = fut.result()
            split_results[sk] = sres
            print(f"  Phase 2: finished {sk} ({time.time() - t_all:.1f}s)", flush=True)

    # Free fold cache immediately
    res_map.clear()
    gc.collect()

    # =========================================================================
    # COMPUTE MACRO AGGREGATIONS ACROSS ALL 7 SPLITS (4 ID + 3 OOD)
    # =========================================================================
    all_keys = [f"{t}_{s}" for t, s in SPLITS_ORDER]
    id_keys = [f"{t}_{s}" for t, s in SPLITS_ORDER if s == "ID"]
    ood_keys = [f"{t}_{s}" for t, s in SPLITS_ORDER if s == "OOD"]

    split_meta = {k: split_results[k]["split_meta"] for k in all_keys}
    bs_mean = round(float(np.mean([split_meta[k]["best_single_acc"] for k in all_keys])), 2)

    # 1) VerAUC Macro
    ver_names = list(split_results[all_keys[0]]["ver"].keys())
    ver_macro: dict[str, dict[str, Any]] = {}
    for mk in ver_names:
        ver_macro[mk] = {
            "ver_auc":     round(float(np.mean([split_results[k]["ver"][mk]["ver_auc"] for k in all_keys])), 2),
            "id_ver_auc":  round(float(np.mean([split_results[k]["ver"][mk]["ver_auc"] for k in id_keys])), 2),
            "ood_ver_auc": round(float(np.mean([split_results[k]["ver"][mk]["ver_auc"] for k in ood_keys])), 2),
            "acc":         round(float(np.mean([split_results[k]["ver"][mk]["acc"] for k in all_keys])), 2),
            "bacc":        round(float(np.mean([split_results[k]["ver"][mk]["bacc"] for k in all_keys])), 2),
            "brier":       round(float(np.mean([split_results[k]["ver"][mk]["brier"] for k in all_keys])), 4),
            "per_split":   {k: split_results[k]["ver"][mk]["ver_auc"] for k in all_keys},
        }

    # 2) Retrospective Cascade Macro (Tables 2, 3 & Figure 7)
    casc_names = list(split_results[all_keys[0]]["cascade"].keys())
    casc_macro: dict[str, dict[str, dict[str, Any]]] = {}
    for cname in casc_names:
        casc_macro[cname] = {}
        for pk in split_results[all_keys[0]]["cascade"][cname].keys():
            vals = [split_results[k]["cascade"][cname][pk] for k in all_keys]
            id_v = [split_results[k]["cascade"][cname][pk] for k in id_keys]
            od_v = [split_results[k]["cascade"][cname][pk] for k in ood_keys]
            s95 = [v["sav95"] for v in vals if v["sav95"] is not None]
            s98 = [v["sav98"] for v in vals if v["sav98"] is not None]
            s100 = [v["sav100"] for v in vals if v["sav100"] is not None]
            casc_macro[cname][pk] = {
                "ver_auc":        round(float(np.mean([v["ver_auc"] for v in vals])), 2),
                "id_ver_auc":     round(float(np.mean([v["ver_auc"] for v in id_v])), 2),
                "ood_ver_auc":    round(float(np.mean([v["ver_auc"] for v in od_v])), 2),
                "aiq_bs":         round(float(np.mean([v["aiq_bs"] for v in vals])), 2),
                "id_aiq_bs":      round(float(np.mean([v["aiq_bs"] for v in id_v])), 2),
                "ood_aiq_bs":     round(float(np.mean([v["aiq_bs"] for v in od_v])), 2),
                "acc_at_bs_cost": round(float(np.mean([v["acc_at_bs_cost"] for v in vals])), 2),
                "max_acc":        round(float(np.mean([v["max_acc"] for v in vals])), 2),
                "sav95_mean":     round(float(np.mean(s95)), 1) if s95 else None,
                "sav95_n":        len(s95),
                "sav98_mean":     round(float(np.mean(s98)), 1) if s98 else None,
                "sav100_mean":    round(float(np.mean(s100)), 1) if s100 else None,
                "ge_bs_n":        int(sum(int(v["ge_bs"]) for v in vals)),
                "calls_at_50bs":  round(float(np.mean([v["calls_at_50bs"] for v in vals])), 2),
                "calls_at_bs":    round(float(np.mean([v["calls_at_bs"] for v in vals])), 2),
            }

    # 3) Table 9 Prospective Macro
    prosp_names = list(split_results[all_keys[0]]["prospective"]["50bs"]["methods"].keys())
    prosp_macro: dict[str, dict[str, Any]] = {}
    for reg in ("50bs", "100bs", "t95"):
        prosp_macro[reg] = {"methods": {}, "paired_ci_summary": {}}
        for pn in prosp_names:
            ms = [split_results[k]["prospective"][reg]["methods"][pn] for k in all_keys]
            id_m = [split_results[k]["prospective"][reg]["methods"][pn] for k in id_keys]
            od_m = [split_results[k]["prospective"][reg]["methods"][pn] for k in ood_keys]
            prosp_macro[reg]["methods"][pn] = {
                "score":            round(float(np.mean([m["score"] for m in ms])), 2),
                "id_score":         round(float(np.mean([m["score"] for m in id_m])), 2),
                "ood_score":        round(float(np.mean([m["score"] for m in od_m])), 2),
                "cost_pct_bs":      round(float(np.mean([m["cost_pct_bs"] for m in ms])), 1),
                "sav_pct":          round(float(np.mean([m["sav_pct"] for m in ms])), 1),
                "avg_calls":        round(float(np.mean([m["avg_calls"] for m in ms])), 2),
                "ver_rate":         round(float(np.mean([m["ver_rate"] for m in ms])), 1),
                "esc2_rate":        round(float(np.mean([m["esc2_rate"] for m in ms])), 1),
                "esc3_rate":        round(float(np.mean([m["esc3_rate"] for m in ms])), 1),
                "n_le_50bs":        int(sum(m["cost_pct_bs"] <= 50.0 for m in ms)),
                "n_le_100bs":       int(sum(m["cost_pct_bs"] <= 100.0 for m in ms)),
                "n_attains_95bs":   int(sum(int(m["attains_95bs"]) for m in ms)),
                "n_attains_bs":     int(sum(int(m["attains_bs"]) for m in ms)),
                "rand_score":       round(float(np.mean([m["rand_score"] for m in ms])), 2),
                "rand_cost_pct_bs": round(float(np.mean([m["rand_cost_pct_bs"] for m in ms])), 1),
                "alw2_score":       round(float(np.mean([m["alw2_score"] for m in ms])), 2),
                "alw2_cost_pct_bs": round(float(np.mean([m["alw2_cost_pct_bs"] for m in ms])), 1),
                "alw3_score":       round(float(np.mean([m["alw3_score"] for m in ms])), 2),
                "alw3_cost_pct_bs": round(float(np.mean([m["alw3_cost_pct_bs"] for m in ms])), 1),
            }
        ci_arms = list(split_results[all_keys[0]]["prospective"][reg]["paired_cis"].keys())
        for arm in ci_arms:
            prosp_macro[reg]["paired_ci_summary"][arm] = {}
            for cmp_k in split_results[all_keys[0]]["prospective"][reg]["paired_cis"][arm].keys():
                cis = [split_results[k]["prospective"][reg]["paired_cis"][arm][cmp_k] for k in all_keys]
                prosp_macro[reg]["paired_ci_summary"][arm][cmp_k] = {
                    "mean_diff_pp": round(float(np.mean([c[0] for c in cis])), 2),
                    "n_pos_sig":    int(sum(c[1] > 0.0 for c in cis)),
                    "n_neg_sig":    int(sum(c[2] < 0.0 for c in cis)),
                    "n_pos_dir":    int(sum(c[0] > 0.0 for c in cis)),
                }

    # 4) Table 10 Panel A (C_end) & Panel B (Matched 64-Tok) Macro
    cend_keys = [k for k in split_results[all_keys[0]]["cend"].keys() if not k.startswith("cq_")]
    cend_macro: dict[str, Any] = {}
    for ck in cend_keys:
        vals = [split_results[k]["cend"][ck] for k in all_keys]
        se = [v["sav95_cend"] for v in vals if v["sav95_cend"] is not None]
        bm = [v["breakeven_mult"] for v in vals if v["breakeven_mult"] is not None]
        cend_macro[ck] = {
            "sav95_cend_mean": round(float(np.mean(se)), 1) if se else None,
            "sav95_cend_n":    len(se),
            "be_mult_min":     round(float(min(bm)), 1) if bm else None,
            "be_mult_max":     round(float(max(bm)), 1) if bm else None,
            "per_split":       {k: split_results[k]["cend"][ck] for k in all_keys},
        }

    ctrl64_macro: dict[str, dict[str, Any]] = {}
    for pol_lbl in ("T2", "T3"):
        ctrl64_macro[pol_lbl] = {}
        for aname in split_results[all_keys[0]]["ctrl64"][pol_lbl].keys():
            vals = [split_results[k]["ctrl64"][pol_lbl][aname] for k in all_keys]
            s95 = [v["sav95"] for v in vals if v["sav95"] is not None]
            ctrl64_macro[pol_lbl][aname] = {
                "ver_auc":        round(float(np.mean([v["ver_auc"] for v in vals])), 2),
                "aiq_bs":         round(float(np.mean([v["aiq_bs"] for v in vals])), 2),
                "aiq_common":     round(float(np.mean([v["aiq_common"] for v in vals])), 2),
                "acc_at_bs_cost": round(float(np.mean([v["acc_at_bs_cost"] for v in vals])), 2),
                "sav95_mean":     round(float(np.mean(s95)), 1) if s95 else None,
                "sav95_n":        len(s95),
                "ge_bs_n":        int(sum(int(v["ge_bs"]) for v in vals)),
                "per_split":      {k: split_results[k]["ctrl64"][pol_lbl][aname] for k in all_keys},
            }

    # 5) LOMO summary
    lomo_out = {f"{t}_{s}": lomo_map[(t, s)] for t, s in lomo_specs}

    # =========================================================================
    # SAVE COMPLETE VERIFIED JSON
    # =========================================================================
    payload = {
        "config": GLOBAL_CONFIG,
        "runtime_seconds": round(time.time() - t_all, 1),
        "splits_order": all_keys,
        "split_meta": split_meta,
        "best_single_7split_mean": bs_mean,
        "ver_macro": ver_macro,
        "cascade_macro": casc_macro,
        "prospective_macro": prosp_macro,
        "cend_macro": cend_macro,
        "ctrl64_macro": ctrl64_macro,
        "lomo_zero_label": lomo_out,
        "per_split": split_results,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2))

    # =========================================================================
    # PRINT PUBLICATION-READY SUMMARY TABLES
    # =========================================================================
    print(f"\n{'='*160}")
    print(f"TABLE 2 & FIGURE 5 — COMPLETE 7-SPLIT RETROSPECTIVE FRONTIERS (C_ext+ver | Best-Single={bs_mean:.2f}% | Runtime={payload['runtime_seconds']}s)")
    print(f"{'='*160}")
    t2_rows = [
        ("Step1_Emb4B_0Train",      "T1"),
        ("Emb4B_v2_QueryOnly",      "T1"),
        ("Step1_MoER_PlainQ",       "T1"),
        ("Step1_MoER_0Train",       "T1"),
        ("Emb4B_Occam_O2",          "EU_Ind_T2"),
        ("Emb4B_Occam_O2",          "ProgConf_T3"),
        ("Emb4B_v2_Cascade",        "EU_Ind_T2"),
        ("Emb4B_v2_Cascade",        "ProgConf_T3"),
        ("CheapFirst_Occam_1MoE",   "CheapFirst_T2"),
        ("CheapFirst_Occam_1MoE",   "CheapFirst_T3"),
        ("MoER_SingleMoE_O2",       "EU_Ind_T2"),
        ("MoER_SingleMoE_O2",       "ProgConf_T3"),
        ("MoER_SingleMoE_O2",       "DynProg_Both_T3"),
        ("MoER_MultiMoE_O2",        "EU_Ind_T2"),
        ("MoER_MultiMoE_O2",        "ProgConf_T3"),
        ("MoER_MultiMoE_O2",        "DynProg_Both_T3"),
        ("MoER_MultiMoE_Q36G4_O2",  "ProgConf_T3"),
    ]
    print(f"{'Method [Policy]':44s} | {'VerAUC':>6s} | {'AIQ':>6s} | {'OOD':>6s} | {'S@BS':>6s} | {'MaxA':>6s} | {'Sav95%':>8s} | {'>=BS':>4s} | {'C@50':>4s} | {'C@BS':>4s}")
    print("-" * 124)
    for cname, pk in t2_rows:
        r = casc_macro[cname][pk]
        s95_s = f"{r['sav95_mean']:5.1f}%({r['sav95_n']})" if r["sav95_mean"] is not None else "  N/A(0)"
        print(f"{f'{cname} [{pk}]':44s} | {r['ver_auc']:5.2f}% | {r['aiq_bs']:5.2f}% | {r['ood_aiq_bs']:5.2f}% | "
              f"{r['acc_at_bs_cost']:5.2f}% | {r['max_acc']:5.2f}% | {s95_s:>8s} | {r['ge_bs_n']:d}/7  | {r['calls_at_50bs']:4.2f} | {r['calls_at_bs']:4.2f}")

    print(f"\n{'='*150}")
    print("TABLE 3 — COMPONENT ABLATIONS, VERIFIER SPECTRUM & ASYMMETRIC T=1->2->3->4 PROGRESSION (ALL 7 SPLITS)")
    print(f"{'='*150}")
    t3_rows = [
        ("MoER_SingleMoE_O2",               "ProgConf_T3"),
        ("MoER_SingleMoE_O2_NoModelCenter", "ProgConf_T3"),
        ("MoER_SingleMoE_O2_NoZCA",         "ProgConf_T3"),
        ("MoER_SingleMoE_O2_BodyOnly",      "ProgConf_T3"),
        ("MoER_SingleMoE_O2_NoQuery",       "ProgConf_T3"),
        ("MoER_SingleMoE_O2_UnitBW",        "ProgConf_T3"),
        ("MoER_SingleMoE_O2_PlainQ",        "ProgConf_T3"),
        ("MoER_SingleMoE_O0_NW",            "ProgConf_T3"),
        ("MoER_SingleMoE_O1_NCA",           "ProgConf_T3"),
        ("MoER_SingleMoE_O3_Linear",        "ProgConf_T3"),
        ("MoER_MultiMoE_O2",                "ProgConf_T3"),
        ("MoER_MultiMoE_O2_NoModelCenter",  "ProgConf_T3"),
        ("MoER_MultiMoE_O2_NoZCA",          "ProgConf_T3"),
        ("MoER_MultiMoE_O2_BodyOnly",       "ProgConf_T3"),
        ("MoER_MultiMoE_O2_NoQuery",        "ProgConf_T3"),
        ("MoER_MultiMoE_O2_UnitBW",         "ProgConf_T3"),
        ("MoER_MultiMoE_O2_PlainQ",         "ProgConf_T3"),
        ("MoER_MultiMoE_O0_NW",             "ProgConf_T3"),
        ("MoER_MultiMoE_O1_NCA",            "ProgConf_T3"),
        ("MoER_MultiMoE_O3_Linear",         "ProgConf_T3"),
    ]
    print(f"{'Ablation / Verifier Variant':46s} | {'VerAUC':>6s} | {'ID_V':>6s} | {'OOD_V':>6s} | {'AIQ':>6s} | {'OOD':>6s} | {'S@BS':>6s} | {'Sav95%':>8s} | {'>=BS':>4s}")
    print("-" * 124)
    for cname, pk in t3_rows:
        r = casc_macro[cname][pk]
        s95_s = f"{r['sav95_mean']:5.1f}%({r['sav95_n']})" if r["sav95_mean"] is not None else "  N/A(0)"
        print(f"{f'{cname} [{pk}]':46s} | {r['ver_auc']:5.2f}% | {r['id_ver_auc']:5.2f}% | {r['ood_ver_auc']:5.2f}% | "
              f"{r['aiq_bs']:5.2f}% | {r['ood_aiq_bs']:5.2f}% | {r['acc_at_bs_cost']:5.2f}% | {s95_s:>8s} | {r['ge_bs_n']:d}/7")

    print("\n--- FIGURE 7: ASYMMETRIC MULTI-HOP PROGRESSION (T=1 -> T=2 -> T=3 -> T=4) ---")
    for lbl, t1_k, m_k in [
        ("Emb4B_Occam_O2",    "Step1_Emb4B_0Train", "Emb4B_Occam_O2"),
        ("Emb4B_v2_Cascade",  "Emb4B_v2_QueryOnly", "Emb4B_v2_Cascade"),
        ("MoER_SingleMoE_O2", "Step1_MoER_0Train",  "MoER_SingleMoE_O2"),
        ("MoER_MultiMoE_O2",  "Step1_MoER_0Train",  "MoER_MultiMoE_O2"),
    ]:
        r1 = casc_macro[t1_k]["T1"]
        r2p = casc_macro[m_k]["ProgConf_T2"]
        r2e = casc_macro[m_k]["EU_Ind_T2"]
        r3p = casc_macro[m_k]["ProgConf_T3"]
        r4p = casc_macro[m_k]["ProgConf_T4"]
        print(f"  {lbl:20s}: T1={r1['aiq_bs']:.2f}/{r1['acc_at_bs_cost']:.2f} | "
              f"T2(EU)={r2e['aiq_bs']:.2f}/{r2e['acc_at_bs_cost']:.2f} | "
              f"T2(PC)={r2p['aiq_bs']:.2f}/{r2p['acc_at_bs_cost']:.2f} | "
              f"T3(PC)={r3p['aiq_bs']:.2f}/{r3p['acc_at_bs_cost']:.2f} | "
              f"T4(PC)={r4p['aiq_bs']:.2f}/{r4p['acc_at_bs_cost']:.2f}")

    print(f"\n{'='*150}")
    print("TABLE 9 — STRICT LEAK-FREE PROSPECTIVE FROZEN POLICIES (7-SPLIT MACRO + 2000-BOOTSTRAP PAIRED CIs)")
    print(f"{'='*150}")
    for reg, title in [("50bs", "50%-BS BUDGET"), ("100bs", "100%-BS BUDGET"), ("t95", "TARGET 95% BS (UNBUFFERED)")]:
        print(f"\n--- {title} ---")
        for pn in prosp_names:
            m = prosp_macro[reg]["methods"][pn]
            print(f"  {pn:26s}: Score={m['score']:5.2f}% (ID={m['id_score']:5.2f}, OOD={m['ood_score']:5.2f}) | "
                  f"Cost={m['cost_pct_bs']:5.1f}% BS | Calls={m['avg_calls']:4.2f} | Ver/E2/E3={m['ver_rate']:4.1f}/{m['esc2_rate']:4.1f}/{m['esc3_rate']:4.1f}% | "
                  f"Rand={m['rand_score']:5.2f}%@{m['rand_cost_pct_bs']:5.1f}%")
        for arm in ("MoER_SingleMoE_O2_T2", "MoER_SingleMoE_O2_T3", "MoER_MultiMoE_O2_T2", "MoER_MultiMoE_O2_T3"):
            cs = prosp_macro[reg]["paired_ci_summary"][arm]
            print(f"    CI {arm:22s}: vsBS={cs['vs_BestSingle']['mean_diff_pp']:+.2f}({cs['vs_BestSingle']['n_pos_sig']}/7) "
                  f"vsEmb0={cs['vs_Emb4B_0Train_Q']['mean_diff_pp']:+.2f}({cs['vs_Emb4B_0Train_Q']['n_pos_sig']}/7) "
                  f"vsEmbRBF={cs['vs_Emb4B_RBF_Q']['mean_diff_pp']:+.2f}({cs['vs_Emb4B_RBF_Q']['n_pos_sig']}/7) "
                  f"vsEmbO2={cs['vs_Emb4B_Occam_O2']['mean_diff_pp']:+.2f}({cs['vs_Emb4B_Occam_O2']['n_pos_sig']}/7) "
                  f"AdapVsRand={cs['Adap_vs_Rand']['mean_diff_pp']:+.2f}({cs['Adap_vs_Rand']['n_pos_sig']}/7)")

    print(f"\n{'='*150}")
    print("TABLE 10 — PANEL A (END-TO-END C_end) & PANEL B (MATCHED 64-TOKEN CONTROL UNDER SAME 0-HP O2 KERNEL)")
    print(f"{'='*150}")
    print("Panel A (7-Split Mean C_end Sav95% & Break-Even C_q Multiplier):")
    for ck in ("Emb4B_v2_QueryOnly", "Emb4B_Occam_O2_T3", "Step1_MoER_0Train", "MoER_SingleMoE_O2_T3", "MoER_MultiMoE_O2_T3"):
        cm = cend_macro[ck]
        print(f"  {ck:24s}: Sav95(C_end)={cm['sav95_cend_mean']}% ({cm['sav95_cend_n']}/7) | Break-Even={cm['be_mult_min']}x - {cm['be_mult_max']}x C_q")
    print("\nPanel B (Matched 64-Token Control — Fixed 0-Train MoER Step 1, 64-Tok Cost, Exact Same 0-HP O2 Kernel):")
    for pol_lbl in ("T2", "T3"):
        print(f"  [{pol_lbl}]")
        for aname, v in ctrl64_macro[pol_lbl].items():
            print(f"    {aname:18s}: VerAUC={v['ver_auc']:5.2f}% | AIQ={v['aiq_bs']:5.2f}% (Common={v['aiq_common']:5.2f}%) | "
                  f"S@BS={v['acc_at_bs_cost']:5.2f}% | Sav95={v['sav95_mean']}% ({v['sav95_n']}/7) | >=BS={v['ge_bs_n']}/7")

    print(f"\nSaved complete authoritative JSON to {OUT_PATH} (Total runtime: {payload['runtime_seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
