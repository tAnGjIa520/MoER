#!/usr/bin/env python3
"""Route 2 — Motivation-Aligned Training-Free Verification & Progressive Multi-Hop Cascading (`A -> B -> C`).

Evaluates across ALL 7 paper splits (OpenSpec ID/OOD, RB-2000 Full-6 ID/OOD, xRouteBench ID/OOD,
SPROUT-Hard ID) with EXACT fold alignment, exact realized cost billing (`C_ext + C_ver`), and the
exact `evaluate_pareto_frontier` metric used across the paper.

Covers 4 tightly structured research pillars:
  1. Direction 1 (Obs. 1 + 2 + 3 Training-Free Verification):
     - Small-K sensitivity (K = 3, 5, 8, 12, 16, 24, 32) & Self-Tuning Adaptive Bandwidth (Std, Zelnik-Manor)
     - Task-Local Correct-vs-Wrong Prototype Verification (0-K_resp Soft-NW & Top-K_q + Global + vMF Bayes)
     - Single-prefill frozen MoE representations (`body`, `body+end16`, compact deep trajectory, 0-label std)
     - Single-scout (Qwen3-30B, Qwen3-30B-Thinking, Qwen3.6-35B, Gemma-4-26B) & Multi-MoE + Min1K comparisons
  2. Direction 2 (Multi-Hop Cascading: T = 2 vs T = 3 vs T = 4):
     - Exact causal billing for every model called & verified, nested thresholds (T=3 strictly generalizes T=2)
     - Dynamic Runtime Progressive Multi-Hop (`DynProgEU`, T=2/3/4) with decreasing tier cost penalty
     - Training-Free NW Conditional Rescue utility P(r_m=1 | forall j in S_t, r_j=0, x)
     - Causal Trust-Last verification bypass ablation on final hop
  3. Direction 3 (Accuracy-Constrained Cost-Tiered Progressive Cascading):
     - Exact user formulation `ProgAbsEU` (argmin_{p_hat >= alpha_1} c_hat -> step up tier +delta)
     - Relative accuracy-gap progressive tiering `ProgRelEU` (argmin_{p_hat >= p_max - g_1} c_hat -> tighten gap)
     - Pure confidence-threshold progressive tier ladder `ProgConf`
     - Strict apples-to-apples comparison on `TF_Emb4B`, `Min1K_Emb4B`, Trained `v2_Emb4B`,
       100% Training-Free 1-Scout/Multi-Scout MoE, `Min1K`, and Trained `SkillMap_v2`!
  4. Prospective Leak-Free Fold-Internal Validation (50%-BS & 100%-BS Budgets):
     - Strictly selects frozen operating policies via query-level LOO on training fold `tr` (ZERO test peeking!)
     - Evaluates frozen `T=1`, `T=2`, `ProgRelEU T=3`, and `DynProg T=3` on held-out `te` across all 7 splits!

Resource etiquette:
  - Enforces single-threaded BLAS (`OMP/OPENBLAS/VECLIB/MKL/NUMEXPR=1`) in main & spawned workers.
  - Defaults to `--workers 4`, streams ONE representation at a time from read-only `/tmp/moer_fast_cache/`,
    and frees large temporaries immediately (`del` + `gc.collect()`).

Saves complete verified JSON to `results/expert_mapping/route2_progressive_cascade_results.json`.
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

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = Path("/tmp/moer_fast_cache")
V2_PRED_CACHE = Path("/tmp/route2_preds_v2")
OUT_PATH = ROOT / "results/expert_mapping/route2_progressive_cascade_results.json"

BENCHMARKS = ["openspec", "rb2k_full6", "xrb", "sprout_hard"]
SPLITS_ORDER = [
    ("openspec", "ID"), ("openspec", "OOD"),
    ("rb2k_full6", "ID"), ("rb2k_full6", "OOD"),
    ("xrb", "ID"), ("xrb", "OOD"),
    ("sprout_hard", "ID"),
]

H200_USD_PER_SEC = 3.50 / 3600.0
SCOUT_COSTS: dict[str, tuple[float, float]] = {
    "qwen3_30b_a3b":          (3.0, 0.0103),
    "qwen3_30b_a3b_thinking": (3.0, 0.0103),
    "qwen36_35b_a3b":         (3.0, 0.0103),
    "gemma4_26b_a4b":         (4.0, 0.0108),
}


def worker_init() -> None:
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[v] = "1"
    warnings.filterwarnings("ignore")


# =============================================================================
# BASIC MATH, HONEST COST BILLING & COMPACT MMAP STREAMING LOADERS
# =============================================================================
def l2_norm(X: np.ndarray) -> np.ndarray:
    X = np.nan_to_num(X.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    return X / np.maximum(np.linalg.norm(X, axis=-1, keepdims=True), 1e-8)


def clip_logit(p: np.ndarray, eps: float = 1e-3) -> np.ndarray:
    return logit(np.clip(p, eps, 1.0 - eps))


def safe_probs(raw: np.ndarray) -> np.ndarray:
    P = np.nan_to_num(raw.astype(np.float32), nan=0.0)
    P = np.maximum(P, 0.0)
    return P / np.maximum(P.sum(axis=-1, keepdims=True), 1e-9)


def extract_query_band_50_100(raw: np.ndarray) -> np.ndarray:
    P = safe_probs(raw)
    N, L, _ = P.shape
    lo = int(round(L * 0.50))
    return np.sqrt(np.maximum(P[:, lo:, :], 0.0)).reshape(N, -1).astype(np.float32)


def compute_scout_cost(tag: str, ans_tok: np.ndarray, scouts: tuple[str, ...]) -> np.ndarray:
    active_b = sum(SCOUT_COSTS[s][0] for s in scouts)
    sec_per_ans = sum(SCOUT_COSTS[s][1] for s in scouts)
    if tag == "openspec":
        return (active_b * 0.25 * (160.0 + np.minimum(ans_tok, 1024.0))).astype(np.float64)
    return np.full_like(ans_tok, sec_per_ans * H200_USD_PER_SEC, dtype=np.float64)


def compute_emb4b_cost(tag: str, ans_tok: np.ndarray) -> np.ndarray:
    if tag == "openspec":
        return (4.0 * 0.25 * (160.0 + np.minimum(ans_tok, 64.0))).astype(np.float64)
    return np.full_like(ans_tok, 0.0060 * H200_USD_PER_SEC, dtype=np.float64)


def prep_query(Q_tr: np.ndarray, Q_te: np.ndarray, std_scale: bool = False) -> tuple[np.ndarray, np.ndarray]:
    mu = Q_tr.mean(axis=0, keepdims=True)
    if std_scale:
        sd = np.maximum(Q_tr.std(axis=0, keepdims=True), np.float32(1e-3))
        return l2_norm((Q_tr - mu) / sd), l2_norm((Q_te - mu) / sd)
    return l2_norm(Q_tr - mu), l2_norm(Q_te - mu)


def prep_resp(Z_tr: np.ndarray, Z_te: np.ndarray, std_scale: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Obs. 3: Per-model training-fold mean subtraction (+ optional 0-label global dim std) + L2-norm."""
    mu = Z_tr.mean(axis=0, keepdims=True)
    if std_scale:
        sd = np.maximum((Z_tr - mu).std(axis=(0, 1), keepdims=True), np.float32(1e-3))
        return l2_norm((Z_tr - mu) / sd), l2_norm((Z_te - mu) / sd)
    return l2_norm(Z_tr - mu), l2_norm(Z_te - mu)


def load_body_idx(bdir: Path, meta: dict, scout: str, idx: np.ndarray, with_e16: bool = False) -> np.ndarray:
    sm = meta["scouts"][scout]
    L, l_base, l_max = sm["L"], sm["l_lo"], sm["l_deep_hi"]
    lo = max(l_base, int(round(L * 0.70)))
    hi = min(l_max, max(lo + 1, int(round(L * 0.84))))
    a, b = lo - l_base, hi - l_base
    arr = np.load(bdir / f"{scout}_body_deep_p.npy", mmap_mode="r")
    sub = np.asarray(arr[idx, :, a:b, :], dtype=np.float32)
    N_i, M = sub.shape[:2]
    pl = np.sqrt(np.maximum(sub, 0.0)).reshape(N_i, M, -1).astype(np.float32)
    if not with_e16:
        return pl
    e16 = np.asarray(np.load(bdir / f"{scout}_e16_70_84.npy", mmap_mode="r")[idx], dtype=np.float32)
    wt = np.float32(np.sqrt(pl.shape[-1] / e16.shape[-1]) * 0.55)
    return np.concatenate([pl, e16 * wt], axis=-1)


def load_compact_traj_idx(bdir: Path, meta: dict, scout: str, idx: np.ndarray) -> np.ndarray:
    """Compact single-prefill deep trajectory: 3 sub-bands in 60%-90% + end_16 + start_4 + velocity + last_1."""
    sm = meta["scouts"][scout]
    L, l_base, l_max = sm["L"], sm["l_lo"], sm["l_deep_hi"]
    lo = max(l_base, int(round(L * 0.60)))
    hi = min(l_max, max(lo + 3, int(round(L * 0.90))))
    a, b = lo - l_base, hi - l_base
    arr = np.load(bdir / f"{scout}_body_deep_p.npy", mmap_mode="r")
    sub = np.asarray(arr[idx, :, a:b, :], dtype=np.float32)
    n_l = sub.shape[2]
    edges = np.linspace(0, n_l, 4, dtype=int)
    parts = [
        np.sqrt(np.maximum(sub[:, :, int(edges[i]):max(int(edges[i]) + 1, int(edges[i + 1])), :].mean(axis=2), 0.0))
        for i in range(3)
    ]
    e16 = np.asarray(np.load(bdir / f"{scout}_e16_65_88.npy", mmap_mode="r")[idx], dtype=np.float32)
    s4 = np.asarray(np.load(bdir / f"{scout}_s4_65_88.npy", mmap_mode="r")[idx], dtype=np.float32)
    l1 = np.asarray(np.load(bdir / f"{scout}_last1_65_88.npy", mmap_mode="r")[idx], dtype=np.float32)
    vel = (e16 - s4).astype(np.float32)
    return np.concatenate(
        parts + [e16 * np.float32(1.0), s4 * np.float32(0.55), vel * np.float32(0.65), l1 * np.float32(0.45)],
        axis=-1,
    ).astype(np.float32)


# =============================================================================
# DIRECTION 1: TRAINING-FREE STEP 1, SMALL-K, ADAPTIVE-BW, PROTOTYPES & MIN1K
# =============================================================================
def nw_step1_and_rescue(
    Qt: np.ndarray,
    Qe: np.ndarray,
    Y_tr: np.ndarray,
    C_tr: np.ndarray,
    tau_q: float = 0.08,
    loo_idx: np.ndarray | None = None,
    compute_rescue: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    N_q, M = len(Qe), Y_tr.shape[1]
    P = np.zeros((N_q, M), dtype=np.float64)
    Ch = np.zeros((N_q, M), dtype=np.float64)
    R_cond = np.zeros((N_q, M, M), dtype=np.float64) if compute_rescue else None
    Y32 = Y_tr.astype(np.float32)
    C32 = C_tr.astype(np.float32)
    if compute_rescue:
        F_tr = ((1.0 - Y32)[:, :, None] * Y32[:, None, :]).reshape(len(Y_tr), M * M)
        Fail_tr = 1.0 - Y32
    inv_t = np.float32(1.0 / tau_q)
    bs = 512
    for s in range(0, N_q, bs):
        e = min(N_q, s + bs)
        sim = (Qe[s:e] @ Qt.T).astype(np.float32)
        if loo_idx is not None:
            sim[np.arange(e - s), loo_idx[s:e]] = -1e9
        sc = sim * inv_t
        sc -= sc.max(axis=1, keepdims=True)
        w = np.exp(np.clip(sc, -40.0, 0.0))
        w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
        p_b = (w @ Y32).astype(np.float64)
        P[s:e] = p_b
        Ch[s:e] = (w @ C32).astype(np.float64)
        if compute_rescue:
            num = (w @ F_tr).reshape(e - s, M, M).astype(np.float64)
            den = (w @ Fail_tr).astype(np.float64)[:, :, None]
            R_cond[s:e] = (num + 0.05 * p_b[:, None, :]) / (den + 0.05)
    return P, Ch, R_cond


def sorted_topk(score: np.ndarray, y: np.ndarray, k_max: int) -> tuple[np.ndarray, np.ndarray]:
    K = min(k_max, score.shape[1])
    ix = np.argpartition(-score, K - 1, axis=1)[:, :K]
    rows = np.arange(score.shape[0])[:, None]
    s_top = score[rows, ix]
    ord_ = np.argsort(-s_top, axis=1)
    return s_top[rows, ord_], y[ix[rows, ord_]]


def vote_sorted(ss: np.ndarray, ys: np.ndarray, K: int, tau: float | None = 0.08, adaptive: str | None = None) -> np.ndarray:
    K_u = min(K, ss.shape[1])
    st = ss[:, :K_u]
    yt = ys[:, :K_u]
    smax = st[:, :1]
    if adaptive is None:
        sc = (st - smax) * np.float32(1.0 / tau)
    elif adaptive == "std":
        sd = np.maximum(st.std(axis=1, keepdims=True), np.float32(1e-3))
        sc = (st - smax) / sd
    elif adaptive == "zm":
        bw = np.maximum((np.float32(1.0) - st[:, -1:]) * np.float32(0.15), np.float32(1e-3))
        sc = (st - smax) / bw
    else:
        raise ValueError(adaptive)
    w = np.exp(np.clip(sc, -40.0, 0.0))
    w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
    return np.sum(w * yt, axis=1).astype(np.float64)


def tf_resp_comb(
    Zt: np.ndarray,
    Ze: np.ndarray,
    Y_tr: np.ndarray,
    ks: tuple[int, ...] = (32,),
    taus: tuple[float, ...] = (0.08,),
    include_adaptive: bool = False,
    loo_idx: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Training-Free Top-K Nadaraya-Watson verification (Same-Model + Prior-Shifted All-Model)."""
    N_tr, M = Y_tr.shape
    N_te = len(Ze)
    n_bank = N_tr * M
    Y32 = Y_tr.astype(np.float32)
    y_flat = Y32.reshape(n_bank)
    r_bar_all = np.array([[float(Y_tr.mean())]])
    r_bar_m = Y_tr.mean(axis=0, keepdims=True).astype(np.float64)
    l_shift = clip_logit(r_bar_m) - clip_logit(r_bar_all)

    k_max = max(ks)
    same = {(k, t): np.zeros((N_te, M), dtype=np.float64) for k in ks for t in taus}
    allm = {(k, t): np.zeros((N_te, M), dtype=np.float64) for k in ks for t in taus}
    ad_s = {n: np.zeros((N_te, M), dtype=np.float64) for n in (("std12", "zm12") if include_adaptive else ())}
    ad_a = {n: np.zeros((N_te, M), dtype=np.float64) for n in (("std12", "zm12") if include_adaptive else ())}

    bs_s = 512
    for s0 in range(0, N_te, bs_s):
        e0 = min(N_te, s0 + bs_s)
        B = e0 - s0
        for m in range(M):
            sr = Ze[s0:e0, m] @ Zt[:, m].T
            if loo_idx is not None:
                sr[np.arange(B), loo_idx[s0:e0]] = -1e9
            ss, ys = sorted_topk(sr, Y32[:, m], k_max)
            for k in ks:
                for t in taus:
                    same[(k, t)][s0:e0, m] = vote_sorted(ss, ys, k, tau=t)
            if include_adaptive:
                ad_s["std12"][s0:e0, m] = vote_sorted(ss, ys, 12, adaptive="std")
                ad_s["zm12"][s0:e0, m] = vote_sorted(ss, ys, 12, adaptive="zm")

    Ztf = Zt.reshape(n_bank, -1)
    bs = 128
    for s0 in range(0, N_te, bs):
        e0 = min(N_te, s0 + bs)
        B = e0 - s0
        sr = Ze[s0:e0].reshape(B * M, -1) @ Ztf.T
        if loo_idx is not None:
            q_rows = np.repeat(loo_idx[s0:e0], M)
            for r_i, q_id in enumerate(q_rows):
                sr[r_i, q_id * M : (q_id + 1) * M] = -1e9
        ss, ys = sorted_topk(sr, y_flat, k_max * 2)
        for k in ks:
            for t in taus:
                p_raw = vote_sorted(ss, ys, k * 2, tau=t).reshape(B, M)
                allm[(k, t)][s0:e0] = expit(clip_logit(p_raw) + l_shift)
        if include_adaptive:
            ad_a["std12"][s0:e0] = expit(clip_logit(vote_sorted(ss, ys, 24, adaptive="std").reshape(B, M)) + l_shift)
            ad_a["zm12"][s0:e0] = expit(clip_logit(vote_sorted(ss, ys, 24, adaptive="zm").reshape(B, M)) + l_shift)

    out = {f"K{k}_t{int(t*100):02d}": 0.5 * same[(k, t)] + 0.5 * allm[(k, t)] for k in ks for t in taus}
    if include_adaptive:
        out["AdaptStd_K12"] = 0.5 * ad_s["std12"] + 0.5 * ad_a["std12"]
        out["AdaptZM_K12"] = 0.5 * ad_s["zm12"] + 0.5 * ad_a["zm12"]
        for k in ks:
            out[f"Same_K{k}_t08"] = same[(k, 0.08)]
    return out


def tf_proto_verification(
    Qt: np.ndarray, Qe: np.ndarray, Zt: np.ndarray, Ze: np.ndarray, Y_tr: np.ndarray, P_s1: np.ndarray
) -> dict[str, np.ndarray]:
    """Task-Local Correct-vs-Wrong Prototype Verification (Unites Obs. 1 + 2 + 3, ZERO K_resp!)."""
    N_tr, M, _ = Zt.shape
    N_te = len(Qe)
    Y_pos = (Y_tr >= 0.5).astype(np.float32)
    Y_neg = (1.0 - Y_pos).astype(np.float32)

    Z_q_pos = np.einsum("nmd,nm->nd", Zt, Y_pos)
    Z_q_neg = np.einsum("nmd,nm->nd", Zt, Y_neg)
    Zt_pos_m = Zt * Y_pos[:, :, None]
    Zt_neg_m = Zt * Y_neg[:, :, None]

    mu_glb_pos = l2_norm(np.einsum("nmd,nm->md", Zt, Y_pos))
    mu_glb_neg = l2_norm(np.einsum("nmd,nm->md", Zt, Y_neg))
    delta_glb = np.einsum("nmd,md->nm", Ze, mu_glb_pos - mu_glb_neg)

    delta_soft_pool = np.zeros((N_te, M), dtype=np.float64)
    delta_soft_same = np.zeros((N_te, M), dtype=np.float64)
    delta_k25_comb = np.zeros((N_te, M), dtype=np.float64)

    bs = 512
    K_q = min(25, N_tr)
    inv_tq = np.float32(1.0 / 0.08)
    for s in range(0, N_te, bs):
        e = min(N_te, s + bs)
        sq = (Qe[s:e] @ Qt.T).astype(np.float32)
        sc = sq * inv_tq
        sc -= sc.max(axis=1, keepdims=True)
        w = np.exp(np.clip(sc, -40.0, 0.0))
        w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-12)

        mp_s = l2_norm(w @ Z_q_pos)
        mn_s = l2_norm(w @ Z_q_neg)
        delta_soft_pool[s:e] = np.einsum("bmd,bd->bm", Ze[s:e], mp_s - mn_s)
        for m in range(M):
            mp_m = l2_norm(w @ Zt_pos_m[:, m, :])
            mn_m = l2_norm(w @ Zt_neg_m[:, m, :])
            delta_soft_same[s:e, m] = np.sum(Ze[s:e, m] * (mp_m - mn_m), axis=1)

        ix = np.argpartition(-sq, K_q - 1, axis=1)[:, :K_q]
        mp_k = l2_norm(Z_q_pos[ix].sum(axis=1))
        mn_k = l2_norm(Z_q_neg[ix].sum(axis=1))
        dp_k = np.einsum("bmd,bd->bm", Ze[s:e], mp_k - mn_k)
        ds_k = np.zeros_like(dp_k)
        for m in range(M):
            mp_km = l2_norm(Zt_pos_m[ix, m, :].sum(axis=1))
            mn_km = l2_norm(Zt_neg_m[ix, m, :].sum(axis=1))
            ds_k[:, m] = np.sum(Ze[s:e, m] * (mp_km - mn_km), axis=1)
        delta_k25_comb[s:e] = 0.5 * dp_k + 0.5 * ds_k

    l_s1 = clip_logit(P_s1)
    l_prior = clip_logit(Y_tr.mean(axis=0, keepdims=True).astype(np.float64))
    return {
        "Proto_SoftPool_NoS1": expit(l_prior + 6.0 * delta_soft_pool),
        "Proto_SoftComb_Bayes": expit(l_s1 + 4.0 * delta_soft_pool + 4.0 * delta_soft_same),
        "Proto_K25Comb_Bayes": expit(l_s1 + 8.0 * delta_k25_comb),
        "Proto_Soft+Glb": expit(l_s1 + 4.0 * delta_soft_pool + 3.0 * delta_soft_same + 3.0 * delta_glb),
    }


def min1k_fold(
    Qt: np.ndarray, Qe: np.ndarray, Zt_list: list[np.ndarray], Ze_list: list[np.ndarray], Y_tr: np.ndarray,
    gamma_r: float = 3.0, gamma_q: float = 1.5, alpha: float = 1.5,
) -> np.ndarray:
    """Minimal 1-Solve Closed-Form Kernel Ridge (per-model + pooled)."""
    N_tr, M = Y_tr.shape
    N_te = len(Qe)
    n_sc = float(len(Zt_list))
    Y64 = Y_tr.astype(np.float64)
    P_pw = np.zeros((N_te, M), dtype=np.float64)

    if N_tr <= 2200:
        Sq_tr = (Qt @ Qt.T).astype(np.float64)
        Sq_te = (Qe @ Qt.T).astype(np.float64)
        for m in range(M):
            Sr_tr = sum((Zt[:, m] @ Zt[:, m].T).astype(np.float64) for Zt in Zt_list) / n_sc
            Sr_te = sum((Ze[:, m] @ Zt[:, m].T).astype(np.float64) for Zt, Ze in zip(Zt_list, Ze_list)) / n_sc
            Kt = np.exp(gamma_r * (Sr_tr - 1.0) + gamma_q * (Sq_tr - 1.0))
            Ke = np.exp(gamma_r * (Sr_te - 1.0) + gamma_q * (Sq_te - 1.0))
            ym = Y64[:, m]
            yb = ym.mean()
            cf = cho_factor(Kt + alpha * np.eye(N_tr), overwrite_a=True)
            P_pw[:, m] = np.clip(Ke @ cho_solve(cf, ym - yb) + yb, 0.0, 1.0)
    else:
        rng = np.random.default_rng(42)
        m_land = 800
        land = rng.choice(N_tr, size=m_land, replace=False)
        Sq_tr = (Qt @ Qt[land].T).astype(np.float64)
        Sq_te = (Qe @ Qt[land].T).astype(np.float64)
        I_m = np.eye(m_land, dtype=np.float64)
        for m in range(M):
            Sr_tr = sum((Zt[:, m] @ Zt[land, m].T).astype(np.float64) for Zt in Zt_list) / n_sc
            Sr_te = sum((Ze[:, m] @ Zt[land, m].T).astype(np.float64) for Zt, Ze in zip(Zt_list, Ze_list)) / n_sc
            Kt = np.exp(gamma_r * (Sr_tr - 1.0) + gamma_q * (Sq_tr - 1.0))
            Ke = np.exp(gamma_r * (Sr_te - 1.0) + gamma_q * (Sq_te - 1.0))
            ym = Y64[:, m]
            yb = ym.mean()
            w = np.linalg.solve(Kt.T @ Kt + alpha * I_m, Kt.T @ (ym - yb))
            P_pw[:, m] = np.clip(Ke @ w + yb, 0.0, 1.0)

    n_bank = N_tr * M
    rng = np.random.default_rng(42)
    m_land = min(800, n_bank)
    land = rng.choice(n_bank, size=m_land, replace=False) if n_bank > m_land else np.arange(n_bank)
    land_q = land // M
    Sq_tr_p = np.repeat((Qt @ Qt[land_q].T).astype(np.float32), M, axis=0)
    Sq_te_p = np.repeat((Qe @ Qt[land_q].T).astype(np.float32), M, axis=0)
    Sr_tr_p = np.zeros((n_bank, m_land), dtype=np.float32)
    Sr_te_p = np.zeros((N_te * M, m_land), dtype=np.float32)
    for Zt, Ze in zip(Zt_list, Ze_list):
        Ztf = Zt.reshape(n_bank, -1)
        Zef = Ze.reshape(N_te * M, -1)
        ZL = Ztf[land]
        Sr_tr_p += Ztf @ ZL.T
        Sr_te_p += Zef @ ZL.T
    Sr_tr_p /= np.float32(n_sc)
    Sr_te_p /= np.float32(n_sc)
    Kt_p = np.exp(gamma_r * (Sr_tr_p - 1.0) + gamma_q * (Sq_tr_p - 1.0)).astype(np.float64)
    Ke_p = np.exp(gamma_r * (Sr_te_p - 1.0) + gamma_q * (Sq_te_p - 1.0)).astype(np.float64)
    y_flat = Y64.reshape(n_bank)
    yb = y_flat.mean()
    w = np.linalg.solve(Kt_p.T @ Kt_p + alpha * np.eye(m_land), Kt_p.T @ (y_flat - yb))
    p_raw = np.clip((Ke_p @ w + yb).reshape(N_te, M), 1e-3, 1.0 - 1e-3)
    l_shift = clip_logit(Y64.mean(axis=0, keepdims=True)) - clip_logit(np.array([[yb]]))
    P_pool = expit(clip_logit(p_raw) + l_shift)
    return 0.5 * P_pw + 0.5 * P_pool


# =============================================================================
# PARETO EVALUATOR & MULTI-HOP / PROGRESSIVE CASCADE POLICIES
# =============================================================================
def evaluate_pareto_frontier(
    points: list[tuple[float, float, float]], c_lo: float, c_bs: float, bs_acc: float
) -> dict:
    """Exact paper Pareto envelope evaluator (`AIQ_BS`, `Acc@BS_Cost`, `MaxAcc`, `Sav95/98/100`, `avg_calls`)."""
    pts = sorted(points, key=lambda x: (x[0], -x[1]))
    env, ba = [], -1e9
    for c, a, cl in pts:
        if a > ba + 1e-9:
            env.append((c, a, cl))
            ba = a
    ec = np.array([p[0] for p in env])
    ea = np.array([p[1] for p in env])
    ecl = np.array([p[2] for p in env])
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
    }


def sweep_pre_route(Y_ev: np.ndarray, C_ev: np.ndarray, P_s1: np.ndarray, C_hat: np.ndarray) -> list[tuple[float, float, float]]:
    c_scale = max(float(np.median(C_ev.mean(0))), 1e-9)
    lams = np.concatenate([[0.0], np.geomspace(1e-4 / c_scale, 1e3 / c_scale, 70)])
    idx = np.arange(len(Y_ev))
    return [
        (float(C_ev[idx, (P_s1 - lam * C_hat).argmax(1)].mean()),
         float(Y_ev[idx, (P_s1 - lam * C_hat).argmax(1)].mean() * 100.0), 1.0)
        for lam in lams
    ]


def eval_ladder_progeu(
    Y_ev, C_ev, C_ver, P_s1, P_ver, CV_hat, ladder, r_lad, lam_stop_grid, th1_grid, r2_grid, skip_grid
) -> dict[int, list[tuple[float, float, float]]]:
    T, N = ladder.shape
    idx = np.arange(N)
    y_l = Y_ev[idx[None, :], ladder]
    c_l = C_ev[idx[None, :], ladder]
    v_l = C_ver[idx[None, :], ladder]
    p_l = P_ver[idx[None, :], ladder]
    cv_l = CV_hat[idx[None, :], ladder]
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

    cg = cv_l / np.maximum(r_lad, 1e-6)
    pts = {t: [] for t in range(2, T + 1)}
    for lam_s in lam_stop_grid:
        th_eu = 1.0 - lam_s * cg
        can_ever = th_eu[1] > 0.0
        if not can_ever.any():
            continue
        for th1 in th1_grid:
            eff1 = np.minimum(th1, th_eu[1])
            e1 = can_ever & (bp[0] < eff1)
            c2 = np.where(e1, cc[1], cc[0])
            y2 = np.where(e1, by[1], by[0])
            n2 = 1.0 + e1.astype(np.float64)
            for ts in skip_grid:
                ver = can_ever & (ps1_0 < ts)
                pt = (float(np.where(ver, c2, c_l[0]).mean()),
                      float(np.where(ver, y2, y_l[0]).mean() * 100.0),
                      float(np.where(ver, n2, 1.0).mean()))
                for t in range(2, T + 1):
                    pts[t].append(pt)
            if T >= 3 and e1.any():
                for r2 in r2_grid:
                    eff2 = np.minimum(th1 * r2, th_eu[2])
                    e2 = e1 & (bp[1] < eff2)
                    c3 = np.where(e2, cc[2], c2)
                    y3 = np.where(e2, by[2], y2)
                    n3 = n2 + e2.astype(np.float64)
                    for ts in skip_grid:
                        ver = can_ever & (ps1_0 < ts)
                        pt3 = (float(np.where(ver, c3, c_l[0]).mean()),
                               float(np.where(ver, y3, y_l[0]).mean() * 100.0),
                               float(np.where(ver, n3, 1.0).mean()))
                        pts[3].append(pt3)
                        if T >= 4:
                            pts[4].append(pt3)
    return pts


def sweep_progtier_eu(
    Y_ev, C_ev, C_ver, P_s1, C_hat, P_ver, V_hat, mode: str = "rel", max_calls: int = 3
) -> dict[int, list[tuple[float, float, float]]]:
    """Direction 3: Accuracy-Constrained Cost-Tiered Progressive Cascading (A -> B -> C).
      - mode='abs': User's exact absolute bar `argmin_{p_hat >= alpha_1} c_hat` -> step up `+delta`.
      - mode='rel': Relative quality-gap bar `argmin_{p_hat >= p_max - g_1} c_hat` -> tighten gap.
    """
    N, M = Y_ev.shape
    T = min(max_calls, M)
    idx = np.arange(N)
    CV_hat = C_hat + V_hat
    p_max = P_s1.max(axis=1, keepdims=True)
    c_scale = max(float(np.median(C_ev.mean(0))), 1e-9)
    pre = sweep_pre_route(Y_ev, C_ev, P_s1, C_hat)
    all_pts = {t: list(pre) for t in range(2, T + 1)}

    if mode == "abs":
        a1_grid = (0.35, 0.50, 0.62, 0.72, 0.80, 0.88, 0.95)
        d_grid = (0.04, 0.09, 0.16)
    else:
        a1_grid = (0.00, 0.03, 0.07, 0.12, 0.18, 0.26, 0.36, 0.50)
        d_grid = (0.03, 0.07, 0.14)

    lam_stop_grid = np.concatenate([[0.0], np.geomspace(2e-3 / c_scale, 30.0 / c_scale, 11)])
    th1_grid = (0.60, 0.76, 0.88, 1.01)
    r2_grid = (0.65, 0.85, 1.00)
    skip_grid = (0.88, 0.96, 1.01)

    for a1 in a1_grid:
        q1 = (P_s1 >= a1) if mode == "abs" else (P_s1 >= (p_max - a1))
        m1 = np.where(q1, -C_hat, -1e18 + P_s1).argmax(axis=1)
        for delta in d_grid:
            ladder = np.zeros((T, N), dtype=np.int64)
            r_lad = np.zeros((T, N), dtype=np.float64)
            called = np.zeros((N, M), dtype=bool)
            ladder[0] = m1
            r_lad[0] = P_s1[idx, m1]
            called[idx, m1] = True
            last_p = P_s1[idx, m1].copy()
            for st in range(1, T):
                if mode == "abs":
                    bar = np.maximum(a1 + st * delta, last_p + delta)
                else:
                    bar = np.maximum(p_max[:, 0] - max(0.0, a1 - st * delta), last_p + min(delta, 0.03))
                qt = (~called) & (P_s1 >= bar[:, None])
                mt = np.where(called, -1e30, np.where(qt, -CV_hat, -1e18 + P_s1)).argmax(axis=1)
                ladder[st] = mt
                r_lad[st] = P_s1[idx, mt]
                called[idx, mt] = True
                last_p = P_s1[idx, mt]
            sub = eval_ladder_progeu(Y_ev, C_ev, C_ver, P_s1, P_ver, CV_hat, ladder, r_lad, lam_stop_grid, th1_grid, r2_grid, skip_grid)
            for t in range(2, T + 1):
                all_pts[t].extend(sub[t])
    return all_pts


def sweep_progconf(
    Y_ev, C_ev, C_ver, P_s1, C_hat, P_ver, V_hat, max_calls: int = 3
) -> dict[int, list[tuple[float, float, float]]]:
    """Pure Confidence-Threshold Progressive Tier Cascade (lam_1 >= lam_2 >= lam_3, theta_1 >= theta_2)."""
    N, M = Y_ev.shape
    T = min(max_calls, M)
    idx = np.arange(N)
    CV_hat = C_hat + V_hat
    c_scale = max(float(np.median(C_ev.mean(0))), 1e-9)
    pre = sweep_pre_route(Y_ev, C_ev, P_s1, C_hat)
    all_pts = {t: list(pre) for t in range(2, T + 1)}

    lam1_grid = np.concatenate([[0.0], np.geomspace(5e-3 / c_scale, 25.0 / c_scale, 12)])
    for lam1 in lam1_grid:
        m1 = (P_s1 - lam1 * C_hat).argmax(axis=1)
        for frac in (0.0, 0.15, 0.40, 0.80):
            lam2 = lam1 * frac
            ladder = np.zeros((T, N), dtype=np.int64)
            r_lad = np.ones((T, N), dtype=np.float64)
            called = np.zeros((N, M), dtype=bool)
            ladder[0] = m1
            called[idx, m1] = True
            m2 = np.where(called, -1e18, P_s1 - lam2 * CV_hat).argmax(axis=1)
            ladder[1] = m2
            called[idx, m2] = True
            if T >= 3:
                m3 = np.where(called, -1e18, P_s1 - (0.15 * lam2) * CV_hat).argmax(axis=1)
                ladder[2] = m3
            sub = eval_ladder_progeu(
                Y_ev, C_ev, C_ver, P_s1, P_ver, CV_hat, ladder, r_lad,
                np.array([0.0]), (0.45, 0.58, 0.68, 0.76, 0.83, 0.89, 0.94, 0.98), (0.60, 0.80, 0.95), (0.88, 0.96, 1.01),
            )
            for t in range(2, T + 1):
                all_pts[t].extend(sub[t])
    return all_pts


def sweep_dyn_progeu(
    Y_ev, C_ev, C_ver, P_s1, C_hat, P_ver, V_hat,
    R_cond: np.ndarray | None = None,
    step1_mode: str = "both",  # "util" | "both" (util + accuracy-gap)
    max_calls: int = 4,
    tau_trust_last: float = 0.0,
) -> dict[int, list[tuple[float, float, float]]]:
    """Dynamic Runtime Progressive Multi-Hop Cascade (`DynProgEU`, T=2, 3, 4)!
    At runtime, dynamically picks the optimal next uncalled model maximizing
      u_t(m) = (1 - best_p) * r_m(x) - lam_t * (C_hat[m] + V_hat[m])
    with progressive decreasing tier cost penalty lam_3 = gamma * lam_2 (gamma <= 1),
    strictly nested T=2 <= T=3 <= T=4, and 100% causal billing.
    """
    N, M = Y_ev.shape
    T = min(max_calls, M)
    idx = np.arange(N)
    CV_hat = C_hat + V_hat
    p_max = P_s1.max(axis=1, keepdims=True)
    c_scale = max(float(np.median(C_ev.mean(0))), 1e-9)

    pre = sweep_pre_route(Y_ev, C_ev, P_s1, C_hat)
    pts = {t: list(pre) for t in range(2, T + 1)}

    m1_list = []
    if step1_mode in ("util", "both"):
        for lam1 in np.concatenate([[0.0], np.geomspace(5e-3 / c_scale, 25.0 / c_scale, 14)]):
            m1_list.append((P_s1 - lam1 * C_hat).argmax(axis=1))
    if step1_mode == "both":
        for g1 in (0.02, 0.05, 0.09, 0.14, 0.22, 0.35):
            q1 = P_s1 >= (p_max - g1)
            m1_list.append(np.where(q1, -C_hat, -1e18 + P_s1).argmax(axis=1))

    lam2_grid = np.concatenate([[0.0], np.geomspace(1e-3 / c_scale, 60.0 / c_scale, 16)])
    skip_grid = (0.88, 0.96, 1.01)
    gamma3_grid = (0.25, 0.50, 1.00)
    th2_grid = (0.45, 0.65, 1.01)

    for m1 in m1_list:
        p1_s1, p1_v = P_s1[idx, m1], P_ver[idx, m1]
        y1, c1, v1 = Y_ev[idx, m1], C_ev[idx, m1], C_ver[idx, m1]
        r1 = R_cond[idx, m1, :] if R_cond is not None else P_s1

        for lam2 in lam2_grid:
            u_wc1 = r1 - lam2 * CV_hat
            u_wc1[idx, m1] = -1e18
            can_ever = u_wc1.max(axis=1) > 0.0
            if not can_ever.any():
                continue

            u2 = (1.0 - p1_v)[:, None] * r1 - lam2 * CV_hat
            u2[idx, m1] = -1e18
            m2 = u2.argmax(axis=1)
            e1 = can_ever & (u2[idx, m2] > 0.0)

            p2_v, y2 = P_ver[idx, m2], Y_ev[idx, m2]
            bp2 = np.where(e1 & (p2_v > p1_v), p2_v, p1_v)
            by2 = np.where(e1 & (p2_v > p1_v), y2, y1)
            cc2 = np.where(e1, c1 + v1 + C_ev[idx, m2] + C_ver[idx, m2], c1 + v1)
            nc2 = 1.0 + e1.astype(np.float64)

            if tau_trust_last > 0.0:
                tr2 = e1 & (p1_v < tau_trust_last)
                by2_t2 = np.where(tr2, y2, by2)
                cc2_t2 = np.where(tr2, c1 + v1 + C_ev[idx, m2], cc2)
            else:
                by2_t2, cc2_t2 = by2, cc2

            for ts in skip_grid:
                ver = can_ever & (p1_s1 < ts)
                pt = (float(np.where(ver, cc2_t2, c1).mean()),
                      float(np.where(ver, by2_t2, y1).mean() * 100.0),
                      float(np.where(ver, nc2, 1.0).mean()))
                for t in range(2, T + 1):
                    pts[t].append(pt)

            if T >= 3 and e1.any():
                r2 = np.minimum(r1, R_cond[idx, m2, :]) if R_cond is not None else P_s1
                for gam in gamma3_grid:
                    u3 = (1.0 - bp2)[:, None] * r2 - (lam2 * gam) * CV_hat
                    u3[idx, m1] = -1e18
                    u3[idx, m2] = -1e18
                    m3 = u3.argmax(axis=1)
                    bu3 = u3[idx, m3]
                    p3_v, y3 = P_ver[idx, m3], Y_ev[idx, m3]
                    c3_ext, c3_ver = C_ev[idx, m3], C_ver[idx, m3]

                    for th2 in th2_grid:
                        e2 = e1 & (bp2 < th2) & (bu3 > 0.0)
                        bp3 = np.where(e2 & (p3_v > bp2), p3_v, bp2)
                        by3 = np.where(e2 & (p3_v > bp2), y3, by2)
                        cc3 = np.where(e2, cc2 + c3_ext + c3_ver, cc2)
                        nc3 = nc2 + e2.astype(np.float64)
                        if tau_trust_last > 0.0:
                            tr3 = e2 & (bp2 < tau_trust_last)
                            by3_eval = np.where(tr3, y3, by3)
                            cc3_eval = np.where(tr3, cc2 + c3_ext, cc3)
                        else:
                            by3_eval, cc3_eval = by3, cc3
                        for ts in skip_grid:
                            ver = can_ever & (p1_s1 < ts)
                            pt3 = (float(np.where(ver, cc3_eval, c1).mean()),
                                   float(np.where(ver, by3_eval, y1).mean() * 100.0),
                                   float(np.where(ver, nc3, 1.0).mean()))
                            pts[3].append(pt3)
                            if T >= 4:
                                pts[4].append(pt3)

                        if T >= 4 and e2.any() and th2 == 0.65:
                            r3 = np.minimum(r2, R_cond[idx, m3, :]) if R_cond is not None else P_s1
                            u4 = (1.0 - bp3)[:, None] * r3 - (lam2 * gam * 0.5) * CV_hat
                            u4[idx, m1] = -1e18
                            u4[idx, m2] = -1e18
                            u4[idx, m3] = -1e18
                            m4 = u4.argmax(axis=1)
                            e3 = e2 & (bp3 < 0.50) & (u4[idx, m4] > 0.0)
                            p4_v, y4 = P_ver[idx, m4], Y_ev[idx, m4]
                            by4 = np.where(e3 & (p4_v > bp3), y4, by3)
                            cc4 = np.where(e3, cc3 + C_ev[idx, m4] + C_ver[idx, m4], cc3)
                            nc4 = nc3 + e3.astype(np.float64)
                            for ts in skip_grid:
                                ver = can_ever & (p1_s1 < ts)
                                pts[4].append((float(np.where(ver, cc4, c1).mean()),
                                               float(np.where(ver, by4, y1).mean() * 100.0),
                                               float(np.where(ver, nc4, 1.0).mean())))
    return pts


# =============================================================================
# SECTION 4: STRICTLY LEAK-FREE PROSPECTIVE FROZEN-POLICY VALIDATION
# =============================================================================
def eval_frozen_policy(Y, C, C_ver, P_s1, C_hat, P_ver, V_hat, policy: tuple):
    """Evaluate a SINGLE frozen policy tuple on held-out fold `te` with 100% causal billing."""
    N, M = Y.shape
    idx = np.arange(N)
    kind = policy[0]
    if kind == "pre":
        lam1 = policy[1]
        m1 = (P_s1 - lam1 * C_hat).argmax(axis=1)
        return Y[idx, m1], C[idx, m1], np.ones(N), np.zeros(N), np.zeros(N), np.zeros(N)

    CV_hat = C_hat + V_hat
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
        bp2 = np.where(e1 & (p2_v > p1_v), p2_v, p1_v)
        by2 = np.where(e1 & (p2_v > p1_v), y2, y1)
        cc2 = np.where(e1, c1 + v1 + C[idx, m2] + C_ver[idx, m2], np.where(ver, c1 + v1, c1))

        if th2 <= 0.0:
            return by2, cc2, 1.0 + e1.astype(float), ver.astype(float), e1.astype(float), np.zeros(N)

        u3 = (1.0 - bp2)[:, None] * P_s1 - (lam2 * gam) * CV_hat
        u3[idx, m1] = -1e18
        u3[idx, m2] = -1e18
        m3 = u3.argmax(axis=1)
        e2 = e1 & (bp2 < th2) & (u3[idx, m3] > 0.0)
        p3_v, y3 = P_ver[idx, m3], Y[idx, m3]
        by3 = np.where(e2 & (p3_v > bp2), y3, by2)
        cc3 = np.where(e2, cc2 + C[idx, m3] + C_ver[idx, m3], cc2)
        calls = 1.0 + e1.astype(float) + e2.astype(float)
        return by3, cc3, calls, ver.astype(float), e1.astype(float), e2.astype(float)

    if kind == "progrel":
        _, g1, delta, lam_s, th1, r2, tau_skip = policy
        p_max = P_s1.max(axis=1, keepdims=True)
        called = np.zeros((N, M), dtype=bool)
        m1 = np.where(P_s1 >= (p_max - g1), -C_hat, -1e18 + P_s1).argmax(axis=1)
        called[idx, m1] = True
        last_p = P_s1[idx, m1].copy()

        bar2 = np.maximum(p_max[:, 0] - max(0.0, g1 - delta), last_p + min(delta, 0.03))
        m2 = np.where(called, -1e30, np.where((~called) & (P_s1 >= bar2[:, None]), -CV_hat, -1e18 + P_s1)).argmax(axis=1)
        called[idx, m2] = True
        last_p2 = P_s1[idx, m2].copy()

        bar3 = np.maximum(p_max[:, 0] - max(0.0, g1 - 2.0 * delta), last_p2 + min(delta, 0.03))
        m3 = np.where(called, -1e30, np.where((~called) & (P_s1 >= bar3[:, None]), -CV_hat, -1e18 + P_s1)).argmax(axis=1)

        th_eu2 = 1.0 - lam_s * (CV_hat[idx, m2] / np.maximum(P_s1[idx, m2], 1e-6))
        th_eu3 = 1.0 - lam_s * (CV_hat[idx, m3] / np.maximum(P_s1[idx, m3], 1e-6))
        ver = (th_eu2 > 0.0) & (P_s1[idx, m1] < tau_skip)

        p1_v, y1, c1, v1 = P_ver[idx, m1], Y[idx, m1], C[idx, m1], C_ver[idx, m1]
        e1 = ver & (p1_v < np.minimum(th1, th_eu2))
        p2_v, y2 = P_ver[idx, m2], Y[idx, m2]
        bp2 = np.where(e1 & (p2_v > p1_v), p2_v, p1_v)
        by2 = np.where(e1 & (p2_v > p1_v), y2, y1)
        cc2 = np.where(e1, c1 + v1 + C[idx, m2] + C_ver[idx, m2], np.where(ver, c1 + v1, c1))

        if r2 <= 0.0:
            return by2, cc2, 1.0 + e1.astype(float), ver.astype(float), e1.astype(float), np.zeros(N)
        e2 = e1 & (bp2 < np.minimum(th1 * r2, th_eu3))
        p3_v, y3 = P_ver[idx, m3], Y[idx, m3]
        by3 = np.where(e2 & (p3_v > bp2), y3, by2)
        cc3 = np.where(e2, cc2 + C[idx, m3] + C_ver[idx, m3], cc2)
        calls = 1.0 + e1.astype(float) + e2.astype(float)
        return by3, cc3, calls, ver.astype(float), e1.astype(float), e2.astype(float)
    raise ValueError(kind)


def select_prospective_policies(
    Y_tr, C_tr, C_ver_tr, P_s1_loo, C_hat_loo, P_ver_loo, V_hat_tr, family: str
) -> tuple[tuple, tuple]:
    """Strictly leak-free fold-internal policy selection on training fold LOO (`50%-BS` & `100%-BS`)."""
    N_tr, M = Y_tr.shape
    idx = np.arange(N_tr)
    m_accs = Y_tr.mean(0) * 100.0
    m_costs = C_tr.mean(0)
    c_bs_tr = float(m_costs[int(np.argmax(m_accs))])
    c_scale = max(float(np.median(m_costs)), 1e-9)
    CV_hat = C_hat_loo + V_hat_tr

    cand: list[tuple[tuple, float, float]] = []
    # Always include T=1 pre-routing points
    for l1 in np.concatenate([[0.0], np.geomspace(1e-3 / c_scale, 60.0 / c_scale, 60)]):
        m1 = (P_s1_loo - l1 * C_hat_loo).argmax(axis=1)
        cand.append((("pre", float(l1)), float(C_tr[idx, m1].mean()), float(Y_tr[idx, m1].mean() * 100.0)))

    if family in ("eu_t2", "dyn_t3"):
        lam1_grid = np.concatenate([[0.0], np.geomspace(5e-3 / c_scale, 25.0 / c_scale, 10)])
        lam2_grid = np.concatenate([[0.0], np.geomspace(1e-3 / c_scale, 60.0 / c_scale, 12)])
        s1_specs = [("util", float(l1)) for l1 in lam1_grid]
        if family == "dyn_t3":
            s1_specs += [("gap", g1) for g1 in (0.04, 0.10, 0.20)]
        p_max = P_s1_loo.max(axis=1, keepdims=True)
        for s1_mode, s1_val in s1_specs:
            if s1_mode == "util":
                m1 = (P_s1_loo - s1_val * C_hat_loo).argmax(axis=1)
            else:
                m1 = np.where(P_s1_loo >= (p_max - s1_val), -C_hat_loo, -1e18 + P_s1_loo).argmax(axis=1)
            p1_s1, p1_v = P_s1_loo[idx, m1], P_ver_loo[idx, m1]
            y1, c1, v1 = Y_tr[idx, m1], C_tr[idx, m1], C_ver_tr[idx, m1]
            for l2 in lam2_grid:
                u_wc1 = P_s1_loo - l2 * CV_hat
                u_wc1[idx, m1] = -1e18
                can_ever = u_wc1.max(axis=1) > 0.0
                if not can_ever.any():
                    continue
                u2 = (1.0 - p1_v)[:, None] * P_s1_loo - l2 * CV_hat
                u2[idx, m1] = -1e18
                m2 = u2.argmax(axis=1)
                e1 = can_ever & (u2[idx, m2] > 0.0)
                p2_v, y2 = P_ver_loo[idx, m2], Y_tr[idx, m2]
                bp2 = np.where(e1 & (p2_v > p1_v), p2_v, p1_v)
                by2 = np.where(e1 & (p2_v > p1_v), y2, y1)
                cc2 = np.where(e1, c1 + v1 + C_tr[idx, m2] + C_ver_tr[idx, m2], c1 + v1)
                for ts in (0.90, 0.97, 1.01):
                    ver = can_ever & (p1_s1 < ts)
                    cand.append((("dyn", s1_mode, s1_val, float(l2), 1.0, 0.0, ts),
                                 float(np.where(ver, cc2, c1).mean()),
                                 float(np.where(ver, by2, y1).mean() * 100.0)))
                if family == "dyn_t3" and e1.any():
                    for gam in (0.30, 0.65):
                        u3 = (1.0 - bp2)[:, None] * P_s1_loo - (l2 * gam) * CV_hat
                        u3[idx, m1] = -1e18
                        u3[idx, m2] = -1e18
                        m3 = u3.argmax(axis=1)
                        bu3 = u3[idx, m3]
                        p3_v, y3 = P_ver_loo[idx, m3], Y_tr[idx, m3]
                        c3_add = C_tr[idx, m3] + C_ver_tr[idx, m3]
                        for th2 in (0.50, 0.72):
                            e2 = e1 & (bp2 < th2) & (bu3 > 0.0)
                            by3 = np.where(e2 & (p3_v > bp2), y3, by2)
                            cc3 = np.where(e2, cc2 + c3_add, cc2)
                            for ts in (0.92, 1.01):
                                ver = can_ever & (p1_s1 < ts)
                                cand.append((("dyn", s1_mode, s1_val, float(l2), gam, th2, ts),
                                             float(np.where(ver, cc3, c1).mean()),
                                             float(np.where(ver, by3, y1).mean() * 100.0)))

    elif family == "progrel_t3":
        p_max = P_s1_loo.max(axis=1, keepdims=True)
        lam_s_grid = np.concatenate([[0.0], np.geomspace(3e-3 / c_scale, 25.0 / c_scale, 8)])
        for g1 in (0.02, 0.06, 0.12, 0.20, 0.32):
            m1 = np.where(P_s1_loo >= (p_max - g1), -C_hat_loo, -1e18 + P_s1_loo).argmax(axis=1)
            for delta in (0.04, 0.10):
                called = np.zeros((N_tr, M), dtype=bool)
                called[idx, m1] = True
                bar2 = np.maximum(p_max[:, 0] - max(0.0, g1 - delta), P_s1_loo[idx, m1] + min(delta, 0.03))
                m2 = np.where(called, -1e30, np.where((~called) & (P_s1_loo >= bar2[:, None]), -CV_hat, -1e18 + P_s1_loo)).argmax(axis=1)
                called[idx, m2] = True
                bar3 = np.maximum(p_max[:, 0] - max(0.0, g1 - 2.0 * delta), P_s1_loo[idx, m2] + min(delta, 0.03))
                m3 = np.where(called, -1e30, np.where((~called) & (P_s1_loo >= bar3[:, None]), -CV_hat, -1e18 + P_s1_loo)).argmax(axis=1)

                p1_s1, p1_v = P_s1_loo[idx, m1], P_ver_loo[idx, m1]
                y1, c1, v1 = Y_tr[idx, m1], C_tr[idx, m1], C_ver_tr[idx, m1]
                p2_v, y2, c2_add = P_ver_loo[idx, m2], Y_tr[idx, m2], C_tr[idx, m2] + C_ver_tr[idx, m2]
                p3_v, y3, c3_add = P_ver_loo[idx, m3], Y_tr[idx, m3], C_tr[idx, m3] + C_ver_tr[idx, m3]
                cg2 = CV_hat[idx, m2] / np.maximum(P_s1_loo[idx, m2], 1e-6)
                cg3 = CV_hat[idx, m3] / np.maximum(P_s1_loo[idx, m3], 1e-6)
                for lam_s in lam_s_grid:
                    th_eu2 = 1.0 - lam_s * cg2
                    can_ever = th_eu2 > 0.0
                    if not can_ever.any():
                        continue
                    th_eu3 = 1.0 - lam_s * cg3
                    for th1 in (0.65, 0.82, 1.01):
                        e1 = can_ever & (p1_v < np.minimum(th1, th_eu2))
                        bp2 = np.where(e1 & (p2_v > p1_v), p2_v, p1_v)
                        by2 = np.where(e1 & (p2_v > p1_v), y2, y1)
                        cc2 = np.where(e1, c1 + v1 + c2_add, c1 + v1)
                        for ts in (0.92, 1.01):
                            ver = can_ever & (p1_s1 < ts)
                            cand.append((("progrel", g1, delta, float(lam_s), th1, 0.0, ts),
                                         float(np.where(ver, cc2, c1).mean()),
                                         float(np.where(ver, by2, y1).mean() * 100.0)))
                        for r2 in (0.70, 1.00):
                            e2 = e1 & (bp2 < np.minimum(th1 * r2, th_eu3))
                            by3 = np.where(e2 & (p3_v > bp2), y3, by2)
                            cc3 = np.where(e2, cc2 + c3_add, cc2)
                            for ts in (0.92, 1.01):
                                ver = can_ever & (p1_s1 < ts)
                                cand.append((("progrel", g1, delta, float(lam_s), th1, r2, ts),
                                             float(np.where(ver, cc3, c1).mean()),
                                             float(np.where(ver, by3, y1).mean() * 100.0)))

    def pick(frac: float) -> tuple:
        feas = [x for x in cand if x[1] <= frac * c_bs_tr]
        if feas:
            return max(feas, key=lambda x: (x[2], -x[1]))[0]
        return min(cand, key=lambda x: x[1])[0]

    return pick(0.50), pick(1.00)


# =============================================================================
# FOLD WORKER (LOW-RAM MMAP STREAMING ACROSS ALL 42 FOLDS)
# =============================================================================
def run_one_fold(job: tuple[str, str, int, np.ndarray, np.ndarray]) -> tuple[str, str, int, dict]:
    tag, sp_name, fi, tr, te = job
    bdir = CACHE_DIR / tag
    meta = json.loads((bdir / "meta.json").read_text())
    Y = np.asarray(np.load(bdir / "Y.npy", mmap_mode="r"), dtype=np.float64)
    C = np.asarray(np.load(bdir / "C.npy", mmap_mode="r"), dtype=np.float64)
    ans_tok = np.asarray(np.load(bdir / "qwen3_30b_a3b_ans_tok.npy", mmap_mode="r"), dtype=np.float64)
    Y_tr, C_tr = Y[tr], C[tr]
    Y_te, C_te = Y[te], C[te]
    M = Y.shape[1]

    C_sc1 = compute_scout_cost(tag, ans_tok, ("qwen3_30b_a3b",))
    C_emb = compute_emb4b_cost(tag, ans_tok)
    N_tr = len(tr)
    # Deterministic LOO calibration subset (full tr when <=2000; 2000 queries vs full tr bank when >2000)
    loo_ix = np.arange(N_tr, dtype=np.int64) if N_tr <= 2000 else np.linspace(0, N_tr - 1, 2000, dtype=np.int64)
    Y_loo, C_loo = Y_tr[loo_ix], C_tr[loo_ix]
    V1_tr = np.broadcast_to(C_sc1[tr].mean(axis=0, keepdims=True), (len(loo_ix), M))
    V1_te = np.broadcast_to(C_sc1[tr].mean(axis=0, keepdims=True), (len(te), M))
    Ve_tr = np.broadcast_to(C_emb[tr].mean(axis=0, keepdims=True), (len(loo_ix), M))
    Ve_te = np.broadcast_to(C_emb[tr].mean(axis=0, keepdims=True), (len(te), M))

    # --- Step 1 (MoE raw & 0-label std + LOO) ---
    q3_r0_m = np.load(bdir / "q3_r0.npy", mmap_mode="r")
    q3_r4_m = np.load(bdir / "q3_r4.npy", mmap_mode="r")
    q_tr = np.hstack([extract_query_band_50_100(q3_r0_m[tr]), extract_query_band_50_100(q3_r4_m[tr])])
    q_te = np.hstack([extract_query_band_50_100(q3_r0_m[te]), extract_query_band_50_100(q3_r4_m[te])])

    Qs_tr, Qs_te = prep_query(q_tr, q_te, std_scale=False)
    P_s1_raw, C_s1_raw, _ = nw_step1_and_rescue(Qs_tr, Qs_te, Y_tr, C_tr, tau_q=0.08, compute_rescue=False)

    Qst_tr, Qst_te = prep_query(q_tr, q_te, std_scale=True)
    P_s1_std, C_s1_std, R_moe = nw_step1_and_rescue(Qst_tr, Qst_te, Y_tr, C_tr, tau_q=0.08, compute_rescue=True)
    P_s1_std_loo, C_s1_std_loo, _ = nw_step1_and_rescue(Qst_tr, Qst_tr[loo_ix], Y_tr, C_tr, tau_q=0.08, loo_idx=loo_ix, compute_rescue=False)
    del q_tr, q_te, Qst_tr, Qst_te

    preds: dict[str, np.ndarray] = {}
    prosp_fold: dict[str, dict] = {}

    def run_prosp_family(key: str, ps1_l, cs1_l, pv_l, ps1_t, cs1_t, pv_t, cver_tr, cver_te, vtr, vte, fam: str):
        p50, p100 = select_prospective_policies(Y_loo, C_loo, cver_tr[loo_ix], ps1_l, cs1_l, pv_l, vtr, fam)
        prosp_fold[key] = {}
        for bname, pol in (("50bs", p50), ("100bs", p100)):
            yt, ct, clt, vt, e2t, e3t = eval_frozen_policy(Y_te, C_te, cver_te, ps1_t, cs1_t, pv_t, vte, pol)
            prosp_fold[key][bname] = {
                "y": yt.astype(np.float32), "c": ct.astype(np.float32), "calls": clt.astype(np.float32),
                "ver": vt.astype(np.float32), "e2": e2t.astype(np.float32), "e3": e3t.astype(np.float32),
            }

    # --- Emb-4B (Step 1 + Step 2 + Min1K + Prospective LOO!) ---
    emb_m = np.load(bdir / "emb4b.npy", mmap_mode="r")
    er_m = np.load(bdir / "emb4b_resp64.npy", mmap_mode="r")
    qe_u_tr = l2_norm(np.asarray(emb_m[tr], dtype=np.float32))
    qe_u_te = l2_norm(np.asarray(emb_m[te], dtype=np.float32))
    Qe_tr, Qe_te = prep_query(qe_u_tr, qe_u_te, std_scale=False)
    P_emb_s1, C_emb_s1, R_emb = nw_step1_and_rescue(Qe_tr, Qe_te, Y_tr, C_tr, tau_q=0.08, compute_rescue=True)
    P_emb_loo, C_emb_loo, _ = nw_step1_and_rescue(Qe_tr, Qe_tr[loo_ix], Y_tr, C_tr, tau_q=0.08, loo_idx=loo_ix, compute_rescue=False)

    ed_tr = (np.asarray(er_m[tr], dtype=np.float32) - qe_u_tr[:, None, :]).astype(np.float32)
    ed_te = (np.asarray(er_m[te], dtype=np.float32) - qe_u_te[:, None, :]).astype(np.float32)
    Zed_tr, Zed_te = prep_resp(ed_tr, ed_te)
    del ed_tr, ed_te, qe_u_tr, qe_u_te
    preds["TF_Emb4B_K32"] = tf_resp_comb(Zed_tr, Zed_te, Y_tr, ks=(32,), taus=(0.08,))["K32_t08"]
    P_emb_v_loo = tf_resp_comb(Zed_tr, Zed_tr[loo_ix], Y_tr, ks=(32,), taus=(0.08,), loo_idx=loo_ix)["K32_t08"]
    preds["Min1K_Emb4B"] = min1k_fold(Qe_tr, Qe_te, [Zed_tr], [Zed_te], Y_tr)
    del Zed_tr, Zed_te, Qe_tr, Qe_te
    gc.collect()

    run_prosp_family("TF_Emb4B_QOnly", P_emb_loo, C_emb_loo, None, P_emb_s1, C_emb_s1, None, C_emb[tr], C_emb[te], Ve_tr, Ve_te, "pre")
    run_prosp_family("TF_Emb4B_EU_T2", P_emb_loo, C_emb_loo, P_emb_v_loo, P_emb_s1, C_emb_s1, preds["TF_Emb4B_K32"], C_emb[tr], C_emb[te], Ve_tr, Ve_te, "eu_t2")
    run_prosp_family("TF_Emb4B_DynProg_T3", P_emb_loo, C_emb_loo, P_emb_v_loo, P_emb_s1, C_emb_s1, preds["TF_Emb4B_K32"], C_emb[tr], C_emb[te], Ve_tr, Ve_te, "dyn_t3")
    del P_emb_loo, C_emb_loo, P_emb_v_loo

    # Prospective MoE QOnly_Std
    run_prosp_family("TF_MoE_QOnly_Std", P_s1_std_loo, C_s1_std_loo, None, P_s1_std, C_s1_std, None, C_sc1[tr], C_sc1[te], V1_tr, V1_te, "pre")

    # --- Direction 1a: Qwen3-30B-A3B body[70:84] Small-K + Adaptive-BW + Task-Local Prototypes ---
    z_tr_raw = load_body_idx(bdir, meta, "qwen3_30b_a3b", tr, with_e16=False)
    z_te_raw = load_body_idx(bdir, meta, "qwen3_30b_a3b", te, with_e16=False)
    Zb_tr, Zb_te = prep_resp(z_tr_raw, z_te_raw, std_scale=False)
    del z_tr_raw, z_te_raw
    sk_b = tf_resp_comb(Zb_tr, Zb_te, Y_tr, ks=(3, 5, 8, 12, 16, 24, 32), taus=(0.08,), include_adaptive=True)
    pr_b = tf_proto_verification(Qs_tr, Qs_te, Zb_tr, Zb_te, Y_tr, P_s1_raw)
    for k in (3, 5, 8, 12, 16, 24, 32):
        preds[f"D1_Q3_Body_K{k}"] = sk_b[f"K{k}_t08"]
    preds["D1_Q3_Body_Same_K12"] = sk_b["Same_K12_t08"]
    preds["D1_Q3_Body_AdaptStd_K12"] = sk_b["AdaptStd_K12"]
    preds["D1_Q3_Body_AdaptZM_K12"] = sk_b["AdaptZM_K12"]
    for pk, pv in pr_b.items():
        preds[f"D1_Q3_{pk}"] = pv
    preds["D1_Q3_Hyb_Proto+K12"] = 0.5 * pr_b["Proto_SoftComb_Bayes"] + 0.5 * sk_b["K12_t08"]
    del Zb_tr, Zb_te, sk_b, pr_b
    gc.collect()

    # --- Direction 1b: Qwen3-30B-A3B Body+End16 (raw + 0-label std + Min1K + Prospective LOO) ---
    z_tr_raw = load_body_idx(bdir, meta, "qwen3_30b_a3b", tr, with_e16=True)
    z_te_raw = load_body_idx(bdir, meta, "qwen3_30b_a3b", te, with_e16=True)
    Zq3_tr, Zq3_te = prep_resp(z_tr_raw, z_te_raw, std_scale=False)
    r_be = tf_resp_comb(Zq3_tr, Zq3_te, Y_tr, ks=(12, 16, 32), taus=(0.06, 0.08))
    preds["TF_Q3_BE_K12_t06"] = r_be["K12_t06"]
    preds["TF_Q3_BE_K16_t06"] = r_be["K16_t06"]
    preds["TF_Q3_BE_K32_t08"] = r_be["K32_t08"]
    preds["Min1K_Q3_BE"] = min1k_fold(Qs_tr, Qs_te, [Zq3_tr], [Zq3_te], Y_tr)
    del Zq3_tr, Zq3_te

    Zq3s_tr, Zq3s_te = prep_resp(z_tr_raw, z_te_raw, std_scale=True)
    del z_tr_raw, z_te_raw
    preds["TF_Q3_BE_Std_K32"] = tf_resp_comb(Zq3s_tr, Zq3s_te, Y_tr, ks=(32,), taus=(0.08,))["K32_t08"]
    P_q3s_loo = tf_resp_comb(Zq3s_tr, Zq3s_tr[loo_ix], Y_tr, ks=(32,), taus=(0.08,), loo_idx=loo_ix)["K32_t08"]
    del Zq3s_tr, Zq3s_te
    gc.collect()

    run_prosp_family("TF_Q3_BE_Std_EU_T2", P_s1_std_loo, C_s1_std_loo, P_q3s_loo, P_s1_std, C_s1_std, preds["TF_Q3_BE_Std_K32"], C_sc1[tr], C_sc1[te], V1_tr, V1_te, "eu_t2")
    run_prosp_family("TF_Q3_BE_Std_ProgRel_T3", P_s1_std_loo, C_s1_std_loo, P_q3s_loo, P_s1_std, C_s1_std, preds["TF_Q3_BE_Std_K32"], C_sc1[tr], C_sc1[te], V1_tr, V1_te, "progrel_t3")
    run_prosp_family("TF_Q3_BE_Std_DynProg_T3", P_s1_std_loo, C_s1_std_loo, P_q3s_loo, P_s1_std, C_s1_std, preds["TF_Q3_BE_Std_K32"], C_sc1[tr], C_sc1[te], V1_tr, V1_te, "dyn_t3")
    del P_q3s_loo

    # Q3 Compact Trajectory (raw & 0-label std)
    zt_tr_r = load_compact_traj_idx(bdir, meta, "qwen3_30b_a3b", tr)
    zt_te_r = load_compact_traj_idx(bdir, meta, "qwen3_30b_a3b", te)
    Zt3_tr, Zt3_te = prep_resp(zt_tr_r, zt_te_r, std_scale=False)
    preds["TF_Q3_Traj_K32"] = tf_resp_comb(Zt3_tr, Zt3_te, Y_tr, ks=(32,), taus=(0.08,))["K32_t08"]
    del Zt3_tr, Zt3_te
    Zt3s_tr, Zt3s_te = prep_resp(zt_tr_r, zt_te_r, std_scale=True)
    del zt_tr_r, zt_te_r
    preds["TF_Q3_Traj_Std_K32"] = tf_resp_comb(Zt3s_tr, Zt3s_te, Y_tr, ks=(32,), taus=(0.08,))["K32_t08"]
    del Zt3s_tr, Zt3s_te
    gc.collect()

    # --- Direction 1c: Qwen3-30B-Thinking (same 3B active cost!) ---
    ztk_tr, ztk_te = prep_resp(load_body_idx(bdir, meta, "qwen3_30b_a3b_thinking", tr, with_e16=True),
                               load_body_idx(bdir, meta, "qwen3_30b_a3b_thinking", te, with_e16=True))
    preds["TF_Q3Think_BE_K32"] = tf_resp_comb(ztk_tr, ztk_te, Y_tr, ks=(32,), taus=(0.08,))["K32_t08"]
    del ztk_tr, ztk_te
    gc.collect()

    # --- Direction 1d: Qwen3.6-35B-A3B (same 3B active cost!) BodyE16, Traj, Traj_Std, Min1K, Prospective LOO ---
    z36_tr_r = load_body_idx(bdir, meta, "qwen36_35b_a3b", tr, with_e16=True)
    z36_te_r = load_body_idx(bdir, meta, "qwen36_35b_a3b", te, with_e16=True)
    Zq36_tr, Zq36_te = prep_resp(z36_tr_r, z36_te_r, std_scale=False)
    del z36_tr_r, z36_te_r
    preds["TF_Q36_BE_K32"] = tf_resp_comb(Zq36_tr, Zq36_te, Y_tr, ks=(32,), taus=(0.08,))["K32_t08"]
    preds["Min1K_Q36_BE"] = min1k_fold(Qs_tr, Qs_te, [Zq36_tr], [Zq36_te], Y_tr)
    del Zq36_tr, Zq36_te

    zt36_tr_r = load_compact_traj_idx(bdir, meta, "qwen36_35b_a3b", tr)
    zt36_te_r = load_compact_traj_idx(bdir, meta, "qwen36_35b_a3b", te)
    Zt36_tr, Zt36_te = prep_resp(zt36_tr_r, zt36_te_r, std_scale=False)
    preds["TF_Q36_Traj_K32"] = tf_resp_comb(Zt36_tr, Zt36_te, Y_tr, ks=(32,), taus=(0.08,))["K32_t08"]
    P_q36t_loo = tf_resp_comb(Zt36_tr, Zt36_tr[loo_ix], Y_tr, ks=(32,), taus=(0.08,), loo_idx=loo_ix)["K32_t08"]
    preds["Min1K_Q36_Traj"] = min1k_fold(Qs_tr, Qs_te, [Zt36_tr], [Zt36_te], Y_tr)
    del Zt36_tr, Zt36_te

    Zt36s_tr, Zt36s_te = prep_resp(zt36_tr_r, zt36_te_r, std_scale=True)
    del zt36_tr_r, zt36_te_r
    preds["TF_Q36_Traj_Std_K32"] = tf_resp_comb(Zt36s_tr, Zt36s_te, Y_tr, ks=(32,), taus=(0.08,))["K32_t08"]
    P_q36ts_loo = tf_resp_comb(Zt36s_tr, Zt36s_tr[loo_ix], Y_tr, ks=(32,), taus=(0.08,), loo_idx=loo_ix)["K32_t08"]
    del Zt36s_tr, Zt36s_te
    gc.collect()

    run_prosp_family("TF_Q36_Traj_EU_T2", P_s1_std_loo, C_s1_std_loo, P_q36t_loo, P_s1_std, C_s1_std, preds["TF_Q36_Traj_K32"], C_sc1[tr], C_sc1[te], V1_tr, V1_te, "eu_t2")
    run_prosp_family("TF_Q36_Traj_ProgRel_T3", P_s1_std_loo, C_s1_std_loo, P_q36t_loo, P_s1_std, C_s1_std, preds["TF_Q36_Traj_K32"], C_sc1[tr], C_sc1[te], V1_tr, V1_te, "progrel_t3")
    run_prosp_family("TF_Q36_Traj_DynProg_T3", P_s1_std_loo, C_s1_std_loo, P_q36t_loo, P_s1_std, C_s1_std, preds["TF_Q36_Traj_K32"], C_sc1[tr], C_sc1[te], V1_tr, V1_te, "dyn_t3")
    run_prosp_family("TF_Q36_TrajStd_DynProg_T3", P_s1_std_loo, C_s1_std_loo, P_q36ts_loo, P_s1_std, C_s1_std, preds["TF_Q36_Traj_Std_K32"], C_sc1[tr], C_sc1[te], V1_tr, V1_te, "dyn_t3")
    del P_q36t_loo, P_q36ts_loo, P_s1_std_loo, C_s1_std_loo

    # --- Direction 1e: Gemma-4-26B-A4B (4B active) & Multi-MoE ---
    zg4_tr, zg4_te = prep_resp(load_body_idx(bdir, meta, "gemma4_26b_a4b", tr, with_e16=True),
                               load_body_idx(bdir, meta, "gemma4_26b_a4b", te, with_e16=True))
    preds["TF_G4_BE_K32"] = tf_resp_comb(zg4_tr, zg4_te, Y_tr, ks=(32,), taus=(0.08,))["K32_t08"]
    del zg4_tr, zg4_te, Qs_tr, Qs_te
    gc.collect()

    # Clean Training-Free Multi-MoE (honestly billed 2x3B!)
    preds["TF_MS_Traj_Q3+Q36"] = 0.5 * preds["TF_Q3_Traj_K32"] + 0.5 * preds["TF_Q36_Traj_K32"]
    preds["TF_MS_TrajStd_Q3+Q36"] = 0.5 * preds["TF_Q3_Traj_Std_K32"] + 0.5 * preds["TF_Q36_Traj_Std_K32"]

    return tag, sp_name, fi, {
        "P_s1_raw": P_s1_raw.astype(np.float32), "C_s1_raw": C_s1_raw.astype(np.float32),
        "P_s1_std": P_s1_std.astype(np.float32), "C_s1_std": C_s1_std.astype(np.float32),
        "R_moe": R_moe.astype(np.float32),
        "P_emb_s1": P_emb_s1.astype(np.float32), "C_emb_s1": C_emb_s1.astype(np.float32),
        "R_emb": R_emb.astype(np.float32),
        "preds": {k: v.astype(np.float32) for k, v in preds.items()},
        "prosp": prosp_fold,
    }


def main():
    parser = argparse.ArgumentParser(description="Route 2: Training-Free Verification & Progressive Multi-Hop Cascade")
    parser.add_argument("--workers", type=int, default=4, help="Parallel worker processes (default: 4)")
    args = parser.parse_args()

    t0 = time.time()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    metas = {t: json.loads((CACHE_DIR / t / "meta.json").read_text()) for t in BENCHMARKS}
    jobs = []
    # LPT ordering: xrb -> sprout_hard -> rb2k_full6 -> openspec
    for t in ["xrb", "sprout_hard", "rb2k_full6", "openspec"]:
        for sp_name, folds in metas[t]["splits"].items():
            for fi, (tr, te) in enumerate(folds):
                jobs.append((t, sp_name, fi, np.asarray(tr, dtype=np.int64), np.asarray(te, dtype=np.int64)))

    print(f"[Route2] Dispatching {len(jobs)} folds across {args.workers} workers (single-threaded BLAS, low-RAM streaming)...", flush=True)
    fold_out: dict[tuple[str, str, int], dict] = {}
    ctx = mp.get_context("spawn")
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx, initializer=worker_init) as ex:
        futs = [ex.submit(run_one_fold, j) for j in jobs]
        for fut in as_completed(futs):
            t, sp, fi, res = fut.result()
            fold_out[(t, sp, fi)] = res
            done += 1
            if done % 6 == 0 or done == len(jobs):
                print(f"  Completed {done}/{len(jobs)} folds ({time.time() - t0:.1f}s)", flush=True)

    # =========================================================================
    # ASSEMBLE ALL 7 SPLITS & EVALUATE SECTIONS 1, 2, 3, 4
    # =========================================================================
    t_eval = time.time()
    has_v2_cache = all((V2_PRED_CACHE / f"v2_{t}_{sp}.npz").exists() for t, sp in SPLITS_ORDER)
    print(f"[Route2] Evaluating Pareto frontiers & prospective summaries (v2_cache={has_v2_cache})...", flush=True)

    payload = {
        "config": {
            "tau_q_step1": 0.08,
            "tau_r_step2_default": 0.08,
            "workers": args.workers,
            "has_v2_baselines": has_v2_cache,
            "splits": [f"{t}_{sp}" for t, sp in SPLITS_ORDER],
        },
        "splits": {},
        "section1_direction1_macro": {},
        "section2_multihop_progtier_macro": {},
        "section3_apples_to_apples_spectrum": {},
        "section4_prospective_macro": {},
    }

    # Methods to run FULL Multi-Hop & Progressive Tiering comparison on (Sections 2 & 3)
    spectrum_specs = [
        ("TF_Emb4B_K32",          "emb", "TF_Emb4B_K32",          "embv", False),
        ("Min1K_Emb4B",           "emb", "Min1K_Emb4B",           "embv", False),
        ("TF_Q3_Body_K32",        "raw", "D1_Q3_Body_K32",        "1s",   False),
        ("TF_Q3_BE_K16_t06",      "std", "TF_Q3_BE_K16_t06",      "1s",   False),
        ("TF_Q3_BE_Std_K32",      "std", "TF_Q3_BE_Std_K32",      "1s",   False),
        ("TF_Q36_Traj_K32",       "std", "TF_Q36_Traj_K32",       "1s",   False),
        ("TF_Q36_Traj_Std_K32",   "std", "TF_Q36_Traj_Std_K32",   "1s",   False),
        ("TF_MS_Traj_Q3+Q36",     "std", "TF_MS_Traj_Q3+Q36",     "2q",   False),
        ("TF_MS_TrajStd_Q3+Q36",  "std", "TF_MS_TrajStd_Q3+Q36",  "2q",   False),
        ("Min1K_Q36_BE",          "std", "Min1K_Q36_BE",          "1s",   False),
        ("Min1K_Q36_Traj",        "std", "Min1K_Q36_Traj",        "1s",   False),
    ]
    if has_v2_cache:
        spectrum_specs += [
            ("v2_Emb4B_Trained",     "v2_emb", "P_v2_emb_ver", "embv", True),
            ("v2_SkillMap_1Scout",   "v2_moe", "P_v2_1s",      "1s",   True),
            ("v2_SkillMap_Multi",    "v2_moe", "P_v2_ms",      "qg",   True),
        ]

    for tag, sp in SPLITS_ORDER:
        bdir = CACHE_DIR / tag
        Y = np.asarray(np.load(bdir / "Y.npy", mmap_mode="r"), dtype=np.float64)
        C = np.asarray(np.load(bdir / "C.npy", mmap_mode="r"), dtype=np.float64)
        ans_tok = np.asarray(np.load(bdir / "qwen3_30b_a3b_ans_tok.npy", mmap_mode="r"), dtype=np.float64)
        C_ver_map = {
            "1s":   compute_scout_cost(tag, ans_tok, ("qwen3_30b_a3b",)),
            "g4":   compute_scout_cost(tag, ans_tok, ("gemma4_26b_a4b",)),
            "2q":   compute_scout_cost(tag, ans_tok, ("qwen3_30b_a3b", "qwen36_35b_a3b")),
            "qg":   compute_scout_cost(tag, ans_tok, ("qwen36_35b_a3b", "gemma4_26b_a4b")),
            "embv": compute_emb4b_cost(tag, ans_tok),
        }

        folds = [(np.asarray(tr, dtype=np.int64), np.asarray(te, dtype=np.int64)) for tr, te in metas[tag]["splits"][sp]]
        te_all = np.concatenate([te for _, te in folds])
        Y_ev, C_ev = Y[te_all], C[te_all]
        n_ev, M = Y_ev.shape

        def cat_f(k: str) -> np.ndarray:
            return np.concatenate([fold_out[(tag, sp, fi)][k] for fi in range(len(folds))]).astype(np.float64)

        P_s1_raw, C_s1_raw = cat_f("P_s1_raw"), cat_f("C_s1_raw")
        P_s1_std, C_s1_std, R_moe = cat_f("P_s1_std"), cat_f("C_s1_std"), cat_f("R_moe")
        P_emb_s1, C_emb_s1, R_emb = cat_f("P_emb_s1"), cat_f("C_emb_s1"), cat_f("R_emb")

        Vhat_map = {}
        for ck, cmat in C_ver_map.items():
            ch = np.zeros((n_ev, M), dtype=np.float64)
            pos = 0
            for tr, te in folds:
                ch[pos:pos + len(te)] = cmat[tr].mean(axis=0, keepdims=True)
                pos += len(te)
            Vhat_map[ck] = ch

        pred_keys = list(fold_out[(tag, sp, 0)]["preds"].keys())
        P_dict = {
            mk: np.concatenate([fold_out[(tag, sp, fi)]["preds"][mk] for fi in range(len(folds))]).astype(np.float64)
            for mk in pred_keys
        }
        v2_z = np.load(V2_PRED_CACHE / f"v2_{tag}_{sp}.npz") if has_v2_cache else None

        m_accs, m_costs = Y_ev.mean(0) * 100.0, C_ev.mean(0)
        bs_idx, ch_idx = int(np.argmax(m_accs)), int(np.argmin(m_costs))
        bs_acc, c_bs, c_lo = float(m_accs[bs_idx]), float(m_costs[bs_idx]), float(m_costs[ch_idx])
        yb = (Y_ev >= 0.5).astype(int)

        def vauc(Pm: np.ndarray) -> float:
            return round(float(np.mean([roc_auc_score(yb[:, m], Pm[:, m]) * 100.0 for m in range(M) if len(np.unique(yb[:, m])) == 2])), 2)

        sp_key = f"{tag}_{sp}"
        sp_entry = {
            "benchmark": tag, "split": sp,
            "best_single_acc": round(bs_acc, 2),
            "oracle_acc": round(float(Y_ev.max(axis=1).mean() * 100.0), 2),
            "direction1": {},
            "spectrum": {},
            "prospective": {},
        }

        # --- Section 1: Direction 1 (Step 1 + All Step-2 Verifiers under standard 2-step EU_Ind_T2) ---
        for nm, ps, cs in [
            ("Step1_TF_Emb4B_QOnly", P_emb_s1, C_emb_s1),
            ("Step1_TF_MoE_S0S4",    P_s1_raw, C_s1_raw),
            ("Step1_TF_MoE_S0S4_Std", P_s1_std, C_s1_std),
        ]:
            r = evaluate_pareto_frontier(sweep_pre_route(Y_ev, C_ev, ps, cs), c_lo, c_bs, bs_acc)
            r["ver_auroc"] = vauc(ps)
            sp_entry["direction1"][nm] = r

        for mk in pred_keys:
            if "Emb4B" in mk:
                ps1, cs1, ck = P_emb_s1, C_emb_s1, "embv"
            elif mk.startswith("D1_"):
                ps1, cs1, ck = P_s1_raw, C_s1_raw, "1s"
            elif mk.startswith("TF_G4"):
                ps1, cs1, ck = P_s1_std, C_s1_std, "g4"
            elif "Q3+Q36" in mk:
                ps1, cs1, ck = P_s1_std, C_s1_std, "2q"
            else:
                ps1, cs1, ck = P_s1_std, C_s1_std, "1s"
            pts_t2 = sweep_dyn_progeu(Y_ev, C_ev, C_ver_map[ck][te_all], ps1, cs1, P_dict[mk], Vhat_map[ck], None, "util", 2)[2]
            r = evaluate_pareto_frontier(pts_t2, c_lo, c_bs, bs_acc)
            r["ver_auroc"] = vauc(P_dict[mk])
            sp_entry["direction1"][mk] = r

        # --- Section 2 & 3: Multi-Hop (T=2, 3, 4) & Progressive Tiering Spectrum ---
        for label, s1_kind, ver_key, ck, is_v2 in spectrum_specs:
            if s1_kind == "emb":
                ps1, cs1, r_cond = P_emb_s1, C_emb_s1, R_emb
            elif s1_kind == "raw":
                ps1, cs1, r_cond = P_s1_raw, C_s1_raw, R_moe
            elif s1_kind == "std":
                ps1, cs1, r_cond = P_s1_std, C_s1_std, R_moe
            elif s1_kind == "v2_emb":
                ps1, cs1, r_cond = v2_z["P_v2_emb"], v2_z["C_v2_emb"], None
            else:
                ps1, cs1, r_cond = v2_z["P_v2_s1"], v2_z["C_v2_s1"], None
            pver = v2_z[ver_key] if is_v2 else P_dict[ver_key]
            cver, vhat = C_ver_map[ck][te_all], Vhat_map[ck]

            du = sweep_dyn_progeu(Y_ev, C_ev, cver, ps1, cs1, pver, vhat, None, "util", 4, 0.0)
            db = sweep_dyn_progeu(Y_ev, C_ev, cver, ps1, cs1, pver, vhat, None, "both", 4, 0.0)
            pa = sweep_progtier_eu(Y_ev, C_ev, cver, ps1, cs1, pver, vhat, "abs", 3)
            pr = sweep_progtier_eu(Y_ev, C_ev, cver, ps1, cs1, pver, vhat, "rel", 3)
            pc = sweep_progconf(Y_ev, C_ev, cver, ps1, cs1, pver, vhat, 3)

            pols = {
                "EU_Ind_T2":       du[2],
                "DynProg_Util_T3": du[3],
                "DynProg_Util_T4": du[4],
                "DynProg_Both_T2": db[2],
                "DynProg_Both_T3": db[3],
                "DynProg_Both_T4": db[4],
                "ProgConf_T2":     pc[2],
                "ProgConf_T3":     pc[3],
                "ProgAbsEU_T2":    pa[2],
                "ProgAbsEU_T3":    pa[3],
                "ProgRelEU_T2":    pr[2],
                "ProgRelEU_T3":    pr[3],
            }
            if r_cond is not None:
                dc = sweep_dyn_progeu(Y_ev, C_ev, cver, ps1, cs1, pver, vhat, r_cond, "both", 3, 0.0)
                pols["DynProg_Cond_T3"] = dc[3]
            if label in ("TF_Q36_Traj_K32", "TF_Q36_Traj_Std_K32", "TF_Q3_BE_Std_K32", "TF_Emb4B_K32"):
                dt = sweep_dyn_progeu(Y_ev, C_ev, cver, ps1, cs1, pver, vhat, None, "util", 3, 0.35)
                pols["DynProg_Util_T3_Trust"] = dt[3]

            sp_entry["spectrum"][label] = {
                "ver_auroc": vauc(pver),
                "policies": {pn: evaluate_pareto_frontier(pts, c_lo, c_bs, bs_acc) for pn, pts in pols.items()},
            }

        # --- Section 4: Prospective Frozen-Policy Held-Out Aggregation ---
        prosp_keys = list(fold_out[(tag, sp, 0)]["prosp"].keys())
        for pk in prosp_keys:
            sp_entry["prospective"][pk] = {}
            for bname in ("50bs", "100bs"):
                ya = np.concatenate([fold_out[(tag, sp, fi)]["prosp"][pk][bname]["y"] for fi in range(len(folds))])
                ca = np.concatenate([fold_out[(tag, sp, fi)]["prosp"][pk][bname]["c"] for fi in range(len(folds))])
                cla = np.concatenate([fold_out[(tag, sp, fi)]["prosp"][pk][bname]["calls"] for fi in range(len(folds))])
                va = np.concatenate([fold_out[(tag, sp, fi)]["prosp"][pk][bname]["ver"] for fi in range(len(folds))])
                e2a = np.concatenate([fold_out[(tag, sp, fi)]["prosp"][pk][bname]["e2"] for fi in range(len(folds))])
                e3a = np.concatenate([fold_out[(tag, sp, fi)]["prosp"][pk][bname]["e3"] for fi in range(len(folds))])
                sp_entry["prospective"][pk][bname] = {
                    "score": round(float(ya.mean() * 100.0), 2),
                    "cost_pct_bs": round(float(ca.mean() / c_bs * 100.0), 1),
                    "avg_calls": round(float(cla.mean()), 2),
                    "ver_rate": round(float(va.mean() * 100.0), 1),
                    "esc2_rate": round(float(e2a.mean() * 100.0), 1),
                    "esc3_rate": round(float(e3a.mean() * 100.0), 1),
                }

        payload["splits"][sp_key] = sp_entry

    # =========================================================================
    # COMPUTE 7-SPLIT MACRO SUMMARIES & PRINT REPORT TABLES
    # =========================================================================
    sp_objs = [payload["splits"][f"{t}_{sp}"] for t, sp in SPLITS_ORDER]
    bs_mean = float(np.mean([s["best_single_acc"] for s in sp_objs]))

    def macro_from_dicts(items: list[tuple[dict, float, str]]) -> dict:
        aiq = float(np.mean([d["aiq_bs"] for d, _, _ in items]))
        id_a = float(np.mean([d["aiq_bs"] for d, _, sp in items if sp == "ID"]))
        ood_a = float(np.mean([d["aiq_bs"] for d, _, sp in items if sp == "OOD"]))
        sbs = float(np.mean([d["acc_at_bs_cost"] for d, _, _ in items]))
        mx = float(np.mean([d["max_acc"] for d, _, _ in items]))
        s95v = [d["sav95"] for d, _, _ in items if d["sav95"] is not None]
        s95 = round(float(np.mean(s95v)), 1) if s95v else None
        ge = sum(1 for d, bs, _ in items if d["acc_at_bs_cost"] >= bs - 1e-9)
        c50 = float(np.mean([d["calls_at_50bs"] for d, _, _ in items]))
        cbs = float(np.mean([d["calls_at_bs"] for d, _, _ in items]))
        return {
            "aiq_bs": round(aiq, 2), "id_aiq_bs": round(id_a, 2), "ood_aiq_bs": round(ood_a, 2),
            "acc_at_bs_cost": round(sbs, 2), "max_acc": round(mx, 2),
            "sav95_mean": s95, "sav95_n": len(s95v), "ge_bs_n": ge,
            "calls_at_50bs": round(c50, 2), "calls_at_bs": round(cbs, 2),
        }

    # Section 1 macro
    print(f"\n{'='*118}")
    print(f"SECTION 1 — DIRECTION 1: SMALL-K, ADAPTIVE-BW, PROTOTYPES & TRAINING-FREE VERIFIERS (BestSingle={bs_mean:.2f}%)")
    print(f"{'='*118}")
    print(f"  {'Method':28s} | {'VerAUC':>6s} | {'AIQ':>6s} | {'ID_AIQ':>6s} | {'OODAIQ':>6s} | {'S@BS':>6s} | {'Sav95':>6s} | {'>=BS':>4s}")
    print("  " + "-" * 90)
    for mk in sp_objs[0]["direction1"]:
        m = macro_from_dicts([(s["direction1"][mk], s["best_single_acc"], s["split"]) for s in sp_objs])
        m["ver_auroc"] = round(float(np.mean([s["direction1"][mk]["ver_auroc"] for s in sp_objs])), 2)
        payload["section1_direction1_macro"][mk] = m
        s95s = f"{m['sav95_mean']:5.1f}%" if m["sav95_mean"] is not None else "   N/A"
        print(f"  {mk:28s} | {m['ver_auroc']:5.2f}% | {m['aiq_bs']:5.2f}% | {m['id_aiq_bs']:5.2f}% | {m['ood_aiq_bs']:5.2f}% | {m['acc_at_bs_cost']:5.2f}% | {s95s} | {m['ge_bs_n']}/7")

    # Section 2 & 3 macro
    print(f"\n{'='*122}")
    print("SECTION 2 & 3 — MULTI-HOP (T=2/3/4) & PROGRESSIVE TIERING ACROSS FULL VERIFIER SPECTRUM")
    print(f"{'='*122}")
    for label, *_ in spectrum_specs:
        v_mean = round(float(np.mean([s["spectrum"][label]["ver_auroc"] for s in sp_objs])), 2)
        pol_keys = list(sp_objs[0]["spectrum"][label]["policies"].keys())
        payload["section3_apples_to_apples_spectrum"][label] = {"ver_auroc": v_mean, "policies": {}}
        print(f"\n  >>> {label} (VerAUC={v_mean:.2f}%)")
        print(f"  {'Policy':22s} | {'AIQ':>6s} | {'ID_AIQ':>6s} | {'OODAIQ':>6s} | {'S@BS':>6s} | {'MaxAcc':>6s} | {'Sav95':>6s} | {'>=BS':>4s} | {'C@50':>4s} | {'C@BS':>4s}")
        print("  " + "-" * 98)
        for pn in pol_keys:
            m = macro_from_dicts([(s["spectrum"][label]["policies"][pn], s["best_single_acc"], s["split"]) for s in sp_objs])
            payload["section3_apples_to_apples_spectrum"][label]["policies"][pn] = m
            s95s = f"{m['sav95_mean']:5.1f}%" if m["sav95_mean"] is not None else "   N/A"
            print(f"  {pn:22s} | {m['aiq_bs']:5.2f}% | {m['id_aiq_bs']:5.2f}% | {m['ood_aiq_bs']:5.2f}% | {m['acc_at_bs_cost']:5.2f}% | {m['max_acc']:5.2f}% | {s95s} | {m['ge_bs_n']}/7 | {m['calls_at_50bs']:4.2f} | {m['calls_at_bs']:4.2f}")

    # Store Section 2 highlight (best 100% TF 1-Scout)
    payload["section2_multihop_progtier_macro"] = {
        "TF_Q36_Traj_K32": payload["section3_apples_to_apples_spectrum"]["TF_Q36_Traj_K32"],
        "TF_Q36_Traj_Std_K32": payload["section3_apples_to_apples_spectrum"]["TF_Q36_Traj_Std_K32"],
        "TF_Q3_BE_Std_K32": payload["section3_apples_to_apples_spectrum"]["TF_Q3_BE_Std_K32"],
    }

    # Section 4 Prospective macro
    print(f"\n{'='*118}")
    print(f"SECTION 4 — PROSPECTIVE LEAK-FREE FOLD-INTERNAL VALIDATION (7-Split Mean | BestSingle={bs_mean:.2f}%)")
    print(f"{'='*118}")
    for bname in ("50bs", "100bs"):
        print(f"\n  [Target Budget: {bname.upper()}]")
        print(f"  {'Method':28s} | {'Score':>6s} | {'Cost%BS':>7s} | {'Calls':>5s} | {'Ver%':>5s} | {'Esc2%':>5s} | {'Esc3%':>5s} | {'>=BS':>4s}")
        print("  " + "-" * 86)
        for pk in sp_objs[0]["prospective"]:
            sc = float(np.mean([s["prospective"][pk][bname]["score"] for s in sp_objs]))
            cp = float(np.mean([s["prospective"][pk][bname]["cost_pct_bs"] for s in sp_objs]))
            cl = float(np.mean([s["prospective"][pk][bname]["avg_calls"] for s in sp_objs]))
            vr = float(np.mean([s["prospective"][pk][bname]["ver_rate"] for s in sp_objs]))
            e2 = float(np.mean([s["prospective"][pk][bname]["esc2_rate"] for s in sp_objs]))
            e3 = float(np.mean([s["prospective"][pk][bname]["esc3_rate"] for s in sp_objs]))
            ge = sum(1 for s in sp_objs if s["prospective"][pk][bname]["score"] >= s["best_single_acc"] - 1e-9)
            payload["section4_prospective_macro"].setdefault(pk, {})[bname] = {
                "score": round(sc, 2), "cost_pct_bs": round(cp, 1), "avg_calls": round(cl, 2),
                "ver_rate": round(vr, 1), "esc2_rate": round(e2, 1), "esc3_rate": round(e3, 1), "ge_bs_n": ge,
            }
            print(f"  {pk:28s} | {sc:5.2f}% | {cp:6.1f}% | {cl:5.2f} | {vr:4.1f}% | {e2:4.1f}% | {e3:4.1f}% | {ge}/7")

    OUT_PATH.write_text(json.dumps(payload, indent=2))
    print(f"\n[Route2] Saved verified JSON to {OUT_PATH} in {time.time() - t0:.1f}s (eval {time.time() - t_eval:.1f}s).", flush=True)


if __name__ == "__main__":
    main()
