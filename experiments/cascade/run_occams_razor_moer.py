#!/usr/bin/env python3
"""Occam's Razor MoER Benchmark — Ultra-Clean, Zero-Feature-Soup, Minimal-Hyperparameter
Verification, Zero-Label LOMO Onboarding & Downstream T=1/T=2/T=3 Cascading across ALL 7 Splits.

Strict Occam's Razor Design (100% Zero Leakage, Single Global Recipe Across All 7 Paper Splits):
  - Step 1 (Obs. 1 — Query Skill Demand): 100% Training-Free Nadaraya-Watson retrieval on upper-half
    (50%-100%) query S0+Sk Hellinger distributions:
      * Plain centered Hellinger (`tau=0.08` [1 HP] and self-tuning local `tau` [1 HP: K=32])
      * Canonical `IDF80` (`idf=0.80, tau=0.08` [2 HPs], matching paper Step 1)
      * Fair `Emb-4B` query control (`tau=0.08` [1 HP])
  - Step 2a (Obs. 3 — Style Debiasing, 0 Tuned Representation HPs!):
    STRIP AWAY ALL FEATURE SOUP (NO 6-band BAND_FRACS, NO start_4/last_1 multi-weight soup,
    NO CLR concat, NO 10-dim struct_L, NO 8-dim qresp_align, NO 5x separate ZCA passes, NO std-clip!).
    Literally 2 lines of math: Hellinger sqrt(p) -> per-model centering (x - mu_m) ->
    single 0-label ZCA whitening (Cov_tr + bar_lambda * I)^{-1/2} (gamma=0.5, reg_frac=1.0) -> L2 norm.
    Tests ONLY 3 textbook-simple inputs + fair Emb-4B control:
      * F1_Body:       body_mean over [52%, 94%)
      * F2_BodyEnd:    body_mean + end_16 equal 1:1 concat over [52%, 94%)
      * F3_BodyEndEnt: F2_BodyEnd + single scalar deep routing entropy H_body (Obs. 2a),
                       per-model standardized to equal per-coordinate RMS 1/sqrt(d)
      * Emb4B_Diff / Emb4B_Resp: exact same single 0-label centering + single 0-label ZCA!
  - Step 2b (Obs. 2 — Strictly "Find Nearest Historical Responses & Score From Similarity"!):
      * O0_PureNW (0 learned params):
          Pure Top-K cosine vote (single unified K=16 or K=32, single tau=0.08 OR parameter-free
          Zelnik-Manor & Perona self-tuning local tau_i = s_1 - s_{K/2} -> 1 HP total!):
          (a) all-bank + 0-param Bayes prior shift, (b) 50/50 same-model + all-bank,
          (c) unweighted query+response cosine 0.5*(s_q + s_r).
      * O1_NCA_MetricKNN (ONE single trainable linear projection W: d -> 128, pure kNN at inference!):
          NO 3-tower MLP, NO lin_skip, NO s1_gate, NO SWA!
          Trained via query-LOO mini-batch soft-kNN (Goldberger et al. NCA BCE + equal 1:1
          within-model Pairwise VerAUC + anchored L2 reg * ||W - W_0||_F^2).
          Also tests O1_NCA_QueryCond (FixQ with fixed q, and Wz+Wq with ONE linear W_q on query)
          AND Zero-Label LOMO Newcomer Onboarding (OpenSpec Gemma-3-27B & RB-2000 GPT-4)!
      * O2_Pure1Kernel (ONE pure single-kernel similarity solver, ZERO magic blend weights!):
          - Unit default (0 tuned HPs!): gamma_r = gamma_q = 1.0, lam = 1.0
          - Median heuristic (0 tuned HPs!): gamma_r = 1/med(d_r), gamma_q = 1/med(d_q), lam = 1.0
          - Compact 2-HP: shared gamma = 1.5, lam = 3.0
          Both pure response K_r = exp(-gamma_r ||z-z'||_2) and query-conditioned
          K = (1 + exp(-gamma_q ||q-q'||_2)) * exp(-gamma_r ||z-z'||_2).
          Multi-MoE literally averages the two response cosines (s_1 + s_2)/2 inside the same 1-line kernel!
      * O3_PureLinear (0 tuned HPs!): standard LogisticRegression(C=1.0) on [z_tilde, one_hot(m)].

Saves complete verified JSON to `results/expert_mapping/occams_razor_moer_results.json`.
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
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)
warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "experiments/openspec", ROOT / "experiments/motivation", ROOT / "experiments/expert_mapping"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import fast_multicore_cascade as fmc
import run_route2_progressive_cascade as r2

FAST_CACHE = Path("/tmp/moer_fast_cache")
EXTRA_CACHE = Path("/tmp/moer_verauc_extra")
PREV_VB_PATH = ROOT / "results/expert_mapping/verauc_breakthrough_results.json"
OUT_PATH = ROOT / "results/expert_mapping/occams_razor_moer_results.json"

BENCHMARKS = ["openspec", "rb2k_full6", "xrb", "sprout_hard"]
SCOUTS = ["qwen3_30b_a3b", "qwen36_35b_a3b", "gemma4_26b_a4b"]
SPLITS_ORDER = [
    ("openspec", "ID"), ("openspec", "OOD"),
    ("rb2k_full6", "ID"), ("rb2k_full6", "OOD"),
    ("xrb", "ID"), ("xrb", "OOD"),
    ("sprout_hard", "ID"),
]

# Single global Occam's Razor constants (explicitly audited!)
GLOBAL_CONFIG = {
    "step1_tau_q": 0.08,
    "step1_idf_pow": 0.80,
    "zca_gamma": 0.50,       # textbook exact inverse square root (Cov + delta*I)^{-1/2}
    "zca_reg_frac": 1.00,    # textbook unit mean-eigenvalue shrinkage delta = bar_lambda
    "zca_max_dim": 320,
    "o0_tau": 0.08,
    "o0_K_list": [16, 32],
    "o1_rank": 128,
    "o1_reg": 1e-3,
    "o1_tau": 0.08,
    "o1_K": 32,
    "o1_steps": 220,
    "o1_oof_steps": 160,
    "o1_lr": 5e-3,
    "o1_bs": 128,
    "o2_m_land": 1600,
    "o2_unit": {"gamma_q": 1.0, "gamma_r": 1.0, "lam": 1.0},
    "o2_median": {"gamma_q": "1/median(d_q)", "gamma_r": "1/median(d_r)", "lam": 1.0},
    "o2_g15l3": {"gamma_q": 1.5, "gamma_r": 1.5, "lam": 3.0},
    "o3_C": 1.0,
}


def worker_init() -> None:
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[v] = "1"
    torch.set_num_threads(1)
    warnings.filterwarnings("ignore")


# =============================================================================
# CORE 0-LABEL MATH HELPERS (2 LINES OF TEXTBOOK GEOMETRY!)
# =============================================================================
def l2n(X: np.ndarray) -> np.ndarray:
    X = np.nan_to_num(X.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    return X / np.maximum(np.linalg.norm(X, axis=-1, keepdims=True), np.float32(1e-8))


def clip_logit(p: np.ndarray, eps: float = 1e-3) -> np.ndarray:
    return logit(np.clip(p, eps, 1.0 - eps))


def norm_prob(raw: np.ndarray) -> np.ndarray:
    x = np.nan_to_num(raw.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    x = np.maximum(x, 0.0)
    s = x.sum(axis=-1, keepdims=True)
    return np.where(s > 1e-8, x / np.maximum(s, 1e-8), np.float32(1.0 / x.shape[-1]))


def fast_top_pca(Xt: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    n_obs, D = Xt.shape
    k_use = min(k, D, n_obs)
    if D <= 768:
        cov = (Xt.T @ Xt).astype(np.float64) / max(n_obs, 1)
        evals, evecs = np.linalg.eigh(cov)
        order = np.argsort(evals)[::-1][:k_use]
        return np.maximum(evals[order], 0.0), evecs[:, order].astype(np.float32)
    sub = Xt if n_obs <= 4500 else Xt[np.linspace(0, n_obs - 1, 4500, dtype=int)]
    ns = len(sub)
    p = min(k_use + 24, D, ns)
    rng = np.random.default_rng(42)
    Omega = rng.standard_normal((D, p)).astype(np.float32)
    Q, _ = np.linalg.qr(sub @ Omega, mode="reduced")
    for _ in range(2):
        Q, _ = np.linalg.qr(sub @ (sub.T @ Q), mode="reduced")
    B = Q.T @ sub
    _, S, Vt = np.linalg.svd(B, full_matrices=False)
    return (S[:k_use].astype(np.float64) ** 2) / max(ns, 1), Vt[:k_use].T.astype(np.float32)


def zca_chunked_from_mmap(
    paths_and_slices: list[tuple[Path, int, int]],
    tr: np.ndarray,
    te: np.ndarray,
    M: int,
    max_dim: int = 320,
) -> tuple[np.ndarray, np.ndarray]:
    """Memory-safe (<250 MB) exact Hellinger -> per-model centering -> 0-label ZCA whitening.
    Each item in `paths_and_slices` is `(npy_path, lo, hi)` on a probability tensor `(N, M, L, E)`.
    Literally 2 lines of math:
      1) x = sqrt(max(p, 0)); x_c = x - mean_tr_m(x)
      2) z = l2n((Cov_tr + mean(evals)*I)^{-1/2} x_c)
    """
    mmaps = [np.load(p, mmap_mode="r") for p, _, _ in paths_and_slices]
    dims = []
    for mm, (_, lo, hi) in zip(mmaps, paths_and_slices):
        dims.append((hi - lo) * mm.shape[-1])
    D = sum(dims)
    N_tr, N_te = len(tr), len(te)

    def _load_chunk(idx: np.ndarray) -> np.ndarray:
        nq = len(idx)
        parts = []
        for mm, (_, lo, hi) in zip(mmaps, paths_and_slices):
            arr = np.asarray(mm[idx, :, lo:hi, :], dtype=np.float32)
            parts.append(np.sqrt(np.maximum(arr, np.float32(0.0))).reshape(nq, M, -1))
        return parts[0] if len(parts) == 1 else np.concatenate(parts, axis=-1)

    # Pass 1: exact per-model mean on tr (in chunks of 1024)
    mu = np.zeros((1, M, D), dtype=np.float64)
    for s in range(0, N_tr, 1024):
        e = min(N_tr, s + 1024)
        mu += _load_chunk(tr[s:e]).sum(axis=0, keepdims=True, dtype=np.float64)
    mu = (mu / max(N_tr, 1)).astype(np.float32)

    # Fit 0-label ZCA on evenly-subsampled tr (up to 4500 rows, exact match to fast_top_pca)
    max_q = max(1, 4500 // M)
    sub_pos = np.arange(N_tr) if N_tr <= max_q else np.linspace(0, N_tr - 1, max_q, dtype=int)
    sub_x = (_load_chunk(tr[sub_pos]) - mu).reshape(len(sub_pos) * M, D)
    evals, vecs = fast_top_pca(sub_x, max_dim)
    del sub_x
    k = len(evals)
    delta = max(float(evals.mean()), 1e-8)
    proj = (vecs * np.power(evals + delta, -0.5).astype(np.float32)[None, :]).astype(np.float32)  # (D, k)

    # Pass 2: project tr and te in chunks
    Zt = np.empty((N_tr, M, k), dtype=np.float32)
    for s in range(0, N_tr, 1024):
        e = min(N_tr, s + 1024)
        xc = (_load_chunk(tr[s:e]) - mu).reshape((e - s) * M, D)
        Zt[s:e] = l2n(xc @ proj).reshape(e - s, M, k)
    Ze = np.empty((N_te, M, k), dtype=np.float32)
    for s in range(0, N_te, 1024):
        e = min(N_te, s + 1024)
        xc = (_load_chunk(te[s:e]) - mu).reshape((e - s) * M, D)
        Ze[s:e] = l2n(xc @ proj).reshape(e - s, M, k)
    return Zt, Ze


def zca_dense_clean(X_tr: np.ndarray, X_te: np.ndarray, max_dim: int = 320) -> tuple[np.ndarray, np.ndarray, tuple]:
    """Exact same 0-label per-model centering + ZCA whitening `(Cov + mean(evals)*I)^{-1/2}` on dense 3D arrays."""
    N_tr, M, D = X_tr.shape
    N_te = X_te.shape[0]
    mu = X_tr.mean(axis=0, keepdims=True).astype(np.float32)
    Xt = (X_tr.astype(np.float32) - mu).reshape(N_tr * M, D)
    Xe = (X_te.astype(np.float32) - mu).reshape(N_te * M, D)
    evals, vecs = fast_top_pca(Xt, max_dim)
    k = len(evals)
    delta = max(float(evals.mean()), 1e-8)
    scale = np.power(evals + delta, -0.5).astype(np.float32)
    proj = (vecs * scale[None, :]).astype(np.float32)
    return l2n(Xt @ proj).reshape(N_tr, M, k), l2n(Xe @ proj).reshape(N_te, M, k), (mu, proj)


def append_entropy_equal_scale(
    Zt: np.ndarray, Ze: np.ndarray, H_tr: np.ndarray, H_te: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Append single scalar deep routing entropy H_body (Obs. 2a) at exact equal per-coordinate RMS
    (1/sqrt(d), zero magic weights!) to unit-sphere ZCA vector z_tilde and re-L2-normalize."""
    d = Zt.shape[-1]
    h_mu = H_tr.mean(axis=0, keepdims=True)
    h_sd = np.maximum((H_tr - h_mu).std(axis=(0, 1), keepdims=True), np.float32(1e-4))
    scale = np.float32(1.0 / np.sqrt(float(d)))
    ht = np.clip((H_tr - h_mu) / h_sd, -6.0, 6.0).astype(np.float32)[:, :, None] * scale
    he = np.clip((H_te - h_mu) / h_sd, -6.0, 6.0).astype(np.float32)[:, :, None] * scale
    return l2n(np.concatenate([Zt, ht], axis=-1)), l2n(np.concatenate([Ze, he], axis=-1))


# =============================================================================
# STEP 1 (OBS. 1): 100% TRAINING-FREE NW QUERY RETRIEVAL
# =============================================================================
def nw_step1_0train(
    Qt: np.ndarray, Qe: np.ndarray, Y_tr: np.ndarray, C_tr: np.ndarray,
    tau: float = 0.08, self_tune_K: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Returns (P_loo, C_loo, P_te, C_te)."""
    N_tr, M = Y_tr.shape
    Y32, C32 = Y_tr.astype(np.float32), C_tr.astype(np.float32)
    inv_t = np.float32(1.0 / tau)

    def _run(Qq: np.ndarray, is_loo: bool):
        nq = len(Qq)
        P = np.zeros((nq, M), dtype=np.float64)
        Ch = np.zeros((nq, M), dtype=np.float64)
        for s in range(0, nq, 512):
            e = min(nq, s + 512)
            sim = (Qq[s:e] @ Qt.T).astype(np.float32)
            if is_loo:
                sim[np.arange(e - s), np.arange(s, e)] = -1e9
            if self_tune_K is not None:
                K_u = min(self_tune_K, sim.shape[1] - (1 if is_loo else 0))
                ix = np.argpartition(-sim, K_u - 1, axis=1)[:, :K_u]
                rows = np.arange(e - s)[:, None]
                sv = sim[rows, ix]
                sv_s = np.sort(sv, axis=1)[:, ::-1]
                tau_loc = np.maximum(sv_s[:, 0:1] - sv_s[:, K_u // 2 : K_u // 2 + 1], np.float32(1e-3))
                sc = (sv - sv_s[:, 0:1]) / tau_loc
                w = np.exp(np.clip(sc, -40.0, 0.0))
                w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
                P[s:e] = np.einsum("bk,bkm->bm", w, Y32[ix])
                Ch[s:e] = np.einsum("bk,bkm->bm", w, C32[ix])
            else:
                sc = sim * inv_t
                sc -= sc.max(axis=1, keepdims=True)
                w = np.exp(np.clip(sc, -40.0, 0.0))
                w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
                P[s:e] = w @ Y32
                Ch[s:e] = w @ C32
        return P, Ch

    P_loo, C_loo = _run(Qt, True)
    P_te, C_te = _run(Qe, False)
    return P_loo, C_loo, P_te, C_te


# =============================================================================
# VERIFIER O0: 100% TRAINING-FREE PURE NW NEAREST-NEIGHBOR VOTING
# =============================================================================
def topk_nw_vote(score: np.ndarray, y: np.ndarray, K: int, tau: float = 0.08, self_tune: bool = False) -> np.ndarray:
    n_cols = score.shape[1]
    K_u = min(K, n_cols)
    ix = np.argpartition(score, n_cols - K_u, axis=1)[:, -K_u:]
    rows = np.arange(score.shape[0])[:, None]
    sv = score[rows, ix]
    if self_tune:
        sv_s = np.sort(sv, axis=1)[:, ::-1]
        tau_loc = np.maximum(sv_s[:, 0:1] - sv_s[:, K_u // 2 : K_u // 2 + 1], np.float32(1e-3))
        st = (sv - sv_s[:, 0:1]) / tau_loc
    else:
        st = sv * np.float32(1.0 / tau)
        st = st - st.max(axis=1, keepdims=True)
    w = np.exp(np.clip(st, -40.0, 0.0))
    w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
    return np.sum(w * y[ix], axis=1).astype(np.float64)


def _topk_votes_multi(score: np.ndarray, y: np.ndarray, ks: tuple[int, ...], tau: float = 0.08) -> dict[str, np.ndarray]:
    """Single-pass extraction of K=16/32 fixed-tau AND K=32 self-tune from ONE argpartition!"""
    n_cols = score.shape[1]
    k_max = min(max(ks), n_cols)
    ix_max = np.argpartition(score, n_cols - k_max, axis=1)[:, -k_max:]
    rows = np.arange(score.shape[0])[:, None]
    sv_max = score[rows, ix_max]
    ord_desc = np.argsort(-sv_max, axis=1)
    sv_s = sv_max[rows, ord_desc]
    y_s = y[ix_max[rows, ord_desc]]

    out: dict[str, np.ndarray] = {}
    inv_t = np.float32(1.0 / tau)
    for K in ks:
        ku = min(K, k_max)
        sv = sv_s[:, :ku]
        st = (sv - sv[:, 0:1]) * inv_t
        w = np.exp(np.clip(st, -40.0, 0.0))
        w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
        out[f"K{K}"] = np.sum(w * y_s[:, :ku], axis=1).astype(np.float64)
    # Self-tune at k_max (Zelnik-Manor & Perona local scale tau_i = s_1 - s_{K/2}, 0 continuous HPs!)
    tau_loc = np.maximum(sv_s[:, 0:1] - sv_s[:, k_max // 2 : k_max // 2 + 1], np.float32(1e-3))
    st_loc = (sv_s - sv_s[:, 0:1]) / tau_loc
    w_loc = np.exp(np.clip(st_loc, -40.0, 0.0))
    w_loc /= np.maximum(w_loc.sum(axis=1, keepdims=True), 1e-12)
    out["ST"] = np.sum(w_loc * y_s, axis=1).astype(np.float64)
    return out


def run_o0_bundle(
    Zt_list: list[np.ndarray],
    Ze_list: list[np.ndarray],
    Y_tr: np.ndarray,
    ks: tuple[int, ...] = (16, 32),
    tau: float = 0.08,
    Qt: np.ndarray | None = None,
    Qe: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Single-pass O0_PureNW computing All and 50/50 for all K in `ks` + Self-Tune in ONE matmul pass!"""
    N_tr, M = Y_tr.shape
    N_te = len(Ze_list[0])
    n_bank = N_tr * M
    inv_s = np.float32(1.0 / len(Zt_list))
    Y32 = Y_tr.astype(np.float32)
    ybf = Y32.reshape(n_bank)
    ls = clip_logit(Y_tr.mean(axis=0, keepdims=True)) - clip_logit(np.array([[float(Y_tr.mean())]]))

    tags = [f"K{K}" for K in ks] + ["ST"]
    p_all = {t: np.zeros((N_te, M), dtype=np.float64) for t in tags}
    Zbf_l = [Z.reshape(n_bank, -1) for Z in Zt_list]
    for s0 in range(0, N_te, 128):
        e0 = min(N_te, s0 + 128)
        B = e0 - s0
        sr = np.zeros((B * M, n_bank), dtype=np.float32)
        for Zbf, Zq in zip(Zbf_l, Ze_list):
            sr += inv_s * (Zq[s0:e0].reshape(B * M, -1) @ Zbf.T)
        if Qt is not None and Qe is not None:
            sq = (Qe[s0:e0] @ Qt.T).astype(np.float32)
            sr = np.float32(0.5) * (sr + np.repeat(np.repeat(sq, M, axis=0), M, axis=1))
        vs = _topk_votes_multi(sr, ybf, ks, tau=tau)
        for t in tags:
            p_all[t][s0:e0] = expit(clip_logit(vs[t].reshape(B, M)) + ls)

    p_same = {t: np.zeros((N_te, M), dtype=np.float64) for t in tags}
    for s0 in range(0, N_te, 256):
        e0 = min(N_te, s0 + 256)
        sq = (Qe[s0:e0] @ Qt.T).astype(np.float32) if (Qt is not None and Qe is not None) else None
        for m in range(M):
            sr = np.zeros((e0 - s0, N_tr), dtype=np.float32)
            for Zb, Zq in zip(Zt_list, Ze_list):
                sr += inv_s * (Zq[s0:e0, m] @ Zb[:, m].T)
            if sq is not None:
                sr = np.float32(0.5) * (sr + sq)
            vs = _topk_votes_multi(sr, Y32[:, m], ks, tau=tau)
            for t in tags:
                p_same[t][s0:e0, m] = vs[t]

    res: dict[str, np.ndarray] = {}
    for t in tags:
        res[f"All_{t}"] = p_all[t]
        res[f"5050_{t}"] = 0.5 * p_same[t] + 0.5 * p_all[t]
    return res


def run_o0_pure_nw(
    Zt_list: list[np.ndarray],
    Ze_list: list[np.ndarray],
    Y_tr: np.ndarray,
    K: int = 32,
    tau: float = 0.08,
    self_tune: bool = False,
    mode: str = "5050",  # "all" | "5050"
    Qt: np.ndarray | None = None,
    Qe: np.ndarray | None = None,
    need_oof: bool = False,
) -> tuple[np.ndarray | None, np.ndarray]:
    """Ultra-clean O0_PureNW: ONE single K, ONE single tau (or parameter-free self-tuning local tau).
    Multi-MoE averages response cosine similarities with equal 1/S weights (zero magic weights).
    Query conditioning (when Qt/Qe provided) averages 0.5*(s_q + s_r) with zero weights.
    """
    N_tr, M = Y_tr.shape

    def _pred(Zb_l, Yb, Zq_l, Qb, Qq):
        nb, Mb = Yb.shape
        nq = len(Zq_l[0])
        n_bank = nb * Mb
        inv_s = np.float32(1.0 / len(Zb_l))
        Yb32 = Yb.astype(np.float32)
        ybf = Yb32.reshape(n_bank)
        ls = clip_logit(Yb.mean(axis=0, keepdims=True)) - clip_logit(np.array([[float(Yb.mean())]]))

        # All-bank (+ 0-param Bayes prior shift)
        Zbf_l = [Z.reshape(n_bank, -1) for Z in Zb_l]
        p_all = np.zeros((nq, Mb), dtype=np.float64)
        for s0 in range(0, nq, 128):
            e0 = min(nq, s0 + 128)
            B = e0 - s0
            sr = np.zeros((B * Mb, n_bank), dtype=np.float32)
            for Zbf, Zq in zip(Zbf_l, Zq_l):
                sr += inv_s * (Zq[s0:e0].reshape(B * Mb, -1) @ Zbf.T)
            if Qb is not None and Qq is not None:
                sq = (Qq[s0:e0] @ Qb.T).astype(np.float32)
                sr = np.float32(0.5) * (sr + np.repeat(np.repeat(sq, Mb, axis=0), Mb, axis=1))
            pr = topk_nw_vote(sr, ybf, K, tau, self_tune=self_tune).reshape(B, Mb)
            p_all[s0:e0] = expit(clip_logit(pr) + ls)
        if mode == "all":
            return p_all

        # Same-model with the EXACT SAME K and tau!
        p_same = np.zeros((nq, Mb), dtype=np.float64)
        for s0 in range(0, nq, 256):
            e0 = min(nq, s0 + 256)
            sq = (Qq[s0:e0] @ Qb.T).astype(np.float32) if (Qb is not None and Qq is not None) else None
            for m in range(Mb):
                sr = np.zeros((e0 - s0, nb), dtype=np.float32)
                for Zb, Zq in zip(Zb_l, Zq_l):
                    sr += inv_s * (Zq[s0:e0, m] @ Zb[:, m].T)
                if sq is not None:
                    sr = np.float32(0.5) * (sr + sq)
                p_same[s0:e0, m] = topk_nw_vote(sr, Yb32[:, m], K, tau, self_tune=self_tune)
        return 0.5 * p_same + 0.5 * p_all

    P_te = _pred(Zt_list, Y_tr, Ze_list, Qt, Qe)
    if not need_oof:
        return None, P_te

    q_folds = np.arange(N_tr) % 5
    P_oof = np.zeros((N_tr, M), dtype=np.float64)
    for fk in range(5):
        va = q_folds == fk
        tr_m = ~va
        P_oof[va] = _pred(
            [Z[tr_m] for Z in Zt_list], Y_tr[tr_m], [Z[va] for Z in Zt_list],
            Qt[tr_m] if Qt is not None else None, Qt[va] if Qt is not None else None,
        )
    return P_oof, P_te


# =============================================================================
# VERIFIER O1: NCA DIFFERENTIABLE kNN (ONE SINGLE LINEAR PROJECTION W!)
# =============================================================================
def _train_nca_linear_projection(
    Zt: np.ndarray,
    Y_tr: np.ndarray,
    Qt: np.ndarray | None = None,
    learn_q: bool = False,
    rank: int = 128,
    tau: float = 0.08,
    reg: float = 1e-3,
    steps: int = 220,
    lr: float = 5e-3,
    bs: int = 128,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Train ONE single linear projection matrix W_z (d -> r) [and optionally ONE W_q (d_q -> r)]
    by directly differentiating through query-level LOO mini-batch soft-kNN retrieval!
    Loss = BCE(lgt, y) + PairwiseVerAUC(lgt, y) + reg * ||W - W_0||_F^2 (equal 1:1, NO magic weights!).
    """
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    N_tr, M, d = Zt.shape
    r_z = min(rank, d)
    Wz0 = torch.zeros(r_z, d)
    Wz0[:, :r_z] = torch.eye(r_z)
    Wz = nn.Parameter(Wz0.clone())
    params = [Wz]

    Wq0, Wq = None, None
    if Qt is not None and learn_q:
        dq = Qt.shape[1]
        r_q = min(rank, dq)
        Wq0 = torch.zeros(r_q, dq)
        Wq0[:, :r_q] = torch.eye(r_q)
        Wq = nn.Parameter(Wq0.clone())
        params.append(Wq)

    Zt_t = torch.from_numpy(Zt.astype(np.float32))
    Yt_t = torch.from_numpy(Y_tr.astype(np.float32))
    Qt_t = torch.from_numpy(Qt.astype(np.float32)) if Qt is not None else None

    r_bar_all = float(Y_tr.mean())
    r_bar_m = Y_tr.mean(axis=0)
    l_shift_t = torch.from_numpy((clip_logit(r_bar_m) - clip_logit(r_bar_all)).astype(np.float32))

    opt = torch.optim.Adam(params, lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)

    B = min(bs, N_tr)
    qid = torch.arange(B).repeat_interleave(M)
    same_q = qid[:, None] == qid[None, :]
    inv_tau = float(1.0 / tau)

    for _ in range(steps):
        b = rng.choice(N_tr, size=B, replace=False) if B < N_tr else np.arange(N_tr)
        zb = Zt_t[b].reshape(B * M, d)
        yb = Yt_t[b]
        ybf = yb.reshape(B * M)
        uz = F.normalize(zb @ Wz.T, dim=-1)
        sim = uz @ uz.T
        if Qt_t is not None:
            qb = Qt_t[b]
            if learn_q:
                uq = F.normalize(qb @ Wq.T, dim=-1)
                sq = uq @ uq.T
            else:
                sq = qb @ qb.T
            sim = 0.5 * (sim + sq.repeat_interleave(M, dim=0).repeat_interleave(M, dim=1))
        logits_w = (sim * inv_tau).masked_fill(same_q, -1e9)
        w = F.softmax(logits_w, dim=-1)
        p_raw = (w @ ybf).clamp(1e-5, 1.0 - 1e-5).reshape(B, M)
        lgt = torch.logit(p_raw) + l_shift_t[None, :]

        # Textbook NCA log-likelihood (BCE) + equal 1:1 Pairwise VerAUC + ZCA-anchored L2 shrinkage
        loss_bce = F.binary_cross_entropy_with_logits(lgt, yb)
        pos = (yb >= 0.5).float()
        m_wm = pos[:, None, :] * (1.0 - pos[None, :, :])
        loss_auc = (F.softplus(-(lgt[:, None, :] - lgt[None, :, :])) * m_wm).sum() / m_wm.sum().clamp(min=1.0)
        loss_reg = reg * (Wz - Wz0).pow(2).sum()
        if learn_q:
            loss_reg = loss_reg + reg * (Wq - Wq0).pow(2).sum()
        loss = loss_bce + loss_auc + loss_reg
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()

    return Wz.detach().numpy().astype(np.float32), (Wq.detach().numpy().astype(np.float32) if learn_q else None)


def run_o1_nca_metric_knn(
    Zt_list: list[np.ndarray],
    Ze_list: list[np.ndarray],
    Y_tr: np.ndarray,
    Qt: np.ndarray | None = None,
    Qe: np.ndarray | None = None,
    learn_q: bool = False,
    rank: int = 128,
    tau: float = 0.08,
    reg: float = 1e-3,
    K: int = 32,
    mode: str = "5050",
    self_tune_inf: bool = False,
    steps: int = 220,
    oof_steps: int = 160,
    need_oof: bool = False,
) -> tuple[np.ndarray | None, np.ndarray]:
    """O1_NCA_MetricKNN: ONE single linear projection W (d -> 128), pure nearest-neighbor kNN at inference!
    For multi-MoE, concatenates unit-norm scout vectors 1:1 (equal weight, unit norm) -> STILL ONE matrix W!
    """
    N_tr, M = Y_tr.shape
    Zt = l2n(np.concatenate(Zt_list, axis=-1)) if len(Zt_list) > 1 else Zt_list[0]
    Ze = l2n(np.concatenate(Ze_list, axis=-1)) if len(Ze_list) > 1 else Ze_list[0]

    def _fit_pred(Z_b, Y_b, Z_q, Q_b, Q_q, stp):
        Wz, Wq = _train_nca_linear_projection(
            Z_b, Y_b, Qt=Q_b, learn_q=learn_q, rank=rank, tau=tau, reg=reg, steps=stp,
            lr=GLOBAL_CONFIG["o1_lr"], bs=GLOBAL_CONFIG["o1_bs"],
        )
        Ub = l2n(Z_b @ Wz.T)
        Uq = l2n(Z_q @ Wz.T)
        if Q_b is not None and Wq is not None:
            Qb_u, Qq_u = l2n(Q_b @ Wq.T), l2n(Q_q @ Wq.T)
        else:
            Qb_u, Qq_u = Q_b, Q_q
        _, P = run_o0_pure_nw([Ub], [Uq], Y_b, K=K, tau=tau, self_tune=self_tune_inf, mode=mode, Qt=Qb_u, Qe=Qq_u, need_oof=False)
        return P

    P_te = _fit_pred(Zt, Y_tr, Ze, Qt, Qe, steps)
    if not need_oof:
        return None, P_te

    q_folds = np.arange(N_tr) % 5
    P_oof = np.zeros((N_tr, M), dtype=np.float64)
    for fk in range(5):
        va = q_folds == fk
        tr_m = ~va
        P_oof[va] = _fit_pred(
            Zt[tr_m], Y_tr[tr_m], Zt[va],
            Qt[tr_m] if Qt is not None else None, Qt[va] if Qt is not None else None,
            oof_steps,
        )
    return P_oof, P_te


# =============================================================================
# VERIFIER O2: ONE PURE SINGLE-KERNEL SIMILARITY SOLVER (ZERO MAGIC WEIGHTS!)
# =============================================================================
def run_o2_pure1kernel_bundle(
    Zt_list: list[np.ndarray],
    Ze_list: list[np.ndarray],
    Y_tr: np.ndarray,
    Qt: np.ndarray | None = None,
    Qe: np.ndarray | None = None,
    specs: list[tuple[str, str, float | str, float | str | None, float, bool]] = (),
    m_land: int = 1600,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Evaluate a bundle of O2_Pure1Kernel variants reusing the SAME landmark distance matrices!
    Each spec is `(name, kind, gamma_r, gamma_q_or_None, lam, need_oof)`:
      - pure response kernel (`gamma_q is None`): K = exp(-gamma_r * ||z - z'||_2)
      - query-conditioned product kernel:         K = (1 + exp(-gamma_q * ||q - q'||_2)) * exp(-gamma_r * ||z - z'||_2)
    Multi-MoE averages the cosine similarities `(s_1 + s_2)/2` inside the exact same 1-line kernel!
    Supports `gamma = "median"` (exact 0-HP median heuristic `1 / median(d)` computed strictly on `tr`!).
    """
    N_tr, M = Y_tr.shape
    N_te = len(Ze_list[0])
    n_obs, n_te_obs = N_tr * M, N_te * M

    rng = np.random.default_rng(42)
    m_u = min(m_land, n_obs)
    if n_obs <= m_u:
        land = np.arange(n_obs)
    else:
        per_m = m_u // M
        land = np.sort(np.concatenate([rng.choice(N_tr, size=min(per_m, N_tr), replace=False) * M + m for m in range(M)]))
    m_u = len(land)

    # Exact average response cosine across scouts (1/S, zero weights!)
    sz_tr = np.zeros((n_obs, m_u), dtype=np.float32)
    sz_te = np.zeros((n_te_obs, m_u), dtype=np.float32)
    inv_s = np.float32(1.0 / len(Zt_list))
    for Zt, Ze in zip(Zt_list, Ze_list):
        Ztf, Zef = Zt.reshape(n_obs, -1), Ze.reshape(n_te_obs, -1)
        ZL = Ztf[land]
        sz_tr += inv_s * (Ztf @ ZL.T)
        sz_te += inv_s * (Zef @ ZL.T)

    dr_tr = np.sqrt(np.maximum(np.float32(2.0) - np.float32(2.0) * sz_tr, np.float32(0.0)))
    dr_te = np.sqrt(np.maximum(np.float32(2.0) - np.float32(2.0) * sz_te, np.float32(0.0)))
    del sz_tr, sz_te

    # Compute median distance on landmark-vs-landmark block strictly inside tr (O(m_u^2), exact & fast!)
    dr_ll = dr_tr[land, :]
    med_r = float(np.median(dr_ll[dr_ll > 1e-4])) if np.any(dr_ll > 1e-4) else 1.0

    dq_tr, dq_te, med_q = None, None, 1.0
    if Qt is not None and Qe is not None:
        QL = Qt[land // M]
        dq_tr = np.sqrt(np.maximum(np.float32(2.0) - np.float32(2.0) * (Qt @ QL.T), np.float32(0.0)))
        dq_te = np.sqrt(np.maximum(np.float32(2.0) - np.float32(2.0) * (Qe @ QL.T), np.float32(0.0)))
        dq_ll = dq_tr[land // M, :]
        med_q = float(np.median(dq_ll[dq_ll > 1e-4])) if np.any(dq_ll > 1e-4) else 1.0

    r_bar_m = Y_tr.mean(axis=0, keepdims=True)
    y_c = (Y_tr - r_bar_m).reshape(n_obs).astype(np.float32)
    I_m = np.eye(m_u, dtype=np.float64)
    q_folds = np.arange(N_tr) % 5
    qf_flat = np.repeat(q_folds, M)

    preds_out: dict[str, np.ndarray] = {}
    oof_out: dict[str, np.ndarray] = {}

    for name, _, gr_spec, gq_spec, lam, need_oof in specs:
        gr = (1.0 / med_r) if gr_spec == "median" else float(gr_spec)
        K_tr = np.exp(np.float32(-gr) * dr_tr)
        K_te = np.exp(np.float32(-gr) * dr_te)
        if gq_spec is not None:
            gq = (1.0 / med_q) if gq_spec == "median" else float(gq_spec)
            Kq_tr = np.repeat(np.exp(np.float32(-gq) * dq_tr), M, axis=0)
            Kq_te = np.repeat(np.exp(np.float32(-gq) * dq_te), M, axis=0)
            K_tr = (np.float32(1.0) + Kq_tr) * K_tr
            K_te = (np.float32(1.0) + Kq_te) * K_te
            del Kq_tr, Kq_te

        K_LL = K_tr[land, :].astype(np.float64)
        K_LL = 0.5 * (K_LL + K_LL.T)
        # Exact float64 Gram accumulation (guarantees PSD even for n_obs > 40,000!)
        G = np.zeros((m_u, m_u), dtype=np.float64)
        b_c = np.zeros(m_u, dtype=np.float64)
        for s0 in range(0, n_obs, 4096):
            e0 = min(n_obs, s0 + 4096)
            K64 = K_tr[s0:e0].astype(np.float64)
            G += K64.T @ K64
            b_c += K64.T @ y_c[s0:e0].astype(np.float64)
        G = 0.5 * (G + G.T)

        def _safe_solve(A_mat: np.ndarray, rhs: np.ndarray) -> np.ndarray:
            A_sym = 0.5 * (A_mat + A_mat.T)
            for jit in (1e-3, 1e-2, 1e-1, 1.0):
                try:
                    return cho_solve(cho_factor(A_sym + jit * I_m, overwrite_a=False), rhs)
                except np.linalg.LinAlgError:
                    continue
            return np.linalg.lstsq(A_sym + 1e-2 * I_m, rhs, rcond=None)[0]

        a_full = _safe_solve(G + lam * K_LL, b_c)
        preds_out[name] = np.clip((K_te @ a_full.astype(np.float32)).astype(np.float64).reshape(N_te, M) + r_bar_m, 0.0, 1.0)

        if need_oof:
            P_oof = np.zeros((N_tr, M), dtype=np.float64)
            for fk in range(5):
                va_q = q_folds == fk
                va_f = qf_flat == fk
                rb_f = Y_tr[~va_q].mean(axis=0, keepdims=True)
                yc_f = (Y_tr - rb_f).reshape(n_obs).astype(np.float64)
                Kv = K_tr[va_f]
                Kv64 = Kv.astype(np.float64)
                G_f = G - (Kv64.T @ Kv64)
                b_f = np.zeros(m_u, dtype=np.float64)
                tr_idx_f = np.flatnonzero(~va_f)
                for s0 in range(0, len(tr_idx_f), 4096):
                    sl = tr_idx_f[s0 : s0 + 4096]
                    b_f += K_tr[sl].astype(np.float64).T @ yc_f[sl]
                a_f = _safe_solve(G_f + lam * K_LL, b_f)
                P_oof[va_q] = np.clip((Kv @ a_f.astype(np.float32)).astype(np.float64).reshape(-1, M) + rb_f, 0.0, 1.0)
            oof_out[name] = P_oof
        del K_tr, K_te, K_LL, G

    del dr_tr, dr_te, dq_tr, dq_te
    return oof_out, preds_out


# =============================================================================
# VERIFIER O3: TEXTBOOK LOGISTIC REGRESSION (C=1.0, 0 TUNED HPs!)
# =============================================================================
def run_o3_pure_linear(
    Zt_list: list[np.ndarray],
    Ze_list: list[np.ndarray],
    Y_tr: np.ndarray,
    C_reg: float = 1.0,
    need_oof: bool = False,
) -> tuple[np.ndarray | None, np.ndarray]:
    N_tr, M = Y_tr.shape
    N_te = len(Ze_list[0])
    Zt = l2n(np.concatenate(Zt_list, axis=-1)) if len(Zt_list) > 1 else Zt_list[0]
    Ze = l2n(np.concatenate(Ze_list, axis=-1)) if len(Ze_list) > 1 else Ze_list[0]

    def _fit_pred(Zb, Yb, Zq):
        nb, nq = len(Zb), len(Zq)
        oh_b = np.tile(np.eye(M, dtype=np.float32)[None, :, :], (nb, 1, 1))
        oh_q = np.tile(np.eye(M, dtype=np.float32)[None, :, :], (nq, 1, 1))
        Xb = np.concatenate([Zb, oh_b], axis=-1).reshape(nb * M, -1)
        Xq = np.concatenate([Zq, oh_q], axis=-1).reshape(nq * M, -1)
        clf = LogisticRegression(C=C_reg, solver="lbfgs", max_iter=250).fit(Xb, (Yb.reshape(-1) >= 0.5).astype(int))
        return clf.predict_proba(Xq)[:, 1].reshape(nq, M)

    P_te = _fit_pred(Zt, Y_tr, Ze)
    if not need_oof:
        return None, P_te

    q_folds = np.arange(N_tr) % 5
    P_oof = np.zeros((N_tr, M), dtype=np.float64)
    for fk in range(5):
        va = q_folds == fk
        P_oof[va] = _fit_pred(Zt[~va], Y_tr[~va], Zt[va])
    return P_oof, P_te


# =============================================================================
# FOLD WORKER (ALL 7 SPLITS, ALL OCCAM TIERS + LEAK-FREE PROSPECTIVE CHECKS!)
# =============================================================================
def fold_worker(tag: str, sp: str, fi: int) -> dict[str, Any]:
    fdir, edir = FAST_CACHE / tag, EXTRA_CACHE / tag
    meta = json.loads((fdir / "meta.json").read_text())
    tr = np.asarray(meta["splits"][sp][fi][0], dtype=np.int64)
    te = np.asarray(meta["splits"][sp][fi][1], dtype=np.int64)
    Y = np.asarray(np.load(fdir / "Y.npy", mmap_mode="r"), dtype=np.float64)
    C = np.asarray(np.load(fdir / "C.npy", mmap_mode="r"), dtype=np.float64)
    Y_tr, C_tr, Y_te, C_te = Y[tr], C[tr], Y[te], C[te]
    n_tr, n_te, M = len(tr), len(te), int(meta["M"])

    # Exact honest realized & ex-ante billing per verifier family
    ans_tr = np.asarray(np.load(fdir / "qwen3_30b_a3b_ans_tok.npy", mmap_mode="r")[tr], dtype=np.float64)
    ans_te = np.asarray(np.load(fdir / "qwen3_30b_a3b_ans_tok.npy", mmap_mode="r")[te], dtype=np.float64)

    def _cost_tuple(sc_tup):
        ctr = fmc.compute_custom_scout_cost(tag, ans_tr, sc_tup)
        cte = fmc.compute_custom_scout_cost(tag, ans_te, sc_tup)
        vtr = np.broadcast_to(ctr.mean(axis=0, keepdims=True), (n_tr, M)).copy()
        vte = np.broadcast_to(ctr.mean(axis=0, keepdims=True), (n_te, M)).copy()
        return ctr, cte, vtr, vte

    c_emb_tr, c_emb_te = fmc.compute_emb4b_cost(tag, ans_tr), fmc.compute_emb4b_cost(tag, ans_te)
    v_emb_tr = np.broadcast_to(c_emb_tr.mean(axis=0, keepdims=True), (n_tr, M)).copy()
    v_emb_te = np.broadcast_to(c_emb_tr.mean(axis=0, keepdims=True), (n_te, M)).copy()
    c_1s3_tr, c_1s3_te, v_1s3_tr, v_1s3_te = _cost_tuple(("qwen3_30b_a3b",))
    c_1s4_tr, c_1s4_te, v_1s4_tr, v_1s4_te = _cost_tuple(("gemma4_26b_a4b",))
    c_2s7_tr, c_2s7_te, v_2s7_tr, v_2s7_te = _cost_tuple(("qwen36_35b_a3b", "gemma4_26b_a4b"))

    # --- STEP 1: 100% Training-Free Obs. 1 Query Retrieval ---
    emb = np.load(fdir / "emb4b.npy", mmap_mode="r")
    qe_tr_raw = np.asarray(emb[tr], dtype=np.float32)
    qe_te_raw = np.asarray(emb[te], dtype=np.float32)
    mu_e = qe_tr_raw.mean(0, keepdims=True)
    Qe_tr, Qe_te = l2n(qe_tr_raw - mu_e), l2n(qe_te_raw - mu_e)
    P_s1_emb_tr, C_s1_emb_tr, P_s1_emb_te, C_s1_emb_te = nw_step1_0train(Qe_tr, Qe_te, Y_tr, C_tr, tau=0.08)
    _, v_qe = fast_top_pca(Qe_tr, 192)
    Qe_c_tr, Qe_c_te = l2n(Qe_tr @ v_qe), l2n(Qe_te @ v_qe)

    r0_tr = norm_prob(np.asarray(np.load(fdir / "q3_r0.npy", mmap_mode="r")[tr]))
    r0_te = norm_prob(np.asarray(np.load(fdir / "q3_r0.npy", mmap_mode="r")[te]))
    qdr_key = "q3_r8.npy" if meta["has_q8"] else "q3_r4.npy"
    r4_tr = norm_prob(np.asarray(np.load(fdir / qdr_key, mmap_mode="r")[tr]))
    r4_te = norm_prob(np.asarray(np.load(fdir / qdr_key, mmap_mode="r")[te]))
    lo50 = int(round(r0_tr.shape[1] * 0.50))
    qm_tr_raw = np.hstack([np.sqrt(r0_tr[:, lo50:, :]).reshape(n_tr, -1), np.sqrt(r4_tr[:, lo50:, :]).reshape(n_tr, -1)])
    qm_te_raw = np.hstack([np.sqrt(r0_te[:, lo50:, :]).reshape(n_te, -1), np.sqrt(r4_te[:, lo50:, :]).reshape(n_te, -1)])
    mu_q = qm_tr_raw.mean(0, keepdims=True)
    sd_q = np.maximum(qm_tr_raw.std(0, keepdims=True), np.float32(1e-3))

    # Plain centered Hellinger (0 IDF exponent!)
    Qp_tr, Qp_te = l2n(qm_tr_raw - mu_q), l2n(qm_te_raw - mu_q)
    P_s1_pln_tr, C_s1_pln_tr, P_s1_pln_te, C_s1_pln_te = nw_step1_0train(Qp_tr, Qp_te, Y_tr, C_tr, tau=0.08)
    _, _, P_s1_plnst_te, C_s1_plnst_te = nw_step1_0train(Qp_tr, Qp_te, Y_tr, C_tr, self_tune_K=32)

    # Canonical IDF80 Step 1
    Qm_tr = l2n((qm_tr_raw - mu_q) / np.power(sd_q, np.float32(0.80)))
    Qm_te = l2n((qm_te_raw - mu_q) / np.power(sd_q, np.float32(0.80)))
    P_s1_moe_tr, C_s1_moe_tr, P_s1_moe_te, C_s1_moe_te = nw_step1_0train(Qm_tr, Qm_te, Y_tr, C_tr, tau=0.08)
    _, v_qm = fast_top_pca(Qm_tr, 192)
    Qm_c_tr, Qm_c_te = l2n(Qm_tr @ v_qm), l2n(Qm_te @ v_qm)
    del r0_tr, r0_te, r4_tr, r4_te, qm_tr_raw, qm_te_raw

    preds: dict[str, np.ndarray] = {}
    oof_store: dict[str, np.ndarray] = {}

    # =========================================================================
    # 1. FAIR EMB-4B CONTROLS (EXACT SAME STEP 2a + O0 / O1 / O2 / O3!)
    # =========================================================================
    er_tr = np.asarray(np.load(fdir / "emb4b_resp64.npy", mmap_mode="r")[tr], dtype=np.float32)
    er_te = np.asarray(np.load(fdir / "emb4b_resp64.npy", mmap_mode="r")[te], dtype=np.float32)
    ed_tr = (er_tr - l2n(qe_tr_raw)[:, None, :]).astype(np.float32)
    ed_te = (er_te - l2n(qe_te_raw)[:, None, :]).astype(np.float32)
    Z_eb_d_tr, Z_eb_d_te, _ = zca_dense_clean(ed_tr, ed_te, max_dim=320)
    Z_eb_r_tr, Z_eb_r_te, _ = zca_dense_clean(er_tr, er_te, max_dim=320)
    del er_tr, er_te, ed_tr, ed_te, qe_tr_raw, qe_te_raw

    # O0 PureNW on Emb-4B (single-pass fused!)
    eb_o0 = run_o0_bundle([Z_eb_d_tr], [Z_eb_d_te], Y_tr, ks=(32,), tau=0.08)
    preds["O0_Emb4B_Diff_All_K32"] = eb_o0["All_K32"]
    preds["O0_Emb4B_Diff_5050_K32"] = eb_o0["5050_K32"]
    preds["O0_Emb4B_Diff_5050_ST"] = eb_o0["5050_ST"]
    _, preds["O0_Emb4B_Resp_5050_ST"] = run_o0_pure_nw([Z_eb_r_tr], [Z_eb_r_te], Y_tr, K=32, self_tune=True, mode="5050")

    # O1 NCA on Emb-4B
    oof_eb_nca, preds["O1_Emb4B_Diff_NCA"] = run_o1_nca_metric_knn([Z_eb_d_tr], [Z_eb_d_te], Y_tr, need_oof=True)
    oof_store["O1_Emb4B_Diff_NCA"] = oof_eb_nca
    _, preds["O1_Emb4B_Diff_NCA_WzWq"] = run_o1_nca_metric_knn([Z_eb_d_tr], [Z_eb_d_te], Y_tr, Qt=Qe_c_tr, Qe=Qe_c_te, learn_q=True)

    # O2 Pure1Kernel on Emb-4B
    oof_k, pk = run_o2_pure1kernel_bundle(
        [Z_eb_d_tr], [Z_eb_d_te], Y_tr, Qt=Qe_tr, Qe=Qe_te,
        specs=[
            ("O2_Emb4B_Diff_R_Unit",  "R",  1.0,      None,     1.0, False),
            ("O2_Emb4B_Diff_QR_Unit", "QR", 1.0,      1.0,      1.0, True),
            ("O2_Emb4B_Diff_QR_Med",  "QR", "median", "median", 1.0, False),
            ("O2_Emb4B_Diff_QR_G15",  "QR", 1.5,      1.5,      3.0, False),
        ],
    )
    preds.update(pk)
    oof_store.update(oof_k)
    _, pk_r = run_o2_pure1kernel_bundle(
        [Z_eb_r_tr], [Z_eb_r_te], Y_tr, Qt=Qe_tr, Qe=Qe_te,
        specs=[("O2_Emb4B_Resp_QR_Unit", "QR", 1.0, 1.0, 1.0, False)],
    )
    preds.update(pk_r)

    # O3 PureLinear on Emb-4B
    _, preds["O3_Emb4B_Diff_Lin"] = run_o3_pure_linear([Z_eb_d_tr], [Z_eb_d_te], Y_tr, C_reg=1.0)
    del Z_eb_d_tr, Z_eb_d_te, Z_eb_r_tr, Z_eb_r_te
    gc.collect()

    # =========================================================================
    # 2. STEP 2a: ULTRA-CLEAN 0-LABEL F1 / F2 / F3 FOR ALL 3 SCOUTS
    # =========================================================================
    reps: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    for sc in SCOUTS:
        sm = meta["scouts"][sc]
        L, l_base, l_max = sm["L"], sm["l_lo"], sm["l_deep_hi"]
        lo52 = max(l_base, int(round(L * 0.52))) - l_base
        hi94 = min(l_max, max(lo52 + l_base + 1, int(round(L * 0.94)))) - l_base

        bd_p = fdir / f"{sc}_body_deep_p.npy"
        ed_p = edir / f"{sc}_e16_deep_p.npy"

        f1_tr, f1_te = zca_chunked_from_mmap([(bd_p, lo52, hi94)], tr, te, M, max_dim=320)
        f2_tr, f2_te = zca_chunked_from_mmap([(bd_p, lo52, hi94), (ed_p, lo52, hi94)], tr, te, M, max_dim=320)

        hb_tr = np.asarray(np.load(fdir / f"{sc}_H_body_50_92.npy", mmap_mode="r")[tr], dtype=np.float32)
        hb_te = np.asarray(np.load(fdir / f"{sc}_H_body_50_92.npy", mmap_mode="r")[te], dtype=np.float32)
        f3_tr, f3_te = append_entropy_equal_scale(f2_tr, f2_te, hb_tr, hb_te)

        # Standalone Obs. 2a negative-entropy signal (0 HPs, 0 learned params)
        if sc in ("qwen3_30b_a3b", "gemma4_26b_a4b"):
            h_mu = hb_tr.mean(axis=0, keepdims=True)
            h_sd = np.maximum((hb_tr - h_mu).std(axis=(0, 1), keepdims=True), np.float32(1e-4))
            short_s = "Q3" if sc == "qwen3_30b_a3b" else "G4"
            preds[f"Obs2a_NegEnt_{short_s}"] = expit(-(hb_te - h_mu) / h_sd).astype(np.float64)

        reps[sc] = {"F1": (f1_tr, f1_te), "F2": (f2_tr, f2_te), "F3": (f3_tr, f3_te)}
        gc.collect()

    combos_all = [
        ("1MoE_Q3",     ["qwen3_30b_a3b"]),
        ("1MoE_Q36",    ["qwen36_35b_a3b"]),
        ("1MoE_G4",     ["gemma4_26b_a4b"]),
        ("2MoE_Q36+G4", ["qwen36_35b_a3b", "gemma4_26b_a4b"]),
        ("2MoE_Q3+G4",  ["qwen3_30b_a3b", "gemma4_26b_a4b"]),
    ]
    combos_core = [
        ("1MoE_Q3",     ["qwen3_30b_a3b"]),
        ("1MoE_G4",     ["gemma4_26b_a4b"]),
        ("2MoE_Q36+G4", ["qwen36_35b_a3b", "gemma4_26b_a4b"]),
    ]

    # =========================================================================
    # 3. VERIFIER O0: 100% TRAINING-FREE PURE NW (F1, F2, F3 — FUSED SINGLE PASS!)
    # =========================================================================
    for cname, scs in combos_all:
        Zt_f1, Ze_f1 = [reps[s]["F1"][0] for s in scs], [reps[s]["F1"][1] for s in scs]
        Zt_f2, Ze_f2 = [reps[s]["F2"][0] for s in scs], [reps[s]["F2"][1] for s in scs]

        # F1_Body (1 matmul pass!)
        b_f1 = run_o0_bundle(Zt_f1, Ze_f1, Y_tr, ks=(32,), tau=0.08)
        preds[f"O0_F1_{cname}_All_K32"] = b_f1["All_K32"]
        preds[f"O0_F1_{cname}_5050_K32"] = b_f1["5050_K32"]
        preds[f"O0_F1_{cname}_5050_ST"] = b_f1["5050_ST"]

        # F2_BodyEnd (1 matmul pass for K=16, K=32, All, 50/50, SelfTune!)
        b_f2 = run_o0_bundle(Zt_f2, Ze_f2, Y_tr, ks=(16, 32), tau=0.08)
        preds[f"O0_F2_{cname}_All_K16"] = b_f2["All_K16"]
        preds[f"O0_F2_{cname}_All_K32"] = b_f2["All_K32"]
        preds[f"O0_F2_{cname}_5050_K16"] = b_f2["5050_K16"]
        preds[f"O0_F2_{cname}_5050_K32"] = b_f2["5050_K32"]
        preds[f"O0_F2_{cname}_5050_ST"] = b_f2["5050_ST"]

        # Unweighted Query + Response cosine (1 matmul pass!)
        b_f2q = run_o0_bundle(Zt_f2, Ze_f2, Y_tr, ks=(32,), tau=0.08, Qt=Qm_tr, Qe=Qm_te)
        preds[f"O0_F2_{cname}_QR_K32"] = b_f2q["5050_K32"]
        preds[f"O0_F2_{cname}_QR_ST"] = b_f2q["5050_ST"]

        # OOF strictly for the 3 prospective O0 models (self-tune!)
        if cname in ("1MoE_Q3", "1MoE_G4", "2MoE_Q36+G4"):
            oof_st, _ = run_o0_pure_nw(Zt_f2, Ze_f2, Y_tr, K=32, self_tune=True, mode="5050", need_oof=True)
            oof_store[f"O0_F2_{cname}_5050_ST"] = oof_st

    for cname, scs in combos_core:
        Zt_f3, Ze_f3 = [reps[s]["F3"][0] for s in scs], [reps[s]["F3"][1] for s in scs]
        _, preds[f"O0_F3_{cname}_5050_ST"] = run_o0_pure_nw(Zt_f3, Ze_f3, Y_tr, K=32, self_tune=True, mode="5050")

    # =========================================================================
    # 4. VERIFIER O1: NCA DIFFERENTIABLE kNN (ONE SINGLE LINEAR MATRIX W!)
    # =========================================================================
    for cname, scs in combos_core:
        Zt_f1, Ze_f1 = [reps[s]["F1"][0] for s in scs], [reps[s]["F1"][1] for s in scs]
        _, preds[f"O1_F1_{cname}_NCA"] = run_o1_nca_metric_knn(Zt_f1, Ze_f1, Y_tr)

    for cname, scs in combos_all:
        Zt_f2, Ze_f2 = [reps[s]["F2"][0] for s in scs], [reps[s]["F2"][1] for s in scs]
        need_o1 = cname in ("1MoE_G4", "2MoE_Q36+G4", "2MoE_Q3+G4")
        oof_n, p_n = run_o1_nca_metric_knn(Zt_f2, Ze_f2, Y_tr, need_oof=need_o1)
        preds[f"O1_F2_{cname}_NCA"] = p_n
        if need_o1:
            oof_store[f"O1_F2_{cname}_NCA"] = oof_n

        # Query-conditioned Wz + Wq
        _, preds[f"O1_F2_{cname}_NCA_WzWq"] = run_o1_nca_metric_knn(Zt_f2, Ze_f2, Y_tr, Qt=Qm_c_tr, Qe=Qm_c_te, learn_q=True)

        if cname in ("1MoE_Q3", "1MoE_G4", "2MoE_Q36+G4"):
            _, preds[f"O1_F2_{cname}_NCA_FixQ"] = run_o1_nca_metric_knn(Zt_f2, Ze_f2, Y_tr, Qt=Qm_tr, Qe=Qm_te, learn_q=False)
        if cname == "2MoE_Q36+G4":
            _, preds["O1_F2_2MoE_Q36+G4_NCA_AllBank"] = run_o1_nca_metric_knn(Zt_f2, Ze_f2, Y_tr, mode="all")
            _, preds["O1_F2_2MoE_Q36+G4_NCA_STInf"] = run_o1_nca_metric_knn(Zt_f2, Ze_f2, Y_tr, self_tune_inf=True)

    for cname, scs in combos_core:
        Zt_f3, Ze_f3 = [reps[s]["F3"][0] for s in scs], [reps[s]["F3"][1] for s in scs]
        _, preds[f"O1_F3_{cname}_NCA"] = run_o1_nca_metric_knn(Zt_f3, Ze_f3, Y_tr)

    # =========================================================================
    # 5. VERIFIER O2: ONE PURE SINGLE-KERNEL SIMILARITY SOLVER
    # =========================================================================
    for cname, scs in combos_all:
        Zt_f1, Ze_f1 = [reps[s]["F1"][0] for s in scs], [reps[s]["F1"][1] for s in scs]
        f1_specs = [
            (f"O2_F1_{cname}_R_Unit",  "R",  1.0, None, 1.0, False),
            (f"O2_F1_{cname}_QR_Unit", "QR", 1.0, 1.0,  1.0, cname in ("1MoE_G4", "2MoE_Q36+G4")),
        ]
        if cname in ("1MoE_Q3", "1MoE_G4", "2MoE_Q36+G4"):
            f1_specs.append((f"O2_F1_{cname}_QR_Med", "QR", "median", "median", 1.0, False))
        oof_k, pk = run_o2_pure1kernel_bundle(Zt_f1, Ze_f1, Y_tr, Qt=Qm_tr, Qe=Qm_te, specs=f1_specs)
        preds.update(pk)
        oof_store.update(oof_k)

        Zt_f2, Ze_f2 = [reps[s]["F2"][0] for s in scs], [reps[s]["F2"][1] for s in scs]
        f2_specs = [
            (f"O2_F2_{cname}_R_Unit",  "R",  1.0,      None,     1.0, cname in ("1MoE_Q3", "1MoE_G4", "2MoE_Q36+G4")),
            (f"O2_F2_{cname}_QR_Unit", "QR", 1.0,      1.0,      1.0, cname in ("1MoE_Q3", "1MoE_G4", "2MoE_Q36+G4", "2MoE_Q3+G4")),
            (f"O2_F2_{cname}_QR_Med",  "QR", "median", "median", 1.0, cname in ("1MoE_G4", "2MoE_Q36+G4", "2MoE_Q3+G4")),
            (f"O2_F2_{cname}_QR_G15",  "QR", 1.5,      1.5,      3.0, cname == "2MoE_Q36+G4"),
        ]
        if cname in ("1MoE_Q3", "1MoE_G4", "2MoE_Q36+G4"):
            f2_specs.append((f"O2_F2_{cname}_R_Med", "R", "median", None, 1.0, False))
            f2_specs.append((f"O2_F2_{cname}_R_G15", "R", 1.5,      None, 3.0, False))
        oof_k, pk = run_o2_pure1kernel_bundle(Zt_f2, Ze_f2, Y_tr, Qt=Qm_tr, Qe=Qm_te, specs=f2_specs)
        preds.update(pk)
        oof_store.update(oof_k)

        # True 0-HP end-to-end check: plain centered query Qp (no IDF80!) + Unit kernel!
        if cname == "2MoE_Q36+G4":
            oof_p, pk_p = run_o2_pure1kernel_bundle(
                Zt_f2, Ze_f2, Y_tr, Qt=Qp_tr, Qe=Qp_te,
                specs=[("O2_F2_2MoE_Q36+G4_QR_Unit_PlainQ", "QR", 1.0, 1.0, 1.0, True)],
            )
            preds.update(pk_p)
            oof_store.update(oof_p)

    for cname, scs in combos_core:
        Zt_f3, Ze_f3 = [reps[s]["F3"][0] for s in scs], [reps[s]["F3"][1] for s in scs]
        _, pk = run_o2_pure1kernel_bundle(
            Zt_f3, Ze_f3, Y_tr, Qt=Qm_tr, Qe=Qm_te,
            specs=[(f"O2_F3_{cname}_QR_Unit", "QR", 1.0, 1.0, 1.0, False)],
        )
        preds.update(pk)

    # =========================================================================
    # 6. VERIFIER O3: PURE LOGISTIC REGRESSION (C=1.0, 0 TUNED HPs!)
    # =========================================================================
    for cname, scs in combos_all:
        Zt_f1, Ze_f1 = [reps[s]["F1"][0] for s in scs], [reps[s]["F1"][1] for s in scs]
        Zt_f2, Ze_f2 = [reps[s]["F2"][0] for s in scs], [reps[s]["F2"][1] for s in scs]
        _, preds[f"O3_F1_{cname}_Lin"] = run_o3_pure_linear(Zt_f1, Ze_f1, Y_tr, C_reg=1.0)
        need_o3 = cname in ("1MoE_Q3", "1MoE_G4", "2MoE_Q36+G4")
        oof_l, p_l = run_o3_pure_linear(Zt_f2, Ze_f2, Y_tr, C_reg=1.0, need_oof=need_o3)
        preds[f"O3_F2_{cname}_Lin"] = p_l
        if need_o3:
            oof_store[f"O3_F2_{cname}_Lin"] = oof_l

    for cname, scs in combos_core:
        Zt_f3, Ze_f3 = [reps[s]["F3"][0] for s in scs], [reps[s]["F3"][1] for s in scs]
        _, preds[f"O3_F3_{cname}_Lin"] = run_o3_pure_linear(Zt_f3, Ze_f3, Y_tr, C_reg=1.0)

    del reps
    gc.collect()

    # =========================================================================
    # 7. PROSPECTIVE LEAK-FREE FROZEN POLICY EVALUATION (SELECTED STRICTLY ON tr!)
    # =========================================================================
    prosp: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    prosp_specs = [
        ("Step1_TF_MoE_Plain_T1",         P_s1_pln_tr, C_s1_pln_tr, P_s1_pln_te, C_s1_pln_te, None, None, c_1s3_tr, c_1s3_te, v_1s3_tr, v_1s3_te, "pre"),
        ("Step1_TF_MoE_IDF80_T1",         P_s1_moe_tr, C_s1_moe_tr, P_s1_moe_te, C_s1_moe_te, None, None, c_1s3_tr, c_1s3_te, v_1s3_tr, v_1s3_te, "pre"),
        ("O1_Emb4B_NCA_T2",               P_s1_emb_tr, C_s1_emb_tr, P_s1_emb_te, C_s1_emb_te, oof_store["O1_Emb4B_Diff_NCA"], preds["O1_Emb4B_Diff_NCA"], c_emb_tr, c_emb_te, v_emb_tr, v_emb_te, "eu_t2"),
        ("O2_Emb4B_QR_Unit_T2",           P_s1_emb_tr, C_s1_emb_tr, P_s1_emb_te, C_s1_emb_te, oof_store["O2_Emb4B_Diff_QR_Unit"], preds["O2_Emb4B_Diff_QR_Unit"], c_emb_tr, c_emb_te, v_emb_tr, v_emb_te, "eu_t2"),
        ("O0_F2_1MoE_Q3_ST_T2",           P_s1_moe_tr, C_s1_moe_tr, P_s1_moe_te, C_s1_moe_te, oof_store["O0_F2_1MoE_Q3_5050_ST"], preds["O0_F2_1MoE_Q3_5050_ST"], c_1s3_tr, c_1s3_te, v_1s3_tr, v_1s3_te, "eu_t2"),
        ("O0_F2_1MoE_G4_ST_T3",           P_s1_moe_tr, C_s1_moe_tr, P_s1_moe_te, C_s1_moe_te, oof_store["O0_F2_1MoE_G4_5050_ST"], preds["O0_F2_1MoE_G4_5050_ST"], c_1s4_tr, c_1s4_te, v_1s4_tr, v_1s4_te, "dyn_t3"),
        ("O0_F2_2MoE_Q36+G4_ST_T3",       P_s1_moe_tr, C_s1_moe_tr, P_s1_moe_te, C_s1_moe_te, oof_store["O0_F2_2MoE_Q36+G4_5050_ST"], preds["O0_F2_2MoE_Q36+G4_5050_ST"], c_2s7_tr, c_2s7_te, v_2s7_tr, v_2s7_te, "dyn_t3"),
        ("O1_F2_1MoE_G4_NCA_T2",          P_s1_moe_tr, C_s1_moe_tr, P_s1_moe_te, C_s1_moe_te, oof_store["O1_F2_1MoE_G4_NCA"], preds["O1_F2_1MoE_G4_NCA"], c_1s4_tr, c_1s4_te, v_1s4_tr, v_1s4_te, "eu_t2"),
        ("O1_F2_1MoE_G4_NCA_T3",          P_s1_moe_tr, C_s1_moe_tr, P_s1_moe_te, C_s1_moe_te, oof_store["O1_F2_1MoE_G4_NCA"], preds["O1_F2_1MoE_G4_NCA"], c_1s4_tr, c_1s4_te, v_1s4_tr, v_1s4_te, "dyn_t3"),
        ("O1_F2_2MoE_Q36+G4_NCA_T2",      P_s1_moe_tr, C_s1_moe_tr, P_s1_moe_te, C_s1_moe_te, oof_store["O1_F2_2MoE_Q36+G4_NCA"], preds["O1_F2_2MoE_Q36+G4_NCA"], c_2s7_tr, c_2s7_te, v_2s7_tr, v_2s7_te, "eu_t2"),
        ("O1_F2_2MoE_Q36+G4_NCA_T3",      P_s1_moe_tr, C_s1_moe_tr, P_s1_moe_te, C_s1_moe_te, oof_store["O1_F2_2MoE_Q36+G4_NCA"], preds["O1_F2_2MoE_Q36+G4_NCA"], c_2s7_tr, c_2s7_te, v_2s7_tr, v_2s7_te, "dyn_t3"),
        ("O1_F2_2MoE_Q3+G4_NCA_T3",       P_s1_moe_tr, C_s1_moe_tr, P_s1_moe_te, C_s1_moe_te, oof_store["O1_F2_2MoE_Q3+G4_NCA"], preds["O1_F2_2MoE_Q3+G4_NCA"], c_2s7_tr, c_2s7_te, v_2s7_tr, v_2s7_te, "dyn_t3"),
        ("O2_F1_1MoE_G4_QR_Unit_T3",      P_s1_moe_tr, C_s1_moe_tr, P_s1_moe_te, C_s1_moe_te, oof_store["O2_F1_1MoE_G4_QR_Unit"], preds["O2_F1_1MoE_G4_QR_Unit"], c_1s4_tr, c_1s4_te, v_1s4_tr, v_1s4_te, "dyn_t3"),
        ("O2_F2_1MoE_Q3_QR_Unit_T3",      P_s1_moe_tr, C_s1_moe_tr, P_s1_moe_te, C_s1_moe_te, oof_store["O2_F2_1MoE_Q3_QR_Unit"], preds["O2_F2_1MoE_Q3_QR_Unit"], c_1s3_tr, c_1s3_te, v_1s3_tr, v_1s3_te, "dyn_t3"),
        ("O2_F2_1MoE_G4_QR_Unit_T2",      P_s1_moe_tr, C_s1_moe_tr, P_s1_moe_te, C_s1_moe_te, oof_store["O2_F2_1MoE_G4_QR_Unit"], preds["O2_F2_1MoE_G4_QR_Unit"], c_1s4_tr, c_1s4_te, v_1s4_tr, v_1s4_te, "eu_t2"),
        ("O2_F2_1MoE_G4_QR_Unit_T3",      P_s1_moe_tr, C_s1_moe_tr, P_s1_moe_te, C_s1_moe_te, oof_store["O2_F2_1MoE_G4_QR_Unit"], preds["O2_F2_1MoE_G4_QR_Unit"], c_1s4_tr, c_1s4_te, v_1s4_tr, v_1s4_te, "dyn_t3"),
        ("O2_F2_2MoE_Q36+G4_R_Unit_T3",   P_s1_moe_tr, C_s1_moe_tr, P_s1_moe_te, C_s1_moe_te, oof_store["O2_F2_2MoE_Q36+G4_R_Unit"], preds["O2_F2_2MoE_Q36+G4_R_Unit"], c_2s7_tr, c_2s7_te, v_2s7_tr, v_2s7_te, "dyn_t3"),
        ("O2_F2_2MoE_Q36+G4_QR_Unit_T2",  P_s1_moe_tr, C_s1_moe_tr, P_s1_moe_te, C_s1_moe_te, oof_store["O2_F2_2MoE_Q36+G4_QR_Unit"], preds["O2_F2_2MoE_Q36+G4_QR_Unit"], c_2s7_tr, c_2s7_te, v_2s7_tr, v_2s7_te, "eu_t2"),
        ("O2_F2_2MoE_Q36+G4_QR_Unit_T3",  P_s1_moe_tr, C_s1_moe_tr, P_s1_moe_te, C_s1_moe_te, oof_store["O2_F2_2MoE_Q36+G4_QR_Unit"], preds["O2_F2_2MoE_Q36+G4_QR_Unit"], c_2s7_tr, c_2s7_te, v_2s7_tr, v_2s7_te, "dyn_t3"),
        ("O2_F2_2MoE_Q36+G4_QR_Med_T3",   P_s1_moe_tr, C_s1_moe_tr, P_s1_moe_te, C_s1_moe_te, oof_store["O2_F2_2MoE_Q36+G4_QR_Med"], preds["O2_F2_2MoE_Q36+G4_QR_Med"], c_2s7_tr, c_2s7_te, v_2s7_tr, v_2s7_te, "dyn_t3"),
        ("O2_F2_2MoE_Q36+G4_QR_G15_T3",   P_s1_moe_tr, C_s1_moe_tr, P_s1_moe_te, C_s1_moe_te, oof_store["O2_F2_2MoE_Q36+G4_QR_G15"], preds["O2_F2_2MoE_Q36+G4_QR_G15"], c_2s7_tr, c_2s7_te, v_2s7_tr, v_2s7_te, "dyn_t3"),
        ("O2_F2_2MoE_Q36+G4_PlainQ_T3",   P_s1_pln_tr, C_s1_pln_tr, P_s1_pln_te, C_s1_pln_te, oof_store["O2_F2_2MoE_Q36+G4_QR_Unit_PlainQ"], preds["O2_F2_2MoE_Q36+G4_QR_Unit_PlainQ"], c_2s7_tr, c_2s7_te, v_2s7_tr, v_2s7_te, "dyn_t3"),
        ("O2_F2_2MoE_Q3+G4_QR_Unit_T3",   P_s1_moe_tr, C_s1_moe_tr, P_s1_moe_te, C_s1_moe_te, oof_store["O2_F2_2MoE_Q3+G4_QR_Unit"], preds["O2_F2_2MoE_Q3+G4_QR_Unit"], c_2s7_tr, c_2s7_te, v_2s7_tr, v_2s7_te, "dyn_t3"),
        ("O3_F2_2MoE_Q36+G4_Lin_T3",      P_s1_moe_tr, C_s1_moe_tr, P_s1_moe_te, C_s1_moe_te, oof_store["O3_F2_2MoE_Q36+G4_Lin"], preds["O3_F2_2MoE_Q36+G4_Lin"], c_2s7_tr, c_2s7_te, v_2s7_tr, v_2s7_te, "dyn_t3"),
    ]
    for pname, ps1_o, cs1_o, ps1_t, cs1_t, pv_o, pv_t, ctr, cte, vtr, vte, fam in prosp_specs:
        pol50, pol100 = r2.select_prospective_policies(Y_tr, C_tr, ctr, ps1_o, cs1_o, pv_o, vtr, fam)
        prosp[pname] = {}
        for bname, pol in [("50bs", pol50), ("100bs", pol100)]:
            yt, ct, clt, _, _, _ = r2.eval_frozen_policy(Y_te, C_te, cte, ps1_t, cs1_t, pv_t, vte, pol)
            prosp[pname][bname] = {"y": yt, "c": ct, "calls": clt}

    return {
        "te": te,
        "P_s1_emb": P_s1_emb_te, "C_s1_emb": C_s1_emb_te,
        "P_s1_pln": P_s1_pln_te, "C_s1_pln": C_s1_pln_te,
        "P_s1_plnst": P_s1_plnst_te, "C_s1_plnst": C_s1_plnst_te,
        "P_s1_moe": P_s1_moe_te, "C_s1_moe": C_s1_moe_te,
        "V_emb": v_emb_te, "V_1s3": v_1s3_te, "V_1s4": v_1s4_te, "V_2s7": v_2s7_te,
        "preds": preds,
        "prosp": prosp,
    }


# =============================================================================
# BONUS CHECK: ZERO-LABEL LOMO NEWCOMER ONBOARDING (Gemma-3-27B & GPT-4!)
# =============================================================================
def lomo_split_worker(tag: str, sp: str) -> dict[str, Any]:
    """Zero-Label Leave-One-Model-Out Onboarding on OpenSpec (m_new=2, Gemma-3-27B)
    and RB-2000 Full-6 (m_new=5, GPT-4).
    Strictly ZERO labels on newcomer m_new! Only subtracts unlabeled newcomer mean z_bar_new on tr,
    applies seen-only 0-label ZCA, and tests O0_PureNW_ST, O1_NCA_MetricKNN (trained ONLY on seen!),
    O2_Pure1Kernel_R_Unit (fitted ONLY on seen!), and O3_PureLinear (shared w fitted ONLY on seen!).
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

    # Load raw F2 Hellinger arrays for scouts + Emb4B_Diff (small benchmarks: N<=2000!)
    emb_q = np.asarray(np.load(fdir / "emb4b.npy", mmap_mode="r"), dtype=np.float32)
    emb_r = np.asarray(np.load(fdir / "emb4b_resp64.npy", mmap_mode="r"), dtype=np.float32)
    emb_d = (emb_r - l2n(emb_q)[:, None, :]).astype(np.float32)

    r0 = norm_prob(np.asarray(np.load(fdir / "q3_r0.npy", mmap_mode="r")))
    qdr_key = "q3_r8.npy" if meta["has_q8"] else "q3_r4.npy"
    r4 = norm_prob(np.asarray(np.load(fdir / qdr_key, mmap_mode="r")))
    lo50 = int(round(r0.shape[1] * 0.50))
    qm_raw = np.hstack([np.sqrt(r0[:, lo50:, :]).reshape(N, -1), np.sqrt(r4[:, lo50:, :]).reshape(N, -1)])
    del r0, r4

    f2_raw: dict[str, np.ndarray] = {}
    for sc in SCOUTS:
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

    # Reference Step-1 accuracies: without newcomer vs oracle-supervised with newcomer
    acc_no_new_l, acc_sup_l = [], []
    te_all = np.concatenate([np.asarray(te, dtype=np.int64) for _, te in folds])
    y_new_ev = (Y[te_all, m_new] >= 0.5).astype(int)

    q_folds_prep = []
    for tr_raw, te_raw in folds:
        tr, te = np.asarray(tr_raw, dtype=np.int64), np.asarray(te_raw, dtype=np.int64)
        muq = qm_raw[tr].mean(0, keepdims=True)
        sdq = np.maximum(qm_raw[tr].std(0, keepdims=True), np.float32(1e-3))
        Qmt = l2n((qm_raw[tr] - muq) / np.power(sdq, np.float32(0.80)))
        Qme = l2n((qm_raw[te] - muq) / np.power(sdq, np.float32(0.80)))
        mue = emb_q[tr].mean(0, keepdims=True)
        Qet, Qee = l2n(emb_q[tr] - mue), l2n(emb_q[te] - mue)
        _, _, P_sup, _ = nw_step1_0train(Qmt, Qme, Y[tr], C[tr], tau=0.08)
        acc_sup_l.append(Y[te][np.arange(len(te)), P_sup.argmax(1)])
        ch_no = np.asarray(seen)[P_sup[:, seen].argmax(1)]
        acc_no_new_l.append(Y[te][np.arange(len(te)), ch_no])
        q_folds_prep.append((tr, te, Qmt, Qme, Qet, Qee))

    no_new_acc = round(float(np.concatenate(acc_no_new_l).mean() * 100.0), 2)
    sup_acc = round(float(np.concatenate(acc_sup_l).mean() * 100.0), 2)

    backbone_specs = [
        ("Emb4B_Diff", [emb_d], "emb"),
        ("1MoE_Q3",    [f2_raw["qwen3_30b_a3b"]], "moe"),
        ("1MoE_G4",    [f2_raw["gemma4_26b_a4b"]], "moe"),
        ("2MoE_Q36+G4",[f2_raw["qwen36_35b_a3b"], f2_raw["gemma4_26b_a4b"]], "moe"),
        ("2MoE_Q3+G4", [f2_raw["qwen3_30b_a3b"], f2_raw["gemma4_26b_a4b"]], "moe"),
    ]

    methods_out: dict[str, dict[str, float]] = {}
    for bname, arr_list, qtype in backbone_specs:
        # Track 4 Occam verifiers per backbone
        v_names = ["O0_PureNW_ST", "O1_NCA_MetricKNN", "O2_Pure1Kernel_R_Unit", "O3_PureLinear"]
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
                Zs_t, _, (_, proj) = zca_dense_clean(Xs_tr, Xs_te, max_dim=320)
                mu_new = arr[tr, m_new].mean(axis=0, keepdims=True).astype(np.float32)
                Zn_t = l2n((arr[tr, m_new].astype(np.float32) - mu_new) @ proj)
                Zn_e = l2n((arr[te, m_new].astype(np.float32) - mu_new) @ proj)
                Zs_tr_l.append(Zs_t)
                Zn_tr_l.append(Zn_t)
                Zn_te_l.append(Zn_e)

            Zs_cat = l2n(np.concatenate(Zs_tr_l, axis=-1)) if len(Zs_tr_l) > 1 else Zs_tr_l[0]
            Zn_tr_cat = l2n(np.concatenate(Zn_tr_l, axis=-1)) if len(Zn_tr_l) > 1 else Zn_tr_l[0]
            Zn_te_cat = l2n(np.concatenate(Zn_te_l, axis=-1)) if len(Zn_te_l) > 1 else Zn_te_l[0]
            Zsf = Zs_cat.reshape(N_tr * S, -1)

            def _record(vn: str, p_te_v: np.ndarray, p_cal_tr: np.ndarray):
                te_preds[vn].append(p_te_v)
                if len(np.unique(y_new_tr_b)) == 2:
                    cal_aucs[vn].append(roc_auc_score(y_new_tr_b, p_cal_tr) * 100.0)
                # Zero-roll Step-1 routing with seen true labels + newcomer zero-label pseudo-labels!
                Y_aug = Y[tr].copy()
                Y_aug[:, m_new] = np.clip(p_cal_tr, 0.0, 1.0)
                _, _, P_rt, _ = nw_step1_0train(Qt_u, Qe_u, Y_aug, C[tr], tau=0.08)
                rt_accs[vn].append(Y[te][np.arange(N_te), P_rt.argmax(1)])

            # 1) O0_PureNW_ST (0-train, 0-label newcomer, 1 HP K=32)
            sr_te = Zn_te_cat @ Zsf.T
            sr_tr = Zn_tr_cat @ Zsf.T
            for i in range(N_tr):
                sr_tr[i, i * S : (i + 1) * S] = -1e9
            _record(
                "O0_PureNW_ST",
                topk_nw_vote(sr_te, y_seen_f, 32, self_tune=True),
                topk_nw_vote(sr_tr, y_seen_f, 32, self_tune=True),
            )

            # 2) O1_NCA_MetricKNN (ONE linear W trained ONLY on seen models, pure kNN vote!)
            Wz, _ = _train_nca_linear_projection(
                Zs_cat, Y_seen_tr, rank=128, tau=0.08, reg=1e-3, steps=220, lr=5e-3, bs=128
            )
            Usf = l2n(Zsf @ Wz.T)
            Un_tr = l2n(Zn_tr_cat @ Wz.T)
            Un_te = l2n(Zn_te_cat @ Wz.T)
            su_te = Un_te @ Usf.T
            su_tr = Un_tr @ Usf.T
            for i in range(N_tr):
                su_tr[i, i * S : (i + 1) * S] = -1e9
            _record(
                "O1_NCA_MetricKNN",
                topk_nw_vote(su_te, y_seen_f, 32, tau=0.08, self_tune=False),
                topk_nw_vote(su_tr, y_seen_f, 32, tau=0.08, self_tune=False),
            )

            # 3) O2_Pure1Kernel_R_Unit (0-HP pure response kernel fitted ONLY on seen models!)
            n_obs_s = N_tr * S
            m_u = min(1600, n_obs_s)
            rng_l = np.random.default_rng(42)
            land = np.arange(n_obs_s) if n_obs_s <= m_u else np.sort(rng_l.choice(n_obs_s, size=m_u, replace=False))
            ZL = Zsf[land]
            K_s = np.exp(-np.sqrt(np.maximum(np.float32(2.0) - np.float32(2.0) * (Zsf @ ZL.T), np.float32(0.0))))
            K_nte = np.exp(-np.sqrt(np.maximum(np.float32(2.0) - np.float32(2.0) * (Zn_te_cat @ ZL.T), np.float32(0.0))))
            K_ntr = np.exp(-np.sqrt(np.maximum(np.float32(2.0) - np.float32(2.0) * (Zn_tr_cat @ ZL.T), np.float32(0.0))))
            K_LL = K_s[land, :].astype(np.float64)
            K_LL = 0.5 * (K_LL + K_LL.T)
            K_s64 = K_s.astype(np.float64)
            G_s = K_s64.T @ K_s64
            G_s = 0.5 * (G_s + G_s.T)
            rb_s = Y_seen_tr.mean(axis=0, keepdims=True)
            yc_s = (Y_seen_tr - rb_s).reshape(n_obs_s).astype(np.float64)
            I_l = np.eye(len(land), dtype=np.float64)
            def _lomo_solve(A_m, rhs_v):
                A_sym = 0.5 * (A_m + A_m.T)
                for jit in (1e-3, 1e-2, 1e-1, 1.0):
                    try:
                        return cho_solve(cho_factor(A_sym + jit * I_l, overwrite_a=False), rhs_v)
                    except np.linalg.LinAlgError:
                        continue
                return np.linalg.lstsq(A_sym + 1e-2 * I_l, rhs_v, rcond=None)[0]
            a_s = _lomo_solve(G_s + 1.0 * K_LL, K_s64.T @ yc_s).astype(np.float32)
            # Note: zero-label newcomer uses overall seen mean `Y_seen_tr.mean()` as neutral prior
            p_k_te = np.clip((K_nte @ a_s).astype(np.float64) + float(Y_seen_tr.mean()), 0.0, 1.0)
            # Query-grouped 5-fold OOF for probe calibration on tr (strictly leak-free!)
            p_k_tr = np.zeros(N_tr, dtype=np.float64)
            q_fl = np.arange(N_tr) % 5
            qf_s = np.repeat(q_fl, S)
            for fk in range(5):
                va_q = q_fl == fk
                va_f = qf_s == fk
                Kv64 = K_s64[va_f]
                rb_f = Y_seen_tr[~va_q].mean(axis=0, keepdims=True)
                yc_f = (Y_seen_tr - rb_f).reshape(n_obs_s).astype(np.float64)
                a_f = _lomo_solve(G_s - (Kv64.T @ Kv64) + 1.0 * K_LL, K_s64[~va_f].T @ yc_f[~va_f]).astype(np.float32)
                p_k_tr[va_q] = np.clip((K_ntr[va_q] @ a_f).astype(np.float64) + float(Y_seen_tr[~va_q].mean()), 0.0, 1.0)
            _record("O2_Pure1Kernel_R_Unit", p_k_te, p_k_tr)

            # 4) O3_PureLinear (0-HP shared hyperplane w fitted ONLY on seen models!)
            oh_s = np.tile(np.eye(S, dtype=np.float32)[None, :, :], (N_tr, 1, 1)).reshape(n_obs_s, S)
            X_s_lin = np.concatenate([Zsf, oh_s], axis=-1)
            clf_s = LogisticRegression(C=1.0, solver="lbfgs", max_iter=250).fit(X_s_lin, (y_seen_f >= 0.5).astype(int))
            w_shared = clf_s.coef_[0, : Zsf.shape[1]].astype(np.float32)
            b_mean = float(clf_s.intercept_[0] + clf_s.coef_[0, Zsf.shape[1] :].mean())
            p_lin_te = expit(Zn_te_cat @ w_shared + b_mean).astype(np.float64)
            p_lin_tr = np.zeros(N_tr, dtype=np.float64)
            for fk in range(5):
                va_q = q_fl == fk
                va_f = qf_s == fk
                clf_f = LogisticRegression(C=1.0, solver="lbfgs", max_iter=250).fit(X_s_lin[~va_f], (y_seen_f[~va_f] >= 0.5).astype(int))
                wf = clf_f.coef_[0, : Zsf.shape[1]].astype(np.float32)
                bf = float(clf_f.intercept_[0] + clf_f.coef_[0, Zsf.shape[1] :].mean())
                p_lin_tr[va_q] = expit(Zn_tr_cat[va_q] @ wf + bf).astype(np.float64)
            _record("O3_PureLinear", p_lin_te, p_lin_tr)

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
# METRICS & HYPERPARAMETER AUDIT CATALOG
# =============================================================================
def eval_ver_metrics(Y_ev: np.ndarray, P: np.ndarray) -> dict[str, float]:
    yb = (Y_ev >= 0.5).astype(int)
    M = Y_ev.shape[1]
    aucs, baccs = [], []
    for m in range(M):
        if len(np.unique(yb[:, m])) == 2:
            aucs.append(roc_auc_score(yb[:, m], P[:, m]) * 100.0)
            baccs.append(balanced_accuracy_score(yb[:, m], (P[:, m] >= 0.5).astype(int)) * 100.0)
    acc = float(((P >= 0.5).astype(int) == yb).mean() * 100.0)
    brier = float(np.mean((P - yb) ** 2))
    return {
        "ver_auc": round(float(np.mean(aucs)), 2) if aucs else 50.0,
        "bacc": round(float(np.mean(baccs)), 2) if baccs else 50.0,
        "acc": round(acc, 2),
        "brier": round(brier, 4),
    }


def describe_hyperparams(method_name: str) -> tuple[int, str]:
    """Return exact (count, human-readable list) of non-default tuned hyperparameters."""
    if method_name.startswith("Obs2a_NegEnt"):
        return 0, "0 (none)"
    if method_name == "Step1_TF_Emb4B":
        return 1, "1 (tau=0.08)"
    if method_name == "Step1_TF_MoE_Plain":
        return 1, "1 (tau=0.08)"
    if method_name == "Step1_TF_MoE_Plain_ST":
        return 1, "1 (K=32, self-tune tau)"
    if method_name == "Step1_TF_MoE_IDF80":
        return 2, "2 (idf=0.80, tau=0.08)"
    if method_name.startswith("O0_"):
        if "_ST" in method_name:
            return 1, "1 (K=32, self-tune tau)"
        k_s = "K=16" if "_K16" in method_name else "K=32"
        return 2, f"2 ({k_s}, tau=0.08)"
    if method_name.startswith("O1_"):
        if "_STInf" in method_name:
            return 3, "3 (r=128, reg=1e-3, K=32; self-tune inf)"
        return 4, "4 (r=128, reg=1e-3, K=32, tau=0.08)"
    if method_name.startswith("O2_"):
        if "_Unit" in method_name:
            if "_PlainQ" in method_name:
                return 0, "0 (g=1, lam=1; Q=Plain)"
            if "_R_Unit" in method_name:
                return 0, "0 (g=1, lam=1; resp only)"
            return 0, "0 (g=1, lam=1; +S1 Q)"
        if "_Med" in method_name:
            return 0, "0 (g=1/med, lam=1)"
        if "_G15" in method_name:
            return 2, "2 (g=1.5, lam=3.0)"
    if method_name.startswith("O3_"):
        return 0, "0 (sklearn C=1.0)"
    return -1, "N/A"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    t_all = time.time()
    order = {"xrb": 0, "sprout_hard": 1, "rb2k_full6": 2, "openspec": 3}
    specs = []
    for tag in sorted(BENCHMARKS, key=lambda t: order[t]):
        meta = json.loads((FAST_CACHE / tag / "meta.json").read_text())
        for sp in sorted(meta["splits"].keys(), key=lambda s: 0 if s == "OOD" else 1):
            for fi in range(len(meta["splits"][sp])):
                specs.append((tag, sp, fi))
    lomo_specs = [("openspec", "ID"), ("openspec", "OOD"), ("rb2k_full6", "ID"), ("rb2k_full6", "OOD")]

    print(f"[Occam's Razor MoER] Running {len(specs)} folds + {len(lomo_specs)} LOMO splits with workers={args.workers}...", flush=True)
    ctx = mp.get_context("spawn")
    res_map: dict[tuple[str, str, int], dict] = {}
    lomo_map: dict[tuple[str, str], dict] = {}
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx, initializer=worker_init) as ex:
        futs_fold = {ex.submit(fold_worker, tag, sp, fi): ("fold", tag, sp, fi) for tag, sp, fi in specs}
        futs_lomo = {ex.submit(lomo_split_worker, tag, sp): ("lomo", tag, sp, -1) for tag, sp in lomo_specs}
        all_futs = {**futs_fold, **futs_lomo}
        done = 0
        total_jobs = len(all_futs)
        for fut in as_completed(all_futs):
            kind, tag, sp, fi = all_futs[fut]
            out = fut.result()
            if kind == "fold":
                res_map[(tag, sp, fi)] = out
            else:
                lomo_map[(tag, sp)] = out
            done += 1
            if done % 2 == 0 or done == total_jobs or done <= 4:
                print(f"  completed {done}/{total_jobs} jobs ({kind}:{tag}:{sp}:{fi}, {time.time() - t_all:.1f}s)", flush=True)

    # =========================================================================
    # AGGREGATE ALL 7 SPLITS: VERAUC + DOWNSTREAM T=1/T=2/T=3 + PROSPECTIVE
    # =========================================================================
    sample_f = next(iter(res_map.values()))
    method_names = list(sample_f["preds"].keys())
    prosp_names = list(sample_f["prosp"].keys())

    cascade_specs = [
        ("Step1_TF_Emb4B_T1",                  None,                                  "emb",   "emb", "V_emb"),
        ("Step1_TF_MoE_Plain_T1",              None,                                  "pln",   "1s3", "V_1s3"),
        ("Step1_TF_MoE_Plain_ST_T1",           None,                                  "plnst", "1s3", "V_1s3"),
        ("Step1_TF_MoE_IDF80_T1",              None,                                  "moe",   "1s3", "V_1s3"),
        ("O0_Emb4B_Diff_5050_ST",              "O0_Emb4B_Diff_5050_ST",               "emb",   "emb", "V_emb"),
        ("O1_Emb4B_Diff_NCA",                  "O1_Emb4B_Diff_NCA",                   "emb",   "emb", "V_emb"),
        ("O2_Emb4B_Diff_QR_Unit",              "O2_Emb4B_Diff_QR_Unit",               "emb",   "emb", "V_emb"),
        ("O3_Emb4B_Diff_Lin",                  "O3_Emb4B_Diff_Lin",                   "emb",   "emb", "V_emb"),
        ("O0_F1_1MoE_G4_5050_ST",              "O0_F1_1MoE_G4_5050_ST",               "moe",   "1s4", "V_1s4"),
        ("O0_F2_1MoE_Q3_5050_ST",              "O0_F2_1MoE_Q3_5050_ST",               "moe",   "1s3", "V_1s3"),
        ("O0_F2_1MoE_G4_5050_ST",              "O0_F2_1MoE_G4_5050_ST",               "moe",   "1s4", "V_1s4"),
        ("O0_F2_2MoE_Q36+G4_5050_ST",          "O0_F2_2MoE_Q36+G4_5050_ST",           "moe",   "2s7", "V_2s7"),
        ("O0_F2_2MoE_Q3+G4_5050_ST",           "O0_F2_2MoE_Q3+G4_5050_ST",            "moe",   "2s7", "V_2s7"),
        ("O1_F1_1MoE_G4_NCA",                  "O1_F1_1MoE_G4_NCA",                   "moe",   "1s4", "V_1s4"),
        ("O1_F2_1MoE_Q3_NCA",                  "O1_F2_1MoE_Q3_NCA",                   "moe",   "1s3", "V_1s3"),
        ("O1_F2_1MoE_Q36_NCA",                 "O1_F2_1MoE_Q36_NCA",                  "moe",   "1s3", "V_1s3"),
        ("O1_F2_1MoE_G4_NCA",                  "O1_F2_1MoE_G4_NCA",                   "moe",   "1s4", "V_1s4"),
        ("O1_F2_2MoE_Q36+G4_NCA",              "O1_F2_2MoE_Q36+G4_NCA",               "moe",   "2s7", "V_2s7"),
        ("O1_F2_2MoE_Q36+G4_NCA_WzWq",         "O1_F2_2MoE_Q36+G4_NCA_WzWq",          "moe",   "2s7", "V_2s7"),
        ("O1_F2_2MoE_Q3+G4_NCA",               "O1_F2_2MoE_Q3+G4_NCA",                "moe",   "2s7", "V_2s7"),
        ("O2_F1_1MoE_G4_QR_Unit",              "O2_F1_1MoE_G4_QR_Unit",               "moe",   "1s4", "V_1s4"),
        ("O2_F1_2MoE_Q36+G4_QR_Unit",          "O2_F1_2MoE_Q36+G4_QR_Unit",           "moe",   "2s7", "V_2s7"),
        ("O2_F2_1MoE_Q3_QR_Unit",              "O2_F2_1MoE_Q3_QR_Unit",               "moe",   "1s3", "V_1s3"),
        ("O2_F2_1MoE_Q36_QR_Unit",             "O2_F2_1MoE_Q36_QR_Unit",              "moe",   "1s3", "V_1s3"),
        ("O2_F2_1MoE_G4_QR_Unit",              "O2_F2_1MoE_G4_QR_Unit",               "moe",   "1s4", "V_1s4"),
        ("O2_F2_2MoE_Q36+G4_R_Unit",           "O2_F2_2MoE_Q36+G4_R_Unit",            "moe",   "2s7", "V_2s7"),
        ("O2_F2_2MoE_Q36+G4_QR_Unit",          "O2_F2_2MoE_Q36+G4_QR_Unit",           "moe",   "2s7", "V_2s7"),
        ("O2_F2_2MoE_Q36+G4_QR_Unit_PlainQ",   "O2_F2_2MoE_Q36+G4_QR_Unit_PlainQ",    "pln",   "2s7", "V_2s7"),
        ("O2_F2_2MoE_Q36+G4_QR_Med",           "O2_F2_2MoE_Q36+G4_QR_Med",            "moe",   "2s7", "V_2s7"),
        ("O2_F2_2MoE_Q36+G4_QR_G15",           "O2_F2_2MoE_Q36+G4_QR_G15",            "moe",   "2s7", "V_2s7"),
        ("O2_F2_2MoE_Q3+G4_QR_Unit",           "O2_F2_2MoE_Q3+G4_QR_Unit",            "moe",   "2s7", "V_2s7"),
        ("O2_F2_2MoE_Q3+G4_QR_Med",            "O2_F2_2MoE_Q3+G4_QR_Med",             "moe",   "2s7", "V_2s7"),
        ("O3_F1_1MoE_G4_Lin",                  "O3_F1_1MoE_G4_Lin",                   "moe",   "1s4", "V_1s4"),
        ("O3_F2_1MoE_Q3_Lin",                  "O3_F2_1MoE_Q3_Lin",                   "moe",   "1s3", "V_1s3"),
        ("O3_F2_1MoE_G4_Lin",                  "O3_F2_1MoE_G4_Lin",                   "moe",   "1s4", "V_1s4"),
        ("O3_F2_2MoE_Q36+G4_Lin",              "O3_F2_2MoE_Q36+G4_Lin",               "moe",   "2s7", "V_2s7"),
        ("O3_F2_2MoE_Q3+G4_Lin",               "O3_F2_2MoE_Q3+G4_Lin",                "moe",   "2s7", "V_2s7"),
    ]

    split_ver: dict[str, dict[str, dict[str, float]]] = {}
    split_casc: dict[str, dict[str, dict[str, dict]]] = {}
    split_prosp: dict[str, dict[str, dict[str, dict]]] = {}
    split_meta: dict[str, dict[str, float]] = {}

    for tag, sp in SPLITS_ORDER:
        fdir = FAST_CACHE / tag
        meta = json.loads((fdir / "meta.json").read_text())
        Y = np.asarray(np.load(fdir / "Y.npy", mmap_mode="r"), dtype=np.float64)
        C = np.asarray(np.load(fdir / "C.npy", mmap_mode="r"), dtype=np.float64)
        ans = np.asarray(np.load(fdir / "qwen3_30b_a3b_ans_tok.npy", mmap_mode="r"), dtype=np.float64)

        fouts = [res_map[(tag, sp, fi)] for fi in range(len(meta["splits"][sp]))]
        te_all = np.concatenate([f["te"] for f in fouts])
        Y_ev, C_ev, ans_ev = Y[te_all], C[te_all], ans[te_all]

        m_accs, m_costs = Y_ev.mean(0) * 100.0, C_ev.mean(0)
        bs_idx, ch_idx = int(np.argmax(m_accs)), int(np.argmin(m_costs))
        bs_acc, c_bs, c_lo = float(m_accs[bs_idx]), float(m_costs[bs_idx]), float(m_costs[ch_idx])
        sk = f"{tag}_{sp}"
        split_meta[sk] = {"best_single_acc": round(bs_acc, 2), "oracle_acc": round(float(Y_ev.max(1).mean() * 100.0), 2)}

        s1_P = {
            "emb":   np.concatenate([f["P_s1_emb"] for f in fouts], axis=0),
            "pln":   np.concatenate([f["P_s1_pln"] for f in fouts], axis=0),
            "plnst": np.concatenate([f["P_s1_plnst"] for f in fouts], axis=0),
            "moe":   np.concatenate([f["P_s1_moe"] for f in fouts], axis=0),
        }
        s1_C = {
            "emb":   np.concatenate([f["C_s1_emb"] for f in fouts], axis=0),
            "pln":   np.concatenate([f["C_s1_pln"] for f in fouts], axis=0),
            "plnst": np.concatenate([f["C_s1_plnst"] for f in fouts], axis=0),
            "moe":   np.concatenate([f["C_s1_moe"] for f in fouts], axis=0),
        }
        v_hats = {vk: np.concatenate([f[vk] for f in fouts], axis=0) for vk in ("V_emb", "V_1s3", "V_1s4", "V_2s7")}
        c_vers = {
            "emb": fmc.compute_emb4b_cost(tag, ans_ev),
            "1s3": fmc.compute_custom_scout_cost(tag, ans_ev, ("qwen3_30b_a3b",)),
            "1s4": fmc.compute_custom_scout_cost(tag, ans_ev, ("gemma4_26b_a4b",)),
            "2s7": fmc.compute_custom_scout_cost(tag, ans_ev, ("qwen36_35b_a3b", "gemma4_26b_a4b")),
        }

        split_ver[sk] = {
            "Step1_TF_Emb4B":        eval_ver_metrics(Y_ev, s1_P["emb"]),
            "Step1_TF_MoE_Plain":    eval_ver_metrics(Y_ev, s1_P["pln"]),
            "Step1_TF_MoE_Plain_ST": eval_ver_metrics(Y_ev, s1_P["plnst"]),
            "Step1_TF_MoE_IDF80":    eval_ver_metrics(Y_ev, s1_P["moe"]),
        }
        P_ev_map: dict[str, np.ndarray] = {}
        for mk in method_names:
            P_ev = np.concatenate([f["preds"][mk] for f in fouts], axis=0)
            P_ev_map[mk] = P_ev
            split_ver[sk][mk] = eval_ver_metrics(Y_ev, P_ev)

        split_casc[sk] = {}
        for cname, pkey, s1_t, ck, vk in cascade_specs:
            ps1, cs1 = s1_P[s1_t], s1_C[s1_t]
            if pkey is None:
                pts1 = r2.sweep_pre_route(Y_ev, C_ev, ps1, cs1)
                ev1 = r2.evaluate_pareto_frontier(pts1, c_lo, c_bs, bs_acc)
                vkey = {"emb": "Step1_TF_Emb4B", "pln": "Step1_TF_MoE_Plain", "plnst": "Step1_TF_MoE_Plain_ST", "moe": "Step1_TF_MoE_IDF80"}[s1_t]
                ev1["ver_auc"] = split_ver[sk][vkey]["ver_auc"]
                split_casc[sk][cname] = {"T1": ev1}
            else:
                pv = P_ev_map[pkey]
                cv, vh = c_vers[ck], v_hats[vk]
                pts_t2, _ = fmc.sweep_unified_cascade_points_fast(Y_ev, C_ev, cv, ps1, cs1, pv, C_scout_hat=vh)
                ev_t2 = r2.evaluate_pareto_frontier(pts_t2, c_lo, c_bs, bs_acc)
                pts_pc = r2.sweep_progconf(Y_ev, C_ev, cv, ps1, cs1, pv, vh, max_calls=3)
                ev_pc3 = r2.evaluate_pareto_frontier(pts_pc[3], c_lo, c_bs, bs_acc)
                pts_dp = r2.sweep_dyn_progeu(Y_ev, C_ev, cv, ps1, cs1, pv, vh, step1_mode="both", max_calls=3)
                ev_dp3 = r2.evaluate_pareto_frontier(pts_dp[3], c_lo, c_bs, bs_acc)
                vauc = split_ver[sk][pkey]["ver_auc"]
                for d_ev in (ev_t2, ev_pc3, ev_dp3):
                    d_ev["ver_auc"] = vauc
                split_casc[sk][cname] = {"EU_Ind_T2": ev_t2, "ProgConf_T3": ev_pc3, "DynProg_Both_T3": ev_dp3}

        split_prosp[sk] = {}
        for pname in prosp_names:
            split_prosp[sk][pname] = {}
            for bname in ("50bs", "100bs"):
                ya = np.concatenate([f["prosp"][pname][bname]["y"] for f in fouts])
                ca = np.concatenate([f["prosp"][pname][bname]["c"] for f in fouts])
                cla = np.concatenate([f["prosp"][pname][bname]["calls"] for f in fouts])
                split_prosp[sk][pname][bname] = {
                    "score": round(float(ya.mean() * 100.0), 2),
                    "cost_pct_bs": round(float(ca.mean() / c_bs * 100.0), 1),
                    "avg_calls": round(float(cla.mean()), 2),
                }

    # =========================================================================
    # SUMMARIZE & PRINT COMPLETE TABLES WITH EXPLICIT # HYPERPARAMS
    # =========================================================================
    all_keys = [f"{t}_{s}" for t, s in SPLITS_ORDER]
    id_keys = [f"{t}_{s}" for t, s in SPLITS_ORDER if s == "ID"]
    ood_keys = [f"{t}_{s}" for t, s in SPLITS_ORDER if s == "OOD"]
    all_ver_names = ["Step1_TF_Emb4B", "Step1_TF_MoE_Plain", "Step1_TF_MoE_Plain_ST", "Step1_TF_MoE_IDF80"] + method_names

    ver_macro: dict[str, dict] = {}
    print(f"\n{'='*178}")
    print(f"OCCAM'S RAZOR MoER — COMPLETE 7-SPLIT VERAUC LEADERBOARD (Runtime: {time.time() - t_all:.1f}s)")
    print(f"{'='*178}")
    hdr = f"{'Method':36s} | {'#HP (Spec)':34s} | {'All7':>6s} | {'ID4':>6s} | {'OOD3':>6s} | {'Acc':>5s} | {'BAcc':>5s} | {'Brier':>6s} | {'osID':>5s} {'osOD':>5s} {'rbID':>5s} {'rbOD':>5s} {'xrID':>5s} {'xrOD':>5s} {'spID':>5s}"
    print(hdr)
    print("-" * len(hdr))
    for mk in all_ver_names:
        nhp, hp_desc = describe_hyperparams(mk)
        v_all = float(np.mean([split_ver[k][mk]["ver_auc"] for k in all_keys]))
        v_id = float(np.mean([split_ver[k][mk]["ver_auc"] for k in id_keys]))
        v_ood = float(np.mean([split_ver[k][mk]["ver_auc"] for k in ood_keys]))
        acc = float(np.mean([split_ver[k][mk]["acc"] for k in all_keys]))
        bacc = float(np.mean([split_ver[k][mk]["bacc"] for k in all_keys]))
        brier = float(np.mean([split_ver[k][mk]["brier"] for k in all_keys]))
        ps = [split_ver[k][mk]["ver_auc"] for k in all_keys]
        ver_macro[mk] = {
            "n_hyperparams": nhp, "hyperparams_desc": hp_desc,
            "ver_auc": round(v_all, 2), "id_ver_auc": round(v_id, 2), "ood_ver_auc": round(v_ood, 2),
            "acc": round(acc, 2), "bacc": round(bacc, 2), "brier": round(brier, 4),
            "per_split_ver_auc": {k: split_ver[k][mk]["ver_auc"] for k in all_keys},
        }
        print(f"{mk:36s} | {hp_desc:34s} | {v_all:5.2f}% | {v_id:5.2f}% | {v_ood:5.2f}% | {acc:5.2f} | {bacc:5.2f} | {brier:6.4f} | "
              f"{ps[0]:5.2f} {ps[1]:5.2f} {ps[2]:5.2f} {ps[3]:5.2f} {ps[4]:5.2f} {ps[5]:5.2f} {ps[6]:5.2f}")

    # Downstream Cascade Macro Summary
    casc_macro: dict[str, dict[str, dict]] = {}
    print(f"\n{'='*146}")
    print("DOWNSTREAM CASCADE IMPACT (EXACT REALIZED BILLING C_ext+ver | T=1, T=2 EU_Ind, T=3 ProgConf & DynProg_Both)")
    print(f"{'='*146}")
    chdr = f"{'Verifier / Cascade Policy':52s} | {'VerAUC':>6s} | {'AIQ':>6s} | {'ID_AIQ':>6s} | {'OODAIQ':>6s} | {'S@BS':>6s} | {'MaxAcc':>6s} | {'Sav95% (n)':>11s} | {'>=BS':>4s} | {'C@BS':>4s}"
    print(chdr)
    print("-" * len(chdr))
    for cname, _, _, _, _ in cascade_specs:
        casc_macro[cname] = {}
        pols = list(split_casc[all_keys[0]][cname].keys())
        for pk in pols:
            vals = [split_casc[k][cname][pk] for k in all_keys]
            id_v = [split_casc[k][cname][pk] for k in id_keys]
            od_v = [split_casc[k][cname][pk] for k in ood_keys]
            s95 = [v["sav95"] for v in vals if v["sav95"] is not None]
            ge_bs = sum(1 for k in all_keys if split_casc[k][cname][pk]["acc_at_bs_cost"] >= split_meta[k]["best_single_acc"] - 1e-9)
            row = {
                "ver_auc": round(float(np.mean([v["ver_auc"] for v in vals])), 2),
                "aiq_bs": round(float(np.mean([v["aiq_bs"] for v in vals])), 2),
                "id_aiq_bs": round(float(np.mean([v["aiq_bs"] for v in id_v])), 2),
                "ood_aiq_bs": round(float(np.mean([v["aiq_bs"] for v in od_v])), 2),
                "acc_at_bs_cost": round(float(np.mean([v["acc_at_bs_cost"] for v in vals])), 2),
                "max_acc": round(float(np.mean([v["max_acc"] for v in vals])), 2),
                "sav95_mean": round(float(np.mean(s95)), 1) if s95 else None,
                "sav95_n": len(s95),
                "ge_bs_n": ge_bs,
                "calls_at_bs": round(float(np.mean([v["calls_at_bs"] for v in vals])), 2),
            }
            casc_macro[cname][pk] = row
            s95_s = f"{row['sav95_mean']:5.1f}% ({row['sav95_n']})" if row["sav95_mean"] is not None else "   N/A (0)"
            lbl = f"{cname} [{pk}]"
            print(f"{lbl:52s} | {row['ver_auc']:5.2f}% | {row['aiq_bs']:5.2f}% | {row['id_aiq_bs']:5.2f}% | {row['ood_aiq_bs']:5.2f}% | "
                  f"{row['acc_at_bs_cost']:5.2f}% | {row['max_acc']:5.2f}% | {s95_s:>11s} | {row['ge_bs_n']:d}/7 | {row['calls_at_bs']:4.2f}")

    # Prospective Leak-Free Frozen Policy Macro Summary
    prosp_macro: dict[str, dict] = {}
    bs_mean = round(float(np.mean([split_meta[k]["best_single_acc"] for k in all_keys])), 2)
    print(f"\n{'='*122}")
    print(f"PROSPECTIVE LEAK-FREE FROZEN POLICIES (Selected Strictly on tr OOF/LOO -> Frozen Eval on te | Best-Single={bs_mean:.2f}%)")
    print(f"{'='*122}")
    phdr = f"{'Policy Family':34s} | {'50%-BS Score (Cost%, Calls)':>28s} | {'100%-BS Score (Cost%, Calls)':>29s}"
    print(phdr)
    print("-" * len(phdr))
    for pname in prosp_names:
        prosp_macro[pname] = {}
        for bname in ("50bs", "100bs"):
            prosp_macro[pname][bname] = {
                "score": round(float(np.mean([split_prosp[k][pname][bname]["score"] for k in all_keys])), 2),
                "id_score": round(float(np.mean([split_prosp[k][pname][bname]["score"] for k in id_keys])), 2),
                "ood_score": round(float(np.mean([split_prosp[k][pname][bname]["score"] for k in ood_keys])), 2),
                "cost_pct_bs": round(float(np.mean([split_prosp[k][pname][bname]["cost_pct_bs"] for k in all_keys])), 1),
                "avg_calls": round(float(np.mean([split_prosp[k][pname][bname]["avg_calls"] for k in all_keys])), 2),
            }
        b50, b100 = prosp_macro[pname]["50bs"], prosp_macro[pname]["100bs"]
        print(f"{pname:34s} | {b50['score']:5.2f}% ({b50['cost_pct_bs']:5.1f}%, {b50['avg_calls']:4.2f}c) | "
              f"{b100['score']:5.2f}% ({b100['cost_pct_bs']:5.1f}%, {b100['avg_calls']:4.2f}c)")

    # Zero-Label LOMO Summary
    lomo_out: dict[str, dict] = {}
    print(f"\n{'='*136}")
    print("BONUS CHECK: ZERO-LABEL LOMO NEWCOMER ONBOARDING (ZERO LABELS ON NEWCOMER! OpenSpec Gemma-3-27B & RB-2000 GPT-4)")
    print(f"{'='*136}")
    for tag, sp in lomo_specs:
        d = lomo_map[(tag, sp)]
        lomo_out[f"{tag}_{sp}"] = d
        print(f"  [{tag} {sp} — Newcomer: {d['newcomer']}] (No-Newcomer={d['no_newcomer_acc']:.2f}%, Oracle-Sup={d['supervised_tf_acc']:.2f}%)")
        for mname, mv in d["methods"].items():
            print(f"    {mname:38s}: OnlineVerAUC={mv['online_ver_auroc']:5.2f}% | ProbeCalAUC={mv['probe_cal_auroc']:5.2f}% | RouteAcc={mv['route_acc']:5.2f}% (Rec={mv['gain_recovery_pct']:5.1f}%)")

    # Direct comparison against previous VerAUC Breakthrough
    prev_ref = {}
    if PREV_VB_PATH.exists():
        vb = json.loads(PREV_VB_PATH.read_text())
        for k in [
            "B_Emb4B_1Mod_Kernel", "A_1MoE_Q3_FullZCA", "A_2MoE_Q36+G4_FullZCA",
            "B_1MoE_Q3_1Mod_Kernel", "B_1MoE_G4_1Mod_Kernel", "B_2MoE_Q36+G4_1Mod_Kernel", "B_2MoE_Q3+G4_1Mod_Kernel",
            "B_1MoE_Q3_1Mod_AlignNet", "B_1MoE_G4_1Mod_AlignNet", "B_2MoE_Q36+G4_1Mod_AlignNet",
            "B_2MoE_Q36+G4_1Mod_Linear",
        ]:
            if k in vb["ver_macro"]:
                prev_ref[k] = {
                    "ver_macro": vb["ver_macro"][k],
                    "cascade_macro": vb["cascade_macro"].get(k, {}),
                }

    payload = {
        "config": GLOBAL_CONFIG,
        "runtime_seconds": round(time.time() - t_all, 1),
        "split_meta": split_meta,
        "ver_macro": ver_macro,
        "cascade_macro": casc_macro,
        "prospective_macro": prosp_macro,
        "lomo_zero_label": lomo_out,
        "prev_verauc_breakthrough_ref": prev_ref,
        "per_split_ver": split_ver,
        "per_split_cascade": split_casc,
        "per_split_prospective": split_prosp,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved complete verified results JSON to {OUT_PATH} (Total runtime: {time.time() - t_all:.1f}s)")


if __name__ == "__main__":
    main()
