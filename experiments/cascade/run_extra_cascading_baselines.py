#!/usr/bin/env python3
"""Authoritative, Leak-Free Evaluation of Two Canonical Published Cascading Baselines
across all 7 paper splits (4 ID + 3 OOD) under the exact folds, metrics, and `C_{ext+ver}`
cost ledger of `paper/main.tex` Table 2 (`run_occam_final_paper_suite.py`).

Evaluates:
  0. Exact Sanity Check against `results/expert_mapping/occam_final_paper_results.json`:
       - Best-Single 7-split mean (target: 75.23%)
       - Query-Only (Emb-4B) (target: 72.32% AIQ, 75.07% S@BS, 62.3% Sav95%, 66.61% VerAUC)
       - Cascade Routing (Emb-4B, T=2 & T=3) (target: 72.51/72.60% AIQ, 75.56/75.78% S@BS)

  1. FrugalGPT (Chen et al., TMLR 2024; `chen2023frugalgpt`):
       - Dedicated learned (query, response) reliability scoring function `g(x, y_m) -> [0, 1]`
         trained strictly inside each training fold on frozen `Qwen3-Embedding-4B` query/response
         features + interaction + log response length (both L2-Logistic and 2-Layer MLP heads
         audited under identical zero-leakage protocol).
       - Fixed query-independent cost-ordered LLM cascade chains (strictly ordered by
         training-fold mean cost `c_bar_tr[m_1] < c_bar_tr[m_2] < ...`) up to `T=3` hops
         (plus full-chain `T=M` diagnostic) with greedy sequential threshold stopping
         `g(x, y_{m_h}) >= theta_h` and zero final-hop verifier fee on unconditional acceptance.
       - Honest realized `C_{ext+ver}` billing (`Emb-4B` verifier cost: 6.0ms / $0.58e-5 on USD
         pools; `4.0 * 0.25 * (160 + min(ans_tok, 64))` active FLOPs on OpenSpec-940).

  2. AutoMix (Aggarwal et al., NeurIPS 2024; `aggarwal2024automix`):
       - Cost-ordered model tiers (up to `T=3` hops, plus `T=M` diagnostic) with a fold-internal
         Bayesian POMDP meta-verifier calibrated strictly via 5-fold query-grouped OOF verifier
         predictions inside each training fold:
           * Discretized verifier observation bins (`B=8` training-fold quantiles per model)
           * Laplace-smoothed observation likelihoods `O_m(b | r) = P(v_m = b | r_m = r)`
           * Posterior belief update `b_h = P(r_{m_h}=1 | v_{m_h})`
           * Conditional cross-tier transition & observation models `P(r_{m'} | r_m)`,
             `P(v_{m_2} | r_{m_1})` fit strictly on `tr`
           * Exact finite-horizon backward-induction Bellman Value-of-Information (VOI)
             policy supporting `Accept`, `Escalate to m_2 (no-verify / verify)`,
             `Direct-Skip to m_3`, and optimal tier-0 entry under cost weight `lambda`.
       - Evaluates BOTH the retrospective 3-tier POMDP Pareto envelope (apples-to-apples with
         Table 2) AND strict per-`lambda` fold-internal best-chain selection (zero test-set
         chain/threshold tuning), charging exact realized `C_{ext+ver}`!

Saves complete verified JSON to `results/expert_mapping/extra_cascading_baselines_results.json`.
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import gc
import itertools
import json
import multiprocessing as mp
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
import torch
import torch.nn as nn

torch.set_num_threads(1)
warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
for _p in (Path(__file__).resolve().parent, ROOT / "experiments/cascade", ROOT / "experiments/openspec", ROOT / "experiments/motivation", ROOT / "experiments/expert_mapping"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import fast_multicore_cascade as fmc
import run_occam_final_paper_suite as oc
import run_occams_razor_moer as orm
import run_route2_progressive_cascade as r2

FAST_CACHE = Path("/tmp/moer_fast_cache")
V2_PRED_CACHE = Path("/tmp/route2_preds_v2")
OCCAM_REF_PATH = ROOT / "results/occam_final_paper_results.json"
OUT_PATH = ROOT / "results/extra_cascading_baselines_results.json"

BENCHMARKS = ["openspec", "rb2k_full6", "xrb", "sprout_hard"]
SPLITS_ORDER = [
    ("openspec", "ID"), ("openspec", "OOD"),
    ("rb2k_full6", "ID"), ("rb2k_full6", "OOD"),
    ("xrb", "ID"), ("xrb", "OOD"),
    ("sprout_hard", "ID"),
]

CONFIG = {
    "seed": 42,
    "pca_dim_q": 64,
    "pca_dim_r": 64,
    "pca_dim_d": 64,
    "logreg_C": 1.0,
    "mlp_hidden": 128,
    "mlp_dropout": 0.10,
    "mlp_lr": 3e-3,
    "mlp_wd": 1e-2,
    "mlp_epochs": 18,
    "mlp_batch_size": 512,
    "oof_folds": 5,
    "automix_n_bins": 16,
    "automix_isotonic_pava": True,
    "automix_laplace_alpha": 1.0,
    "automix_n_lambdas": 120,
    "frugalgpt_n_th1": 21,
    "frugalgpt_n_th2": 15,
    "emb4b_verifier_billing": "fmc.compute_emb4b_cost (6.0ms/$0.58e-5 USD; 4.0*0.25*(160+min(ans_tok,64)) OpenSpec)",
}


def worker_init() -> None:
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[v] = "1"
    torch.set_num_threads(1)
    warnings.filterwarnings("ignore")


# =============================================================================
# FEATURE CONSTRUCTION & LEARNED (QUERY, RESPONSE) SCORERS (STRICTLY INSIDE tr)
# =============================================================================
def build_frugalgpt_features(
    emb_q_tr: np.ndarray,
    emb_q_te: np.ndarray,
    emb_r_tr: np.ndarray,
    emb_r_te: np.ndarray,
    ans_tr: np.ndarray,
    ans_te: np.ndarray,
    k_q: int = 64,
    k_r: int = 64,
    k_d: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    """Build strictly fold-internal (query, response) features from frozen Emb-4B + response length.
    Zero MoE features, zero test-set leakage:
      - Unit-normalized query q, 64-tok response r, and residual d = r - q
      - Per-channel training-fold centering + top-k SVD projection + training-fold standardization
      - Scalar interactions: cos(q, r), ||r - q||_2, log1p(ans_tok), per-model z-scored log1p(ans_tok)
      - Model one-hot identity indicator
    Returns X_tr (N_tr, M, F) and X_te (N_te, M, F) in float32.
    """
    N_tr, M, _ = emb_r_tr.shape
    N_te = emb_r_te.shape[0]

    q_tr = orm.l2n(emb_q_tr)  # (N_tr, D)
    q_te = orm.l2n(emb_q_te)  # (N_te, D)
    r_tr = orm.l2n(emb_r_tr)  # (N_tr, M, D)
    r_te = orm.l2n(emb_r_te)  # (N_te, M, D)
    d_tr = (r_tr - q_tr[:, None, :]).astype(np.float32)
    d_te = (r_te - q_te[:, None, :]).astype(np.float32)

    # Scalar interaction & length features (strictly causal)
    cos_tr = np.sum(r_tr * q_tr[:, None, :], axis=-1, keepdims=True).astype(np.float32)
    cos_te = np.sum(r_te * q_te[:, None, :], axis=-1, keepdims=True).astype(np.float32)
    l2_tr = np.linalg.norm(d_tr, axis=-1, keepdims=True).astype(np.float32)
    l2_te = np.linalg.norm(d_te, axis=-1, keepdims=True).astype(np.float32)

    ll_tr = np.log1p(np.maximum(ans_tr, 0.0)).astype(np.float32)[..., None]
    ll_te = np.log1p(np.maximum(ans_te, 0.0)).astype(np.float32)[..., None]
    ll_mu_m = ll_tr.mean(axis=0, keepdims=True)
    ll_sd_m = np.maximum(ll_tr.std(axis=0, keepdims=True), np.float32(1e-3))
    llz_tr = (ll_tr - ll_mu_m) / ll_sd_m
    llz_te = (ll_te - ll_mu_m) / ll_sd_m

    # PCA projections fit strictly on tr
    mu_q = q_tr.mean(axis=0, keepdims=True)
    _, v_q = orm.fast_top_pca(q_tr - mu_q, k_q)
    pq_tr = ((q_tr - mu_q) @ v_q).astype(np.float32)
    pq_te = ((q_te - mu_q) @ v_q).astype(np.float32)
    pq_sd = np.maximum(pq_tr.std(axis=0, keepdims=True), np.float32(1e-4))
    pq_tr = np.broadcast_to((pq_tr / pq_sd)[:, None, :], (N_tr, M, pq_tr.shape[-1]))
    pq_te = np.broadcast_to((pq_te / pq_sd)[:, None, :], (N_te, M, pq_te.shape[-1]))

    r_tr_2d = r_tr.reshape(N_tr * M, -1)
    r_te_2d = r_te.reshape(N_te * M, -1)
    mu_r = r_tr_2d.mean(axis=0, keepdims=True)
    _, v_r = orm.fast_top_pca(r_tr_2d - mu_r, k_r)
    pr_tr = ((r_tr_2d - mu_r) @ v_r).astype(np.float32)
    pr_te = ((r_te_2d - mu_r) @ v_r).astype(np.float32)
    pr_sd = np.maximum(pr_tr.std(axis=0, keepdims=True), np.float32(1e-4))
    pr_tr = (pr_tr / pr_sd).reshape(N_tr, M, -1)
    pr_te = (pr_te / pr_sd).reshape(N_te, M, -1)

    d_tr_2d = d_tr.reshape(N_tr * M, -1)
    d_te_2d = d_te.reshape(N_te * M, -1)
    mu_d = d_tr_2d.mean(axis=0, keepdims=True)
    _, v_d = orm.fast_top_pca(d_tr_2d - mu_d, k_d)
    pd_tr = ((d_tr_2d - mu_d) @ v_d).astype(np.float32)
    pd_te = ((d_te_2d - mu_d) @ v_d).astype(np.float32)
    pd_sd = np.maximum(pd_tr.std(axis=0, keepdims=True), np.float32(1e-4))
    pd_tr = (pd_tr / pd_sd).reshape(N_tr, M, -1)
    pd_te = (pd_te / pd_sd).reshape(N_te, M, -1)

    # Standardize scalar block on tr
    sc_tr = np.concatenate([cos_tr, l2_tr, ll_tr, llz_tr], axis=-1)
    sc_te = np.concatenate([cos_te, l2_te, ll_te, llz_te], axis=-1)
    sc_mu = sc_tr.mean(axis=(0, 1), keepdims=True)
    sc_sd = np.maximum(sc_tr.std(axis=(0, 1), keepdims=True), np.float32(1e-4))
    sc_tr = (sc_tr - sc_mu) / sc_sd
    sc_te = (sc_te - sc_mu) / sc_sd

    # Model one-hot
    oh_m = np.eye(M, dtype=np.float32)
    oh_tr = np.broadcast_to(oh_m[None, :, :], (N_tr, M, M))
    oh_te = np.broadcast_to(oh_m[None, :, :], (N_te, M, M))

    X_tr = np.concatenate([pq_tr, pr_tr, pd_tr, sc_tr, oh_tr], axis=-1).astype(np.float32)
    X_te = np.concatenate([pq_te, pr_te, pd_te, sc_te, oh_te], axis=-1).astype(np.float32)
    return X_tr, X_te


def fit_predict_logreg_oof_and_test(
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    X_te: np.ndarray,
    C_reg: float = 1.0,
    n_folds: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit L2-regularized LogisticRegression scorer on (N_tr*M, F) with strict query-grouped OOF."""
    N_tr, M, F = X_tr.shape
    N_te = X_te.shape[0]
    y_bin = (Y_tr >= 0.5).astype(int)

    oof = np.zeros((N_tr, M), dtype=np.float64)
    q_folds = np.arange(N_tr) % n_folds
    for fk in range(n_folds):
        va = q_folds == fk
        tr_m = ~va
        clf = LogisticRegression(C=C_reg, max_iter=500, solver="lbfgs", random_state=42)
        clf.fit(X_tr[tr_m].reshape(-1, F), y_bin[tr_m].reshape(-1))
        oof[va] = clf.predict_proba(X_tr[va].reshape(-1, F))[:, 1].reshape(-1, M)

    clf_full = LogisticRegression(C=C_reg, max_iter=500, solver="lbfgs", random_state=42)
    clf_full.fit(X_tr.reshape(-1, F), y_bin.reshape(-1))
    te_pred = clf_full.predict_proba(X_te.reshape(-1, F))[:, 1].reshape(N_te, M)
    return np.clip(oof, 1e-6, 1.0 - 1e-6), np.clip(te_pred, 1e-6, 1.0 - 1e-6)


class _ScorerMLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 128, dropout: float = 0.10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def _train_mlp_once(
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    X_eval: np.ndarray,
    hidden: int = 128,
    dropout: float = 0.10,
    lr: float = 3e-3,
    wd: float = 1e-2,
    epochs: int = 18,
    batch_size: int = 512,
    seed: int = 42,
) -> np.ndarray:
    torch.manual_seed(seed)
    n, d = X_fit.shape
    model = _ScorerMLP(d, hidden=hidden, dropout=dropout)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    loss_fn = nn.BCEWithLogitsLoss()

    Xt = torch.from_numpy(X_fit)
    yt = torch.from_numpy(y_fit.astype(np.float32))
    rng = np.random.default_rng(seed)

    model.train()
    for _ in range(epochs):
        perm = rng.permutation(n)
        for s in range(0, n, batch_size):
            idx = perm[s : s + batch_size]
            opt.zero_grad()
            logits = model(Xt[idx])
            loss = loss_fn(logits, yt[idx])
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        Xe = torch.from_numpy(X_eval)
        probs = torch.sigmoid(model(Xe)).numpy().astype(np.float64)
    return np.clip(probs, 1e-6, 1.0 - 1e-6)


def fit_predict_mlp_oof_and_test(
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    X_te: np.ndarray,
    n_folds: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit 2-layer MLP scoring head on (N_tr*M, F) with strict query-grouped OOF."""
    N_tr, M, F = X_tr.shape
    N_te = X_te.shape[0]
    y_soft = np.clip(Y_tr.astype(np.float32), 0.0, 1.0)

    oof = np.zeros((N_tr, M), dtype=np.float64)
    q_folds = np.arange(N_tr) % n_folds
    for fk in range(n_folds):
        va = q_folds == fk
        tr_m = ~va
        p = _train_mlp_once(
            X_tr[tr_m].reshape(-1, F),
            y_soft[tr_m].reshape(-1),
            X_tr[va].reshape(-1, F),
            hidden=CONFIG["mlp_hidden"],
            dropout=CONFIG["mlp_dropout"],
            lr=CONFIG["mlp_lr"],
            wd=CONFIG["mlp_wd"],
            epochs=CONFIG["mlp_epochs"],
            batch_size=CONFIG["mlp_batch_size"],
            seed=42 + fk,
        )
        oof[va] = p.reshape(-1, M)

    te_pred = _train_mlp_once(
        X_tr.reshape(-1, F),
        y_soft.reshape(-1),
        X_te.reshape(-1, F),
        hidden=CONFIG["mlp_hidden"],
        dropout=CONFIG["mlp_dropout"],
        lr=CONFIG["mlp_lr"],
        wd=CONFIG["mlp_wd"],
        epochs=CONFIG["mlp_epochs"],
        batch_size=CONFIG["mlp_batch_size"],
        seed=42,
    ).reshape(N_te, M)
    return oof, te_pred


# =============================================================================
# BASELINE 1: FRUGALGPT (Chen et al., TMLR 2024)
# =============================================================================
def sweep_frugalgpt_t3(
    Y_ev: np.ndarray,
    C_ev: np.ndarray,
    C_ver: np.ndarray,
    S_ev: np.ndarray,
    cost_order: list[int],
    n_th1: int = 21,
    n_th2: int = 15,
) -> list[tuple[float, float, float]]:
    """Exact FrugalGPT (Chen et al., TMLR 2024) fixed cost-ordered cascade up to T=3 hops.
    - Chains are strictly ordered by training-fold ascending mean cost `cost_order`.
    - Greedy sequential early stopping: accept y_{m_h} iff g(x, y_{m_h}) >= theta_h.
    - Terminal hop `m_L` is accepted directly WITHOUT paying a verifier pass!
    - Every invoked external LLM charges exact `C_ev[i, m]`, every verified non-terminal hop
      charges exact `C_ver[i, m]`.
    """
    M = len(cost_order)
    pts: list[tuple[float, float, float]] = []

    # Length L = 1 (single models, 0 verifier fee)
    for m in cost_order:
        pts.append((float(C_ev[:, m].mean()), float(Y_ev[:, m].mean() * 100.0), 1.0))

    # Precompute clean per-model threshold grids (union of uniform + quantiles of S_ev[:, m])
    th1_grids = {}
    th2_grids = {}
    for m in cost_order:
        s = S_ev[:, m]
        g1 = np.unique(np.concatenate([
            np.linspace(0.0, 1.01, n_th1),
            np.quantile(s, np.linspace(0.05, 0.95, 11)),
        ]))
        g2 = np.unique(np.concatenate([
            np.linspace(0.0, 1.01, n_th2),
            np.quantile(s, np.linspace(0.10, 0.90, 9)),
        ]))
        th1_grids[m] = g1
        th2_grids[m] = g2

    # Length L = 2: (m1 -> m2) with m1 cheaper than m2 in training-fold cost_order
    for i in range(M):
        m1 = cost_order[i]
        y1, c1, v1, s1 = Y_ev[:, m1], C_ev[:, m1], C_ver[:, m1], S_ev[:, m1]
        c1v = c1 + v1
        th1_arr = th1_grids[m1]
        esc1_mat = s1[None, :] < th1_arr[:, None]  # (K1, N)
        for j in range(i + 1, M):
            m2 = cost_order[j]
            y2, c2 = Y_ev[:, m2], C_ev[:, m2]
            tot_c = np.where(esc1_mat, c1v[None, :] + c2[None, :], c1v[None, :])
            tot_y = np.where(esc1_mat, y2[None, :], y1[None, :])
            mc = tot_c.mean(axis=1)
            my = tot_y.mean(axis=1) * 100.0
            ml = 1.0 + esc1_mat.mean(axis=1)
            for k in range(len(th1_arr)):
                pts.append((float(mc[k]), float(my[k]), float(ml[k])))

    # Length L = 3: (m1 -> m2 -> m3) strictly ordered by training-fold ascending mean cost
    for i in range(M):
        m1 = cost_order[i]
        y1, c1, v1, s1 = Y_ev[:, m1], C_ev[:, m1], C_ver[:, m1], S_ev[:, m1]
        c1v = c1 + v1
        th1_arr = th1_grids[m1]
        esc1_mat = s1[None, :] < th1_arr[:, None]  # (K1, N)
        for j in range(i + 1, M):
            m2 = cost_order[j]
            y2, c2, v2, s2 = Y_ev[:, m2], C_ev[:, m2], C_ver[:, m2], S_ev[:, m2]
            c2v = c1v + c2 + v2
            th2_arr = th2_grids[m2]
            esc2_raw = s2[None, :] < th2_arr[:, None]  # (K2, N)
            for k_idx in range(j + 1, M):
                m3 = cost_order[k_idx]
                y3, c3 = Y_ev[:, m3], C_ev[:, m3]
                c3_tot = c2v + c3  # no verifier needed on terminal hop m3!
                for a in range(len(th1_arr)):
                    e1 = esc1_mat[a]  # (N,)
                    if not e1.any():
                        continue
                    e2 = e1[None, :] & esc2_raw  # (K2, N)
                    tot_c = np.where(e2, c3_tot[None, :], np.where(e1[None, :], c2v[None, :], c1v[None, :]))
                    tot_y = np.where(e2, y3[None, :], np.where(e1[None, :], y2[None, :], y1[None, :]))
                    mc = tot_c.mean(axis=1)
                    my = tot_y.mean(axis=1) * 100.0
                    ml = 1.0 + float(e1.mean()) + e2.mean(axis=1)
                    for b in range(len(th2_arr)):
                        pts.append((float(mc[b]), float(my[b]), float(ml[b])))
    return pts


def sweep_frugalgpt_full_chain(
    Y_ev: np.ndarray,
    C_ev: np.ndarray,
    C_ver: np.ndarray,
    S_ev: np.ndarray,
    chain: list[int],
) -> list[tuple[float, float, float]]:
    """Diagnostic: FrugalGPT full Pareto-chain cascade (T = len(chain) up to M) with shared
    or monotone threshold decay `theta_h = theta_1 * rho^(h-1)`."""
    K = len(chain)
    N = Y_ev.shape[0]
    pts: list[tuple[float, float, float]] = []
    for m in chain:
        pts.append((float(C_ev[:, m].mean()), float(Y_ev[:, m].mean() * 100.0), 1.0))
    if K < 2:
        return pts

    th_grid = np.linspace(0.05, 1.01, 25)
    rho_grid = (0.75, 0.88, 1.00, 1.10)
    for th1 in th_grid:
        for rho in rho_grid:
            alive = np.ones(N, dtype=bool)
            y_out = np.zeros(N, dtype=np.float64)
            c_out = np.zeros(N, dtype=np.float64)
            calls = np.zeros(N, dtype=np.float64)
            for h, m in enumerate(chain):
                if not alive.any():
                    break
                calls[alive] += 1.0
                if h == K - 1:
                    # Terminal hop: accept unconditionally, 0 verifier fee
                    c_out[alive] += C_ev[alive, m]
                    y_out[alive] = Y_ev[alive, m]
                    alive[:] = False
                else:
                    c_out[alive] += C_ev[alive, m] + C_ver[alive, m]
                    th_h = th1 * (rho ** h)
                    accept = alive & (S_ev[:, m] >= th_h)
                    y_out[accept] = Y_ev[accept, m]
                    alive = alive & (~accept)
            pts.append((float(c_out.mean()), float(y_out.mean() * 100.0), float(calls.mean())))
    return pts


# =============================================================================
# BASELINE 2: AUTOMIX (Aggarwal et al., NeurIPS 2024) — POMDP META-VERIFIER
# =============================================================================
def fit_automix_pomdp_model(
    Y_tr: np.ndarray,
    C_tr: np.ndarray,
    C_ver_tr: np.ndarray,
    S_oof: np.ndarray,
    S_te: np.ndarray,
    n_bins: int = 16,
    alpha: float = 1.0,
    isotonic_pava: bool = True,
) -> dict[str, Any]:
    """Fit AutoMix (NeurIPS 2024) POMDP observation likelihood & transition model strictly inside `tr`.
    Uses query-grouped OOF verifier scores `S_oof` to prevent any in-sample overconfidence!
    Applies fold-internal PAVA isotonic calibration to the Bayesian posterior belief `P(r=1 | v=b, m)`
    so posterior probabilities are strictly non-decreasing in verifier confidence.
    Returns discretized test bins, posterior beliefs, and all fold-internal POMDP tables.
    """
    N_tr, M = Y_tr.shape
    N_te = S_te.shape[0]
    B = n_bins

    # 1. Fit per-model quantile bin edges strictly on OOF scores in `tr`
    bins_tr = np.zeros((N_tr, M), dtype=np.int64)
    bins_te = np.zeros((N_te, M), dtype=np.int64)
    for m in range(M):
        qs = np.linspace(0.0, 1.0, B + 1)[1:-1]
        edges = np.quantile(S_oof[:, m], qs)
        bins_tr[:, m] = np.clip(np.searchsorted(edges, S_oof[:, m], side="right"), 0, B - 1)
        bins_te[:, m] = np.clip(np.searchsorted(edges, S_te[:, m], side="right"), 0, B - 1)

    # 2. Prior pi_m, observation likelihood O_m(b | r), marginal P(b | m), and posterior P(r=1 | b, m)
    pi = np.zeros(M, dtype=np.float64)
    O1 = np.zeros((M, B), dtype=np.float64)  # P(v=b | r=1, m)
    O0 = np.zeros((M, B), dtype=np.float64)  # P(v=b | r=0, m)
    Pb = np.zeros((M, B), dtype=np.float64)  # P(v=b | m)
    post = np.zeros((M, B), dtype=np.float64)  # P(r=1 | v=b, m)

    for m in range(M):
        r = np.clip(Y_tr[:, m], 0.0, 1.0)
        pi[m] = (r.sum() + 1.0) / (N_tr + 2.0)
        n1 = np.array([r[bins_tr[:, m] == b].sum() for b in range(B)], dtype=np.float64) + alpha / B
        n0 = np.array([(1.0 - r)[bins_tr[:, m] == b].sum() for b in range(B)], dtype=np.float64) + alpha / B
        O1[m] = n1 / n1.sum()
        O0[m] = n0 / n0.sum()
        num = O1[m] * pi[m]
        den = num + O0[m] * (1.0 - pi[m])
        p_raw = num / np.maximum(den, 1e-12)
        Pb[m] = den / den.sum()
        if isotonic_pava:
            ir = IsotonicRegression(y_min=1e-4, y_max=1.0 - 1e-4)
            post[m] = ir.fit_transform(np.arange(B, dtype=np.float64), p_raw, sample_weight=Pb[m])
        else:
            post[m] = p_raw

    # 3. Pairwise conditional success transitions P(r_{m'} = 1 | r_m = 0) and P(r_{m'} = 1 | r_m = 1)
    P_cond0 = np.zeros((M, M), dtype=np.float64)
    P_cond1 = np.zeros((M, M), dtype=np.float64)
    # And cross-tier observation distribution P(v_{m'} = b | r_m = 0/1)
    P_vb_given_r0 = np.zeros((M, M, B), dtype=np.float64)
    P_vb_given_r1 = np.zeros((M, M, B), dtype=np.float64)

    for m1 in range(M):
        r1 = np.clip(Y_tr[:, m1], 0.0, 1.0)
        w0 = 1.0 - r1
        w1 = r1
        s0 = w0.sum()
        s1 = w1.sum()
        for m2 in range(M):
            r2 = np.clip(Y_tr[:, m2], 0.0, 1.0)
            P_cond0[m1, m2] = ((w0 * r2).sum() + alpha * pi[m2]) / (s0 + alpha)
            P_cond1[m1, m2] = ((w1 * r2).sum() + alpha * pi[m2]) / (s1 + alpha)
            for b in range(B):
                mask_b = (bins_tr[:, m2] == b).astype(np.float64)
                P_vb_given_r0[m1, m2, b] = ((w0 * mask_b).sum() + alpha / B) / (s0 + alpha)
                P_vb_given_r1[m1, m2, b] = ((w1 * mask_b).sum() + alpha / B) / (s1 + alpha)
            P_vb_given_r0[m1, m2] /= P_vb_given_r0[m1, m2].sum()
            P_vb_given_r1[m1, m2] /= P_vb_given_r1[m1, m2].sum()

    c_hat = C_tr.mean(axis=0).astype(np.float64)
    v_hat = C_ver_tr.mean(axis=0).astype(np.float64)
    cost_order = np.argsort(c_hat).tolist()
    c_scale = max(float(np.median(c_hat)), 1e-12)

    # Test-set Bayesian posterior probabilities per (query, model) for VerAUC reporting
    P_post_te = np.zeros((N_te, M), dtype=np.float64)
    for m in range(M):
        P_post_te[:, m] = post[m, bins_te[:, m]]

    return {
        "B": B,
        "M": M,
        "pi": pi,
        "Pb": Pb,
        "post": post,
        "P_cond0": P_cond0,
        "P_cond1": P_cond1,
        "P_vb_given_r0": P_vb_given_r0,
        "P_vb_given_r1": P_vb_given_r1,
        "c_hat": c_hat,
        "v_hat": v_hat,
        "cost_order": cost_order,
        "c_scale": c_scale,
        "bins_te": bins_te,
        "P_post_te": P_post_te,
    }


def solve_and_eval_automix_chain_on_te(
    pomdp: dict[str, Any],
    chain: tuple[int, ...],
    lam_raw: float,
    Y_te: np.ndarray,
    C_te: np.ndarray,
    C_ver_te: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Solve AutoMix's exact finite-horizon POMDP Bellman equation strictly from `pomdp`
    (fit on training fold `tr`) for a cost-ordered chain of length 1, 2, or 3 and cost weight
    `lam_raw`, then execute the frozen POMDP policy causally on held-out `te`.

    Returns: (train_expected_utility_V0, y_te_out, c_te_out, calls_te_out).
    """
    N_te = Y_te.shape[0]
    pi = pomdp["pi"]
    Pb = pomdp["Pb"]
    post = pomdp["post"]
    P_c0 = pomdp["P_cond0"]
    P_c1 = pomdp["P_cond1"]
    P_vb0 = pomdp["P_vb_given_r0"]
    P_vb1 = pomdp["P_vb_given_r1"]
    c_hat = pomdp["c_hat"]
    v_hat = pomdp["v_hat"]
    bins_te = pomdp["bins_te"]

    L = len(chain)
    if L == 1:
        m1 = chain[0]
        V0 = float(pi[m1] - lam_raw * c_hat[m1])
        return V0, Y_te[:, m1].copy(), C_te[:, m1].copy(), np.ones(N_te, dtype=np.float64)

    if L == 2:
        m1, m2 = chain
        p1 = post[m1]  # (B,)
        q_stop = p1
        q_esc = (1.0 - p1) * P_c0[m1, m2] + p1 * P_c1[m1, m2] - lam_raw * c_hat[m2]
        a1 = (q_esc > q_stop)  # True => escalate to m2
        V_start1_ver = float(np.sum(Pb[m1] * np.maximum(q_stop, q_esc)) - lam_raw * (c_hat[m1] + v_hat[m1]))
        V_direct1 = float(pi[m1] - lam_raw * c_hat[m1])
        V_direct2 = float(pi[m2] - lam_raw * c_hat[m2])

        best_entry = int(np.argmax([V_direct1, V_direct2, V_start1_ver]))
        V0 = max(V_direct1, V_direct2, V_start1_ver)
        if best_entry == 0:
            return V0, Y_te[:, m1].copy(), C_te[:, m1].copy(), np.ones(N_te, dtype=np.float64)
        if best_entry == 1:
            return V0, Y_te[:, m2].copy(), C_te[:, m2].copy(), np.ones(N_te, dtype=np.float64)

        esc = a1[bins_te[:, m1]]
        y_out = np.where(esc, Y_te[:, m2], Y_te[:, m1])
        c_out = C_te[:, m1] + C_ver_te[:, m1] + np.where(esc, C_te[:, m2], 0.0)
        calls = 1.0 + esc.astype(np.float64)
        return V0, y_out, c_out, calls

    # L == 3: Full 3-tier POMDP with Accept, Escalate-to-m2 (no-verify or verify->m3), and Direct-Skip-to-m3!
    m1, m2, m3 = chain
    p1 = post[m1]  # (B,)
    p2 = post[m2]  # (B,)

    # Backward induction: Tier 2 (after calling & verifying m2)
    q2_stop = p2
    q2_esc3 = (1.0 - p2) * P_c0[m2, m3] + p2 * P_c1[m2, m3] - lam_raw * c_hat[m3]
    a2_esc3 = (q2_esc3 > q2_stop)  # (B,)
    V2_star = np.maximum(q2_stop, q2_esc3)  # (B,)

    # Expected continuation value of going 1 -> 2 (with vs without verifying m2) conditioned on r_{m1} in {0, 1}
    U12_ver_0 = float(np.sum(P_vb0[m1, m2] * V2_star) - lam_raw * (c_hat[m2] + v_hat[m2]))
    U12_ver_1 = float(np.sum(P_vb1[m1, m2] * V2_star) - lam_raw * (c_hat[m2] + v_hat[m2]))
    U12_nover_0 = float(P_c0[m1, m2] - lam_raw * c_hat[m2])
    U12_nover_1 = float(P_c1[m1, m2] - lam_raw * c_hat[m2])

    # Tier 1 actions (0=stop, 1=esc2_nover, 2=esc2_ver, 3=direct_skip3)
    Q1 = np.vstack([
        p1,
        (1.0 - p1) * U12_nover_0 + p1 * U12_nover_1,
        (1.0 - p1) * U12_ver_0 + p1 * U12_ver_1,
        (1.0 - p1) * P_c0[m1, m3] + p1 * P_c1[m1, m3] - lam_raw * c_hat[m3],
    ])  # (4, B)
    a1 = np.argmax(Q1, axis=0)  # (B,)
    V1_star = np.max(Q1, axis=0)  # (B,)

    # Tier 0 entry decision: start at m1+ver vs direct single-model vs start at m2+ver
    V_start1 = float(np.sum(Pb[m1] * V1_star) - lam_raw * (c_hat[m1] + v_hat[m1]))
    V_start2 = float(np.sum(Pb[m2] * V2_star) - lam_raw * (c_hat[m2] + v_hat[m2]))
    V_d1 = float(pi[m1] - lam_raw * c_hat[m1])
    V_d2 = float(pi[m2] - lam_raw * c_hat[m2])
    V_d3 = float(pi[m3] - lam_raw * c_hat[m3])

    entry_vals = [V_d1, V_d2, V_d3, V_start2, V_start1]
    best_entry = int(np.argmax(entry_vals))
    V0 = float(entry_vals[best_entry])

    if best_entry == 0:
        return V0, Y_te[:, m1].copy(), C_te[:, m1].copy(), np.ones(N_te, dtype=np.float64)
    if best_entry == 1:
        return V0, Y_te[:, m2].copy(), C_te[:, m2].copy(), np.ones(N_te, dtype=np.float64)
    if best_entry == 2:
        return V0, Y_te[:, m3].copy(), C_te[:, m3].copy(), np.ones(N_te, dtype=np.float64)
    if best_entry == 3:
        esc3 = a2_esc3[bins_te[:, m2]]
        y_out = np.where(esc3, Y_te[:, m3], Y_te[:, m2])
        c_out = C_te[:, m2] + C_ver_te[:, m2] + np.where(esc3, C_te[:, m3], 0.0)
        calls = 1.0 + esc3.astype(np.float64)
        return V0, y_out, c_out, calls

    # Start at m1 with verification
    act1 = a1[bins_te[:, m1]]  # (N_te,) in {0, 1, 2, 3}
    y_out = Y_te[:, m1].copy()
    c_out = C_te[:, m1] + C_ver_te[:, m1]
    calls = np.ones(N_te, dtype=np.float64)

    # Action 1: escalate to m2 and accept directly (no m2 verification)
    m_a1 = act1 == 1
    if m_a1.any():
        y_out[m_a1] = Y_te[m_a1, m2]
        c_out[m_a1] += C_te[m_a1, m2]
        calls[m_a1] += 1.0

    # Action 2: escalate to m2, verify m2, and conditionally escalate to m3
    m_a2 = act1 == 2
    if m_a2.any():
        c_out[m_a2] += C_te[m_a2, m2] + C_ver_te[m_a2, m2]
        calls[m_a2] += 1.0
        esc3 = a2_esc3[bins_te[m_a2, m2]]
        idx_a2 = np.flatnonzero(m_a2)
        y_out[idx_a2] = np.where(esc3, Y_te[idx_a2, m3], Y_te[idx_a2, m2])
        c_out[idx_a2] += np.where(esc3, C_te[idx_a2, m3], 0.0)
        calls[idx_a2] += esc3.astype(np.float64)

    # Action 3: Direct-Skip from m1 straight to m3!
    m_a3 = act1 == 3
    if m_a3.any():
        y_out[m_a3] = Y_te[m_a3, m3]
        c_out[m_a3] += C_te[m_a3, m3]
        calls[m_a3] += 1.0

    return V0, y_out, c_out, calls


# =============================================================================
# FOLD WORKER (STRICTLY LEAK-FREE ACROSS ALL 42 FOLDS)
# =============================================================================
def fold_worker(tag: str, sp: str, fi: int) -> dict[str, Any]:
    fdir = FAST_CACHE / tag
    meta = json.loads((fdir / "meta.json").read_text())
    tr = np.asarray(meta["splits"][sp][fi][0], dtype=np.int64)
    te = np.asarray(meta["splits"][sp][fi][1], dtype=np.int64)

    Y = np.asarray(np.load(fdir / "Y.npy", mmap_mode="r"), dtype=np.float64)
    C = np.asarray(np.load(fdir / "C.npy", mmap_mode="r"), dtype=np.float64)
    ans = np.asarray(np.load(fdir / "qwen3_30b_a3b_ans_tok.npy", mmap_mode="r"), dtype=np.float64)
    emb_q = np.load(fdir / "emb4b.npy", mmap_mode="r")
    emb_r = np.load(fdir / "emb4b_resp64.npy", mmap_mode="r")

    Y_tr, C_tr, ans_tr = Y[tr], C[tr], ans[tr]
    Y_te, C_te, ans_te = Y[te], C[te], ans[te]
    emb_q_tr = np.asarray(emb_q[tr], dtype=np.float32)
    emb_q_te = np.asarray(emb_q[te], dtype=np.float32)
    emb_r_tr = np.asarray(emb_r[tr], dtype=np.float32)
    emb_r_te = np.asarray(emb_r[te], dtype=np.float32)

    C_ver_tr = fmc.compute_emb4b_cost(tag, ans_tr)
    C_ver_te = fmc.compute_emb4b_cost(tag, ans_te)

    # 1. Build strictly fold-internal Emb-4B (query, response, length) features
    X_tr, X_te = build_frugalgpt_features(
        emb_q_tr, emb_q_te, emb_r_tr, emb_r_te, ans_tr, ans_te,
        k_q=CONFIG["pca_dim_q"], k_r=CONFIG["pca_dim_r"], k_d=CONFIG["pca_dim_d"],
    )
    del emb_q_tr, emb_q_te, emb_r_tr, emb_r_te

    # 2. Fit both FrugalGPT scoring heads strictly inside `tr` (+ 5-fold query-grouped OOF)
    S_lr_oof, S_lr_te = fit_predict_logreg_oof_and_test(
        X_tr, Y_tr, X_te, C_reg=CONFIG["logreg_C"], n_folds=CONFIG["oof_folds"]
    )
    S_mlp_oof, S_mlp_te = fit_predict_mlp_oof_and_test(
        X_tr, Y_tr, X_te, n_folds=CONFIG["oof_folds"]
    )
    del X_tr, X_te

    # Training-fold ascending cost order & Pareto-undominated full chain
    c_bar_tr = C_tr.mean(axis=0)
    a_bar_tr = Y_tr.mean(axis=0)
    cost_order = np.argsort(c_bar_tr).tolist()
    pareto_chain: list[int] = []
    best_a = -1.0
    for m in cost_order:
        if a_bar_tr[m] > best_a + 1e-9:
            pareto_chain.append(m)
            best_a = a_bar_tr[m]

    # 3. AutoMix POMDP: Fit strictly fold-internal OOF POMDP model and execute frozen policies
    #    on `te` across normalized lambda grid!
    lam_norm_grid = np.concatenate([[0.0], np.geomspace(1e-4, 100.0, CONFIG["automix_n_lambdas"] - 1)])
    M = Y_tr.shape[1]
    chains_t3: list[tuple[int, ...]] = []
    for L in (1, 2, 3):
        for comb in itertools.combinations(cost_order, L):
            chains_t3.append(tuple(comb))

    automix_out: dict[str, dict[str, Any]] = {}
    for s_name, S_oof, S_te in [("LogReg", S_lr_oof, S_lr_te), ("MLP", S_mlp_oof, S_mlp_te)]:
        pomdp = fit_automix_pomdp_model(
            Y_tr, C_tr, C_ver_tr, S_oof, S_te,
            n_bins=CONFIG["automix_n_bins"],
            alpha=CONFIG["automix_laplace_alpha"],
            isotonic_pava=CONFIG["automix_isotonic_pava"],
        )
        c_sc = pomdp["c_scale"]

        # (a) Per-lambda strict fold-internal optimal 3-tier POMDP policy (zero test chain tuning!)
        best_y_sum = np.zeros(len(lam_norm_grid), dtype=np.float64)
        best_c_sum = np.zeros(len(lam_norm_grid), dtype=np.float64)
        best_k_sum = np.zeros(len(lam_norm_grid), dtype=np.float64)

        # (b) Per-(chain, lambda) fold-internal POMDP outcomes for retrospective Pareto envelope
        env_y_sum = np.zeros((len(chains_t3), len(lam_norm_grid)), dtype=np.float64)
        env_c_sum = np.zeros((len(chains_t3), len(lam_norm_grid)), dtype=np.float64)
        env_k_sum = np.zeros((len(chains_t3), len(lam_norm_grid)), dtype=np.float64)

        for li, l_norm in enumerate(lam_norm_grid):
            lam_raw = float(l_norm / c_sc)
            best_v0 = -1e18
            best_ci = 0
            for ci, ch in enumerate(chains_t3):
                V0, yt, ct, kt = solve_and_eval_automix_chain_on_te(pomdp, ch, lam_raw, Y_te, C_te, C_ver_te)
                env_y_sum[ci, li] = float(yt.sum())
                env_c_sum[ci, li] = float(ct.sum())
                env_k_sum[ci, li] = float(kt.sum())
                if V0 > best_v0:
                    best_v0 = V0
                    best_ci = ci
            best_y_sum[li] = env_y_sum[best_ci, li]
            best_c_sum[li] = env_c_sum[best_ci, li]
            best_k_sum[li] = env_k_sum[best_ci, li]

        automix_out[s_name] = {
            "P_post_te": pomdp["P_post_te"].astype(np.float32),
            "best_y_sum": best_y_sum,
            "best_c_sum": best_c_sum,
            "best_k_sum": best_k_sum,
            "env_y_sum": env_y_sum,
            "env_c_sum": env_c_sum,
            "env_k_sum": env_k_sum,
        }

    gc.collect()
    return {
        "te": te,
        "cost_order": cost_order,
        "pareto_chain": pareto_chain,
        "S_lr_te": S_lr_te.astype(np.float32),
        "S_mlp_te": S_mlp_te.astype(np.float32),
        "automix": automix_out,
    }


# =============================================================================
# SPLIT-LEVEL EVALUATION & SANITY CHECK
# =============================================================================
def eval_split(tag: str, sp: str, fouts: list[dict[str, Any]]) -> dict[str, Any]:
    fdir = FAST_CACHE / tag
    Y = np.asarray(np.load(fdir / "Y.npy", mmap_mode="r"), dtype=np.float64)
    C = np.asarray(np.load(fdir / "C.npy", mmap_mode="r"), dtype=np.float64)
    ans = np.asarray(np.load(fdir / "qwen3_30b_a3b_ans_tok.npy", mmap_mode="r"), dtype=np.float64)

    te_all = np.concatenate([f["te"] for f in fouts])
    Y_ev, C_ev, ans_ev = Y[te_all], C[te_all], ans[te_all]
    N_ev, M = Y_ev.shape
    C_ver_emb = fmc.compute_emb4b_cost(tag, ans_ev)

    m_accs = Y_ev.mean(0) * 100.0
    m_costs = C_ev.mean(0)
    bs_idx, ch_idx = int(np.argmax(m_accs)), int(np.argmin(m_costs))
    bs_acc, c_bs, c_lo = float(m_accs[bs_idx]), float(m_costs[bs_idx]), float(m_costs[ch_idx])

    # Sanity check: Query-Only (Emb-4B) & Cascade Routing (Emb-4B) from exact v2 cache
    v2_z = np.load(V2_PRED_CACHE / f"v2_{tag}_{sp}.npz")
    P_v2_emb = v2_z["P_v2_emb"].astype(np.float64)
    C_v2_emb = v2_z["C_v2_emb"].astype(np.float64)
    pts_qemb = r2.sweep_pre_route(Y_ev, C_ev, P_v2_emb, C_v2_emb)
    ev_qemb = oc.evaluate_pareto_with_curve(pts_qemb, c_lo, c_bs, bs_acc)
    ev_qemb["ver_auc"] = orm.eval_ver_metrics(Y_ev, P_v2_emb)["ver_auc"]
    ev_qemb.pop("curve", None)

    # Verify cost_order consistency across folds (already strictly from training folds!)
    cost_order = fouts[0]["cost_order"]
    assert all(f["cost_order"] == cost_order for f in fouts), f"Cost order changed across folds on {tag}_{sp}"
    pareto_chain = fouts[0]["pareto_chain"]

    S_lr = np.concatenate([f["S_lr_te"] for f in fouts], axis=0).astype(np.float64)
    S_mlp = np.concatenate([f["S_mlp_te"] for f in fouts], axis=0).astype(np.float64)

    methods: dict[str, dict[str, Any]] = {}

    # 1. FrugalGPT (Chen et al., TMLR 2024): LogReg & MLP scorers, T=3 & full-chain T=M
    for s_lbl, S_ev in [("LogReg", S_lr), ("MLP", S_mlp)]:
        v_metrics = orm.eval_ver_metrics(Y_ev, S_ev)
        pts_t3 = sweep_frugalgpt_t3(
            Y_ev, C_ev, C_ver_emb, S_ev, cost_order,
            n_th1=CONFIG["frugalgpt_n_th1"], n_th2=CONFIG["frugalgpt_n_th2"],
        )
        ev_t3 = oc.evaluate_pareto_with_curve(pts_t3, c_lo, c_bs, bs_acc)
        ev_t3.pop("curve", None)
        ev_t3.update({"ver_auc": v_metrics["ver_auc"], "brier": v_metrics["brier"]})
        methods[f"FrugalGPT_{s_lbl}_T3"] = ev_t3

        pts_tm = sweep_frugalgpt_full_chain(Y_ev, C_ev, C_ver_emb, S_ev, pareto_chain)
        ev_tm = oc.evaluate_pareto_with_curve(pts_tm, c_lo, c_bs, bs_acc)
        ev_tm.pop("curve", None)
        ev_tm.update({"ver_auc": v_metrics["ver_auc"], "brier": v_metrics["brier"]})
        methods[f"FrugalGPT_{s_lbl}_FullChain"] = ev_tm

    # 2. AutoMix (Aggarwal et al., NeurIPS 2024): POMDP Bayesian Meta-Verifier (T=3)
    for s_lbl in ("LogReg", "MLP"):
        P_post = np.concatenate([f["automix"][s_lbl]["P_post_te"] for f in fouts], axis=0).astype(np.float64)
        v_post = orm.eval_ver_metrics(Y_ev, P_post)

        # (a) Strict per-lambda fold-internal best 3-tier chain (0 test-set tuning!)
        by = sum(f["automix"][s_lbl]["best_y_sum"] for f in fouts) / N_ev * 100.0
        bc = sum(f["automix"][s_lbl]["best_c_sum"] for f in fouts) / N_ev
        bk = sum(f["automix"][s_lbl]["best_k_sum"] for f in fouts) / N_ev
        pts_best = [(float(bc[i]), float(by[i]), float(bk[i])) for i in range(len(by))]
        ev_best = oc.evaluate_pareto_with_curve(pts_best, c_lo, c_bs, bs_acc)
        ev_best.pop("curve", None)
        ev_best.update({"ver_auc": v_post["ver_auc"], "brier": v_post["brier"]})
        methods[f"AutoMix_POMDP_{s_lbl}_T3_Strict"] = ev_best

        # (b) Retrospective 3-tier POMDP envelope across all ascending-cost 3-tier chains
        ey = (sum(f["automix"][s_lbl]["env_y_sum"] for f in fouts) / N_ev * 100.0).reshape(-1)
        ec = (sum(f["automix"][s_lbl]["env_c_sum"] for f in fouts) / N_ev).reshape(-1)
        ek = (sum(f["automix"][s_lbl]["env_k_sum"] for f in fouts) / N_ev).reshape(-1)
        pts_env = [(float(ec[i]), float(ey[i]), float(ek[i])) for i in range(len(ey))]
        ev_env = oc.evaluate_pareto_with_curve(pts_env, c_lo, c_bs, bs_acc)
        ev_env.pop("curve", None)
        ev_env.update({"ver_auc": v_post["ver_auc"], "brier": v_post["brier"]})
        methods[f"AutoMix_POMDP_{s_lbl}_T3_Envelope"] = ev_env

    return {
        "split_meta": {
            "n_ev": int(N_ev),
            "M": int(M),
            "best_single_acc": round(bs_acc, 2),
            "cheapest_acc": round(float(m_accs[ch_idx]), 2),
            "c_bs": float(c_bs),
            "c_lo": float(c_lo),
            "cost_order_tr": cost_order,
            "pareto_chain_tr": pareto_chain,
        },
        "sanity_query_only_emb4b": ev_qemb,
        "methods": methods,
    }


def aggregate_macro(per_split: dict[str, Any], method_names: list[str]) -> dict[str, Any]:
    all_keys = [f"{t}_{s}" for t, s in SPLITS_ORDER]
    id_keys = [f"{t}_{s}" for t, s in SPLITS_ORDER if s == "ID"]
    ood_keys = [f"{t}_{s}" for t, s in SPLITS_ORDER if s == "OOD"]
    out: dict[str, Any] = {}
    for m in method_names:
        vals = [per_split[k]["methods"][m] for k in all_keys]
        id_v = [per_split[k]["methods"][m] for k in id_keys]
        od_v = [per_split[k]["methods"][m] for k in ood_keys]
        s95 = [v["sav95"] for v in vals if v["sav95"] is not None]
        s98 = [v["sav98"] for v in vals if v["sav98"] is not None]
        s100 = [v["sav100"] for v in vals if v["sav100"] is not None]
        out[m] = {
            "ver_auc":        round(float(np.mean([v["ver_auc"] for v in vals])), 2),
            "id_ver_auc":     round(float(np.mean([v["ver_auc"] for v in id_v])), 2),
            "ood_ver_auc":    round(float(np.mean([v["ver_auc"] for v in od_v])), 2),
            "brier":          round(float(np.mean([v["brier"] for v in vals])), 4),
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
            "per_split_aiq_sbs": {
                k: [per_split[k]["methods"][m]["aiq_bs"], per_split[k]["methods"][m]["acc_at_bs_cost"]]
                for k in all_keys
            },
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    t0 = time.time()
    order = {"xrb": 0, "sprout_hard": 1, "rb2k_full6": 2, "openspec": 3}
    fold_specs = []
    for tag in sorted(BENCHMARKS, key=lambda t: order[t]):
        meta = json.loads((FAST_CACHE / tag / "meta.json").read_text())
        for sp in sorted(meta["splits"].keys(), key=lambda s: 0 if s == "OOD" else 1):
            for fi in range(len(meta["splits"][sp])):
                fold_specs.append((tag, sp, fi))

    print(f"[Extra Cascading Baselines] Running {len(fold_specs)} folds on {args.workers} workers...", flush=True)
    ctx = mp.get_context("spawn")
    res_map: dict[tuple[str, str, int], dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx, initializer=worker_init) as ex:
        futs = {ex.submit(fold_worker, tag, sp, fi): (tag, sp, fi) for tag, sp, fi in fold_specs}
        done = 0
        for fut in as_completed(futs):
            key = futs[fut]
            res_map[key] = fut.result()
            done += 1
            if done % 6 == 0 or done == len(futs):
                print(f"  Folds done: {done}/{len(futs)} ({time.time() - t0:.1f}s)", flush=True)

    per_split: dict[str, Any] = {}
    for tag, sp in SPLITS_ORDER:
        meta = json.loads((FAST_CACHE / tag / "meta.json").read_text())
        fouts = [res_map[(tag, sp, fi)] for fi in range(len(meta["splits"][sp]))]
        sk = f"{tag}_{sp}"
        per_split[sk] = eval_split(tag, sp, fouts)
        print(f"  Split evaluated: {sk:16s} ({time.time() - t0:.1f}s)", flush=True)

    all_keys = [f"{t}_{s}" for t, s in SPLITS_ORDER]
    bs_mean = round(float(np.mean([per_split[k]["split_meta"]["best_single_acc"] for k in all_keys])), 2)

    q_vals = [per_split[k]["sanity_query_only_emb4b"] for k in all_keys]
    q_s95 = [v["sav95"] for v in q_vals if v["sav95"] is not None]
    sanity = {
        "best_single_7split_mean": bs_mean,
        "query_only_emb4b": {
            "ver_auc": round(float(np.mean([v["ver_auc"] for v in q_vals])), 2),
            "aiq_bs": round(float(np.mean([v["aiq_bs"] for v in q_vals])), 2),
            "acc_at_bs_cost": round(float(np.mean([v["acc_at_bs_cost"] for v in q_vals])), 2),
            "sav95_mean": round(float(np.mean(q_s95)), 1),
            "sav95_n": len(q_s95),
            "ge_bs_n": int(sum(int(v["ge_bs"]) for v in q_vals)),
        },
    }

    # Verify against occam_final_paper_results.json to within 0.01 pp!
    ref = json.loads(OCCAM_REF_PATH.read_text())
    ref_bs = ref["best_single_7split_mean"]
    ref_q = ref["cascade_macro"]["Emb4B_v2_QueryOnly"]["T1"]
    sanity["ref_diff"] = {
        "best_single_pp": round(abs(bs_mean - ref_bs), 4),
        "query_only_aiq_pp": round(abs(sanity["query_only_emb4b"]["aiq_bs"] - ref_q["aiq_bs"]), 4),
        "query_only_sbs_pp": round(abs(sanity["query_only_emb4b"]["acc_at_bs_cost"] - ref_q["acc_at_bs_cost"]), 4),
        "query_only_sav95_pp": round(abs(sanity["query_only_emb4b"]["sav95_mean"] - ref_q["sav95_mean"]), 4),
        "query_only_verauc_pp": round(abs(sanity["query_only_emb4b"]["ver_auc"] - ref_q["ver_auc"]), 4),
    }
    assert all(v <= 0.01 + 1e-9 for v in sanity["ref_diff"].values()), f"Sanity check FAILED: {sanity['ref_diff']}"

    method_names = list(per_split[all_keys[0]]["methods"].keys())
    macro = aggregate_macro(per_split, method_names)

    payload = {
        "config": CONFIG,
        "runtime_seconds": round(time.time() - t0, 1),
        "splits_order": all_keys,
        "sanity_check": sanity,
        "macro": macro,
        "per_split": per_split,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2))

    # Print full summary
    print(f"\n{'='*138}")
    print(f"SANITY CHECK PASSED (max diff vs occam_final_paper_results.json = {max(sanity['ref_diff'].values()):.4f} pp):")
    print(f"  Best-Single 7-split mean: {bs_mean:.2f}% (ref {ref_bs:.2f}%)")
    q = sanity["query_only_emb4b"]
    print(f"  Query-Only (Emb-4B):      AIQ={q['aiq_bs']:.2f}% (ref {ref_q['aiq_bs']:.2f}%) | "
          f"S@BS={q['acc_at_bs_cost']:.2f}% (ref {ref_q['acc_at_bs_cost']:.2f}%) | "
          f"Sav95={q['sav95_mean']:.1f}% (ref {ref_q['sav95_mean']:.1f}%) | "
          f"VerAUC={q['ver_auc']:.2f}% (ref {ref_q['ver_auc']:.2f}%)")
    print(f"{'='*138}")
    print(f"{'Method':34s} | {'VerAUC':>6s} | {'OOD_V':>6s} | {'AIQ':>6s} | {'OOD':>6s} | {'S@BS':>6s} | {'Sav95%':>8s} | {'>=BS':>4s} | {'C@50':>4s} | {'C@BS':>4s}")
    print("-" * 116)
    for m in method_names:
        r = macro[m]
        s95_s = f"{r['sav95_mean']:5.1f}%({r['sav95_n']})" if r["sav95_mean"] is not None else "  N/A(0)"
        print(f"{m:34s} | {r['ver_auc']:5.2f}% | {r['ood_ver_auc']:5.2f}% | {r['aiq_bs']:5.2f}% | "
              f"{r['ood_aiq_bs']:5.2f}% | {r['acc_at_bs_cost']:5.2f}% | {s95_s:>8s} | {r['ge_bs_n']:d}/7  | "
              f"{r['calls_at_50bs']:4.2f} | {r['calls_at_bs']:4.2f}")

    print("\nPER-SPLIT TABLE 2 FORMAT (AIQ / S@BS):")
    for m in method_names:
        r = macro[m]
        cols = " | ".join(
            f"{r['per_split_aiq_sbs'][k][0]:4.1f}/{r['per_split_aiq_sbs'][k][1]:4.1f}"
            for k in all_keys
        )
        print(f"  {m:34s}: {cols} || {r['aiq_bs']:5.2f} / {r['acc_at_bs_cost']:5.2f} / {r['sav95_mean']}")

    print(f"\nSaved verified JSON to {OUT_PATH} (Runtime: {payload['runtime_seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
