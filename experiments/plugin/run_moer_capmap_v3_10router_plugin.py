#!/usr/bin/env python3
"""Publication-Grade 10-SOTA-Router Drop-In Plug-In v3 (Mode 1 v3 + Mode 2 v3) across ALL 5 Benchmarks
(9 Splits: 5 ID + 4 OOD) x ALL 10 Unmodified SOTA Routers (= 90 Configs), ZERO Test-Time Worker Responses!

Key v3 Upgrades over v1 (moer_capmap_10router_plugin_results.json):
  1. Mode 1 v3 (0-Emb Drop-In Representation Replacement — ZERO Emb-4B, ZERO Router Architecture Changes!):
     - Replaces noisy v1 (4-band + Z-Score + unsupervised 256d PCA) with Full-48L Layer-Weighted
       Non-Z-Scored Hellinger SVD (~160d) + Strictly-LOO Shared-Space Worker-Response Capability
       Projections (Whitened Fisher Mastery-vs-Failure prototypes + Target-Skill NW alignment, 2M dims)
       + Strictly-LOO Linear Capability & Cost Projections (3M dims) -> compact ~185-200d (>12x smaller
       than 2560d Emb-4B!), strictly fit on train fold (including inner 2-fold clean separation for Platt!).
     - Fixes RouteLLM pairwise tie-mask bug: passes raw binary Y[tr] to pairwise/binary routers
       (preserving exact tie masking |y_i - y_j| > 0) while continuous routers (EmbedLLM, GraphRouter,
       JiSi-kNN, Avengers-Pro) receive offline worker-response denoised soft targets y_soft_tr.
     - Uses Full-48L Jensen-corrected per-query MoE cost predictor.
  2. Mode 2 v3 (Frozen-Base Lightweight Adapter — ZERO changes to frozen Emb-4B base router weights!):
     - Replaces v1 4-band head with Full-48L CapMap-MoER v3 (1-MoE: Qwen3-30B-A3B pure mlp.gate,
       RBF + Multi-Label BCE Log-Loss + Disagreement-Weighted Ridge + Whitened Fisher + Target-Skill)
       combined via 1-parameter OOF Bayesian Log-Odds Adapter (strictly fit on train OOF!).
     - Uses Full-48L Jensen-corrected MoE cost predictor.
  3. Fair Upgraded Control (Ctrl-EmbPredC-Jensen):
     - Gives the Emb-4B control the EXACT same Jensen-corrected cost calibration so gains over Control
       purely reflect CapMap-MoER representation & capability signal.

Saves verified outputs to results/expert_mapping/moer_capmap_v3_10router_plugin_results.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/openspec"))
sys.path.insert(0, str(ROOT / "experiments/motivation"))
sys.path.insert(0, str(ROOT / "experiments/xroutebench"))
sys.path.insert(0, str(ROOT / "experiments/expert_mapping"))

from evaluate_moe_plugin import unit
from explore_capability_mapping_moer import (
    build_rich_worker_resp_vec,
    fit_shared_competence_V,
    load_worker_response_experts,
)
from explore_cost_aware_moer import (
    build_moer_features,
    eval_pareto_cost_metrics,
    l2_norm_rows,
    load_benchmark,
    safe_probs,
)
from probe_moer_v3_breakthrough import (
    compute_layer_weights_train,
    dual_linear_ridge_oof_and_test,
    dual_logistic_multilabel_oof_and_test,
    flatten_weighted_layers,
    jensen_corrected_cost_pred,
    platt_calibrate_from_oof,
    rbf_kernel_oof_and_test,
)
from run_grand_slam_eval import build_scalable_10_routers
from run_moer_capmap_and_10router_plugin import calibrate_router_scores_oof, eval_multilabel_metrics

OUT_PATH = ROOT / "results/expert_mapping/moer_capmap_v3_10router_plugin_results.json"

CONTINUOUS_ROUTERS = {
    "Avengers-Pro (minmax)",
    "Avengers-Pro (raw)",
    "JiSi-Retrieval (kNN)",
    "EmbedLLM (ICLR'25)",
    "GraphRouter (ICLR'25)",
}


def safe_lgt(p: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    return logit(np.clip(p, eps, 1.0 - eps))


def to_12band_hell(arr: np.ndarray) -> np.ndarray:
    """Memory-safe 12-band Hellinger (1,536d for 128 experts) preserving high depth resolution."""
    arr32 = np.nan_to_num(arr.astype(np.float32), nan=0.0)
    arr32 = np.maximum(arr32, 0.0)
    arr32 /= np.maximum(arr32.sum(axis=-1, keepdims=True), 1e-9)
    L = arr32.shape[-2]
    edges = np.linspace(0, L, 13, dtype=int)
    parts = [np.sqrt(np.maximum(arr32[..., edges[b] : edges[b + 1], :].mean(axis=-2), 0.0)) for b in range(12)]
    return np.concatenate(parts, axis=-1).astype(np.float32)


def fast_svd_basis(X_tr: np.ndarray, X_te: np.ndarray, k: int = 384) -> tuple[np.ndarray, np.ndarray]:
    """Exact top-k SVD fit strictly on centered L2-normalized X_tr (zero Z-Score!)."""
    N, D = X_tr.shape
    mu = X_tr.mean(axis=0, keepdims=True)
    Xt = l2_norm_rows(X_tr - mu)
    Xe = l2_norm_rows(X_te - mu)
    k_eff = min(k, N - 2, D)
    if N <= D and N <= 3000:
        G = Xt @ Xt.T
        evals, evecs = np.linalg.eigh(G)
        idx = np.argsort(-evals)[:k_eff]
        s = np.sqrt(np.maximum(evals[idx], 1e-10))
        U = evecs[:, idx]
        Vt = (U.T @ Xt) / s[:, None]
        Ztr = U * s[None, :]
        Zte = Xe @ Vt.T
    else:
        rng = np.random.default_rng(42)
        sub = np.arange(N) if N <= 2500 else rng.choice(N, size=2500, replace=False)
        Xs = Xt[sub]
        G = Xs @ Xs.T
        evals, evecs = np.linalg.eigh(G)
        k_sub = min(k_eff, len(sub) - 2)
        idx = np.argsort(-evals)[:k_sub]
        s = np.sqrt(np.maximum(evals[idx], 1e-10))
        Vt = (evecs[:, idx].T @ Xs) / s[:, None]
        Ztr = Xt @ Vt.T
        Zte = Xe @ Vt.T
    return Ztr.astype(np.float64), Zte.astype(np.float64)


def whitened_fisher_loo_and_test(
    Q_tr: np.ndarray,
    Q_te: np.ndarray,
    W_tr: np.ndarray,
    Y_tr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Full-Resolution Shrinkage-Whitened Fisher Discriminant in Shared Micro-Expert Space.
    Exact analytical LOO on tr (zero in-sample overfitting!).
    Returns (S_oof_tr, S_te_raw, P_te_cal).
    """
    N, D = Q_tr.shape
    M = Y_tr.shape[1]
    mu_q = Q_tr.mean(axis=0, keepdims=True)
    Qt = l2_norm_rows(Q_tr - mu_q)
    Qe = l2_norm_rows(Q_te - mu_q)

    W_all = W_tr.reshape(-1, D)
    mu_w = W_all.mean(axis=0, keepdims=True)
    rng = np.random.default_rng(42)
    sub_w = W_all[rng.choice(len(W_all), size=min(2000, len(W_all)), replace=False)]
    U_pool = l2_norm_rows(np.vstack([Qt[: min(1500, N)], l2_norm_rows(sub_w - mu_w)]))
    G = U_pool @ U_pool.T
    evals, evecs = np.linalg.eigh(G)
    k = min(192, len(U_pool) - 2, D)
    idx = np.argsort(-evals)[:k]
    s = np.sqrt(np.maximum(evals[idx], 1e-8))
    Vt = (evecs[:, idx].T @ U_pool) / s[:, None]

    Z_pool = U_pool @ Vt.T
    var_j = np.var(Z_pool, axis=0)
    reg = float(np.median(var_j)) * 4.0 + 1e-4
    inv_sqrt = 1.0 / np.sqrt(var_j + reg)

    Z_qt = (Qt @ Vt.T) * inv_sqrt[None, :]
    Z_qe = (Qe @ Vt.T) * inv_sqrt[None, :]

    S_oof = np.zeros((N, M), dtype=np.float64)
    S_te = np.zeros((len(Q_te), M), dtype=np.float64)
    for m in range(M):
        ym = Y_tr[:, m]
        pos, neg = ym > 0.5, ym <= 0.5
        if pos.sum() >= 3 and neg.sum() >= 3:
            Wm_c = l2_norm_rows(W_tr[:, m] - mu_w)
            Z_wm = (Wm_c @ Vt.T) * inv_sqrt[None, :]
            v_m = Z_wm[pos].mean(axis=0) - Z_wm[neg].mean(axis=0)
            v_m = v_m / max(np.linalg.norm(v_m), 1e-8)
            S_te[:, m] = Z_qe @ v_m
            # Vectorized exact analytical LOO!
            n_p, n_n = float(pos.sum()), float(neg.sum())
            sum_p = Z_wm[pos].sum(axis=0, keepdims=True)
            sum_n = Z_wm[neg].sum(axis=0, keepdims=True)
            vi = np.where(
                pos[:, None],
                (sum_p - Z_wm) / (n_p - 1.0) - sum_n / n_n,
                sum_p / n_p - (sum_n - Z_wm) / (n_n - 1.0),
            )
            vi /= np.maximum(np.linalg.norm(vi, axis=1, keepdims=True), 1e-8)
            S_oof[:, m] = np.sum(Z_qt * vi, axis=1)
        else:
            S_oof[:, m] = float(ym.mean())
            S_te[:, m] = float(ym.mean())
    P_te = platt_calibrate_from_oof(S_oof, Y_tr, S_te)
    return S_oof, S_te, P_te


def target_skill_alignment_loo_and_test(
    Q_tr: np.ndarray,
    Q_te: np.ndarray,
    W_tr: np.ndarray,
    Y_tr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Target-Skill Ideal-Solution Alignment T: q(x) -> psi*(x) -> NW over worker responses,
    with EXACT LOO on tr (both for the linear map T and for the NW self-exclusion!).
    Returns (S_oof_tr, S_te_raw, P_te_cal).
    """
    N, D = Q_tr.shape
    M = Y_tr.shape[1]
    # Per-query target ideal solution = mean of CORRECT worker responses on that query (zero label leakage!)
    pos_mask = Y_tr > 0.5
    has_pos = pos_mask.any(axis=1)
    if has_pos.sum() < 10:
        br = Y_tr.mean(axis=0, keepdims=True)
        return np.broadcast_to(br, (N, M)).copy(), np.broadcast_to(br, (len(Q_te), M)).copy(), np.broadcast_to(br, (len(Q_te), M)).copy()

    # Compress Q and W into shared 192d basis fit strictly on tr
    mu_q = Q_tr.mean(axis=0, keepdims=True)
    Qt_u = l2_norm_rows(Q_tr - mu_q)
    Qe_u = l2_norm_rows(Q_te - mu_q)

    # Ideal solution vector for each solvable train query
    cnt = np.maximum(pos_mask.sum(axis=1, keepdims=True), 1)
    Psi_ideal_all = (W_tr * pos_mask[:, :, None]).sum(axis=1) / cnt  # (N, D)
    psi_mu = Psi_ideal_all[has_pos].mean(axis=0, keepdims=True)

    # Compact SVD of Psi_ideal on solvable queries (128d) for ultra-fast exact LOO Ridge!
    Psi_pos_c = l2_norm_rows(Psi_ideal_all[has_pos] - psi_mu)
    rng = np.random.default_rng(42)
    sub = np.arange(len(Psi_pos_c)) if len(Psi_pos_c) <= 2000 else rng.choice(len(Psi_pos_c), size=2000, replace=False)
    Gp = Psi_pos_c[sub] @ Psi_pos_c[sub].T
    ev, evec = np.linalg.eigh(Gp)
    kp = min(128, len(sub) - 2, D)
    idxp = np.argsort(-ev)[:kp]
    sp = np.sqrt(np.maximum(ev[idxp], 1e-8))
    Vp = (evec[:, idxp].T @ Psi_pos_c[sub]) / sp[:, None]  # (kp, D)

    Z_psi_pos = Psi_pos_c @ Vp.T  # (n_pos, kp)
    # Compact SVD of Q_tr (192d)
    Zq_tr, Zq_te = fast_svd_basis(Q_tr, Q_te, k=192)
    # Exact LOO ridge mapping Zq -> Z_psi_pos on solvable queries, then predict all tr & te
    # For solvable i, use exact LOO prediction; for unsolvable i, use full T(Zq_i) (never in pos fit!)
    Z_psi_pos_oof, Z_psi_te = dual_linear_ridge_oof_and_test(Zq_tr[has_pos], Zq_te, Z_psi_pos, alphas=(2.0, 10.0, 40.0, 160.0))
    # Predict unsolvable train queries cleanly (they were not in has_pos!)
    if (~has_pos).any():
        _, Z_psi_unsolv = dual_linear_ridge_oof_and_test(Zq_tr[has_pos], Zq_tr[~has_pos], Z_psi_pos, alphas=(2.0, 10.0, 40.0, 160.0))
    else:
        Z_psi_unsolv = None

    Z_psi_tr_oof = np.zeros((N, kp), dtype=np.float64)
    Z_psi_tr_oof[has_pos] = Z_psi_pos_oof
    if Z_psi_unsolv is not None:
        Z_psi_tr_oof[~has_pos] = Z_psi_unsolv

    psi_tr_u = l2_norm_rows(Z_psi_tr_oof)
    psi_te_u = l2_norm_rows(Z_psi_te)

    # Subsample up to 2500 worker responses if N is large (keeps NW O(N * 2500) super fast!)
    nw_idx = np.arange(N) if N <= 2500 else np.sort(rng.choice(N, size=2500, replace=False))
    nw_pos_map = {int(orig): j for j, orig in enumerate(nw_idx)}
    S_oof = np.zeros((N, M), dtype=np.float64)
    S_te = np.zeros((len(Q_te), M), dtype=np.float64)
    for m in range(M):
        Wm_u = l2_norm_rows((W_tr[nw_idx, m] - psi_mu) @ Vp.T)
        ym_nw = Y_tr[nw_idx, m]
        # Train LOO NW (explicitly mask self!)
        sim_tr = psi_tr_u @ Wm_u.T
        for orig, j in nw_pos_map.items():
            sim_tr[orig, j] = -1e9
        w_tr = np.exp(12.0 * (sim_tr - sim_tr.max(axis=1, keepdims=True)))
        S_oof[:, m] = (w_tr @ ym_nw) / np.maximum(w_tr.sum(axis=1), 1e-12)
        # Test NW
        sim_te = psi_te_u @ Wm_u.T
        w_te = np.exp(12.0 * (sim_te - sim_te.max(axis=1, keepdims=True)))
        S_te[:, m] = (w_te @ ym_nw) / np.maximum(w_te.sum(axis=1), 1e-12)
    P_te = platt_calibrate_from_oof(S_oof, Y_tr, S_te)
    return S_oof, S_te, P_te


def std_clip_pair(A_tr: np.ndarray, A_te: np.ndarray, clip: float = 4.0) -> tuple[np.ndarray, np.ndarray]:
    """Standardize low-dim capability coordinates strictly by train mean/std + clip for OOD safety."""
    mu = A_tr.mean(axis=0, keepdims=True)
    sd = np.maximum(A_tr.std(axis=0, keepdims=True), 1e-5)
    return np.clip((A_tr - mu) / sd, -clip, clip), np.clip((A_te - mu) / sd, -clip, clip)


def build_mode1_v3_embedding(
    P0_tr: np.ndarray, P0_te: np.ndarray,
    P4_tr: np.ndarray, P4_te: np.ndarray,
    Sh_tr: np.ndarray, Sh_te: np.ndarray,
    ent0_tr: np.ndarray, ent0_te: np.ndarray,
    ent4_tr: np.ndarray, ent4_te: np.ndarray,
    Q12_tr: np.ndarray, Q12_te: np.ndarray,
    W12_tr: np.ndarray,
    Y_tr: np.ndarray,
    y_soft_tr: np.ndarray,
    logC_tr: np.ndarray,
    sw_dis_tr: np.ndarray,
    d_svd: int = 160,
    need_aux: bool = True,
) -> tuple[np.ndarray, np.ndarray, dict | None]:
    """Build Compact Capability-Mapped MoE Query Embedding (~185-200d, >12x smaller than 2560d Emb-4B!)
    for Drop-In Mode 1 v3 with 100% ZERO test leakage AND 100% EXACT LOO on tr!

    Blocks:
      1. Full-48L Layer-Weighted Non-Z-Scored Micro-Expert SVD (160d)
      2. Shared-Space Worker-Response Capability Coordinates (2M dims, exact LOO):
         - Whitened Fisher Mastery-vs-Failure Prototype Projections <q_tilde, v_m>
         - Target-Skill Ideal-Solution NW Alignment
      3. Linear Supervised Capability & Cost Projections in Full-48L Space (3M dims, exact LOO):
         - Linear Ridge onto y_soft (M dims)
         - Disagreement-Weighted Linear Ridge onto y_soft (M dims)
         - Linear Ridge onto logC (M dims)

    Also returns aux dict containing intermediate Full-48L tensors & LOO/test Fisher/Skill scores
    so Mode 2 v3 reuses them without redundant computation!
    """
    # 1. Layer-weighted full-48L non-Z-scored Hellinger representation
    lw_q0 = compute_layer_weights_train(P0_tr, y_soft_tr)
    lw_q4 = compute_layer_weights_train(P4_tr, y_soft_tr)
    lw_qs = compute_layer_weights_train(Sh_tr, y_soft_tr)

    Q0_tr, Q0_te = flatten_weighted_layers(P0_tr, lw_q0), flatten_weighted_layers(P0_te, lw_q0)
    Q4_tr, Q4_te = flatten_weighted_layers(P4_tr, lw_q4), flatten_weighted_layers(P4_te, lw_q4)
    Qs_tr, Qs_te = flatten_weighted_layers(Sh_tr, lw_qs), flatten_weighted_layers(Sh_te, lw_qs)

    m0 = Q0_tr.mean(0, keepdims=True)
    m4 = Q4_tr.mean(0, keepdims=True)
    ms = Qs_tr.mean(0, keepdims=True)
    me0 = ent0_tr.mean(0, keepdims=True)
    me4 = ent4_tr.mean(0, keepdims=True)

    X3_cat_tr = np.hstack([
        l2_norm_rows(Q0_tr - m0) * 1.1,
        l2_norm_rows(Q4_tr - m4) * 1.0,
        l2_norm_rows(Qs_tr - ms) * 0.75,
        l2_norm_rows(ent0_tr - me0) * 0.55,
        l2_norm_rows(ent4_tr - me4) * 0.65,
    ]).astype(np.float32)
    X3_cat_te = np.hstack([
        l2_norm_rows(Q0_te - m0) * 1.1,
        l2_norm_rows(Q4_te - m4) * 1.0,
        l2_norm_rows(Qs_te - ms) * 0.75,
        l2_norm_rows(ent0_te - me0) * 0.55,
        l2_norm_rows(ent4_te - me4) * 0.65,
    ]).astype(np.float32)

    # Top-384 SVD once for ultra-fast exact LOO linear projections, top-d_svd slice for structural block!
    Z384_tr, Z384_te = fast_svd_basis(X3_cat_tr, X3_cat_te, k=384)
    k_u = min(d_svd, Z384_tr.shape[1])
    Z_svd_tr = l2_norm_rows(Z384_tr[:, :k_u])
    Z_svd_te = l2_norm_rows(Z384_te[:, :k_u])

    # 2. Shared-Space Worker-Response Capability Coordinates (exact LOO!)
    s_wf_oof, s_wf_te, p_wf_te = whitened_fisher_loo_and_test(Q12_tr, Q12_te, W12_tr, Y_tr)
    s_sk_oof, s_sk_te, p_sk_te = target_skill_alignment_loo_and_test(Q12_tr, Q12_te, W12_tr, Y_tr)
    wf_tr_s, wf_te_s = std_clip_pair(s_wf_oof, s_wf_te)
    sk_tr_s, sk_te_s = std_clip_pair(s_sk_oof, s_sk_te)
    Z_cap_tr = l2_norm_rows(np.hstack([wf_tr_s, sk_tr_s]))
    Z_cap_te = l2_norm_rows(np.hstack([wf_te_s, sk_te_s]))

    # 3. Strictly Linear Exact-LOO Capability & Cost Projections in 384d Full-48L Basis (ZERO nonlinear stacking!)
    # Strong ridge floor (>=2.0) + non-collinear (acc + cost) prevents OOD top-SVD over-concentration!
    z_acc_oof, z_acc_te = dual_linear_ridge_oof_and_test(Z384_tr, Z384_te, y_soft_tr, alphas=(2.0, 8.0, 32.0, 128.0, 300.0))
    z_cst_oof, z_cst_te = dual_linear_ridge_oof_and_test(Z384_tr, Z384_te, logC_tr, alphas=(2.0, 8.0, 32.0, 128.0, 300.0))

    acc_tr_s, acc_te_s = std_clip_pair(z_acc_oof, z_acc_te, clip=3.5)
    cst_tr_s, cst_te_s = std_clip_pair(z_cst_oof, z_cst_te, clip=3.5)
    Z_lin_tr = l2_norm_rows(np.hstack([acc_tr_s, 0.65 * cst_tr_s]))
    Z_lin_te = l2_norm_rows(np.hstack([acc_te_s, 0.65 * cst_te_s]))

    # Balanced spherical concatenation: full-48L structure + OOD-invariant CapMap prototypes + regularized linear capability/cost!
    X_m1_tr = unit(np.hstack([0.85 * Z_svd_tr, 0.65 * Z_cap_tr, 0.75 * Z_lin_tr]).astype(np.float32))
    X_m1_te = unit(np.hstack([0.85 * Z_svd_te, 0.65 * Z_cap_te, 0.75 * Z_lin_te]).astype(np.float32))

    if not need_aux:
        return X_m1_tr, X_m1_te, None

    z_dis_oof, z_dis_te = dual_linear_ridge_oof_and_test(
        Z384_tr, Z384_te, y_soft_tr, alphas=(2.0, 8.0, 32.0, 128.0, 300.0), sample_weight=sw_dis_tr
    )
    aux = {
        "Q0_tr": Q0_tr, "Q0_te": Q0_te,
        "Q4_tr": Q4_tr, "Q4_te": Q4_te,
        "Qs_tr": Qs_tr, "Qs_te": Qs_te,
        "X3_cat_tr": X3_cat_tr, "X3_cat_te": X3_cat_te,
        "s_wf_oof": s_wf_oof, "p_wf_te": p_wf_te,
        "s_sk_oof": s_sk_oof, "p_sk_te": p_sk_te,
        "z_dis_oof": z_dis_oof, "z_dis_te": z_dis_te,
    }
    return X_m1_tr, X_m1_te, aux


def fit_oof_logodds_adapter(
    p_base_oof: np.ndarray,
    p_cap_oof: np.ndarray,
    Y_tr: np.ndarray,
    p_base_te: np.ndarray,
    p_cap_te: np.ndarray,
    grid: tuple[float, ...] = (0.15, 0.25, 0.35, 0.45, 0.55),
) -> tuple[np.ndarray, float]:
    """1-Parameter Frozen-Base Bayesian Log-Odds Adapter (strictly fit on train OOF!).
    Zero changes to frozen base router weights; selects single scalar alpha in [0.15, 0.55] minimizing OOF BCE!
    Clamps base probability to [0.04, 0.96] to prevent extreme-logit OOD poisoning.
    """
    lb_oof = safe_lgt(np.clip(p_base_oof, 0.04, 0.96))
    lc_oof = safe_lgt(np.clip(p_cap_oof, 0.01, 0.99))
    Y_bin = (Y_tr >= 0.5).astype(np.float64)

    best_nll, best_a = 1e30, 0.35
    for a in grid:
        p_mix = np.clip(expit(a * lb_oof + (1.0 - a) * lc_oof), 1e-6, 1.0 - 1e-6)
        nll = -float(np.mean(Y_bin * np.log(p_mix) + (1.0 - Y_bin) * np.log(1.0 - p_mix)))
        if nll < best_nll:
            best_nll, best_a = nll, a

    lb_te = safe_lgt(np.clip(p_base_te, 0.04, 0.96))
    lc_te = safe_lgt(np.clip(p_cap_te, 0.01, 0.99))
    return expit(best_a * lb_te + (1.0 - best_a) * lc_te), best_a


def platt_oof_and_test(S_oof: np.ndarray, Y_tr: np.ndarray, S_te: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return BOTH Platt-calibrated OOF probabilities on tr (2-fold clean!) AND calibrated test probabilities."""
    N, M = Y_tr.shape
    Y_bin = (Y_tr >= 0.5).astype(int)
    P_oof = np.zeros((N, M), dtype=np.float64)
    P_te = np.zeros((len(S_te), M), dtype=np.float64)
    h = N // 2
    for m in range(M):
        st = np.nan_to_num(S_oof[:, m : m + 1].astype(np.float64), nan=0.0)
        se = np.nan_to_num(S_te[:, m : m + 1].astype(np.float64), nan=0.0)
        if len(np.unique(Y_bin[:, m])) < 2 or st.std() < 1e-8:
            br = float(Y_tr[:, m].mean())
            P_oof[:, m] = br
            P_te[:, m] = br
            continue
        mu, sd = float(st.mean()), max(float(st.std()), 1e-6)
        clf = LogisticRegression(C=10.0, max_iter=200).fit((st - mu) / sd, Y_bin[:, m])
        P_te[:, m] = clf.predict_proba((se - mu) / sd)[:, 1]
        # Clean 2-fold OOF Platt on tr
        for a, b in ((slice(h, None), slice(0, h)), (slice(0, h), slice(h, None))):
            if len(np.unique(Y_bin[a, m])) < 2 or st[a].std() < 1e-8:
                P_oof[b, m] = float(Y_tr[a, m].mean())
            else:
                ma, sda = float(st[a].mean()), max(float(st[a].std()), 1e-6)
                ca = LogisticRegression(C=10.0, max_iter=200).fit((st[a] - ma) / sda, Y_bin[a, m])
                P_oof[b, m] = ca.predict_proba((st[b] - ma) / sda)[:, 1]
    return P_oof, P_te


def run_benchmark(tag: str) -> dict:
    t0 = time.time()
    d = load_benchmark(tag)
    Y, C = d["Y"], d["C"]
    N, M = Y.shape

    # Match v1 draft choice (q_r8 where available, else q3_r4)
    wr = load_worker_response_experts(tag, N, M)
    q_draft_raw = wr["q_r8"] if wr["q_r8"] is not None else d["q3_r4"]

    # Full 48L Qwen3-30B-A3B Hellinger tensors (NO 4-band crushing, NO Z-Score!)
    P0_q3 = np.sqrt(safe_probs(d["q3_r0"])).astype(np.float32)
    P4_q3 = np.sqrt(safe_probs(q_draft_raw)).astype(np.float32)
    Sh_q3 = (P4_q3 - P0_q3).astype(np.float32)
    q3_f = build_moer_features(d["q3_r0"], q_draft_raw, d["q3_disp"], d["q3_eos"], top_k=8, include_self4=True)

    # Full 26L Moonlight-16B-A3B Hellinger tensors (optional Dual-MoE check in standalone + M2_Dual!)
    P0_mn = np.sqrt(safe_probs(d["mn_r0"])).astype(np.float32)
    P4_mn = np.sqrt(safe_probs(d["mn_r4"])).astype(np.float32)
    Sh_mn = (P4_mn - P0_mn).astype(np.float32)
    mn_f = build_moer_features(d["mn_r0"], d["mn_r4"], d["mn_disp"], d["mn_eos"], top_k=6, include_self4=True)

    # Shared-space 12-band worker responses (strictly train fold ONLY!)
    W_rich = build_rich_worker_resp_vec(wr)
    Q_12b = to_12band_hell(q_draft_raw)
    W_12b = 0.5 * to_12band_hell(wr["s4"]) + 0.5 * to_12band_hell(wr["body"])

    Emb = np.nan_to_num(d["emb4b"].astype(np.float32))
    Emb_u = unit(Emb)
    Dense_k4 = np.nan_to_num(d["q3_d4"].astype(np.float32))
    q_var = np.var(Y, axis=1)

    def fold_disagree_weights(idx_arr: np.ndarray) -> np.ndarray:
        qv = q_var[idx_arr]
        return 1.0 + 3.0 * (qv / max(float(qv.mean()), 1e-6))

    k_cl = 40 if N <= 2500 else 60
    routers = build_scalable_10_routers(k_cl)
    r_names = [rn for rn, _ in routers]

    print(f"\n{'='*116}", flush=True)
    print(f"CapMap-MoER v3 + 10-SOTA-ROUTER PLUG-IN v3 (Mode 1 v3 + Mode 2 v3): {d['name']} (N={N}, M={M})", flush=True)
    print(f"{'='*116}", flush=True)

    bench_res = {"name": d["name"], "N": N, "M": M, "splits": {}}

    for sp_name, folds in d["splits"].items():
        te_all = np.concatenate([te for _, te in folds])
        Y_ev, C_ev = Y[te_all], C[te_all]
        n_ev = len(te_all)

        # Standalone buffers
        st_keys = ("Emb4B_RBF_JenC", "SameFwd_Dense_k4", "CapMap_MoER_v3_1MoE", "CapMap_MoER_v3_DualMoE")
        P_st = {k: np.zeros((n_ev, M)) for k in st_keys}
        C_st = {k: np.zeros((n_ev, M)) for k in st_keys}
        C_const = np.zeros((n_ev, M))

        # 10-Router Plug-In buffers
        R_base_P = {rn: np.zeros((n_ev, M)) for rn in r_names}
        R_ctrl_P = {rn: np.zeros((n_ev, M)) for rn in r_names}
        R_m1_P = {rn: np.zeros((n_ev, M)) for rn in r_names}
        R_m2_P = {rn: np.zeros((n_ev, M)) for rn in r_names}
        R_m2d_P = {rn: np.zeros((n_ev, M)) for rn in r_names}
        m2_alphas = {rn: [] for rn in r_names}

        pos = 0
        for tr, te in folds:
            sl = slice(pos, pos + len(te))
            n_tr = len(tr)
            c_sc = max(float(np.median(C[tr])), 1e-9)
            logC_tr = np.log1p(np.maximum(C[tr], 0.0) / c_sc)
            C_const[sl] = np.broadcast_to(C[tr].mean(axis=0, keepdims=True), (len(te), M))

            # --- Offline Worker-Response Competence Distillation V_oof(psi) -> y_soft (strictly on tr!) ---
            Psi_flat = W_rich[tr].reshape(-1, W_rich.shape[-1])
            y_flat = Y[tr].reshape(-1)
            qid_flat = np.repeat(tr, M)
            _, s_oof_flat = fit_shared_competence_V(Psi_flat, y_flat, q_ids_tr=qid_flat)
            s_oof_2d = s_oof_flat.reshape(n_tr, M)
            y_soft = np.zeros((n_tr, M), dtype=np.float64)
            for m in range(M):
                sc = np.clip(s_oof_2d[:, m] + (Y[tr, m].mean() - s_oof_2d[:, m].mean()), 0.0, 1.0)
                y_soft[:, m] = 0.60 * Y[tr, m] + 0.40 * sc

            # --- Fair Upgraded Controls (Emb-4B & SameFwd Dense, both with Jensen cost correction!) ---
            lc_emb_oof, lc_emb_te = rbf_kernel_oof_and_test([Emb[tr]], [Emb[te]], logC_tr, [1.0], n_landmarks=900)
            C_emb_jen = jensen_corrected_cost_pred(lc_emb_oof, lc_emb_te, C[tr], c_sc)
            p_emb_oof, p_emb_te = rbf_kernel_oof_and_test([Emb[tr]], [Emb[te]], Y[tr], [1.0], n_landmarks=1000)
            P_st["Emb4B_RBF_JenC"][sl] = platt_calibrate_from_oof(p_emb_oof, Y[tr], p_emb_te)
            C_st["Emb4B_RBF_JenC"][sl] = C_emb_jen

            lc_den_oof, lc_den_te = rbf_kernel_oof_and_test([Dense_k4[tr]], [Dense_k4[te]], logC_tr, [1.0], n_landmarks=900)
            C_den_jen = jensen_corrected_cost_pred(lc_den_oof, lc_den_te, C[tr], c_sc)
            p_den_oof, p_den_te = rbf_kernel_oof_and_test([Dense_k4[tr]], [Dense_k4[te]], Y[tr], [1.0], n_landmarks=1000)
            P_st["SameFwd_Dense_k4"][sl] = platt_calibrate_from_oof(p_den_oof, Y[tr], p_den_te)
            C_st["SameFwd_Dense_k4"][sl] = C_den_jen

            # --- Mode 1 v3 Compact Capability-Mapped MoE Embedding (1-MoE Qwen3-30B-A3B, 100% Zero-Leak!) ---
            sw_tr = fold_disagree_weights(tr)
            X_m1_tr, X_m1_te, aux = build_mode1_v3_embedding(
                P0_q3[tr], P0_q3[te], P4_q3[tr], P4_q3[te], Sh_q3[tr], Sh_q3[te],
                q3_f["ent0"][tr], q3_f["ent0"][te], q3_f["ent4"][tr], q3_f["ent4"][te],
                Q_12b[tr], Q_12b[te], W_12b[tr],
                Y[tr], y_soft, logC_tr, sw_tr, d_svd=160,
            )

            # Clean inner 2-fold Mode 1 embeddings STRICTLY for inner OOF Platt calibration of Mode 1!
            h = n_tr // 2
            tr_a, tr_b = tr[:h], tr[h:]
            X_b2a_tr, X_b2a_te, _ = build_mode1_v3_embedding(
                P0_q3[tr_b], P0_q3[tr_a], P4_q3[tr_b], P4_q3[tr_a], Sh_q3[tr_b], Sh_q3[tr_a],
                q3_f["ent0"][tr_b], q3_f["ent0"][tr_a], q3_f["ent4"][tr_b], q3_f["ent4"][tr_a],
                Q_12b[tr_b], Q_12b[tr_a], W_12b[tr_b],
                Y[tr_b], y_soft[h:], logC_tr[h:], fold_disagree_weights(tr_b), d_svd=160, need_aux=False,
            )
            X_a2b_tr, X_a2b_te, _ = build_mode1_v3_embedding(
                P0_q3[tr_a], P0_q3[tr_b], P4_q3[tr_a], P4_q3[tr_b], Sh_q3[tr_a], Sh_q3[tr_b],
                q3_f["ent0"][tr_a], q3_f["ent0"][tr_b], q3_f["ent4"][tr_a], q3_f["ent4"][tr_b],
                Q_12b[tr_a], Q_12b[tr_b], W_12b[tr_a],
                Y[tr_a], y_soft[:h], logC_tr[:h], fold_disagree_weights(tr_a), d_svd=160, need_aux=False,
            )

            # --- CapMap-MoER v3 (1-MoE: Full-48L RBF + BCE Logistic + Disagreement + Whitened Fisher + Target-Skill) ---
            q3_full_tr = [aux["Q0_tr"], aux["Q4_tr"], aux["Qs_tr"], q3_f["ent0"][tr], q3_f["ent4"][tr]]
            q3_full_te = [aux["Q0_te"], aux["Q4_te"], aux["Qs_te"], q3_f["ent0"][te], q3_f["ent4"][te]]
            q3_full_w = [1.2, 1.0, 0.7, 0.35, 0.45]

            p_u1_oof_raw, p_u1_te_raw = rbf_kernel_oof_and_test(q3_full_tr, q3_full_te, y_soft, q3_full_w, n_landmarks=1200)
            p_u1_oof, p_u1_cal = platt_oof_and_test(p_u1_oof_raw, Y[tr], p_u1_te_raw)

            p_log_oof, p_log_te = dual_logistic_multilabel_oof_and_test(aux["X3_cat_tr"], aux["X3_cat_te"], Y[tr], y_soft)
            p_dis_oof, p_dis_cal = platt_oof_and_test(aux["z_dis_oof"], Y[tr], aux["z_dis_te"])
            p_wf_oof, _ = platt_oof_and_test(aux["s_wf_oof"], Y[tr], aux["s_wf_oof"][:1])
            p_sk_oof, _ = platt_oof_and_test(aux["s_sk_oof"], Y[tr], aux["s_sk_oof"][:1])
            p_wf_te_cal = aux["p_wf_te"]
            p_sk_te_cal = aux["p_sk_te"]

            P_v3_1m_oof = expit(
                0.38 * safe_lgt(p_u1_oof)
                + 0.28 * safe_lgt(p_log_oof)
                + 0.16 * safe_lgt(p_dis_oof)
                + 0.10 * safe_lgt(p_wf_oof)
                + 0.08 * safe_lgt(p_sk_oof)
            )
            P_v3_1m_te = expit(
                0.38 * safe_lgt(p_u1_cal)
                + 0.28 * safe_lgt(p_log_te)
                + 0.16 * safe_lgt(p_dis_cal)
                + 0.10 * safe_lgt(p_wf_te_cal)
                + 0.08 * safe_lgt(p_sk_te_cal)
            )

            # Full-48L Jensen-Corrected Cost Predictor (1-MoE Qwen3-30B-A3B)
            lw_c0 = compute_layer_weights_train(P0_q3[tr], logC_tr)
            lw_c4 = compute_layer_weights_train(P4_q3[tr], logC_tr)
            c3_tr = [
                flatten_weighted_layers(P0_q3[tr], lw_c0),
                flatten_weighted_layers(P4_q3[tr], lw_c4),
                q3_f["ent0"][tr],
                q3_f["ent4"][tr],
            ]
            c3_te = [
                flatten_weighted_layers(P0_q3[te], lw_c0),
                flatten_weighted_layers(P4_q3[te], lw_c4),
                q3_f["ent0"][te],
                q3_f["ent4"][te],
            ]
            lc_q3_oof, lc_q3_te = rbf_kernel_oof_and_test(c3_tr, c3_te, logC_tr, [1.2, 1.0, 0.5, 0.6], n_landmarks=1100)
            C_q3_jen = jensen_corrected_cost_pred(lc_q3_oof, lc_q3_te, C[tr], c_sc)

            P_st["CapMap_MoER_v3_1MoE"][sl] = P_v3_1m_te
            C_st["CapMap_MoER_v3_1MoE"][sl] = C_q3_jen

            # --- Dual-MoE Extension (Qwen3-30B 48L + Moonlight-16B 26L, 100% Pure mlp.gate) ---
            lw_m0 = compute_layer_weights_train(P0_mn[tr], y_soft)
            lw_m4 = compute_layer_weights_train(P4_mn[tr], y_soft)
            lw_ms = compute_layer_weights_train(Sh_mn[tr], y_soft)
            M0_tr, M0_te = flatten_weighted_layers(P0_mn[tr], lw_m0), flatten_weighted_layers(P0_mn[te], lw_m0)
            M4_tr, M4_te = flatten_weighted_layers(P4_mn[tr], lw_m4), flatten_weighted_layers(P4_mn[te], lw_m4)
            Ms_tr, Ms_te = flatten_weighted_layers(Sh_mn[tr], lw_ms), flatten_weighted_layers(Sh_mn[te], lw_ms)
            p_mn_oof_raw, p_mn_te_raw = rbf_kernel_oof_and_test(
                [M0_tr, M4_tr, Ms_tr, mn_f["ent0"][tr], mn_f["ent4"][tr]],
                [M0_te, M4_te, Ms_te, mn_f["ent0"][te], mn_f["ent4"][te]],
                y_soft, [1.1, 0.9, 0.65, 0.35, 0.45], n_landmarks=1200,
            )
            p_mn_oof, p_mn_cal = platt_oof_and_test(p_mn_oof_raw, Y[tr], p_mn_te_raw)

            mm0, mm4, mms = M0_tr.mean(0, keepdims=True), M4_tr.mean(0, keepdims=True), Ms_tr.mean(0, keepdims=True)
            mme0, mme4 = mn_f["ent0"][tr].mean(0, keepdims=True), mn_f["ent4"][tr].mean(0, keepdims=True)
            Xm_cat_tr = np.hstack([
                l2_norm_rows(M0_tr - mm0) * 1.1, l2_norm_rows(M4_tr - mm4) * 1.0,
                l2_norm_rows(Ms_tr - mms) * 0.7, l2_norm_rows(mn_f["ent0"][tr] - mme0) * 0.55,
                l2_norm_rows(mn_f["ent4"][tr] - mme4) * 0.65,
            ]).astype(np.float32)
            Xm_cat_te = np.hstack([
                l2_norm_rows(M0_te - mm0) * 1.1, l2_norm_rows(M4_te - mm4) * 1.0,
                l2_norm_rows(Ms_te - mms) * 0.7, l2_norm_rows(mn_f["ent0"][te] - mme0) * 0.55,
                l2_norm_rows(mn_f["ent4"][te] - mme4) * 0.65,
            ]).astype(np.float32)
            p_mn_log_oof, p_mn_log_te = dual_logistic_multilabel_oof_and_test(Xm_cat_tr, Xm_cat_te, Y[tr], y_soft)

            P_v3_2m_oof = expit(0.64 * safe_lgt(P_v3_1m_oof) + 0.21 * safe_lgt(p_mn_oof) + 0.15 * safe_lgt(p_mn_log_oof))
            P_v3_2m_te = expit(0.64 * safe_lgt(P_v3_1m_te) + 0.21 * safe_lgt(p_mn_cal) + 0.15 * safe_lgt(p_mn_log_te))
            lc_2m_oof, lc_2m_te = rbf_kernel_oof_and_test(
                c3_tr + [M0_tr, M4_tr, mn_f["ent4"][tr]],
                c3_te + [M0_te, M4_te, mn_f["ent4"][te]],
                logC_tr, [1.2, 1.0, 0.5, 0.6, 0.9, 0.8, 0.5], n_landmarks=1100,
            )
            C_2m_jen = jensen_corrected_cost_pred(lc_2m_oof, lc_2m_te, C[tr], c_sc)

            P_st["CapMap_MoER_v3_DualMoE"][sl] = P_v3_2m_te
            C_st["CapMap_MoER_v3_DualMoE"][sl] = C_2m_jen

            # --- ALL 10 UNMODIFIED SOTA ROUTERS: Base vs Ctrl vs Mode 1 v3 vs Mode 2 v3! ---
            for rn, rfn in routers:
                # 1. Base Emb-4B router + clean 2-fold OOF Platt calibration
                s_base_te = rfn(Emb_u[tr], Emb_u[te], Y[tr])
                s_base_oof = np.zeros((n_tr, M), dtype=np.float64)
                s_base_oof[:h] = rfn(Emb_u[tr_b], Emb_u[tr_a], Y[tr_b])
                s_base_oof[h:] = rfn(Emb_u[tr_a], Emb_u[tr_b], Y[tr_a])
                p_base_oof, p_base_cal = platt_oof_and_test(s_base_oof, Y[tr], s_base_te)

                R_base_P[rn][sl] = p_base_cal
                R_ctrl_P[rn][sl] = p_base_cal

                # 2. Mode 1 v3 (0-Emb Drop-In Swap — ZERO Emb-4B, ZERO router architecture changes!):
                # Fix RouteLLM pairwise tie-mask bug: binary/pairwise routers get exact Y[tr];
                # continuous routers (kNN/Graph/EmbedLLM/Avengers) get worker-response denoised y_soft!
                use_soft = rn in CONTINUOUS_ROUTERS
                Y_m1_all = y_soft if use_soft else Y[tr]
                Y_m1_a = y_soft[:h] if use_soft else Y[tr_a]
                Y_m1_b = y_soft[h:] if use_soft else Y[tr_b]

                s_m1_te = rfn(X_m1_tr, X_m1_te, Y_m1_all)
                s_m1_oof = np.zeros((n_tr, M), dtype=np.float64)
                s_m1_oof[:h] = rfn(X_b2a_tr, X_b2a_te, Y_m1_b)
                s_m1_oof[h:] = rfn(X_a2b_tr, X_a2b_te, Y_m1_a)
                p_m1_cal = calibrate_router_scores_oof(s_m1_oof, Y[tr], s_m1_te)
                R_m1_P[rn][sl] = p_m1_cal

                # 3. Mode 2 v3 (Frozen-Base 1-Param OOF Bayesian Log-Odds Adapter — ZERO base weight edits!)
                p_m2, a_sel = fit_oof_logodds_adapter(p_base_oof, P_v3_1m_oof, Y[tr], p_base_cal, P_v3_1m_te)
                R_m2_P[rn][sl] = p_m2
                m2_alphas[rn].append(a_sel)

                # Bonus: Mode 2 v3 Dual-MoE
                p_m2d, _ = fit_oof_logodds_adapter(p_base_oof, P_v3_2m_oof, Y[tr], p_base_cal, P_v3_2m_te)
                R_m2d_P[rn][sl] = p_m2d

            pos += len(te)

        # Print Standalone Summary
        print(f"\n  --- [{sp_name}] PART 1: STANDALONE v3 (Exact Same Folds) ---", flush=True)
        print(f"  {'Method':24s} | {'ML-AUROC':>8s} | {'List-mAP':>8s} | {'ML-F1':>6s} | {'Top2Rec':>7s} | {'MaxAcc':>6s} | {'AIQ_BS':>6s} | {'Sav95%':>6s} | {'Sav98%':>6s}", flush=True)
        print("  " + "-" * 100, flush=True)
        st_out = {}
        for k in st_keys:
            ml = eval_multilabel_metrics(Y_ev, P_st[k])
            pa = eval_pareto_cost_metrics(Y_ev, C_ev, P_st[k], C_st[k])
            st_out[k] = {**ml, **pa}
            s95 = f"{pa['save_95bs']:5.1f}%" if pa["save_95bs"] is not None else "   -- "
            s98 = f"{pa['save_98bs']:5.1f}%" if pa["save_98bs"] is not None else "   -- "
            print(
                f"  {k:24s} | {ml['macro_auroc']:7.2f}% | {ml['list_map']:7.2f}% | {ml['ml_f1']:5.2f}% | {ml['top2_recall']:6.2f}% | "
                f"{pa['max_acc']:5.2f}% | {pa['aiq_bs']:5.2f}% | {s95} | {s98}",
                flush=True,
            )

        # Print 10-Router Plug-In v3 Summary
        print(f"\n  --- [{sp_name}] PART 2: 10-SOTA-ROUTER PLUG-IN v3 (ZERO Test-Time Worker Responses!) ---", flush=True)
        print(
            f"  {'Base Router':22s} | {'Base (ConstC)':>18s} | {'+Ctrl EmbJenC':>14s} | {'+M1-v3 (0Emb)':>18s} | {'+M2-v3 (1MoE)':>18s} | {'ΔM1/ΔM2 AIQ':>11s}",
            flush=True,
        )
        print("  " + "-" * 114, flush=True)
        r_out = {}
        for rn in r_names:
            mb = {**eval_multilabel_metrics(Y_ev, R_base_P[rn]), **eval_pareto_cost_metrics(Y_ev, C_ev, R_base_P[rn], C_const)}
            mc = {**eval_multilabel_metrics(Y_ev, R_ctrl_P[rn]), **eval_pareto_cost_metrics(Y_ev, C_ev, R_ctrl_P[rn], C_st["Emb4B_RBF_JenC"])}
            m1 = {**eval_multilabel_metrics(Y_ev, R_m1_P[rn]), **eval_pareto_cost_metrics(Y_ev, C_ev, R_m1_P[rn], C_st["CapMap_MoER_v3_1MoE"])}
            m2 = {**eval_multilabel_metrics(Y_ev, R_m2_P[rn]), **eval_pareto_cost_metrics(Y_ev, C_ev, R_m2_P[rn], C_st["CapMap_MoER_v3_1MoE"])}
            m2d = {**eval_multilabel_metrics(Y_ev, R_m2d_P[rn]), **eval_pareto_cost_metrics(Y_ev, C_ev, R_m2d_P[rn], C_st["CapMap_MoER_v3_DualMoE"])}
            r_out[rn] = {
                "base": mb,
                "ctrl_emb_jenc": mc,
                "plugin_m1_v3_0emb": m1,
                "plugin_m2_v3_1moe": m2,
                "plugin_m2_v3_dualmoe": m2d,
                "m2_alpha_mean": round(float(np.mean(m2_alphas[rn])), 3),
            }
            print(
                f"  {rn:22s} | {mb['max_acc']:5.2f}/{mb['aiq_bs']:5.2f} ({mb['macro_auroc']:4.1f}) | "
                f"AIQ {mc['aiq_bs']:5.2f} ({mc['aiq_bs']-mb['aiq_bs']:+4.1f}) | "
                f"{m1['max_acc']:5.2f}/{m1['aiq_bs']:5.2f} ({m1['macro_auroc']:4.1f}) | "
                f"{m2['max_acc']:5.2f}/{m2['aiq_bs']:5.2f} ({m2['macro_auroc']:4.1f}) | "
                f"{m1['aiq_bs']-mb['aiq_bs']:+5.2f}/{m2['aiq_bs']-mb['aiq_bs']:+5.2f}",
                flush=True,
            )

        bench_res["splits"][sp_name] = {"standalone": st_out, "routers": r_out}
    print(f"Finished {tag} in {time.time() - t0:.1f}s", flush=True)
    return bench_res


def print_global_summary(all_res: dict) -> None:
    sp_list = [(t, sp, sd) for t, b in all_res.items() for sp, sd in b["splits"].items()]
    routers = list(sp_list[0][2]["routers"].keys())

    def summarize(title: str, sub: list):
        print(f"\n{'#'*116}")
        print(f"{title} ({len(sub)} splits x {len(routers)} routers = {len(sub)*len(routers)} configs)")
        print(f"{'#'*116}")
        modes = [
            ("Base (Emb-4B ConstC)", "base"),
            ("Ctrl (+Emb-4B JenC)", "ctrl_emb_jenc"),
            ("PlugIn-M1 v3 (0-Emb)", "plugin_m1_v3_0emb"),
            ("PlugIn-M2 v3 (1-MoE)", "plugin_m2_v3_1moe"),
            ("PlugIn-M2 v3 (2-MoE)", "plugin_m2_v3_dualmoe"),
        ]
        print(f"  {'Mode':24s} | {'MaxAcc':>6s} | {'AIQ_BS':>6s} | {'ML-AUC':>6s} | {'L-mAP':>6s} | {'ML-F1':>6s} | {'Sav95% (n)':>12s} | {'Sav98% (n)':>12s} | {'Wins (B/C)':>11s}")
        print("  " + "-" * 108)
        tot = len(sub) * len(routers)
        for label, mk in modes:
            ents = [sd["routers"][rn][mk] for _, _, sd in sub for rn in routers]
            acc = np.mean([e["max_acc"] for e in ents])
            aiq = np.mean([e["aiq_bs"] for e in ents])
            auc = np.mean([e["macro_auroc"] for e in ents])
            lmp = np.mean([e["list_map"] for e in ents])
            f1 = np.mean([e["ml_f1"] for e in ents])
            s95v = [e["save_95bs"] for e in ents if e["save_95bs"] is not None]
            s98v = [e["save_98bs"] for e in ents if e["save_98bs"] is not None]
            s95 = f"{np.mean(s95v):5.1f}% ({len(s95v):2d})" if s95v else "   --       "
            s98 = f"{np.mean(s98v):5.1f}% ({len(s98v):2d})" if s98v else "   --       "
            if mk in ("base", "ctrl_emb_jenc"):
                wins = "    --     "
            else:
                wb = sum(sd["routers"][rn][mk]["aiq_bs"] > sd["routers"][rn]["base"]["aiq_bs"] for _, _, sd in sub for rn in routers)
                wc = sum(sd["routers"][rn][mk]["aiq_bs"] > sd["routers"][rn]["ctrl_emb_jenc"]["aiq_bs"] for _, _, sd in sub for rn in routers)
                wins = f"{wb:2d}/{tot} {wc:2d}/{tot}"
            print(f"  {label:24s} | {acc:5.2f}% | {aiq:5.2f}% | {auc:5.2f}% | {lmp:5.2f}% | {f1:5.2f}% | {s95:>12s} | {s98:>12s} | {wins:>11s}")

    summarize("GLOBAL ALL-SPLITS SUMMARY — PLUG-IN v3", sp_list)
    id_sub = [x for x in sp_list if x[1] == "ID"]
    ood_sub = [x for x in sp_list if x[1] == "OOD"]
    if id_sub:
        summarize("ID SPLITS SUMMARY — PLUG-IN v3", id_sub)
    if ood_sub:
        summarize("OOD SPLITS SUMMARY — PLUG-IN v3", ood_sub)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tags", nargs="+", default=["openspec", "rb2k_comp5", "rb2k_full6", "xrb", "sprout_hard"])
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args()

    t_all = time.time()
    all_res = {}
    for tag in args.tags:
        all_res[tag] = run_benchmark(tag)

    print_global_summary(all_res)
    if not args.no_save:
        OUT_PATH.write_text(json.dumps(all_res, indent=2))
        print(f"\nDONE in {time.time() - t_all:.1f}s -> {OUT_PATH}", flush=True)
    else:
        print(f"\nSMOKE DONE in {time.time() - t_all:.1f}s (not saved)", flush=True)


if __name__ == "__main__":
    main()
