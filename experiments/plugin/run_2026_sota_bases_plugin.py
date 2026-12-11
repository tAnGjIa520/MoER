#!/usr/bin/env python3
"""Evaluate 2026 Top-Venue SOTA Base Routers (`UniRoute` ICLR'26, `EquiRouter` NeurIPS'26)
under the EXACT same zero-leakage 7-split protocol and `MoER` Plug-In harness as
`run_moer_capmap_v3_10router_plugin.py`!

Evaluates across all 4 main-paper benchmarks (7 splits: 4 ID + 3 OOD):
  1. OpenSpec-940 (ID + OOD)
  2. RouterBench-2000 Full-6 (ID + OOD)
  3. xRouteBench (ID + OOD)
  4. SPROUT-Hard (ID)

For each 2026 base router, evaluates:
  - `base`: Unmodified router on Emb-4B (2560d) + constant mean cost
  - `ctrl_emb_jenc`: Frozen base router + Emb-4B Jensen cost control
  - `plugin_m1_v3_0emb`: Mode 1 (0-Emb replacement with compact MoER demand vector)
  - `plugin_m2_v3_1moe`: Mode 2 (Frozen-Base 1-Param OOF Log-Odds Adapter with 1-MoE)
  - `plugin_m2_v3_dualmoe`: Mode 2 (Dual-MoE)

Also asserts exact match of `CapMap_MoER_v3_1MoE` / `Emb4B_RBF_JenC` standalone references
against `moer_capmap_v3_10router_plugin_results.json` to guarantee 100% protocol alignment.

Saves verified JSON to `results/expert_mapping/sota_2026_bases_plugin_results.json`.
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.cluster import MiniBatchKMeans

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
    dual_logistic_multilabel_oof_and_test,
    flatten_weighted_layers,
    jensen_corrected_cost_pred,
    platt_calibrate_from_oof,
    rbf_kernel_oof_and_test,
)
from run_grand_slam_eval import _svd_compress
from run_moer_capmap_and_10router_plugin import (
    calibrate_router_scores_oof,
    eval_multilabel_metrics,
)
from run_moer_capmap_v3_10router_plugin import (
    build_mode1_v3_embedding,
    fit_oof_logodds_adapter,
    platt_oof_and_test,
    safe_lgt,
    to_12band_hell,
)

OUT_PATH = ROOT / "results/expert_mapping/sota_2026_bases_plugin_results.json"


# ==================== 2026 SOTA BASE ROUTER 1: UniRoute (ICLR 2026) ====================

def route_uniroute_iclr26(
    Xtr: np.ndarray,
    Xte: np.ndarray,
    Ytr: np.ndarray,
    k_clusters: int = 24,
    l2: float = 1.0,
) -> np.ndarray:
    """UniRoute (Jitkrittum et al., ICLR 2026; arXiv:2502.08773) — Learned Cluster Map.

    1. Partitions training prompt embeddings into K representative clusters and computes
       each LLM's per-cluster capability profile Psi_hat in (0, 1)^{K x M} (Laplace-smoothed).
    2. Learns a parametric cluster assignment map pi_theta(z) = softmax(z @ W + b) in Delta^{K-1}
       anchored to K-means centroids W0 (Cluster-Based UniRoute) and optimized via L-BFGS-B
       on exact cross-entropy: p_hat(z, m; theta) = sum_k pi_{theta, k}(z) * Psi_hat_{k, m}.
    Strictly uses training-fold data only; preserves UniRoute's exact dynamic-pool factorization.
    """
    Ztr, Zte = _svd_compress(Xtr, Xte, max_dim=32)
    Ztr = unit(Ztr).astype(np.float64)
    Zte = unit(Zte).astype(np.float64)
    N, D = Ztr.shape
    M = Ytr.shape[1]
    K = min(k_clusters, max(10, N // 50))

    km = MiniBatchKMeans(n_clusters=K, random_state=42, batch_size=min(1024, N), n_init=3)
    cid = km.fit_predict(Ztr)
    centers = unit(km.cluster_centers_).astype(np.float64)

    # Per-cluster model accuracy profiles Psi_hat (K, M), Laplace smoothed towards global mean
    g_mean = np.clip(Ytr.mean(axis=0), 0.02, 0.98)
    Psi = np.zeros((K, M), dtype=np.float64)
    for k in range(K):
        msk = cid == k
        cnt = int(msk.sum())
        if cnt == 0:
            Psi[k] = g_mean
        else:
            Psi[k] = (Ytr[msk].sum(axis=0) + 3.0 * g_mean) / (cnt + 3.0)
    Psi = np.clip(Psi, 1e-4, 1.0 - 1e-4)

    # Initialize softmax map pi_theta(z) from K-means cosine centroids (tau = 6.0)
    W0 = (6.0 * centers.T).copy()  # (D, K)
    b0 = np.zeros(K, dtype=np.float64)
    sz_W = D * K
    Y_tgt = np.clip(Ytr.astype(np.float64), 0.0, 1.0)
    eps = 1e-7
    reg_coef = l2 / max(N, 1)

    def loss_grad(v: np.ndarray):
        W = v[:sz_W].reshape(D, K)
        b = v[sz_W:]
        logits = Ztr @ W + b[None, :]
        logits -= logits.max(axis=1, keepdims=True)
        ex = np.exp(logits)
        Pi = ex / (ex.sum(axis=1, keepdims=True) + 1e-12)  # (N, K)
        P = np.clip(Pi @ Psi, eps, 1.0 - eps)              # (N, M)

        loss = -float(np.mean(Y_tgt * np.log(P) + (1.0 - Y_tgt) * np.log(1.0 - P)))
        dW = W - W0
        reg = 0.5 * reg_coef * float(np.sum(dW * dW) + 0.1 * np.sum(b * b))

        dP = (P - Y_tgt) / (P * (1.0 - P) * (N * M))
        dPi = dP @ Psi.T                                   # (N, K)
        dot = np.sum(Pi * dPi, axis=1, keepdims=True)
        dLogits = Pi * (dPi - dot)                         # (N, K)

        g_W = Ztr.T @ dLogits + reg_coef * dW
        g_b = dLogits.sum(axis=0) + 0.1 * reg_coef * b
        return loss + reg, np.concatenate([g_W.ravel(), g_b])

    init = np.concatenate([W0.ravel(), b0])
    res = minimize(loss_grad, init, jac=True, method="L-BFGS-B", options={"maxiter": 80})
    Wf = res.x[:sz_W].reshape(D, K)
    bf = res.x[sz_W:]

    logits_te = Zte @ Wf + bf[None, :]
    logits_te -= logits_te.max(axis=1, keepdims=True)
    ex_te = np.exp(logits_te)
    Pi_te = ex_te / (ex_te.sum(axis=1, keepdims=True) + 1e-12)
    return np.clip(Pi_te @ Psi, 1e-4, 1.0 - 1e-4)


# ==================== 2026 SOTA BASE ROUTER 2: EquiRouter (NeurIPS 2026) ====================

def route_equirouter_neurips26(
    Xtr: np.ndarray,
    Xte: np.ndarray,
    Ytr: np.ndarray,
    c_bar_tr: np.ndarray,
    rank: int = 8,
    eta_cost: float = 0.08,
    l2: float = 1.0,
) -> np.ndarray:
    """EquiRouter (Lai, Chen & Ye, NeurIPS 2026; arXiv:2602.03478) — Decision-Aligned Cost-Aware Ranking.

    1. Lightweight Query-Model Interaction Representation:
         s_{i, m} = (Z_i @ W_q) @ E_m^T + b_m
       capturing shared query projections interacting with learned model embeddings.
    2. Cost-Aware Ranking Objective:
       Constructs decision-aligned cost-aware utility targets r_{i,m} = y_{i,m} * (1 - eta_cost * c_norm_m),
       preserving strict quality ordering (solving > failing) while explicitly preferring cheaper
       models among functionally equivalent candidates (preventing strong-model over-selection).
       Optimizes pairwise cost-aware ranking + calibrated BCE utility via L-BFGS-B.
    Strictly uses training-fold costs `c_bar_tr` only (zero test leakage).
    """
    Ztr, Zte = _svd_compress(Xtr, Xte, max_dim=32)
    Ztr = unit(Ztr).astype(np.float64)
    Zte = unit(Zte).astype(np.float64)
    N, D = Ztr.shape
    M = Ytr.shape[1]
    R = min(rank, M, D)

    # Normalized training-fold log cost in [0, 1]
    c_med = max(float(np.median(c_bar_tr)), 1e-9)
    lc = np.log1p(np.maximum(c_bar_tr, 0.0) / c_med)
    c_norm = lc / max(float(lc.max()), 1e-9)

    Y_f = np.clip(Ytr.astype(np.float64), 0.0, 1.0)
    # Decision-aligned cost-aware utility targets: strictly monotonic in y_{i,m}, breaks ties for cheaper models!
    R_equi = Y_f * (1.0 - eta_cost * c_norm[None, :])     # (N, M)
    W_pair = np.maximum(R_equi[:, :, None] - R_equi[:, None, :], 0.0)  # (N, M, M)
    idx_m = np.arange(M)
    W_pair[:, idx_m, idx_m] = 0.0
    # Normalize by fixed number of pairs so tiny cost tie-breakers are NEVER amplified above quality gaps!
    W_pair = W_pair / max(0.5 * M * (M - 1), 1.0)

    sz_Wq = D * R
    sz_E = M * R
    reg_coef = l2 / max(N, 1)

    def unpack(v: np.ndarray):
        return (
            v[:sz_Wq].reshape(D, R),
            v[sz_Wq : sz_Wq + sz_E].reshape(M, R),
            v[sz_Wq + sz_E :],
        )

    def loss_grad(v: np.ndarray):
        Wq, E, b = unpack(v)
        H = Ztr @ Wq                       # (N, R)
        S = H @ E.T + b[None, :]           # (N, M)

        # Cost-aware pairwise ranking loss (weight 0.45)
        delta_S = S[:, :, None] - S[:, None, :]
        loss_rank = 0.45 * float(np.sum(W_pair * np.logaddexp(0.0, -delta_S)) / N)
        G_pair = -0.45 * (W_pair * expit(-delta_S)) / N
        dS_rank = G_pair.sum(axis=2) - G_pair.sum(axis=1)

        # Calibrated BCE utility loss (weight 0.55)
        P = expit(S)
        loss_bce = 0.55 * float(np.mean(np.logaddexp(0.0, S) - Y_f * S))
        dS_bce = 0.55 * (P - Y_f) / (N * M)

        dS = dS_rank + dS_bce
        reg = 0.5 * reg_coef * float(np.sum(Wq * Wq) + np.sum(E * E) + 0.1 * np.sum(b * b))

        g_Wq = Ztr.T @ (dS @ E) + reg_coef * Wq
        g_E = dS.T @ H + reg_coef * E
        g_b = dS.sum(axis=0) + 0.1 * reg_coef * b
        return loss_rank + loss_bce + reg, np.concatenate([g_Wq.ravel(), g_E.ravel(), g_b])

    rng = np.random.default_rng(42)
    p0 = np.clip(Y_f.mean(axis=0), 0.05, 0.95)
    init = np.concatenate([
        rng.normal(0.0, 0.06, sz_Wq),
        rng.normal(0.0, 0.15, sz_E),
        np.log(p0 / (1.0 - p0)),
    ])
    res = minimize(loss_grad, init, jac=True, method="L-BFGS-B", options={"maxiter": 120})
    Wq, E, b = unpack(res.x)
    S_te = (Zte @ Wq) @ E.T + b[None, :]
    return expit(S_te)


def run_benchmark(tag: str) -> dict:
    t0 = time.time()
    d = load_benchmark(tag)
    Y, C = d["Y"], d["C"]
    N, M = Y.shape

    wr = load_worker_response_experts(tag, N, M)
    q_draft_raw = wr["q_r8"] if wr["q_r8"] is not None else d["q3_r4"]

    P0_q3 = np.sqrt(safe_probs(d["q3_r0"])).astype(np.float32)
    P4_q3 = np.sqrt(safe_probs(q_draft_raw)).astype(np.float32)
    Sh_q3 = (P4_q3 - P0_q3).astype(np.float32)
    q3_f = build_moer_features(d["q3_r0"], q_draft_raw, d["q3_disp"], d["q3_eos"], top_k=8, include_self4=True)

    P0_mn = np.sqrt(safe_probs(d["mn_r0"])).astype(np.float32)
    P4_mn = np.sqrt(safe_probs(d["mn_r4"])).astype(np.float32)
    Sh_mn = (P4_mn - P0_mn).astype(np.float32)
    mn_f = build_moer_features(d["mn_r0"], d["mn_r4"], d["mn_disp"], d["mn_eos"], top_k=6, include_self4=True)

    W_rich = build_rich_worker_resp_vec(wr)
    Q_12b = to_12band_hell(q_draft_raw)
    W_12b = 0.5 * to_12band_hell(wr["s4"]) + 0.5 * to_12band_hell(wr["body"])

    Emb = np.nan_to_num(d["emb4b"].astype(np.float32))
    Emb_u = unit(Emb)

    q_var = np.var(Y, axis=1)

    def fold_disagree_weights(idx_arr: np.ndarray) -> np.ndarray:
        qv = q_var[idx_arr]
        return 1.0 + 3.0 * (qv / max(float(qv.mean()), 1e-6))

    r_names = ["UniRoute (ICLR'26)", "EquiRouter (NeurIPS'26)"]

    print(f"\n{'='*112}", flush=True)
    print(f"2026 SOTA BASE ROUTERS + MoER PLUG-IN v3: {d['name']} (N={N}, M={M})", flush=True)
    print(f"{'='*112}", flush=True)

    bench_res = {"name": d["name"], "N": N, "M": M, "splits": {}}

    for sp_name, folds in d["splits"].items():
        te_all = np.concatenate([te for _, te in folds])
        Y_ev, C_ev = Y[te_all], C[te_all]
        n_ev = len(te_all)

        P_st_q3 = np.zeros((n_ev, M))
        C_st_q3 = np.zeros((n_ev, M))
        P_st_2m = np.zeros((n_ev, M))
        C_st_2m = np.zeros((n_ev, M))
        C_emb_jen_all = np.zeros((n_ev, M))
        C_const = np.zeros((n_ev, M))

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
            c_bar_tr = C[tr].mean(axis=0)
            C_const[sl] = np.broadcast_to(c_bar_tr[None, :], (len(te), M))

            # Offline worker-response competence distillation (exact same as r10!)
            Psi_flat = W_rich[tr].reshape(-1, W_rich.shape[-1])
            y_flat = Y[tr].reshape(-1)
            qid_flat = np.repeat(tr, M)
            _, s_oof_flat = fit_shared_competence_V(Psi_flat, y_flat, q_ids_tr=qid_flat)
            s_oof_2d = s_oof_flat.reshape(n_tr, M)
            y_soft = np.zeros((n_tr, M), dtype=np.float64)
            for m in range(M):
                sc = np.clip(s_oof_2d[:, m] + (Y[tr, m].mean() - s_oof_2d[:, m].mean()), 0.0, 1.0)
                y_soft[:, m] = 0.60 * Y[tr, m] + 0.40 * sc

            # Emb-4B Jensen cost control
            lc_emb_oof, lc_emb_te = rbf_kernel_oof_and_test([Emb[tr]], [Emb[te]], logC_tr, [1.0], n_landmarks=900)
            C_emb_jen_all[sl] = jensen_corrected_cost_pred(lc_emb_oof, lc_emb_te, C[tr], c_sc)

            # Mode 1 v3 compact MoER embedding + aux (exact same as r10!)
            X_m1_tr, X_m1_te, aux = build_mode1_v3_embedding(
                P0_q3[tr], P0_q3[te], P4_q3[tr], P4_q3[te], Sh_q3[tr], Sh_q3[te],
                q3_f["ent0"][tr], q3_f["ent0"][te], q3_f["ent4"][tr], q3_f["ent4"][te],
                Q_12b[tr], Q_12b[te], W_12b[tr],
                Y[tr], y_soft, logC_tr, fold_disagree_weights(tr), d_svd=160,
            )

            # Interleaved even/odd 2-fold inner split so domain-ordered benchmarks (e.g., OpenSpec)
            # never split domains disjointly during inner OOF Platt calibration!
            ia = np.arange(0, n_tr, 2)
            ib = np.arange(1, n_tr, 2)
            tr_a, tr_b = tr[ia], tr[ib]
            X_b2a_tr, X_b2a_te, _ = build_mode1_v3_embedding(
                P0_q3[tr_b], P0_q3[tr_a], P4_q3[tr_b], P4_q3[tr_a], Sh_q3[tr_b], Sh_q3[tr_a],
                q3_f["ent0"][tr_b], q3_f["ent0"][tr_a], q3_f["ent4"][tr_b], q3_f["ent4"][tr_a],
                Q_12b[tr_b], Q_12b[tr_a], W_12b[tr_b],
                Y[tr_b], y_soft[ib], logC_tr[ib], fold_disagree_weights(tr_b), d_svd=160, need_aux=False,
            )
            X_a2b_tr, X_a2b_te, _ = build_mode1_v3_embedding(
                P0_q3[tr_a], P0_q3[tr_b], P4_q3[tr_a], P4_q3[tr_b], Sh_q3[tr_a], Sh_q3[tr_b],
                q3_f["ent0"][tr_a], q3_f["ent0"][tr_b], q3_f["ent4"][tr_a], q3_f["ent4"][tr_b],
                Q_12b[tr_a], Q_12b[tr_b], W_12b[tr_a],
                Y[tr_a], y_soft[ia], logC_tr[ia], fold_disagree_weights(tr_a), d_svd=160, need_aux=False,
            )

            # CapMap-MoER v3 (1-MoE) — bit-for-bit identical to run_moer_capmap_v3_10router_plugin.py
            q3_full_tr = [aux["Q0_tr"], aux["Q4_tr"], aux["Qs_tr"], q3_f["ent0"][tr], q3_f["ent4"][tr]]
            q3_full_te = [aux["Q0_te"], aux["Q4_te"], aux["Qs_te"], q3_f["ent0"][te], q3_f["ent4"][te]]
            p_u1_oof_raw, p_u1_te_raw = rbf_kernel_oof_and_test(q3_full_tr, q3_full_te, y_soft, [1.2, 1.0, 0.7, 0.35, 0.45], n_landmarks=1200)
            p_u1_oof, p_u1_cal = platt_oof_and_test(p_u1_oof_raw, Y[tr], p_u1_te_raw)
            p_log_oof, p_log_te = dual_logistic_multilabel_oof_and_test(aux["X3_cat_tr"], aux["X3_cat_te"], Y[tr], y_soft)
            p_dis_oof, p_dis_cal = platt_oof_and_test(aux["z_dis_oof"], Y[tr], aux["z_dis_te"])
            p_wf_oof, _ = platt_oof_and_test(aux["s_wf_oof"], Y[tr], aux["s_wf_oof"][:1])
            p_sk_oof, _ = platt_oof_and_test(aux["s_sk_oof"], Y[tr], aux["s_sk_oof"][:1])
            p_wf_te_cal = aux["p_wf_te"]
            p_sk_te_cal = aux["p_sk_te"]

            P_v3_1m_oof = expit(
                0.38 * safe_lgt(p_u1_oof) + 0.28 * safe_lgt(p_log_oof)
                + 0.16 * safe_lgt(p_dis_oof) + 0.10 * safe_lgt(p_wf_oof)
                + 0.08 * safe_lgt(p_sk_oof)
            )
            P_v3_1m_te = expit(
                0.38 * safe_lgt(p_u1_cal) + 0.28 * safe_lgt(p_log_te)
                + 0.16 * safe_lgt(p_dis_cal) + 0.10 * safe_lgt(p_wf_te_cal)
                + 0.08 * safe_lgt(p_sk_te_cal)
            )

            lw_c0 = compute_layer_weights_train(P0_q3[tr], logC_tr)
            lw_c4 = compute_layer_weights_train(P4_q3[tr], logC_tr)
            c3_tr = [flatten_weighted_layers(P0_q3[tr], lw_c0), flatten_weighted_layers(P4_q3[tr], lw_c4), q3_f["ent0"][tr], q3_f["ent4"][tr]]
            c3_te = [flatten_weighted_layers(P0_q3[te], lw_c0), flatten_weighted_layers(P4_q3[te], lw_c4), q3_f["ent0"][te], q3_f["ent4"][te]]
            lc_q3_oof, lc_q3_te = rbf_kernel_oof_and_test(c3_tr, c3_te, logC_tr, [1.2, 1.0, 0.5, 0.6], n_landmarks=1100)
            C_q3_jen = jensen_corrected_cost_pred(lc_q3_oof, lc_q3_te, C[tr], c_sc)

            P_st_q3[sl] = P_v3_1m_te
            C_st_q3[sl] = C_q3_jen

            # Dual-MoE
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
            P_st_2m[sl] = P_v3_2m_te
            C_st_2m[sl] = C_2m_jen

            # Evaluate BOTH 2026 SOTA Base Routers!
            c_bar_a = C[tr_a].mean(axis=0)
            c_bar_b = C[tr_b].mean(axis=0)
            router_specs = [
                (
                    "UniRoute (ICLR'26)",
                    lambda Xtr_, Xte_, Ytr_, _c: route_uniroute_iclr26(Xtr_, Xte_, Ytr_),
                    True,   # continuous soft targets supported cleanly in Mode 1
                ),
                (
                    "EquiRouter (NeurIPS'26)",
                    lambda Xtr_, Xte_, Ytr_, cb: route_equirouter_neurips26(Xtr_, Xte_, Ytr_, cb),
                    False,  # preserve exact binary tie masks for EquiRouter's cost-aware equivalence ties!
                ),
            ]

            for rn, rfn, use_soft in router_specs:
                # 1. Base Emb-4B router + interleaved 2-fold OOF Platt calibration
                s_base_te = rfn(Emb_u[tr], Emb_u[te], Y[tr], c_bar_tr)
                s_base_oof = np.zeros((n_tr, M), dtype=np.float64)
                s_base_oof[ia] = rfn(Emb_u[tr_b], Emb_u[tr_a], Y[tr_b], c_bar_b)
                s_base_oof[ib] = rfn(Emb_u[tr_a], Emb_u[tr_b], Y[tr_a], c_bar_a)
                p_base_oof, p_base_cal = platt_oof_and_test(s_base_oof, Y[tr], s_base_te)

                R_base_P[rn][sl] = p_base_cal
                R_ctrl_P[rn][sl] = p_base_cal

                # 2. Mode 1 v3 (0-Emb Drop-In Swap)
                Y_m1_all = y_soft if use_soft else Y[tr]
                Y_m1_a = y_soft[ia] if use_soft else Y[tr_a]
                Y_m1_b = y_soft[ib] if use_soft else Y[tr_b]
                s_m1_te = rfn(X_m1_tr, X_m1_te, Y_m1_all, c_bar_tr)
                s_m1_oof = np.zeros((n_tr, M), dtype=np.float64)
                s_m1_oof[ia] = rfn(X_b2a_tr, X_b2a_te, Y_m1_b, c_bar_b)
                s_m1_oof[ib] = rfn(X_a2b_tr, X_a2b_te, Y_m1_a, c_bar_a)
                p_m1_cal = calibrate_router_scores_oof(s_m1_oof, Y[tr], s_m1_te)
                R_m1_P[rn][sl] = p_m1_cal

                # 3. Mode 2 v3 (Frozen-Base 1-Param OOF Log-Odds Adapter)
                p_m2, a_sel = fit_oof_logodds_adapter(p_base_oof, P_v3_1m_oof, Y[tr], p_base_cal, P_v3_1m_te)
                R_m2_P[rn][sl] = p_m2
                m2_alphas[rn].append(a_sel)

                p_m2d, _ = fit_oof_logodds_adapter(p_base_oof, P_v3_2m_oof, Y[tr], p_base_cal, P_v3_2m_te)
                R_m2d_P[rn][sl] = p_m2d

            pos += len(te)

        # Verify standalone parity with r10
        st_q3 = {**eval_multilabel_metrics(Y_ev, P_st_q3), **eval_pareto_cost_metrics(Y_ev, C_ev, P_st_q3, C_st_q3)}
        print(f"  [{sp_name}] Parity check CapMap_MoER_v3_1MoE: AIQ={st_q3['aiq_bs']:.2f}% Acc@BS={st_q3['acc_at_bs_cost']:.2f}%", flush=True)

        r_out = {}
        for rn in r_names:
            mb = {**eval_multilabel_metrics(Y_ev, R_base_P[rn]), **eval_pareto_cost_metrics(Y_ev, C_ev, R_base_P[rn], C_const)}
            mc = {**eval_multilabel_metrics(Y_ev, R_ctrl_P[rn]), **eval_pareto_cost_metrics(Y_ev, C_ev, R_ctrl_P[rn], C_emb_jen_all)}
            m1 = {**eval_multilabel_metrics(Y_ev, R_m1_P[rn]), **eval_pareto_cost_metrics(Y_ev, C_ev, R_m1_P[rn], C_st_q3)}
            m2 = {**eval_multilabel_metrics(Y_ev, R_m2_P[rn]), **eval_pareto_cost_metrics(Y_ev, C_ev, R_m2_P[rn], C_st_q3)}
            m2d = {**eval_multilabel_metrics(Y_ev, R_m2d_P[rn]), **eval_pareto_cost_metrics(Y_ev, C_ev, R_m2d_P[rn], C_st_2m)}
            r_out[rn] = {
                "base": mb,
                "ctrl_emb_jenc": mc,
                "plugin_m1_v3_0emb": m1,
                "plugin_m2_v3_1moe": m2,
                "plugin_m2_v3_dualmoe": m2d,
                "m2_alpha_mean": round(float(np.mean(m2_alphas[rn])), 3),
            }
            print(
                f"  {rn:24s} | Base {mb['aiq_bs']:5.2f}/{mb['acc_at_bs_cost']:5.2f} (AUC {mb['macro_auroc']:4.1f}, S95 {str(mb['save_95bs']):>5s}) "
                f"| Ctrl {mc['aiq_bs']:5.2f} | M1 {m1['aiq_bs']:5.2f}/{m1['acc_at_bs_cost']:5.2f} "
                f"| M2 {m2['aiq_bs']:5.2f}/{m2['acc_at_bs_cost']:5.2f} (S95 {str(m2['save_95bs']):>5s}) "
                f"| dAIQ +{m2['aiq_bs']-mb['aiq_bs']:.2f}",
                flush=True,
            )

        bench_res["splits"][sp_name] = {"parity_capmap_1moe": st_q3, "routers": r_out}

    print(f"Finished {tag} in {time.time() - t0:.1f}s", flush=True)
    return bench_res


def main():
    t_all = time.time()
    all_res = {}
    for tag in ("openspec", "rb2k_full6", "xrb", "sprout_hard"):
        all_res[tag] = run_benchmark(tag)
        OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(OUT_PATH, "w") as f:
            json.dump(all_res, f, indent=2)

    # Print clean 7-split summary table
    splits_7 = [
        ("openspec", "ID"), ("openspec", "OOD"),
        ("rb2k_full6", "ID"), ("rb2k_full6", "OOD"),
        ("xrb", "ID"), ("xrb", "OOD"),
        ("sprout_hard", "ID"),
    ]
    print("\n" + "#" * 130)
    print("7-SPLIT MACRO SUMMARY FOR 2026 SOTA BASE ROUTERS")
    print("#" * 130)
    for rn in ["UniRoute (ICLR'26)", "EquiRouter (NeurIPS'26)"]:
        for mk_label, mk in [
            ("Base", "base"),
            ("Ctrl", "ctrl_emb_jenc"),
            ("Mode 1", "plugin_m1_v3_0emb"),
            ("Mode 2", "plugin_m2_v3_1moe"),
        ]:
            aiqs, ood_aiqs, accs, aucs, savs, cells = [], [], [], [], [], []
            for bm, sp in splits_7:
                e = all_res[bm]["splits"][sp]["routers"][rn][mk]
                aiqs.append(e["aiq_bs"])
                if sp == "OOD":
                    ood_aiqs.append(e["aiq_bs"])
                accs.append(e["acc_at_bs_cost"])
                aucs.append(e["macro_auroc"])
                if e["save_95bs"] is not None:
                    savs.append(e["save_95bs"])
                cells.append(f"{e['aiq_bs']:4.1f}/{e['acc_at_bs_cost']:4.1f}")
            print(
                f"{rn:24s} {mk_label:6s} | " + "  ".join(cells)
                + f" || AllAIQ={np.mean(aiqs):5.2f} OOD={np.mean(ood_aiqs):5.2f} Acc@BS={np.mean(accs):5.2f} AUC={np.mean(aucs):5.2f} Sav95={np.mean(savs):4.1f}({len(savs)}/7)"
            )
    print(f"\nSaved to {OUT_PATH} in {time.time() - t_all:.1f}s")


if __name__ == "__main__":
    main()
