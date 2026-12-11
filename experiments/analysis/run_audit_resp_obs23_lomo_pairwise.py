#!/usr/bin/env python3
"""Comprehensive Response-Side Audit of `Last-Layer Dense` (MoE Built-In Encoder) + `Larger Encoders` (`Qwen3-Emb-8B`)
across ALL response-side `Embedding vs MoE` exhibits in the paper (ZERO paper edits, verified JSON output):

  - Part C: Section 3 Obs 2 (Figure 4b-c on OpenSpec-940)
      * Same-query (1,1) vs (1,0) vs (0,0) clustering on Q=128 balanced queries (>=64 tok) + paired t-test p-value
      * Double-blind cross-family 15NN AUROC (x_j != x_i, m_j != m_i)
  - Part D: Section 3 Obs 3 (Figure 3c-d on OpenSpec-940 & RouterBench-2000 Full-6)
      * Linear external-model identity classification (RidgeClassifier alpha=1.0, 5-fold): Raw / Z-scored / Centered
      * cos(w_raw, v_style) shortcut alignment & centering lift
  - Part F1: Section 5.4 Table 11 (Zero-Label LOMO Onboarding on OpenSpec-940 & RB-2000 Full-6, 4 splits)
      * Emb-4B (64-tok) vs Emb-8B (64-tok & 512-tok) vs Qwen3-30B Last-Layer Dense (L47)
        vs Qwen3.6-35B Last-Layer (L39) / Deep-Dense vs Gemma-4-26B Last-Layer (L29) / Deep-Dense
        vs Full-Dense 2-Fam vs MoER (1-Scout Qwen3-30B & 2-Fam Q36+G4)
  - Part F2: Section 5.4 Table 13 (Dual-Order 1-vs-1 Readout Controls on OpenSpec-940 ID/OOD)
      * Single Last-Layer Dense (L39 / L29) vs Full 8-Layer Dense vs mlp.gate on Qwen3.6-35B & Gemma-4-26B

Saves verified JSON -> `results/expert_mapping/audit_resp_obs23_lomo_pairwise.json`.
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from scipy.stats import ttest_rel
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/openspec"))
sys.path.insert(0, str(ROOT / "experiments/motivation"))
sys.path.insert(0, str(ROOT / "experiments/expert_mapping"))

from eval_full_48l_pure_moe_oracle import load_full_corpus
from explore_expert_model_mapping import extract_query_features, load_aux_scouts_and_embs, unit3d
from run_e1_e2_e3_validation import load_same_forward_dense
from test_lomo_anchored_breakthrough import fit_ridge_safe, pred_ridge_safe
from test_moer_lomo_v2_peer_anchored import build_rich_pure_moe_response_feat
from sklearn.linear_model import LogisticRegression


def fit_peer_anchored_fast(
    F_ans: np.ndarray,
    Y: np.ndarray,
    tr: np.ndarray,
    seen_models: list[int],
    m_new: int,
    mode: str = "blend",
) -> tuple[np.ndarray, float]:
    """Mathematically IDENTICAL to `fit_peer_anchored_predict` in `test_moer_lomo_v2_peer_anchored.py`,
    using exact SVD/dual Woodbury so D=4864 runs 10-20x faster with low memory."""
    n_tr = len(tr)
    S = len(seen_models)
    F_tr = np.nan_to_num(F_ans[tr].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    D = F_tr.shape[-1]

    X_seen_3d = F_tr[:, seen_models, :]
    X_flat = X_seen_3d.reshape(-1, D)
    mu = X_flat.mean(axis=0, keepdims=True)
    sd = np.maximum(X_flat.std(axis=0, keepdims=True), 1e-6)

    def std_and_norm(A):
        Z = np.clip((A - mu) / sd, -12.0, 12.0)
        nrm = np.linalg.norm(Z, axis=-1, keepdims=True)
        return Z / np.maximum(nrm, 1e-8)

    Z_seen = std_and_norm(X_seen_3d)
    Z_new = std_and_norm(F_tr[:, m_new, :])
    Y_seen = Y[tr][:, seen_models].astype(np.float64)
    y_true_new = Y[tr, m_new].astype(np.float64)

    Z_seen_sum = Z_seen.sum(axis=1, keepdims=True)
    Z_seen_mean_other = (Z_seen_sum - Z_seen) / max(S - 1, 1)
    Z_seen_mean_all = Z_seen.mean(axis=1)

    p_abs = None
    if mode in ("abs", "blend"):
        X_abs_tr = np.concatenate([Z_seen, Z_seen - Z_seen_mean_other], axis=-1).reshape(-1, 2 * D)
        y_abs_tr = (Y_seen.reshape(-1) > 0.5).astype(int)
        X_abs_new = np.concatenate([Z_new, Z_new - Z_seen_mean_all], axis=-1)
        clf = LogisticRegression(C=0.5, max_iter=600)
        clf.fit(X_abs_tr, y_abs_tr)
        p_abs = clf.predict_proba(X_abs_new)[:, 1]

    p_peer = None
    if mode in ("peer", "blend"):
        Zc = Z_seen - Z_seen.mean(axis=1, keepdims=True)
        Yc = Y_seen - Y_seen.mean(axis=1, keepdims=True)
        mix_w = (Y_seen.max(axis=1) - Y_seen.min(axis=1) > 1e-6).astype(np.float64)
        if mix_w.sum() < 20:
            mix_w = np.ones(n_tr, dtype=np.float64)

        Zc_flat = (Zc * np.sqrt(mix_w)[:, None, None]).reshape(-1, D)
        Yc_flat = (Yc * np.sqrt(mix_w)[:, None]).reshape(-1)
        folds = np.arange(n_tr) % 3

        # Precompute 3-fold SVD/eigh ONCE per fold instead of 5x Cholesky per fold!
        best_a, best_mse = 20.0, 1e9
        fold_eigs = []
        for fk in range(3):
            mt = folds != fk
            mv = folds == fk
            Zt = (Zc[mt] * np.sqrt(mix_w[mt])[:, None, None]).reshape(-1, D)
            yt = (Yc[mt] * np.sqrt(mix_w[mt])[:, None]).reshape(-1)
            # Use thin SVD of Zt: if n_rows < D use Zt @ Zt.T, else Zt.T @ Zt
            if Zt.shape[0] < D:
                K = Zt @ Zt.T
                evals, U = np.linalg.eigh(K)
                evals = np.maximum(evals, 0.0)
                Uy = U.T @ yt
                Zv_Zt = Zc[mv].reshape(-1, D) @ Zt.T  # (n_val*S, n_tr_rows)
                Zv_U = Zv_Zt @ U
                fold_eigs.append(("dual", evals, Uy, Zv_U, Yc[mv].reshape(-1)))
            else:
                G = Zt.T @ Zt
                evals, V = np.linalg.eigh(G)
                evals = np.maximum(evals, 0.0)
                Vty = V.T @ (Zt.T @ yt)
                Zv_V = Zc[mv].reshape(-1, D) @ V
                fold_eigs.append(("primal", evals, Vty, Zv_V, Yc[mv].reshape(-1)))

        for a in (2.0, 8.0, 25.0, 80.0, 250.0):
            mse_acc = 0.0
            for kind, evals, rhs, Zv_proj, yv in fold_eigs:
                if kind == "dual":
                    pred = Zv_proj @ (rhs / (evals + a))
                else:
                    pred = Zv_proj @ (rhs / (evals + a))
                mse_acc += float(np.mean((pred - yv) ** 2))
            if mse_acc < best_mse:
                best_mse, best_a = mse_acc, a

        # Final fit on all tr with best_a
        if Zc_flat.shape[0] < D:
            K = Zc_flat @ Zc_flat.T
            evals, U = np.linalg.eigh(K)
            evals = np.maximum(evals, 0.0)
            alpha_dual = U @ ((U.T @ Yc_flat) / (evals + best_a))
            w_peer = Zc_flat.T @ alpha_dual
        else:
            G = Zc_flat.T @ Zc_flat
            evals, V = np.linalg.eigh(G)
            evals = np.maximum(evals, 0.0)
            w_peer = V @ ((V.T @ (Zc_flat.T @ Yc_flat)) / (evals + best_a))

        raw_oof_c = Zc @ w_peer
        denom = float(np.sum(raw_oof_c[mix_w > 0] ** 2))
        numer = float(np.sum(raw_oof_c[mix_w > 0] * Yc[mix_w > 0]))
        scale = float(np.clip(numer / max(denom, 1e-8), 0.8, 1.5))
        delta_vs_peers = scale * ((Z_new - Z_seen_mean_all) @ w_peer)
        p_peer = np.clip(Y_seen.mean(axis=1) + delta_vs_peers, 0.0, 1.0)

    y_blend = 0.5 * p_abs + 0.5 * p_peer
    def _au(yh):
        return (
            float(roc_auc_score((y_true_new > 0.5).astype(int), yh) * 100.0)
            if len(np.unique(y_true_new > 0.5)) == 2
            else 50.0
        )
    return (
        y_blend.astype(np.float64), _au(y_blend),
        p_peer.astype(np.float64), _au(p_peer),
    )

INT_DIR = ROOT / "results/expert_mapping/internal_signals_cache"
SCALE_DIR = ROOT / "results/expert_mapping/scaling_cache"
CTRL_DIR = ROOT / "results/pure_moe_oracle/controls"
SHORTLIST_DIR = ROOT / "results/pure_moe_oracle/sprint11_stage2_shortlists"
OUT_PATH = ROOT / "results/expert_mapping/audit_resp_obs23_lomo_pairwise.json"


def l2_norm(X: np.ndarray) -> np.ndarray:
    X = np.nan_to_num(X.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    return X / np.maximum(np.linalg.norm(X, axis=-1, keepdims=True), 1e-12)


def get_moe_deep_concat(aux: dict, sname: str, f_lo: float = 0.70, f_hi: float = 0.84) -> np.ndarray:
    bm = np.nan_to_num(aux[sname]["body_mean"].astype(np.float64), nan=0.0)
    L = bm.shape[2]
    lo, hi = int(round(L * f_lo)), int(round(L * f_hi))
    parts = []
    for l in range(lo, hi):
        Xh = l2_norm(np.sqrt(np.maximum(bm[:, :, l, :], 0.0)))
        Xhd = l2_norm(Xh - Xh.mean(axis=0, keepdims=True))
        parts.append(Xhd)
    return l2_norm(np.concatenate(parts, axis=-1))


def get_dense_solo_views(tag: str, scout: str, keep_mask=None) -> dict[str, np.ndarray]:
    prefix = "openspec" if tag == "openspec" else "rb2k"
    z = np.load(CTRL_DIR / f"{prefix}_dense_solo_{scout}.npz")
    M_raw = 5 if tag == "openspec" else 6
    N_raw = len(z["ids"]) // M_raw
    bm = np.nan_to_num(z["body_mean"].astype(np.float32)).reshape(N_raw, M_raw, len(z["layers"]), -1)
    if keep_mask is not None:
        bm = bm[keep_mask]
    layers = [int(x) for x in z["layers"]]
    # Last layer is always index -1 (L39 for Qwen3.6 40L; L29 for Gemma-4 30L)
    last_l = bm[:, :, -1, :]  # (N, M, D)
    # Deep 70-84% band: Qwen3.6 (40L) -> L27,L30,L33 (indices 3,4,5); Gemma-4 (30L) -> L21,L23,L25 (indices 4,5,6)
    if scout == "qwen36_35b_a3b":
        deep_idx = [3, 4, 5]
    else:
        deep_idx = [4, 5, 6]
    deep_band = bm[:, :, deep_idx, :]  # (N, M, 3, D)
    return {"layers": layers, "last_body": last_l, "deep_band": deep_band, "all8_body": bm}


def same_query_balanced_cos(X: np.ndarray, Y: np.ndarray, mask: np.ndarray) -> dict:
    S = np.einsum("nmd,nkd->nmk", X, X)
    N = Y.shape[0]
    q11, q10, q00 = [], [], []
    for i in range(N):
        pos = np.where((Y[i] >= 0.5) & mask[i])[0]
        neg = np.where((Y[i] < 0.5) & mask[i])[0]
        if len(pos) < 2 or len(neg) < 2:
            continue
        q11.append(np.mean([S[i, a, b] for ix, a in enumerate(pos) for b in pos[ix + 1 :]]))
        q10.append(np.mean([S[i, a, b] for a in pos for b in neg]))
        q00.append(np.mean([S[i, a, b] for ix, a in enumerate(neg) for b in neg[ix + 1 :]]))
    a11, a10, a00 = np.array(q11), np.array(q10), np.array(q00)
    _, pval = ttest_rel(a11, a10)
    return {
        "Q": int(len(a11)),
        "c11": round(float(a11.mean()), 4),
        "c10": round(float(a10.mean()), 4),
        "c00": round(float(a00.mean()), 4),
        "d_11_10": round(float((a11 - a10).mean()), 4),
        "d_00_10": round(float((a00 - a10).mean()), 4),
        "p_11_vs_10": float(pval),
    }


def double_blind_15nn_auroc(X: np.ndarray, Y: np.ndarray) -> float:
    """Exact Figure 4c protocol: exclude BOTH matching query (x_j == x_i) AND matching candidate (m_j == m_i)."""
    N, M, _ = X.shape
    Xf = X.reshape(N * M, -1)
    Yf = (Y.reshape(-1) >= 0.5).astype(np.float64)
    q_idx = np.repeat(np.arange(N), M)
    m_idx = np.tile(np.arange(M), N)
    S = Xf @ Xf.T
    bad = (q_idx[:, None] == q_idx[None, :]) | (m_idx[:, None] == m_idx[None, :])
    S[bad] = -2.0
    top15 = np.argpartition(-S, 15, axis=1)[:, :15]
    preds = Yf[top15].mean(axis=1)
    aucs = [roc_auc_score(Yf[m_idx == m], preds[m_idx == m]) * 100.0 for m in range(M)]
    return round(float(np.mean(aucs)), 2)


def style_audit_3mode(X_raw: np.ndarray, Y: np.ndarray, id_splits: list) -> dict:
    """Exact Figure 3c protocol: 5-fold query-grouped RidgeClassifier(alpha=1.0) on Raw, Z-scored, Centered
    plus cos(w_raw, v_style) on mixed queries."""
    N, M, D = X_raw.shape
    Xn = l2_norm(X_raw)
    acc_raw, acc_z, acc_ctr = [], [], []
    for tr, te in id_splits:
        Xtr = Xn[tr].reshape(-1, D)
        Xte = Xn[te].reshape(-1, D)
        ytr = np.tile(np.arange(M), len(tr))
        yte = np.tile(np.arange(M), len(te))

        clf = RidgeClassifier(alpha=1.0)
        clf.fit(Xtr, ytr)
        acc_raw.append(float((clf.predict(Xte) == yte).mean()) * 100.0)

        mu_g = Xtr.mean(axis=0, keepdims=True)
        sd_g = np.maximum(Xtr.std(axis=0, keepdims=True), 1e-6)
        clf_z = RidgeClassifier(alpha=1.0)
        clf_z.fit((Xtr - mu_g) / sd_g, ytr)
        acc_z.append(float((clf_z.predict((Xte - mu_g) / sd_g) == yte).mean()) * 100.0)

        mu_m = Xn[tr].mean(axis=0, keepdims=True)  # (1, M, D)
        Xtr_c = (Xn[tr] - mu_m).reshape(-1, D)
        Xte_c = (Xn[te] - mu_m).reshape(-1, D)
        clf_c = RidgeClassifier(alpha=1.0)
        clf_c.fit(Xtr_c, ytr)
        acc_ctr.append(float((clf_c.predict(Xte_c) == yte).mean()) * 100.0)

    # Shortcut alignment cos(w_raw, v_style) on mixed queries
    mix = (Y.max(axis=1) - Y.min(axis=1)) > 1e-6
    Xm = Xn[mix]
    Ym = (Y[mix] >= 0.5).astype(np.float64)
    Yc = Ym - Ym.mean(axis=1, keepdims=True)
    Xc = Xm - Xm.mean(axis=1, keepdims=True)
    w_raw = (Xc * Yc[:, :, None]).mean(axis=(0, 1))
    model_means = Xm.mean(axis=0)  # (M, D)
    model_rates = Ym.mean(axis=0) - Ym.mean()
    v_style = (model_means * model_rates[:, None]).mean(axis=0)
    cos_sw = float(
        np.dot(w_raw, v_style)
        / max(np.linalg.norm(w_raw) * np.linalg.norm(v_style), 1e-12)
    )
    return {
        "raw_id_acc": round(float(np.mean(acc_raw)), 2),
        "zscore_id_acc": round(float(np.mean(acc_z)), 2),
        "centered_id_acc": round(float(np.mean(acc_ctr)), 2),
        "cos_wraw_vstyle": round(cos_sw, 3),
    }


def run_part_c_and_d() -> dict:
    print("\n" + "=" * 100, flush=True)
    print("PART C (Section 3 Obs 2: Fig 4b-c) & PART D (Section 3 Obs 3: Style Bias)", flush=True)
    print("=" * 100, flush=True)

    lab_os = np.load(ROOT / "results/openspec/labels.npz", allow_pickle=True)
    keep_os = ~lab_os["probe"].astype(bool)
    data_os, id_os, _, _ = load_full_corpus("openspec")
    Y_os = data_os["Y"]
    N_os, M_os = Y_os.shape
    long_m = data_os["answer_tokens"] >= 64
    aux_os = load_aux_scouts_and_embs("openspec", N_os, M_os, data_os)

    z_e8_os = np.load(SCALE_DIR / "qwen3_emb_8b_openspec.npz")
    z_q30_os = np.load(INT_DIR / "qwen3_30b_internals_openspec.npz")
    q30_last_os = z_q30_os["last_dense_body"].reshape(N_os, M_os, -1).astype(np.float64)
    q36_d_os = get_dense_solo_views("openspec", "qwen36_35b_a3b", keep_os)
    g4_d_os = get_dense_solo_views("openspec", "gemma4_26b_a4b", keep_os)

    def center_unit(X):
        Xn = l2_norm(X)
        return l2_norm(Xn - Xn.mean(axis=0, keepdims=True))

    def deep_band_center_unit(X4d):
        parts = [center_unit(X4d[:, :, l, :]) for l in range(X4d.shape[2])]
        return l2_norm(np.concatenate(parts, axis=-1))

    # Build raw and centered views for Part C (OpenSpec)
    cands_c = [
        ("Resp Emb-4B (64-tok, 2560d)", aux_os["ans_emb64"], center_unit(aux_os["ans_emb64"])),
        ("Resp Emb-8B (64-tok, 4096d)", z_e8_os["resp_emb_64"], center_unit(z_e8_os["resp_emb_64"])),
        ("Resp Emb-8B (512-tok, 4096d)", z_e8_os["resp_emb_512"], center_unit(z_e8_os["resp_emb_512"])),
        ("Qwen3-30B Last-Layer Dense (L47, 2048d)", q30_last_os, center_unit(q30_last_os)),
        ("Qwen3.6-35B Last-Layer Dense (L39, 2048d)", q36_d_os["last_body"], center_unit(q36_d_os["last_body"])),
        ("Qwen3.6-35B Deep-Band Dense (70-84%)", q36_d_os["deep_band"].mean(axis=2), deep_band_center_unit(q36_d_os["deep_band"])),
        ("Gemma-4-26B Last-Layer Dense (L29, 2816d)", g4_d_os["last_body"], center_unit(g4_d_os["last_body"])),
        ("Gemma-4-26B Deep-Band Dense (70-84%)", g4_d_os["deep_band"].mean(axis=2), deep_band_center_unit(g4_d_os["deep_band"])),
        ("Qwen3-30B mlp.gate (70-84%, 128E)", np.sqrt(np.maximum(aux_os["qwen3_30b_a3b"]["body_mean"][:, :, 34:41, :].mean(2), 0.0)), get_moe_deep_concat(aux_os, "qwen3_30b_a3b", 0.70, 0.84)),
        ("Gemma-4-26B mlp.gate (70-84%, 128E)", np.sqrt(np.maximum(aux_os["gemma4_26b_a4b"]["body_mean"][:, :, 21:25, :].mean(2), 0.0)), get_moe_deep_concat(aux_os, "gemma4_26b_a4b", 0.70, 0.84)),
    ]

    part_c = {}
    part_d_os = {}
    print(f"  {'Signal (OpenSpec-940)':42s} | {'(1,1)':>6s} {'(1,0)':>6s} {'(0,0)':>6s} {'d11-10':>7s} {'p-val':>9s} | {'DB-15NN':>7s} | {'RawID':>5s} {'Z-ID':>5s} {'CtrID':>5s} {'cosSW':>6s}", flush=True)
    print("  " + "-" * 116, flush=True)
    for name, X_raw, X_ctr in cands_c:
        sq = same_query_balanced_cos(X_ctr, Y_os, long_m)
        db = double_blind_15nn_auroc(X_ctr, Y_os)
        st = style_audit_3mode(X_raw, Y_os, id_os)
        part_c[name] = {**sq, "double_blind_15nn_auroc": db}
        part_d_os[name] = st
        print(
            f"  {name:42s} | {sq['c11']:6.4f} {sq['c10']:6.4f} {sq['c00']:6.4f} {sq['d_11_10']:+7.4f} {sq['p_11_vs_10']:9.2e} | "
            f"{db:6.2f}% | {st['raw_id_acc']:5.1f} {st['zscore_id_acc']:5.1f} {st['centered_id_acc']:5.1f} {st['cos_wraw_vstyle']:+6.3f}",
            flush=True,
        )

    # Also run Part D Style Audit on RouterBench-2000 Full-6!
    data_rb, id_rb, _, _ = load_full_corpus("rb2k_full6")
    Y_rb = data_rb["Y"]
    N_rb, M_rb = Y_rb.shape
    aux_rb = load_aux_scouts_and_embs("rb2k_full6", N_rb, M_rb, data_rb)
    z_e8_rb = np.load(SCALE_DIR / "qwen3_emb_8b_rb2k_full6.npz")
    z_q30_rb = np.load(INT_DIR / "qwen3_30b_internals_rb2k_full6.npz")
    q30_last_rb = z_q30_rb["last_dense_body"].reshape(N_rb, M_rb, -1).astype(np.float64)
    q36_d_rb = get_dense_solo_views("rb2k_full6", "qwen36_35b_a3b", None)
    g4_d_rb = get_dense_solo_views("rb2k_full6", "gemma4_26b_a4b", None)

    cands_rb = [
        ("Resp Emb-4B (64-tok, 2560d)", aux_rb["ans_emb64"]),
        ("Resp Emb-8B (64-tok, 4096d)", z_e8_rb["resp_emb_64"]),
        ("Resp Emb-8B (512-tok, 4096d)", z_e8_rb["resp_emb_512"]),
        ("Qwen3-30B Last-Layer Dense (L47, 2048d)", q30_last_rb),
        ("Qwen3.6-35B Last-Layer Dense (L39, 2048d)", q36_d_rb["last_body"]),
        ("Gemma-4-26B Last-Layer Dense (L29, 2816d)", g4_d_rb["last_body"]),
        ("Qwen3-30B mlp.gate (70-84%, 128E)", np.sqrt(np.maximum(aux_rb["qwen3_30b_a3b"]["body_mean"][:, :, 34:41, :].mean(2), 0.0))),
        ("Gemma-4-26B mlp.gate (70-84%, 128E)", np.sqrt(np.maximum(aux_rb["gemma4_26b_a4b"]["body_mean"][:, :, 21:25, :].mean(2), 0.0))),
    ]
    part_d_rb = {}
    print(f"\n  {'Style Audit (RouterBench-2000 Full-6, chance=16.7%)':52s} | {'RawID':>5s} {'Z-ID':>5s} {'CtrID':>5s} {'cosSW':>6s}", flush=True)
    print("  " + "-" * 80, flush=True)
    for name, X_raw in cands_rb:
        st = style_audit_3mode(X_raw, Y_rb, id_rb)
        part_d_rb[name] = st
        print(f"  {name:52s} | {st['raw_id_acc']:5.1f} {st['zscore_id_acc']:5.1f} {st['centered_id_acc']:5.1f} {st['cos_wraw_vstyle']:+6.3f}", flush=True)

    return {"part_c_openspec_obs2": part_c, "part_d_style_openspec": part_d_os, "part_d_style_rb2k": part_d_rb}


def run_part_f1_lomo() -> dict:
    print("\n" + "=" * 100, flush=True)
    print("PART F1 (Section 5.4 Table 11): Zero-Label LOMO Onboarding (4 Splits: OpenSpec + RB2k Full-6)", flush=True)
    print("=" * 100, flush=True)

    lab_os = np.load(ROOT / "results/openspec/labels.npz", allow_pickle=True)
    keep_os = ~lab_os["probe"].astype(bool)

    out = {}
    for tag in ["openspec", "rb2k_full6"]:
        data, id_splits, ood_splits, _ = load_full_corpus(tag)
        Y = data["Y"]
        N, M = Y.shape
        best_m = int(np.argmax(Y.mean(0)))
        qfeats = extract_query_features(data)
        aux = load_aux_scouts_and_embs(tag, N, M, data)
        E_q = qfeats["emb4b"]

        z_e8 = np.load(SCALE_DIR / f"qwen3_emb_8b_{tag}.npz")
        z_q30 = np.load(INT_DIR / f"qwen3_30b_internals_{tag}.npz")
        q30_last = z_q30["last_dense_body"].reshape(N, M, -1).astype(np.float32)

        km = keep_os if tag == "openspec" else None
        q36_d = get_dense_solo_views(tag, "qwen36_35b_a3b", km)
        g4_d = get_dense_solo_views(tag, "gemma4_26b_a4b", km)
        _, full_dense_g4 = load_same_forward_dense(tag, "gemma4_26b_a4b", N, M)
        _, full_dense_q36 = load_same_forward_dense(tag, "qwen36_35b_a3b", N, M)
        full_dense_2fam = np.concatenate([full_dense_g4, full_dense_q36], axis=-1)

        moe_q30 = build_rich_pure_moe_response_feat(aux["qwen3_30b_a3b"], N, M)
        moe_g4 = build_rich_pure_moe_response_feat(aux["gemma4_26b_a4b"], N, M)
        moe_q36 = build_rich_pure_moe_response_feat(aux["qwen36_35b_a3b"], N, M)
        moe_2fam = np.concatenate([moe_g4, moe_q36], axis=-1)

        feat_specs = [
            ("Emb-4B (64-tok)", unit3d(aux["ans_emb64"])),
            ("Emb-8B (64-tok)", unit3d(z_e8["resp_emb_64"])),
            ("Emb-8B (512-tok)", unit3d(z_e8["resp_emb_512"])),
            ("Qwen3-30B Last-Dense", unit3d(q30_last)),
            ("Qwen3.6-35B Last-Dense", unit3d(q36_d["last_body"])),
            ("Gemma-4-26B Last-Dense", unit3d(g4_d["last_body"])),
            ("2-Fam Last-Dense", np.concatenate([unit3d(g4_d["last_body"]), unit3d(q36_d["last_body"])], axis=-1)),
            ("Full-Dense 2-Fam", full_dense_2fam),
            ("MoER 1-Scout (Q30)", moe_q30),
            ("MoER 2-Fam (Q36+G4)", moe_2fam),
        ]

        res_b = {"best_m": best_m, "splits": {}}
        for sp_name, splits in [("ID", id_splits), ("OOD", ood_splits)]:
            P_or = np.zeros((N, M))
            seen_best = [j for j in range(M) if j != best_m]
            P_seen_base = np.zeros((N, M))
            for tr, te in splits:
                mu_o, ymu_o, W_o, _ = fit_ridge_safe(E_q[tr], Y[tr])
                P_or[te] = pred_ridge_safe(E_q[te], mu_o, ymu_o, W_o)
                mu_s, ymu_s, W_s, _ = fit_ridge_safe(E_q[tr], Y[tr][:, seen_best])
                pred_seen = pred_ridge_safe(E_q[te], mu_s, ymu_s, W_s)
                for si, sm in enumerate(seen_best):
                    P_seen_base[te, sm] = pred_seen[:, si]
            no_new = float(Y[np.arange(N), [seen_best[k] for k in np.argmax(P_or[:, seen_best], axis=1)]].mean()) * 100.0
            sup_or = float(Y[np.arange(N), np.argmax(P_or, axis=1)].mean()) * 100.0
            alw_new = float(Y[:, best_m].mean()) * 100.0

            sp_out = {"no_new": round(no_new, 2), "alw_new": round(alw_new, 2), "sup": round(sup_or, 2), "methods": {}}
            for fname, F_ans in feat_specs:
                t_f = time.time()
                P_blend = P_seen_base.copy()
                P_peer = P_seen_base.copy()
                cals_b, cals_p = [], []
                for tr, te in splits:
                    yb, cb, yp, cp = fit_peer_anchored_fast(F_ans, Y, tr, seen_best, best_m, mode="blend")
                    cals_b.append(cb); cals_p.append(cp)
                    mu_b, ymu_b, W_b, _ = fit_ridge_safe(E_q[tr], yb[:, None])
                    P_blend[te, best_m] = pred_ridge_safe(E_q[te], mu_b, ymu_b, W_b)[:, 0]
                    mu_p, ymu_p, W_p, _ = fit_ridge_safe(E_q[tr], yp[:, None])
                    P_peer[te, best_m] = pred_ridge_safe(E_q[te], mu_p, ymu_p, W_p)[:, 0]
                acc_b = float(Y[np.arange(N), np.argmax(P_blend, axis=1)].mean()) * 100.0
                acc_p = float(Y[np.arange(N), np.argmax(P_peer, axis=1)].mean()) * 100.0
                sp_out["methods"][f"{fname} Blend"] = {"acc": round(acc_b, 2), "cal_au": round(float(np.mean(cals_b)), 2)}
                sp_out["methods"][f"{fname} Peer"] = {"acc": round(acc_p, 2), "cal_au": round(float(np.mean(cals_p)), 2)}
                print(f"    [{tag:10s} {sp_name:3s}] {fname:24s} | Blend={acc_b:5.2f}% (CalAU={np.mean(cals_b):5.2f}) | Peer={acc_p:5.2f}% (CalAU={np.mean(cals_p):5.2f}) [{time.time()-t_f:.1f}s]", flush=True)
            res_b["splits"][sp_name] = sp_out
        out[tag] = res_b

    # Print clean 4-split LOMO summary matching Table 11!
    mnames = list(out["openspec"]["splits"]["ID"]["methods"].keys())
    no_new_4 = np.mean([out[b]["splits"][s]["no_new"] for b in ["openspec", "rb2k_full6"] for s in ["ID", "OOD"]])
    sup_4 = np.mean([out[b]["splits"][s]["sup"] for b in ["openspec", "rb2k_full6"] for s in ["ID", "OOD"]])
    print(f"  Baselines: NoNew={no_new_4:.2f}% | Supervised Full-Pool={sup_4:.2f}% (Headroom={sup_4-no_new_4:+.2f} pp)", flush=True)
    print(f"  {'Method':30s} | {'OS-ID':>6s} {'OS-OOD':>6s} {'RB-ID':>6s} {'RB-OOD':>6s} | {'4SpMean':>7s} {'Rec%':>6s} {'CalAU':>6s}", flush=True)
    print("  " + "-" * 86, flush=True)
    summary_4 = {}
    for m in mnames:
        vals = [out[b]["splits"][s]["methods"][m]["acc"] for b in ["openspec", "rb2k_full6"] for s in ["ID", "OOD"]]
        cals = [out[b]["splits"][s]["methods"][m]["cal_au"] for b in ["openspec", "rb2k_full6"] for s in ["ID", "OOD"]]
        mean_acc = float(np.mean(vals))
        rec = (mean_acc - no_new_4) / max(sup_4 - no_new_4, 1e-6) * 100.0
        mean_cal = float(np.mean(cals))
        summary_4[m] = {"4sp_acc": round(mean_acc, 2), "pooled_rec_pct": round(rec, 1), "4sp_cal_au": round(mean_cal, 2), "splits": vals}
        print(f"  {m:30s} | {vals[0]:6.2f} {vals[1]:6.2f} {vals[2]:6.2f} {vals[3]:6.2f} | {mean_acc:6.2f}% {rec:5.1f}% {mean_cal:6.2f}", flush=True)
    out["summary_4split"] = summary_4
    return out


def run_part_f2_pairwise_last_dense() -> dict:
    """Compare single Last-Layer Dense (L39 / L29) vs Full 8-Layer Dense vs mlp.gate on Table 13's exact OpenSpec Top-2 Duel!"""
    print("\n" + "=" * 100, flush=True)
    print("PART F2 (Section 5.4 Table 13): Dual-Order 1-vs-1 Readout Controls — Last-Layer Dense vs 8L Dense vs mlp.gate", flush=True)
    print("=" * 100, flush=True)

    from eval_sprint11a_controls import build_decisive_pair_kernel, discover_pair_scouts, generic_depth_weights, solve_duel_from_kernel

    data, id_splits, ood_splits, _ = load_full_corpus("openspec")
    Y = data["Y"]
    N, M = Y.shape
    lab = np.load(ROOT / "results/openspec/labels.npz")
    keep = ~lab["probe"].astype(bool)
    pair_scouts = discover_pair_scouts("openspec")

    out = {}
    for split_name, splits, sl_key in [
        ("ID", id_splits, "openspec_id_shortlist.json"),
        ("OOD", ood_splits, "openspec_ood_shortlist.json"),
    ]:
        sl = json.loads((SHORTLIST_DIR / sl_key).read_text())
        top2 = np.array([[c[0], c[1]] for c in sl["top3_candidates"]], dtype=int)
        out[split_name] = {}

        for sname, has_pos in [("qwen36_35b_a3b", True), ("gemma4_26b_a4b", False)]:
            cz = np.load(CTRL_DIR / f"openspec_duel_controls_{sname}.npz")
            pairs = cz["pairs"]
            L_d = len(cz["layers"])
            dw = generic_depth_weights(L_d).ravel()
            dw = dw / dw.sum()

            # mlp.gate
            pd = pair_scouts[sname]
            M_moe = np.zeros((N, M, M), dtype=np.float32)
            for tr, te in splits:
                K2t, K2e, _, _, _, yf, wf = build_decisive_pair_kernel(pd, Y, tr, te)
                w_p = np.where(wf == 1, 3.0, np.where(wf == 2, 1.5, np.where(wf == 3, 0.7, 0.35)))
                mp, _ = solve_duel_from_kernel(K2t, yf, K2e, pairs, len(te), M, w_tr=w_p, alpha=2.2)
                for pi, (a, b) in enumerate(pairs):
                    M_moe[te, a, b] = mp[:, pi]; M_moe[te, b, a] = -mp[:, pi]

            # Dense: compare (a) Full 8-layer weighted, (b) Last-Layer ONLY (index -1: L39 / L29), (c) Peak Deep layer (index 5: L33 / L23)
            H_best = cz["cf_best_letter"][keep].astype(np.float32)
            dH_list = [H_best[:, :, 0] - H_best[:, :, 1]]
            if has_pos:
                H_pos = cz["cf_pos_verdict"][keep].astype(np.float32)
                dH_list.append(H_pos[:, :, 0] - H_pos[:, :, 1])

            def run_dense_layers(layer_indices: list[int], weights: list[float]) -> np.ndarray:
                M_mat = np.zeros((N, M, M), dtype=np.float32)
                W_all = Y.sum(1).round().astype(int)
                for tr, te in splits:
                    idx_q, idx_p, y_list, w_list = [], [], [], []
                    for qi in tr:
                        for pi, (a, b) in enumerate(pairs):
                            dy = Y[qi, a] - Y[qi, b]
                            if abs(dy) < 1e-6:
                                continue
                            idx_q.append(qi); idx_p.append(pi); y_list.append(dy); w_list.append(W_all[qi])
                    idx_q, idx_p = np.array(idx_q), np.array(idx_p)
                    yf = np.array(y_list, dtype=np.float64)
                    wf = np.array(w_list, dtype=int)
                    w_p = np.where(wf == 1, 3.0, np.where(wf == 2, 1.5, np.where(wf == 3, 0.7, 0.35)))
                    te_q = np.repeat(te, len(pairs))
                    te_p = np.tile(np.arange(len(pairs)), len(te))
                    Kt = np.zeros((len(idx_q), len(idx_q)), dtype=np.float64)
                    Ke = np.zeros((len(te_q), len(idx_q)), dtype=np.float64)
                    for dH in dH_list:
                        Gt = np.zeros_like(Kt)
                        Ge = np.zeros_like(Ke)
                        for li, wt in zip(layer_indices, weights):
                            Xt = dH[idx_q, idx_p, li, :].astype(np.float64)
                            Xe = dH[te_q, te_p, li, :].astype(np.float64)
                            Xt = Xt / np.maximum(np.linalg.norm(Xt, axis=1, keepdims=True), 1e-8)
                            Xe = Xe / np.maximum(np.linalg.norm(Xe, axis=1, keepdims=True), 1e-8)
                            Gt += wt * (Xt @ Xt.T)
                            Ge += wt * (Xe @ Xt.T)
                        Kt += np.exp(-2.0 * (1.0 - Gt)) - np.exp(-2.0 * (1.0 + Gt))
                        Ke += np.exp(-2.0 * (1.0 - Ge)) - np.exp(-2.0 * (1.0 + Ge))
                    mp, _ = solve_duel_from_kernel(Kt, yf, Ke, pairs, len(te), M, w_tr=w_p, alpha=2.2)
                    for pi, (a, b) in enumerate(pairs):
                        M_mat[te, a, b] = mp[:, pi]; M_mat[te, b, a] = -mp[:, pi]
                return M_mat

            M_full8 = run_dense_layers(list(range(L_d)), [float(x) for x in dw])
            M_last1 = run_dense_layers([L_d - 1], [1.0])
            M_deep1 = run_dense_layers([5], [1.0])

            def top2_acc(M_mat):
                picks = [top2[i, 0] if M_mat[i, top2[i, 0], top2[i, 1]] >= 0 else top2[i, 1] for i in range(N)]
                return round(float(Y[np.arange(N), picks].mean()) * 100.0, 2)

            r = {
                "mlp_gate": top2_acc(M_moe),
                "full_8L_dense": top2_acc(M_full8),
                "last_layer_dense": top2_acc(M_last1),
                "peak_deep_1L_dense": top2_acc(M_deep1),
                "last_layer_idx": int(cz["layers"][-1]),
                "peak_layer_idx": int(cz["layers"][5]),
            }
            out[split_name][sname] = r
            print(
                f"  [{split_name:3s}] {sname:15s} | mlp.gate={r['mlp_gate']:5.2f}% | "
                f"Full-8L Dense={r['full_8L_dense']:5.2f}% | Last-Layer Dense (L{r['last_layer_idx']})={r['last_layer_dense']:5.2f}% | "
                f"Single-Deep Dense (L{r['peak_layer_idx']})={r['peak_deep_1L_dense']:5.2f}%",
                flush=True,
            )
    return out


def main() -> None:
    t0 = time.time()
    res = {}
    res.update(run_part_c_and_d())
    res["part_f1_lomo"] = run_part_f1_lomo()
    res["part_f2_pairwise"] = run_part_f2_pairwise_last_dense()
    OUT_PATH.write_text(json.dumps(res, indent=2))
    print(f"\nALL DONE in {time.time()-t0:.1f}s -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
