#!/usr/bin/env python3
"""Comprehensive Audit of `Last-Layer Dense` (MoE Built-In Encoder) + `Larger Encoders` (`Qwen3-Emb-8B`, `Qwen2.5-7B-Dense`)
across ALL Query-Side & End-to-End `Embedding vs MoE` exhibits in the paper (ZERO paper edits, verified JSON output):

  - Part A: Section 3 Obs 1 (Figure 3a-b, OpenSpec-940)
      * Coarse 5-Domain & Within-Code (MBPP vs HumanEval) Silhouette (PCA-64 cosine, seed=42)
  - Part B: Section 3 Obs 1 & 2 (Table 1, ALL 4 benchmarks)
      * Zero-parameter fixed-candidate cross-query consistency (Top-5, Bot-5, 15NN-AUC) on Query-Side & Response-Side
      * Held-out 5-fold linear pairwise preference accuracy on all disagreeing candidate pairs
  - Part E1: Section 5.2 (Table 2, ALL 4 benchmarks / 7 splits: 4 ID + 3 OOD)
      * Step-1 Query-Only (0-Call) routing: Emb-4B vs Emb-8B vs Qwen2.5-7B-Dense vs Qwen3-30B Last-Layer Dense (L47)
        vs Qwen3-30B Deep-Layer Dense (L40) vs Draft-4 Dense (5L) vs MoER Step 1 Only
  - Part E2: Section 5.2-5.3 (Table 2, OpenSpec-940 & RouterBench-2000 Full-6 / 4 splits: 2 ID + 2 OOD)
      * Self-contained End-to-End Verification Cascades (SAME encoder for both Step 1 and Step 2, full cost + ZeroC):
        Emb-4B (64-tok) vs Emb-8B (64/512-tok) vs Qwen3-30B Last-Layer Dense (L47 Q+R)
        vs Qwen3.6-35B Last-Layer (L39) / Deep-Band Dense vs Gemma-4-26B Last-Layer (L29) / Deep-Band Dense
        vs MoER 1-Scout & Multi-Scout

Saves verified JSON -> `results/expert_mapping/audit_query_table1_step1_e2e_cascade.json`.
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, silhouette_score

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/openspec"))
sys.path.insert(0, str(ROOT / "experiments/motivation"))
sys.path.insert(0, str(ROOT / "experiments/expert_mapping"))

from explore_cost_aware_moer import l2_norm_rows, load_benchmark
from probe_moer_v3_breakthrough import jensen_corrected_cost_pred, rbf_kernel_oof_and_test
from run_exp23_internal_signals_eval import eval_signal_verifier_fold
from run_moer_capmap_v3_10router_plugin import platt_oof_and_test
from run_model_scaling_eval import (
    compute_emb_verifier_cost_scaled,
    compute_moe_verifier_cost_scaled,
    eval_emb_verifier_fold,
    eval_moe_verifier_fold,
    ml_auroc,
)
from run_unified_skill_cascade import (
    evaluate_pareto_frontier,
    sweep_pre_route_points,
    sweep_unified_cascade_points,
)
from run_unified_skill_cascade_v2 import (
    fuse_log_odds_oof,
    load_scout_execution_features_v2,
)

INT_DIR = ROOT / "results/expert_mapping/internal_signals_cache"
SCALE_DIR = ROOT / "results/expert_mapping/scaling_cache"
CTRL_DIR = ROOT / "results/pure_moe_oracle/controls"
OUT_PATH = ROOT / "results/expert_mapping/audit_query_table1_step1_e2e_cascade.json"


def l2(X: np.ndarray) -> np.ndarray:
    X = np.nan_to_num(X.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    return X / np.maximum(np.linalg.norm(X, axis=-1, keepdims=True), 1e-12)


def matched_pca(X: np.ndarray, dim: int = 64) -> np.ndarray:
    Xc = l2(X)
    Xc = l2(Xc - Xc.mean(axis=0, keepdims=True))
    return l2(PCA(n_components=min(dim, Xc.shape[0] - 1, Xc.shape[1]), random_state=42).fit_transform(Xc))


def load_query_last_dense(tag: str) -> tuple[np.ndarray, np.ndarray]:
    z = np.load(INT_DIR / f"qwen3_30b_query_last_dense_{tag}.npz")
    return (
        np.nan_to_num(z["last_dense_mean"].astype(np.float32)),
        np.nan_to_num(z["last_dense_last"].astype(np.float32)),
    )


def get_dense_solo_views(tag: str, scout: str, keep_mask=None) -> dict[str, np.ndarray]:
    prefix = "openspec" if tag == "openspec" else "rb2k"
    z = np.load(CTRL_DIR / f"{prefix}_dense_solo_{scout}.npz")
    M_raw = 5 if tag == "openspec" else 6
    N_raw = len(z["ids"]) // M_raw
    bm = np.nan_to_num(z["body_mean"].astype(np.float32)).reshape(N_raw, M_raw, len(z["layers"]), -1)
    if keep_mask is not None:
        bm = bm[keep_mask]
    deep_idx = [3, 4, 5] if scout == "qwen36_35b_a3b" else [4, 5, 6]
    return {
        "last_body": bm[:, :, -1, :],
        "deep_mean": bm[:, :, deep_idx, :].mean(axis=2),
        "deep_cat": bm[:, :, deep_idx, :].reshape(bm.shape[0], bm.shape[1], -1),
    }


# =============================================================================
# PART A: Section 3 Obs 1 (Figure 3a-b, OpenSpec-940 Silhouette)
# =============================================================================
def run_part_a_obs1_silhouette() -> dict:
    print("\n" + "=" * 100, flush=True)
    print("PART A (Section 3 Obs 1, Fig 3a-b): OpenSpec-940 Query Geometry Silhouette (PCA-64, cosine)", flush=True)
    print("=" * 100, flush=True)

    lab = np.load(ROOT / "results/openspec/labels.npz", allow_pickle=True)
    keep = ~lab["probe"].astype(bool)
    doms = lab["domains"][keep].astype(str)
    tasks = [json.loads(line) for line in open(ROOT / "results/openspec/openspec_1000_tasks.jsonl")]
    sub = np.array([
        "mbpp" if "mbpp" in t.get("source", "").lower()
        else ("humaneval" if "humaneval" in t.get("source", "").lower() else "other")
        for t in tasks
    ])[keep]
    code_mask = doms == "code"
    sub_code = sub[code_mask]

    E4 = np.load(ROOT / "results/openspec/features/qwen3_emb_4b.npz")["embedding"][keep].astype(np.float32)
    E8 = np.load(SCALE_DIR / "qwen3_emb_8b_openspec.npz")["query_emb"].astype(np.float32)
    d7 = np.load(ROOT / "results/openspec/features/qwen25_7b_dense.npz")
    q3 = np.load(ROOT / "results/openspec/features/qwen3_30b_a3b.npz")
    q3_l47_mean, q3_l47_last = load_query_last_dense("openspec")

    r0 = np.nan_to_num(q3["raw_0"][keep].astype(np.float32))
    moe_s0 = np.sqrt(np.maximum(r0, 0.0)).reshape(len(r0), -1)

    cands = [
        ("Query Emb-4B (2560d)", E4),
        ("Query Emb-8B (4096d)", E8),
        ("Qwen2.5-7B-Dense S0 L23 (3584d)", d7["dense_0"][keep][:, -1, :]),
        ("Qwen2.5-7B-Dense S0 5L (17,920d)", d7["dense_0"][keep].reshape(len(E4), -1)),
        ("Qwen3-30B Last-Dense L47 Mean (2048d)", q3_l47_mean),
        ("Qwen3-30B Last-Dense L47 LastTok (2048d)", q3_l47_last),
        ("Qwen3-30B Last-HS FP16 Cached (2048d)", q3["last_hs"][keep]),
        ("Qwen3-30B Deep-Dense S0 L40 (2048d)", q3["dense_0"][keep][:, -1, :]),
        ("Qwen3-30B Deep-Dense S0 5L (10,240d)", q3["dense_0"][keep].reshape(len(E4), -1)),
        ("Qwen3-30B mlp.gate S0 (48L x 128E)", moe_s0),
    ]

    out = {}
    print(f"  {'Query Representation':42s} | {'5-Domain Sil':>12s} | {'Within-Code Sil':>15s}", flush=True)
    print("  " + "-" * 76, flush=True)
    for name, X in cands:
        Xd = matched_pca(X, 64)
        Xc = matched_pca(X[code_mask], 64)
        s_dom = float(silhouette_score(Xd, doms, metric="cosine"))
        s_cod = float(silhouette_score(Xc, sub_code, metric="cosine"))
        out[name] = {"coarse_5dom_sil": round(s_dom, 4), "within_code_sil": round(s_cod, 4)}
        print(f"  {name:42s} | {s_dom:12.4f} | {s_cod:15.4f}", flush=True)
    return out


# =============================================================================
# PART B: Section 3 Table 1 (Cross-Query Consistency + Linear Pairwise Preference)
# =============================================================================
def eval_cross_query_2d(X: np.ndarray, Y: np.ndarray) -> dict:
    """Zero-parameter fixed-candidate cross-query (x_j != x_i) consistency for 2D query features (N, D)."""
    Yb = (Y >= 0.5).astype(np.float64)
    N, M = Yb.shape
    Xn = l2(X)
    Xc = l2(Xn - Xn.mean(axis=0, keepdims=True))
    S = Xc @ Xc.T
    S_top = S.copy(); np.fill_diagonal(S_top, -2.0)
    S_bot = S.copy(); np.fill_diagonal(S_bot, +2.0)
    top5 = np.argpartition(-S_top, 5, axis=1)[:, :5]
    bot5 = np.argpartition(S_bot, 5, axis=1)[:, :5]
    top15 = np.argpartition(-S_top, 15, axis=1)[:, :15]
    t5, b5, aucs = [], [], []
    for m in range(M):
        y = Yb[:, m]
        t5.append(float((y[top5] == y[:, None]).mean()) * 100.0)
        b5.append(float((y[bot5] == y[:, None]).mean()) * 100.0)
        p15 = y[top15].mean(axis=1)
        aucs.append(float(roc_auc_score(y, p15)) * 100.0 if len(np.unique(y)) == 2 else 50.0)
    return {
        "top5": round(float(np.mean(t5)), 2),
        "bot5": round(float(np.mean(b5)), 2),
        "auc15": round(float(np.mean(aucs)), 2),
    }


def eval_cross_query_3d(X: np.ndarray, Y: np.ndarray) -> dict:
    """Zero-parameter fixed-candidate cross-query (x_j != x_i) consistency for 3D response features (N, M, D)."""
    Yb = (Y >= 0.5).astype(np.float64)
    N, M, _ = X.shape
    t5, b5, aucs = [], [], []
    for m in range(M):
        Xn = l2(X[:, m, :])
        Xc = l2(Xn - Xn.mean(axis=0, keepdims=True))
        S = Xc @ Xc.T
        S_top = S.copy(); np.fill_diagonal(S_top, -2.0)
        S_bot = S.copy(); np.fill_diagonal(S_bot, +2.0)
        top5 = np.argpartition(-S_top, 5, axis=1)[:, :5]
        bot5 = np.argpartition(S_bot, 5, axis=1)[:, :5]
        top15 = np.argpartition(-S_top, 15, axis=1)[:, :15]
        y = Yb[:, m]
        t5.append(float((y[top5] == y[:, None]).mean()) * 100.0)
        b5.append(float((y[bot5] == y[:, None]).mean()) * 100.0)
        p15 = y[top15].mean(axis=1)
        aucs.append(float(roc_auc_score(y, p15)) * 100.0 if len(np.unique(y)) == 2 else 50.0)
    return {
        "top5": round(float(np.mean(t5)), 2),
        "bot5": round(float(np.mean(b5)), 2),
        "auc15": round(float(np.mean(aucs)), 2),
    }


def eval_linear_pairwise_pref(X: np.ndarray, Y: np.ndarray, folds: list) -> dict:
    """Held-out 5-fold linear pairwise preference accuracy on all disagreeing candidate pairs (a, b)."""
    Yb = (Y >= 0.5).astype(int)
    N, M = Yb.shape
    Xn = l2(X)
    # Use PCA-128 fit strictly on training fold when D > 512 for speed & clean regularization parity
    correct, total, static_correct = 0, 0, 0
    for tr, te in folds:
        Xtr = Xn[tr]; Xte = Xn[te]
        mu = Xtr.mean(0, keepdims=True)
        Xtr_c = Xtr - mu; Xte_c = Xte - mu
        if Xtr_c.shape[1] > 256:
            pca = PCA(n_components=min(128, len(tr) - 1), random_state=42)
            Xtr_p = pca.fit_transform(Xtr_c)
            Xte_p = pca.transform(Xte_c)
        else:
            Xtr_p, Xte_p = Xtr_c, Xte_c

        for a in range(M):
            for b in range(a + 1, M):
                dis_tr = Yb[tr, a] != Yb[tr, b]
                dis_te = Yb[te, a] != Yb[te, b]
                if dis_te.sum() == 0:
                    continue
                y_tr = (Yb[tr[dis_tr], a] > Yb[tr[dis_tr], b]).astype(int)
                y_te = (Yb[te[dis_te], a] > Yb[te[dis_te], b]).astype(int)
                maj = int(y_tr.mean() >= 0.5)
                static_correct += int((y_te == maj).sum())
                if len(np.unique(y_tr)) < 2:
                    correct += int((y_te == maj).sum())
                else:
                    clf = LogisticRegression(C=1.0, max_iter=300)
                    clf.fit(Xtr_p[dis_tr], y_tr)
                    pred = clf.predict(Xte_p[dis_te])
                    correct += int((pred == y_te).sum())
                total += int(len(y_te))
    return {
        "n_pairs": total,
        "acc": round(100.0 * correct / max(total, 1), 2),
        "static_acc": round(100.0 * static_correct / max(total, 1), 2),
    }


def run_part_b_table1() -> dict:
    print("\n" + "=" * 100, flush=True)
    print("PART B (Section 3 Table 1): Cross-Query Consistency (ALL 4 Benchmarks) + Pairwise Preference", flush=True)
    print("=" * 100, flush=True)

    lab_os = np.load(ROOT / "results/openspec/labels.npz", allow_pickle=True)
    keep_os = ~lab_os["probe"].astype(bool)

    out = {"query_side": {}, "response_side": {}, "pairwise_pref": {}}
    rng_xrb = np.random.default_rng(42)

    for tag in ["openspec", "rb2k_full6", "xrb", "sprout_hard"]:
        d = load_benchmark(tag)
        Y = d["Y"]
        N, M = Y.shape
        q_l47_mean, q_l47_last = load_query_last_dense(tag)
        assert len(q_l47_mean) == N

        # Deterministic 3,000-query subsample on xRouteBench matching Table 1
        if tag == "xrb":
            sub = np.sort(rng_xrb.choice(N, size=3000, replace=False))
        else:
            sub = np.arange(N)

        # Query representations
        r0_deep = np.sqrt(np.maximum(np.nan_to_num(d["q3_r0"].astype(np.float32))[:, 24:, :], 0.0)).reshape(N, -1)
        r4_deep = np.sqrt(np.maximum(np.nan_to_num(d["q3_r4"].astype(np.float32))[:, 24:, :], 0.0)).reshape(N, -1)
        q_cands = [
            ("Query Emb-4B (2560d)", d["emb4b"]),
            ("Qwen3-30B Last-Dense S0 Mean (2048d)", q_l47_mean),
            ("Qwen3-30B Last-Dense S0 LastTok (2048d)", q_l47_last),
            ("Qwen3-30B Deep-Dense S4 L40 (2048d)", d["q3_d4"].reshape(N, 5, 2048)[:, -1, :]),
            ("Qwen3-30B Dense S4 5L (10,240d)", d["q3_d4"]),
            ("Query-MoE S0 (mlp.gate)", r0_deep),
            ("Query-MoE S0+S4 (mlp.gate)", np.concatenate([r0_deep, r4_deep], axis=-1)),
        ]
        if d["q3_d0"] is not None:
            q_cands.insert(3, ("Qwen3-30B Deep-Dense S0 L40 (2048d)", d["q3_d0"].reshape(N, 5, 2048)[:, -1, :]))
        if d["d7_d0"] is not None:
            q_cands.insert(1, ("Qwen2.5-7B-Dense S0 L23 (3584d)", d["d7_d0"].reshape(N, 5, 3584)[:, -1, :]))
        if tag in ("openspec", "rb2k_full6"):
            e8_q = np.load(SCALE_DIR / f"qwen3_emb_8b_{tag}.npz")["query_emb"].astype(np.float32)
            q_cands.insert(1, ("Query Emb-8B (4096d)", e8_q))

        print(f"\n  --- [{d['name']}] QUERY-SIDE (N_eval={len(sub)}) ---", flush=True)
        out["query_side"][tag] = {}
        out["pairwise_pref"][tag] = {}
        id_folds = d["splits"]["ID"]
        # Use 5-fold CV for xrb pairwise preference as well so all 4 match paper's 5-fold protocol
        if len(id_folds) == 1:
            from sklearn.model_selection import KFold
            pref_folds = list(KFold(n_splits=5, shuffle=True, random_state=42).split(np.arange(N)))
        else:
            pref_folds = id_folds

        for name, X in q_cands:
            r_cq = eval_cross_query_2d(X[sub], Y[sub])
            r_pf = eval_linear_pairwise_pref(X, Y, pref_folds)
            out["query_side"][tag][name] = r_cq
            out["pairwise_pref"][tag][name] = r_pf
            print(
                f"    {name:40s} | Top5={r_cq['top5']:5.2f} Bot5={r_cq['bot5']:5.2f} 15NN-AUC={r_cq['auc15']:5.2f} | "
                f"PairPref={r_pf['acc']:5.2f}% (static={r_pf['static_acc']:5.2f}%)",
                flush=True,
            )

        # Response-side representations (full response on OpenSpec & RB2k; plus Emb-4B & Resp-MoE)
        if tag in ("openspec", "rb2k_full6"):
            ex_moe = load_scout_execution_features_v2(tag, N, M, "qwen3_30b_a3b")
            z_e8 = np.load(SCALE_DIR / f"qwen3_emb_8b_{tag}.npz")
            z_q30 = np.load(INT_DIR / f"qwen3_30b_internals_{tag}.npz")
            q30_last = z_q30["last_dense_body"].reshape(N, M, -1).astype(np.float32)
            km = keep_os if tag == "openspec" else None
            q36_d = get_dense_solo_views(tag, "qwen36_35b_a3b", km)
            g4_d = get_dense_solo_views(tag, "gemma4_26b_a4b", km)

            if tag == "openspec":
                emb4_r = np.load(ROOT / "results/openspec/features/openspec_qwen3_emb_4b.npz")["qwen3_30b_a3b_embedding_64"].reshape(1000, 5, -1)[keep_os]
            else:
                emb4_r = np.load(ROOT / "results/phase3/worker_answers/routerbench_qwen3_emb_4b.npz")["qwen3_30b_a3b_embedding_64"].reshape(N, 6, -1)

            r_cands = [
                ("Resp Emb-4B (64-tok, 2560d)", emb4_r),
                ("Resp Emb-8B (64-tok, 4096d)", z_e8["resp_emb_64"]),
                ("Resp Emb-8B (512-tok, 4096d)", z_e8["resp_emb_512"]),
                ("Qwen3-30B Last-Dense L47 (1024-tok, 2048d)", q30_last),
                ("Qwen3.6-35B Last-Dense L39 (1024-tok, 2048d)", q36_d["last_body"]),
                ("Qwen3.6-35B Deep-Dense 70-84% (2048d)", q36_d["deep_mean"]),
                ("Gemma-4-26B Last-Dense L29 (1024-tok, 2816d)", g4_d["last_body"]),
                ("Gemma-4-26B Deep-Dense 70-84% (2816d)", g4_d["deep_mean"]),
                ("Resp-MoE Qwen3-30B (128d, 1024-tok)", ex_moe["deep_hell"]),
            ]
            print(f"  --- [{d['name']}] RESPONSE-SIDE ---", flush=True)
            out["response_side"][tag] = {}
            for name, Xr in r_cands:
                rr = eval_cross_query_3d(Xr, Y)
                out["response_side"][tag][name] = rr
                print(
                    f"    {name:44s} | Top5={rr['top5']:5.2f} Bot5={rr['bot5']:5.2f} 15NN-AUC={rr['auc15']:5.2f}",
                    flush=True,
                )

    return out


# =============================================================================
# PART E1: Step-1 Query-Only (0-Call) across ALL 7 Splits of ALL 4 Benchmarks
# =============================================================================
def eval_step1_query_only(X: np.ndarray, Y: np.ndarray, C: np.ndarray, splits: dict) -> dict:
    """Identical RBF + Platt + Jensen cost-head Step-1 evaluation across ID/OOD splits."""
    Xn = l2_norm_rows(np.nan_to_num(X.astype(np.float32))).astype(np.float32)
    N, M = Y.shape
    sp_out = {}
    for sp_name, folds in splits.items():
        te_all = np.concatenate([te for _, te in folds])
        Y_ev, C_ev = Y[te_all], C[te_all]
        n_ev = len(te_all)
        P_ev = np.zeros((n_ev, M))
        C_hat = np.zeros((n_ev, M))
        pos = 0
        for tr, te in folds:
            sl = slice(pos, pos + len(te))
            c_sc = max(float(np.median(C[tr])), 1e-9)
            logC_tr = np.log1p(np.maximum(C[tr], 0.0) / c_sc)
            lc_o, lc_t = rbf_kernel_oof_and_test([Xn[tr]], [Xn[te]], logC_tr, [1.0], n_landmarks=900)
            C_hat[sl] = jensen_corrected_cost_pred(lc_o, lc_t, C[tr], c_sc)
            pe_o, pe_t = rbf_kernel_oof_and_test([Xn[tr]], [Xn[te]], Y[tr], [1.0], n_landmarks=1000)
            _, p_t = platt_oof_and_test(pe_o, Y[tr], pe_t)
            P_ev[sl] = p_t
            pos += len(te)

        m_accs = Y_ev.mean(axis=0) * 100.0
        m_costs = C_ev.mean(axis=0)
        bs_idx = int(np.argmax(m_accs))
        ch_idx = int(np.argmin(m_costs))
        bs_acc, c_bs, c_lo = float(m_accs[bs_idx]), float(m_costs[bs_idx]), float(m_costs[ch_idx])
        pts = sweep_pre_route_points(Y_ev, C_ev, P_ev, C_hat)
        ev = evaluate_pareto_frontier(pts, c_lo, c_bs, bs_acc)
        sp_out[sp_name] = {
            "aiq": round(ev["aiq_bs"], 2),
            "sbs": round(ev["acc_at_bs_cost"], 2),
            "sav95": round(ev["sav95"], 1) if ev["sav95"] is not None else None,
            "ml_auroc": round(ml_auroc(Y_ev, P_ev), 2),
        }
    return sp_out


def run_part_e1_step1_all7() -> dict:
    print("\n" + "=" * 100, flush=True)
    print("PART E1 (Section 5.2 Table 2): Step-1 Query-Only (0-Call) across ALL 7 Splits of 4 Benchmarks", flush=True)
    print("=" * 100, flush=True)

    out = {}
    for tag in ["openspec", "rb2k_full6", "xrb", "sprout_hard"]:
        d = load_benchmark(tag)
        Y, C = d["Y"], d["C"]
        N = len(Y)
        q_l47_mean, q_l47_last = load_query_last_dense(tag)

        cands = [
            ("Query-Only Emb-4B (2560d)", d["emb4b"]),
            ("Qwen3-30B Last-Dense S0 Mean (2048d)", q_l47_mean),
            ("Qwen3-30B Last-Dense S0 LastTok (2048d)", q_l47_last),
            ("Qwen3-30B Deep-Dense S4 L40 (2048d)", d["q3_d4"].reshape(N, 5, 2048)[:, -1, :]),
            ("Qwen3-30B Draft-4 Dense 5L (10,240d)", d["q3_d4"]),
        ]
        if d["q3_d0"] is not None:
            cands.insert(3, ("Qwen3-30B Deep-Dense S0 L40 (2048d)", d["q3_d0"].reshape(N, 5, 2048)[:, -1, :]))
        if d["d7_d0"] is not None:
            cands.insert(1, ("Qwen2.5-7B-Dense S0 5L (17,920d)", d["d7_d0"]))
            cands.insert(2, ("Qwen2.5-7B-Dense S4 5L (17,920d)", d["d7_d4"]))
        if tag in ("openspec", "rb2k_full6"):
            e8_q = np.load(SCALE_DIR / f"qwen3_emb_8b_{tag}.npz")["query_emb"].astype(np.float32)
            cands.insert(1, ("Query-Only Emb-8B (4096d)", e8_q))

        print(f"\n  --- [{d['name']}] ---", flush=True)
        out[tag] = {}
        for name, X in cands:
            r = eval_step1_query_only(X, Y, C, d["splits"])
            out[tag][name] = r
            s_str = " | ".join(f"{sp}: AIQ={v['aiq']:5.2f} S@BS={v['sbs']:5.2f} Sav95={v['sav95'] if v['sav95'] is not None else -1:4.1f} ML={v['ml_auroc']:5.2f}" for sp, v in r.items())
            print(f"    {name:40s} | {s_str}", flush=True)

    # Print 7-split macro summary for methods available on all 4 benchmarks
    common_7 = [
        "Query-Only Emb-4B (2560d)",
        "Qwen3-30B Last-Dense S0 Mean (2048d)",
        "Qwen3-30B Last-Dense S0 LastTok (2048d)",
        "Qwen3-30B Deep-Dense S4 L40 (2048d)",
        "Qwen3-30B Draft-4 Dense 5L (10,240d)",
    ]
    print("\n  === 7-SPLIT MACRO SUMMARY (4 ID + 3 OOD) ===", flush=True)
    sum7 = {}
    for name in common_7:
        vals = [out[t][name][sp] for t in ["openspec", "rb2k_full6", "xrb", "sprout_hard"] for sp in out[t][name]]
        ood_vals = [out[t][name]["OOD"] for t in ["openspec", "rb2k_full6", "xrb"]]
        savs = [v["sav95"] for v in vals if v["sav95"] is not None]
        sum7[name] = {
            "aiq_7sp": round(float(np.mean([v["aiq"] for v in vals])), 2),
            "ood_aiq": round(float(np.mean([v["aiq"] for v in ood_vals])), 2),
            "sbs_7sp": round(float(np.mean([v["sbs"] for v in vals])), 2),
            "sav95_7sp": round(float(np.mean(savs)), 1) if savs else None,
            "sav95_attained": f"{len(savs)}/{len(vals)}",
            "ml_auroc_7sp": round(float(np.mean([v["ml_auroc"] for v in vals])), 2),
        }
        v = sum7[name]
        print(f"    {name:40s} | AIQ={v['aiq_7sp']:5.2f} (OOD={v['ood_aiq']:5.2f}) | S@BS={v['sbs_7sp']:5.2f} | Sav95={v['sav95_7sp']:4.1f} | ML-AU={v['ml_auroc_7sp']:5.2f}", flush=True)
    out["summary_7split"] = sum7
    return out


# =============================================================================
# PART E2: Self-Contained End-to-End Verification Cascades (OpenSpec + RB2k, 4 Splits)
# =============================================================================
def run_part_e2_self_contained_cascade() -> dict:
    print("\n" + "=" * 100, flush=True)
    print("PART E2 (Section 5.2-5.3 Table 2): Self-Contained End-to-End Verification Cascades (4 Splits: OpenSpec + RB2k)", flush=True)
    print("=" * 100, flush=True)

    lab_os = np.load(ROOT / "results/openspec/labels.npz", allow_pickle=True)
    keep_os = ~lab_os["probe"].astype(bool)

    out = {}
    for tag in ["openspec", "rb2k_full6"]:
        d = load_benchmark(tag)
        Y, C = d["Y"], d["C"]
        N, M = Y.shape
        km = keep_os if tag == "openspec" else None

        q_e4 = l2_norm_rows(d["emb4b"].astype(np.float32))
        z_e8 = np.load(SCALE_DIR / f"qwen3_emb_8b_{tag}.npz")
        q_e8 = l2_norm_rows(z_e8["query_emb"].astype(np.float32))
        q_l47_mean, q_l47_last = load_query_last_dense(tag)
        q_l47_mean = l2_norm_rows(q_l47_mean)
        q_l47_last = l2_norm_rows(q_l47_last)

        z_q30_int = np.load(INT_DIR / f"qwen3_30b_internals_{tag}.npz")
        r_q30_last = z_q30_int["last_dense_body"].reshape(N, M, -1).astype(np.float32)
        ans_tok = z_q30_int["answer_tokens"].reshape(N, M).astype(np.float64)

        q36_d = get_dense_solo_views(tag, "qwen36_35b_a3b", km)
        g4_d = get_dense_solo_views(tag, "gemma4_26b_a4b", km)
        ex_q30 = load_scout_execution_features_v2(tag, N, M, "qwen3_30b_a3b")
        ex_q36 = load_scout_execution_features_v2(tag, N, M, "qwen36_35b_a3b")
        ex_g4 = load_scout_execution_features_v2(tag, N, M, "gemma4_26b_a4b")

        if tag == "openspec":
            r_e4 = np.nan_to_num(np.load(ROOT / "results/openspec/features/openspec_qwen3_emb_4b.npz")["qwen3_30b_a3b_embedding_64"].reshape(1000, 5, -1)[keep_os].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        else:
            r_e4 = np.nan_to_num(np.load(ROOT / "results/phase3/worker_answers/routerbench_qwen3_emb_4b.npz")["qwen3_30b_a3b_embedding_64"].reshape(N, 6, -1).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)

        r_e8_64 = np.nan_to_num(z_e8["resp_emb_64"].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        r_e8_512 = np.nan_to_num(z_e8["resp_emb_512"].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        r_q30_last = np.nan_to_num(r_q30_last, nan=0.0, posinf=0.0, neginf=0.0)
        q36_last = np.nan_to_num(q36_d["last_body"], nan=0.0, posinf=0.0, neginf=0.0)
        q36_deep = np.nan_to_num(q36_d["deep_mean"], nan=0.0, posinf=0.0, neginf=0.0)
        g4_last = np.nan_to_num(g4_d["last_body"], nan=0.0, posinf=0.0, neginf=0.0)
        g4_deep = np.nan_to_num(g4_d["deep_mean"], nan=0.0, posinf=0.0, neginf=0.0)

        c_e4_64 = compute_emb_verifier_cost_scaled(tag, ans_tok, 4.0, 64)
        c_e8_64 = compute_emb_verifier_cost_scaled(tag, ans_tok, 8.0, 64)
        c_e8_512 = compute_emb_verifier_cost_scaled(tag, ans_tok, 8.0, 512)
        c_q30 = compute_moe_verifier_cost_scaled(tag, ex_q30["ans_tok"], "qwen3_30b_a3b")
        c_q36 = compute_moe_verifier_cost_scaled(tag, ex_q36["ans_tok"], "qwen36_35b_a3b")
        c_g4 = compute_moe_verifier_cost_scaled(tag, ex_g4["ans_tok"], "gemma4_26b_a4b")
        c_2fam = c_q36 + c_g4

        # Define self-contained cascade arms: (name, kind, Q_feat, R_feat_or_ex, c_mat)
        # Note: use the STRONGER LastTok L47 query encoder for Q36/G4 dense cascades (zero strawmanning!).
        arms = [
            ("Emb-4B Cascade (64-tok)", "emb", q_e4, r_e4, c_e4_64),
            ("Emb-8B Cascade (64-tok)", "emb", q_e8, r_e8_64, c_e8_64),
            ("Emb-8B Cascade (512-tok)", "emb", q_e8, r_e8_512, c_e8_512),
            ("Qwen3-30B Last-Dense E2E (Mean Q + L47 R)", "dense", q_l47_mean, r_q30_last, c_q30),
            ("Qwen3-30B Last-Dense E2E (LastTok Q + L47 R)", "dense", q_l47_last, r_q30_last, c_q30),
            ("Qwen3-30B L47-LT Q + Qwen3.6 Last-Dense (L39)", "dense", q_l47_last, q36_last, c_q36),
            ("Qwen3-30B L47-LT Q + Qwen3.6 Deep-Dense (70-84%)", "dense", q_l47_last, q36_deep, c_q36),
            ("Qwen3-30B L47-LT Q + Gemma-4 Last-Dense (L29)", "dense", q_l47_last, g4_last, c_g4),
            ("Qwen3-30B L47-LT Q + Gemma-4 Deep-Dense (70-84%)", "dense", q_l47_last, g4_deep, c_g4),
            ("Qwen3-30B L47-LT Q + 2-Fam Last-Dense (Q36+G4)", "dense2", q_l47_last, (q36_last, g4_last), c_2fam),
            ("Qwen3-30B L47-LT Q + 2-Fam Deep-Dense (Q36+G4)", "dense2", q_l47_last, (q36_deep, g4_deep), c_2fam),
            ("MoER 1-Scout (Qwen3-30B mlp.gate, E2E)", "moe1", q_l47_last, ex_q30, c_q30),
            ("MoER Multi-Scout (Q36+G4 mlp.gate, E2E)", "moe2", q_l47_last, (ex_q36, ex_g4), c_2fam),
        ]
        # Note: for MoER E2E, use Qwen3-30B query mlp.gate (S0+S4 deep Hellinger) as native Step-1 query representation!
        q_moe_s0 = np.sqrt(np.maximum(np.nan_to_num(d["q3_r0"].astype(np.float32))[:, 24:, :], 0.0)).reshape(N, -1)
        q_moe_s4 = np.sqrt(np.maximum(np.nan_to_num(d["q3_r4"].astype(np.float32))[:, 24:, :], 0.0)).reshape(N, -1)
        q_moe = l2_norm_rows(np.concatenate([l2_norm_rows(q_moe_s0), l2_norm_rows(q_moe_s4)], axis=-1))
        arms[-2] = ("MoER 1-Scout (Qwen3-30B mlp.gate, E2E)", "moe1", q_moe, ex_q30, c_q30)
        arms[-1] = ("MoER Multi-Scout (Q36+G4 mlp.gate, E2E)", "moe2", q_moe, (ex_q36, ex_g4), c_2fam)

        out[tag] = {}
        for sp_name, folds in d["splits"].items():
            te_all = np.concatenate([te for _, te in folds])
            Y_ev, C_ev = Y[te_all], C[te_all]
            C_zero_ev = np.zeros_like(C_ev)
            n_ev = len(te_all)
            m_accs = Y_ev.mean(axis=0) * 100.0
            m_costs = C_ev.mean(axis=0)
            bs_idx = int(np.argmax(m_accs))
            ch_idx = int(np.argmin(m_costs))
            bs_acc, c_bs, c_lo = float(m_accs[bs_idx]), float(m_costs[bs_idx]), float(m_costs[ch_idx])

            out[tag][sp_name] = {}
            print(f"\n  --- [{d['name']} {sp_name}] (BS={bs_acc:.2f}%) ---", flush=True)
            for aname, kind, Q_feat, R_obj, c_mat in arms:
                P_s1 = np.zeros((n_ev, M))
                P_s2 = np.zeros((n_ev, M))
                P_pure = np.zeros((n_ev, M))
                C_hat = np.zeros((n_ev, M))
                C_sc_hat = np.zeros((n_ev, M))
                pos = 0
                for tr, te in folds:
                    sl = slice(pos, pos + len(te))
                    c_sc = max(float(np.median(C[tr])), 1e-9)
                    logC_tr = np.log1p(np.maximum(C[tr], 0.0) / c_sc)
                    C_sc_hat[sl] = c_mat[tr].mean(axis=0, keepdims=True)
                    lc_o, lc_t = rbf_kernel_oof_and_test([Q_feat[tr]], [Q_feat[te]], logC_tr, [1.0], n_landmarks=900)
                    C_hat[sl] = jensen_corrected_cost_pred(lc_o, lc_t, C[tr], c_sc)
                    pe_o, pe_t = rbf_kernel_oof_and_test([Q_feat[tr]], [Q_feat[te]], Y[tr], [1.0], n_landmarks=1000)
                    p1_o, p1_t = platt_oof_and_test(pe_o, Y[tr], pe_t)
                    P_s1[sl] = p1_t

                    if kind in ("emb", "dense"):
                        p_pure_t, (plo_o, plo_t, pke_o, pke_t) = eval_signal_verifier_fold(
                            R_obj, ans_tok, Q_feat[tr], Q_feat[te], tr, te, Y[tr], low_dim_scalar=False
                        )
                        P_pure[sl] = p_pure_t
                        P_s2[sl], _ = fuse_log_odds_oof([p1_o, plo_o, pke_o], [p1_t, plo_t, pke_t], Y[tr])
                    elif kind == "dense2":
                        R1, R2 = R_obj
                        _, (lo1_o, lo1_t, ke1_o, ke1_t) = eval_signal_verifier_fold(R1, ans_tok, Q_feat[tr], Q_feat[te], tr, te, Y[tr], low_dim_scalar=False)
                        _, (lo2_o, lo2_t, ke2_o, ke2_t) = eval_signal_verifier_fold(R2, ans_tok, Q_feat[tr], Q_feat[te], tr, te, Y[tr], low_dim_scalar=False)
                        P_pure[sl], _ = fuse_log_odds_oof([lo1_o, ke1_o, lo2_o, ke2_o], [lo1_t, ke1_t, lo2_t, ke2_t], Y[tr])
                        P_s2[sl], _ = fuse_log_odds_oof([p1_o, lo1_o, ke1_o, lo2_o, ke2_o], [p1_t, lo1_t, ke1_t, lo2_t, ke2_t], Y[tr])
                    elif kind == "moe1":
                        pl, pd, pk = eval_moe_verifier_fold(
                            R_obj, Q_feat[tr], Q_feat[te], Q_feat[tr], Q_feat[te], tr, te, Y[tr]
                        )
                        P_pure[sl], _ = fuse_log_odds_oof([pl[0], pd[0], pk[0]], [pl[1], pd[1], pk[1]], Y[tr])
                        P_s2[sl], _ = fuse_log_odds_oof([p1_o, pl[0], pd[0], pk[0]], [p1_t, pl[1], pd[1], pk[1]], Y[tr])
                    elif kind == "moe2":
                        ex1, ex2 = R_obj
                        pl1, pd1, pk1 = eval_moe_verifier_fold(ex1, Q_feat[tr], Q_feat[te], Q_feat[tr], Q_feat[te], tr, te, Y[tr])
                        pl2, pd2, pk2 = eval_moe_verifier_fold(ex2, Q_feat[tr], Q_feat[te], Q_feat[tr], Q_feat[te], tr, te, Y[tr])
                        P_pure[sl], _ = fuse_log_odds_oof([pl1[0], pd1[0], pk1[0], pl2[0], pd2[0], pk2[0]], [pl1[1], pd1[1], pk1[1], pl2[1], pd2[1], pk2[1]], Y[tr])
                        P_s2[sl], _ = fuse_log_odds_oof([p1_o, pl1[0], pd1[0], pk1[0], pl2[0], pd2[0], pk2[0]], [p1_t, pl1[1], pd1[1], pk1[1], pl2[1], pd2[1], pk2[1]], Y[tr])
                    pos += len(te)

                C_sc_ev = c_mat[te_all]
                pts_full, _ = sweep_unified_cascade_points(Y_ev, C_ev, C_sc_ev, P_s1, C_hat, P_s2, C_scout_hat=C_sc_hat)
                ev_full = evaluate_pareto_frontier(pts_full, c_lo, c_bs, bs_acc)
                pts_zero, _ = sweep_unified_cascade_points(Y_ev, C_ev, C_zero_ev, P_s1, C_hat, P_s2, C_scout_hat=C_zero_ev)
                ev_zero = evaluate_pareto_frontier(pts_zero, c_lo, c_bs, bs_acc)
                r = {
                    "pure_ver_auroc": round(ml_auroc(Y_ev, P_pure), 2),
                    "casc_ver_auroc": round(ml_auroc(Y_ev, P_s2), 2),
                    "aiq": round(ev_full["aiq_bs"], 2),
                    "zeroc_aiq": round(ev_zero["aiq_bs"], 2),
                    "sbs": round(ev_full["acc_at_bs_cost"], 2),
                    "sav95": round(ev_full["sav95"], 1) if ev_full["sav95"] is not None else None,
                }
                out[tag][sp_name][aname] = r
                sv_s = f"{r['sav95']:4.1f}" if r["sav95"] is not None else " N/A"
                print(
                    f"    {aname:46s} | PureAU={r['pure_ver_auroc']:5.2f} | AIQ={r['aiq']:5.2f} (ZC={r['zeroc_aiq']:5.2f}) | "
                    f"S@BS={r['sbs']:5.2f} | Sav95={sv_s}",
                    flush=True,
                )

    # Print clean 4-split E2E summary!
    anames = list(out["openspec"]["ID"].keys())
    print("\n  === 4-SPLIT SELF-CONTAINED E2E CASCADE SUMMARY (OpenSpec + RB2k, 2 ID + 2 OOD) ===", flush=True)
    print(f"  {'Self-Contained Cascade':46s} | {'ID-AU':>5s} {'OOD-AU':>6s} {'4SpAU':>5s} | {'AIQ':>5s} {'ZC-AIQ':>6s} {'S@BS':>5s} {'Sav95':>5s}", flush=True)
    print("  " + "-" * 96, flush=True)
    sum4 = {}
    for a in anames:
        id_au = float(np.mean([out[b]["ID"][a]["pure_ver_auroc"] for b in ["openspec", "rb2k_full6"]]))
        ood_au = float(np.mean([out[b]["OOD"][a]["pure_ver_auroc"] for b in ["openspec", "rb2k_full6"]]))
        m_au = 0.5 * (id_au + ood_au)
        aiq = float(np.mean([out[b][s][a]["aiq"] for b in ["openspec", "rb2k_full6"] for s in ["ID", "OOD"]]))
        zc = float(np.mean([out[b][s][a]["zeroc_aiq"] for b in ["openspec", "rb2k_full6"] for s in ["ID", "OOD"]]))
        sbs = float(np.mean([out[b][s][a]["sbs"] for b in ["openspec", "rb2k_full6"] for s in ["ID", "OOD"]]))
        savs = [out[b][s][a]["sav95"] for b in ["openspec", "rb2k_full6"] for s in ["ID", "OOD"] if out[b][s][a]["sav95"] is not None]
        sav = float(np.mean(savs)) if savs else 0.0
        sum4[a] = {
            "id_au": round(id_au, 2), "ood_au": round(ood_au, 2), "mean_au": round(m_au, 2),
            "aiq": round(aiq, 2), "zeroc_aiq": round(zc, 2), "sbs": round(sbs, 2), "sav95": round(sav, 1),
        }
        print(f"  {a:46s} | {id_au:5.2f} {ood_au:6.2f} {m_au:5.2f} | {aiq:5.2f} {zc:6.2f} {sbs:5.2f} {sav:5.1f}", flush=True)
    out["summary_4split"] = sum4
    return out


def main() -> None:
    t0 = time.time()
    res = {}
    res["part_a_obs1_silhouette"] = run_part_a_obs1_silhouette()
    OUT_PATH.write_text(json.dumps(res, indent=2))
    res["part_b_table1"] = run_part_b_table1()
    OUT_PATH.write_text(json.dumps(res, indent=2))
    res["part_e1_step1_all7"] = run_part_e1_step1_all7()
    OUT_PATH.write_text(json.dumps(res, indent=2))
    res["part_e2_e2e_cascade"] = run_part_e2_self_contained_cascade()
    OUT_PATH.write_text(json.dumps(res, indent=2))
    print(f"\nALL DONE in {time.time()-t0:.1f}s -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
