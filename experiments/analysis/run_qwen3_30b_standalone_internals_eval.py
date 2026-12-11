#!/usr/bin/env python3
"""Standalone Internal-Signal Comparison on `Qwen3-30B-A3B` (30.5B total / 3.3B active / 48L x 128E)
across BOTH `OpenSpec-940` (ID + OOD) and `RouterBench-2000 Full-6` (ID + OOD).

Strictly STANDALONE signals (NO combinations, NO attention) under identical Controlled Step-2 Verifier
(shared `Emb-4B` query index & `Emb-4B` Step-1 prior, exact same folds & cost accounting):
  - `moe_gate_full`:    Qwen3-30B `mlp.gate` (48L x 128E + `H_router`)
  - `last_dense_2048`:  Qwen3-30B final-layer dense body (2048d)
  - `res_dynamics`:     Qwen3-30B 48-layer residual dynamics (48L x 4)
  - `lm_vent_only`:     Qwen3-30B LM-Head Vocab Entropy + Top1 + Margin (9d)
  - `lm_nll_only`:      Qwen3-30B LM-Head NLL / PPL / Min-K% Prob (9d)
  - `lm_head_full`:     Qwen3-30B LM-Head Full (18d)

Saves verified JSON -> `results/expert_mapping/qwen3_30b_standalone_internals_eval.json`.
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/openspec"))
sys.path.insert(0, str(ROOT / "experiments/motivation"))
sys.path.insert(0, str(ROOT / "experiments/expert_mapping"))

from explore_cost_aware_moer import l2_norm_rows, load_benchmark
from probe_moer_v3_breakthrough import jensen_corrected_cost_pred, rbf_kernel_oof_and_test
from run_exp23_internal_signals_eval import (
    eval_signal_verifier_fold,
    eval_style_leakage_vec,
)
from run_moer_capmap_v3_10router_plugin import platt_oof_and_test
from run_model_scaling_eval import (
    compute_moe_verifier_cost_scaled,
    eval_moe_verifier_fold,
    ml_auroc,
)
from run_unified_skill_cascade import (
    evaluate_pareto_frontier,
    sweep_unified_cascade_points,
)
from run_unified_skill_cascade_v2 import (
    fuse_log_odds_oof,
    load_scout_execution_features_v2,
)

INT_DIR = ROOT / "results/expert_mapping/internal_signals_cache"
OUT_PATH = ROOT / "results/expert_mapping/qwen3_30b_standalone_internals_eval.json"


def load_qwen3_internals(tag: str, N: int, M: int) -> dict:
    z = np.load(INT_DIR / f"qwen3_30b_internals_{tag}.npz", allow_pickle=True)
    def rsh(k):
        return np.nan_to_num(z[k].reshape(N, M, *z[k].shape[1:]).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    return {
        "lm_names": [str(x) for x in z["lm_stat_names"]],
        "ans_tok": rsh("answer_tokens").astype(np.float64),
        "lm_stats": rsh("lm_stats"),               # (N, M, 18)
        "res_dyn": rsh("res_dyn"),                 # (N, M, 48, 4)
        "last_dense_body": rsh("last_dense_body"), # (N, M, 2048)
    }


def run_bench(tag: str) -> dict:
    t0 = time.time()
    d = load_benchmark(tag)
    Y, C = d["Y"], d["C"]
    N, M = Y.shape
    Emb4B = l2_norm_rows(np.nan_to_num(d["emb4b"].astype(np.float32))).astype(np.float32)

    ex_moe = load_scout_execution_features_v2(tag, N, M, "qwen3_30b_a3b")
    intl = load_qwen3_internals(tag, N, M)
    ans_tok = intl["ans_tok"]
    lm = intl["lm_stats"]
    X_res_dyn = intl["res_dyn"].reshape(N, M, -1)  # 192d
    X_dense = intl["last_dense_body"]              # 2048d

    style_audit = {
        "lm_nll_only":     eval_style_leakage_vec(lm[:, :, :9], d["splits"]["ID"]),
        "lm_vent_only":    eval_style_leakage_vec(lm[:, :, 9:], d["splits"]["ID"]),
        "lm_head_full":    eval_style_leakage_vec(lm, d["splits"]["ID"]),
        "res_dynamics":    eval_style_leakage_vec(X_res_dyn, d["splits"]["ID"]),
        "last_dense_2048": eval_style_leakage_vec(X_dense, d["splits"]["ID"]),
        "moe_gate_full":   eval_style_leakage_vec(ex_moe["deep_hell"], d["splits"]["ID"]),
    }

    c_mat = compute_moe_verifier_cost_scaled(tag, ex_moe["ans_tok"], "qwen3_30b_a3b")
    signal_specs = [
        ("lm_nll_only",     lm[:, :, :9], True),
        ("lm_vent_only",    lm[:, :, 9:], True),
        ("lm_head_full",    lm,           True),
        ("res_dynamics",    X_res_dyn,    True),
        ("last_dense_2048", X_dense,      False),
    ]
    arm_names = [s[0] for s in signal_specs] + ["moe_gate_full"]

    print(f"\n{'='*110}", flush=True)
    print(f"STANDALONE INTERNAL SIGNALS ON Qwen3-30B-A3B (30.5B/3.3B, 48L x 128E): {d['name']}", flush=True)
    print(f"{'='*110}", flush=True)
    for k, r in style_audit.items():
        print(f"  [Style] {k:16s} | Raw={r['id_acc_raw']:5.2f}% -> Centered={r['id_acc_centered']:5.2f}%", flush=True)

    out = {"name": d["name"], "N": N, "M": M, "style_audit": style_audit, "splits": {}}

    for sp_name, folds in d["splits"].items():
        te_all = np.concatenate([te for _, te in folds])
        Y_ev, C_ev = Y[te_all], C[te_all]
        C_sc_ev = c_mat[te_all]
        C_zero_ev = np.zeros_like(C_ev)
        n_ev = len(te_all)

        m_accs = Y_ev.mean(axis=0) * 100.0
        m_costs = C_ev.mean(axis=0)
        bs_idx = int(np.argmax(m_accs))
        ch_idx = int(np.argmin(m_costs))
        bs_acc, c_bs, c_lo = float(m_accs[bs_idx]), float(m_costs[bs_idx]), float(m_costs[ch_idx])

        P_ref = np.zeros((n_ev, M))
        C_ref = np.zeros((n_ev, M))
        C_sc_hat = np.zeros((n_ev, M))
        pure_P = {a: np.zeros((n_ev, M)) for a in arm_names}
        casc_P = {a: np.zeros((n_ev, M)) for a in arm_names}

        pos = 0
        for tr, te in folds:
            sl = slice(pos, pos + len(te))
            c_sc = max(float(np.median(C[tr])), 1e-9)
            logC_tr = np.log1p(np.maximum(C[tr], 0.0) / c_sc)
            C_sc_hat[sl] = c_mat[tr].mean(axis=0, keepdims=True)

            lc_o, lc_t = rbf_kernel_oof_and_test([Emb4B[tr]], [Emb4B[te]], logC_tr, [1.0], n_landmarks=900)
            C_ref[sl] = jensen_corrected_cost_pred(lc_o, lc_t, C[tr], c_sc)
            pe_o, pe_t = rbf_kernel_oof_and_test([Emb4B[tr]], [Emb4B[te]], Y[tr], [1.0], n_landmarks=1000)
            p_ref_o, p_ref_t = platt_oof_and_test(pe_o, Y[tr], pe_t)
            P_ref[sl] = p_ref_t

            for aname, X_arr, is_low in signal_specs:
                p_pure_t, parts = eval_signal_verifier_fold(
                    X_arr, ans_tok, Emb4B[tr], Emb4B[te], tr, te, Y[tr], low_dim_scalar=is_low
                )
                pure_P[aname][sl] = p_pure_t
                if is_low:
                    p_lo_o, p_lo_t, p_li_o, p_li_t, p_ke_o, p_ke_t = parts
                    casc_P[aname][sl], _ = fuse_log_odds_oof(
                        [p_ref_o, p_lo_o, p_li_o, p_ke_o],
                        [p_ref_t, p_lo_t, p_li_t, p_ke_t],
                        Y[tr],
                    )
                else:
                    p_lo_o, p_lo_t, p_ke_o, p_ke_t = parts
                    casc_P[aname][sl], _ = fuse_log_odds_oof(
                        [p_ref_o, p_lo_o, p_ke_o],
                        [p_ref_t, p_lo_t, p_ke_t],
                        Y[tr],
                    )

            (pl, pd, pk) = eval_moe_verifier_fold(ex_moe, Emb4B[tr], Emb4B[te], Emb4B[tr], Emb4B[te], tr, te, Y[tr])
            pure_P["moe_gate_full"][sl], _ = fuse_log_odds_oof([pl[0], pd[0], pk[0]], [pl[1], pd[1], pk[1]], Y[tr])
            casc_P["moe_gate_full"][sl], _ = fuse_log_odds_oof([p_ref_o, pl[0], pd[0], pk[0]], [p_ref_t, pl[1], pd[1], pk[1]], Y[tr])

            pos += len(te)

        sp_out = {}
        print(f"\n  [{tag} | {sp_name}] BestSingle={bs_acc:.2f}%", flush=True)
        print(f"  {'Signal':18s} | {'PureAUC':>7s} {'CascAUC':>7s} {'AIQ_BS':>7s} {'S@BS':>7s} {'Sav95':>7s} | {'ZeroC AIQ':>9s}", flush=True)
        for a in arm_names:
            pts_f, _ = sweep_unified_cascade_points(Y_ev, C_ev, C_sc_ev, P_ref, C_ref, casc_P[a], C_scout_hat=C_sc_hat)
            pts_z, _ = sweep_unified_cascade_points(Y_ev, C_ev, C_zero_ev, P_ref, C_ref, casc_P[a], C_scout_hat=C_zero_ev)
            r = evaluate_pareto_frontier(pts_f, c_lo, c_bs, bs_acc)
            rz = evaluate_pareto_frontier(pts_z, c_lo, c_bs, bs_acc)
            r["pure_ver_auroc"] = ml_auroc(Y_ev, pure_P[a])
            r["casc_ver_auroc"] = ml_auroc(Y_ev, casc_P[a])
            r["aiq_bs_zerocost"] = rz["aiq_bs"]
            sp_out[a] = r
            s95 = f"{r['sav95']:6.1f}%" if r["sav95"] is not None else "    N/A"
            print(f"  {a:18s} | {r['pure_ver_auroc']:6.2f}% {r['casc_ver_auroc']:6.2f}% {r['aiq_bs']:6.2f}% {r['acc_at_bs_cost']:6.2f}% {s95} | {r['aiq_bs_zerocost']:8.2f}%", flush=True)

        out["splits"][sp_name] = sp_out

    print(f"Finished {tag} in {time.time() - t0:.1f}s", flush=True)
    return out


def main():
    payload = {"model": "Qwen3-30B-A3B-4bit", "benchmarks": {}}
    for tag in ("openspec", "rb2k_full6"):
        if not (INT_DIR / f"qwen3_30b_internals_{tag}.npz").exists():
            print(f"[SKIP] missing qwen3_30b_internals_{tag}.npz")
            continue
        payload["benchmarks"][tag] = run_bench(tag)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved verified Qwen3-30B standalone results -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
