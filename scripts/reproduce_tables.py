#!/usr/bin/env python3
"""Reproduce and audit all main paper tables directly from verified JSON artifacts in `results/`.

Prints exact values matching Figure 3c-d, Tables 1-2, and key Appendix tables of:
  "Routers Route Routers: Your MoE's Internal Router Is Secretly an External LLM Router"
  (arXiv:2612.18311)
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"


def print_table1() -> None:
    d = json.loads((RES / "table1_crossquery_audit.json").read_text())
    order = [("openspec", "OpenSpec-940"), ("rb2k_full6", "RouterBench"), ("xrb", "xRouteBench"), ("sprout_hard", "SPROUT-Hard")]
    print("\n=== Figure 3c-d: Zero-Parameter Nearest-Neighbor Outcome Consistency ===")
    print(f"{'Benchmark':<15} {'Rand':>6} | {'Q-Emb Top5/AUC':>15} | {'Q-MoE Top5/AUC':>15} | {'R-Emb Top5/AUC':>15} | {'R-MoE Top5/Bot5/AUC':>21}")
    print("-" * 102)
    agg = {k: [] for k in ("rand", "qe0", "qe2", "qm0", "qm2", "re0", "re2", "rm0", "rm1", "rm2")}
    for key, label in order:
        row = d[key]
        print(
            f"{label:<15} {row['rand']:6.2f} | "
            f"{row['q_emb'][0]:6.2f} / {row['q_emb'][2]:6.2f} | "
            f"{row['q_moe_s0'][0]:6.2f} / {row['q_moe_s0'][2]:6.2f} | "
            f"{row['r_emb'][0]:6.2f} / {row['r_emb'][2]:6.2f} | "
            f"{row['r_moe'][0]:6.2f} / {row['r_moe'][1]:5.2f} / {row['r_moe'][2]:6.2f}"
        )
        agg["rand"].append(row["rand"])
        agg["qe0"].append(row["q_emb"][0]); agg["qe2"].append(row["q_emb"][2])
        agg["qm0"].append(row["q_moe_s0"][0]); agg["qm2"].append(row["q_moe_s0"][2])
        agg["re0"].append(row["r_emb"][0]); agg["re2"].append(row["r_emb"][2])
        agg["rm0"].append(row["r_moe"][0]); agg["rm1"].append(row["r_moe"][1]); agg["rm2"].append(row["r_moe"][2])
    m = lambda xs: sum(xs) / len(xs)
    print("-" * 102)
    print(
        f"{'4-Bench Mean':<15} {m(agg['rand']):6.2f} | "
        f"{m(agg['qe0']):6.2f} / {m(agg['qe2']):6.2f} | "
        f"{m(agg['qm0']):6.2f} / {m(agg['qm2']):6.2f} | "
        f"{m(agg['re0']):6.2f} / {m(agg['re2']):6.2f} | "
        f"{m(agg['rm0']):6.2f} / {m(agg['rm1']):5.2f} / {m(agg['rm2']):6.2f}"
    )


def print_table2_and_table3() -> None:
    oc = json.loads((RES / "occam_final_paper_results.json").read_text())
    cm = oc["cascade_macro"]
    extra_path = RES / "extra_cascading_baselines_results.json"
    ex = json.loads(extra_path.read_text())["macro"] if extra_path.exists() else {}
    print("\n=== Table 1 (Standalone MoER & Key Baselines, 7-Split Mean, C_ext+ver) ===")
    print(f"{'Method':<38} {'VerAUC':>8} {'AIQ':>8} {'OOD AIQ':>8} {'Score@BS':>9} {'Sav95%':>8} {'>=BS':>6}")
    print("-" * 92)
    rows = [
        ("Query-Only (Emb-4B)", "oc", "Emb4B_v2_QueryOnly", "T1"),
        ("FrugalGPT (Emb-4B, T=3)", "ex", "FrugalGPT_MLP_T3", None),
        ("AutoMix (POMDP, Emb-4B, T=3)", "ex", "AutoMix_POMDP_MLP_T3_Envelope", None),
        ("Cheap-First (MoER Ver., T=3)", "oc", "CheapFirst_Occam_1MoE", "CheapFirst_T3"),
        ("Cascade Routing (Emb-4B, T=2)", "oc", "Emb4B_v2_Cascade", "EU_Ind_T2"),
        ("Cascade Routing (Emb-4B, T=3)", "oc", "Emb4B_v2_Cascade", "ProgConf_T3"),
        ("MoER Step 1 Only (0-Train, T=1)", "oc", "Step1_MoER_0Train", "T1"),
        ("MoER (Single-MoE, 0-HP, T=2)", "oc", "MoER_SingleMoE_O2", "ProgConf_T2"),
        ("MoER (Single-MoE, 0-HP, T=3)", "oc", "MoER_SingleMoE_O2", "ProgConf_T3"),
        ("MoER (Multi-MoE, 0-HP, T=2)", "oc", "MoER_MultiMoE_O2", "ProgConf_T2"),
        ("MoER (Multi-MoE, 0-HP, T=3)", "oc", "MoER_MultiMoE_O2", "ProgConf_T3"),
    ]
    for label, src, key, pol in rows:
        if src == "ex" and key in ex:
            r = ex[key]
        elif src == "oc" and key in cm and pol in cm[key]:
            r = cm[key][pol]
        else:
            continue
        print(
            f"{label:<38} {r['ver_auc']:8.2f} {r['aiq_bs']:8.2f} {r['ood_aiq_bs']:8.2f} "
            f"{r['acc_at_bs_cost']:9.2f} {r['sav95_mean']:8.1f} {r['ge_bs_n']:>3d}/7"
        )

    print("\n=== Table 2 & Appendix Table 8 (Ablations & Verifier Families, Multi-MoE unless noted) ===")
    print(f"{'Variant':<40} {'VerAUC':>8} {'AIQ':>8} {'OOD AIQ':>8} {'Score@BS':>9} {'Sav95%':>8} {'>=BS':>6}")
    print("-" * 94)
    abls = [
        ("Emb-4B (0-HP Kernel, T=3)", "Emb4B_Occam_O2", "ProgConf_T3"),
        ("w/o ending tokens (body only)", "MoER_MultiMoE_O2_BodyOnly", "ProgConf_T3"),
        ("w/o ZCA Whitening", "MoER_MultiMoE_O2_NoZCA", "ProgConf_T3"),
        ("w/o Query Factor (K_r only)", "MoER_MultiMoE_O2_NoQuery", "ProgConf_T3"),
        ("w/o Per-Model Centering", "MoER_MultiMoE_O2_NoModelCenter", "ProgConf_T3"),
        ("Unit Bandwidth (gamma=1, lam=1)", "MoER_MultiMoE_O2_UnitBW", "ProgConf_T3"),
        ("MoER-NW (0-Train, 1 HP, Single-MoE)", "MoER_SingleMoE_O0_NW", "ProgConf_T3"),
        ("MoER-NCA (1 Matrix V, Multi-MoE)", "MoER_MultiMoE_O1_NCA", "ProgConf_T3"),
        ("MoER-Linear (C=1, 0 HP, Multi-MoE)", "MoER_MultiMoE_O3_Linear", "ProgConf_T3"),
    ]
    for label, key, pol in abls:
        if key in cm and pol in cm[key]:
            r = cm[key][pol]
            print(
                f"{label:<40} {r['ver_auc']:8.2f} {r['aiq_bs']:8.2f} {r['ood_aiq_bs']:8.2f} "
                f"{r['acc_at_bs_cost']:9.2f} {r['sav95_mean']:8.1f} {r['ge_bs_n']:>3d}/7"
            )

    print("\n=== Prospective Frozen Policies (Appendix Table 9) & End-to-End C_end (Table 10) ===")
    pm = oc["prospective_macro"]
    for tgt, name in [("50bs", "50%-BS Target"), ("100bs", "100%-BS Target")]:
        m = pm[tgt]["methods"]
        s1 = m["MoER_SingleMoE_O2_T3"]
        mm = m["MoER_MultiMoE_O2_T3"]
        eb = m["QueryOnly_Emb4B_RBF"]
        print(
            f"  {name:<15} | Emb-4B: {eb['score']:.2f}% @ {eb['cost_pct_bs']:.1f}% BS"
            f" | Single-MoE: {s1['score']:.2f}% @ {s1['cost_pct_bs']:.1f}% BS"
            f" | Multi-MoE: {mm['score']:.2f}% @ {mm['cost_pct_bs']:.1f}% BS"
        )
    ce = oc["cend_macro"]
    print(
        f"  End-to-End C_end Sav95% (7-split mean): "
        f"Emb-4B Query-Only = {ce['Emb4B_v2_QueryOnly']['sav95_cend_mean']:.1f}% | "
        f"Single-MoE = {ce['MoER_SingleMoE_O2_T3']['sav95_cend_mean']:.1f}% | "
        f"Multi-MoE = {ce['MoER_MultiMoE_O2_T3']['sav95_cend_mean']:.1f}%"
    )


def print_internals_summary() -> None:
    ins = json.loads((RES / "qwen3_30b_standalone_internals_eval.json").read_text())
    benches = ins.get("benchmarks", {})
    if not benches:
        return
    print("\n=== Standalone Same-Forward Internal Signals on Qwen3-30B-A3B (Appendix Table 15) ===")
    order = [
        ("lm_vent_only", "LM-Head VocabEnt + Margin (9d)"),
        ("lm_nll_only", "LM-Head NLL / PPL / Min-K% (9d)"),
        ("lm_head_full", "LM-Head Full (18d)"),
        ("res_dynamics", "48L Residual Dynamics (192d)"),
        ("last_dense_2048", "Last-Layer Dense State (2048d)"),
        ("moe_gate_full", "mlp.gate (MoER, 128/L)"),
    ]
    for sig, label in order:
        id_aucs, ood_aucs, aiqs = [], [], []
        for b in benches.values():
            sp = b.get("splits", {})
            if sig in sp.get("ID", {}) and sig in sp.get("OOD", {}):
                id_aucs.append(sp["ID"][sig]["pure_ver_auroc"])
                ood_aucs.append(sp["OOD"][sig]["pure_ver_auroc"])
                aiqs.extend([sp["ID"][sig]["aiq_bs"], sp["OOD"][sig]["aiq_bs"]])
        if id_aucs:
            id_m = sum(id_aucs) / len(id_aucs)
            ood_m = sum(ood_aucs) / len(ood_aucs)
            all_m = 0.5 * (id_m + ood_m)
            aiq_m = sum(aiqs) / len(aiqs)
            print(f"  {label:<34} 4-Split VerAUC = {all_m:5.2f}% (ID {id_m:5.2f}% / OOD {ood_m:5.2f}%) | AIQ = {aiq_m:5.2f}%")


def main() -> None:
    print("Historical seven-split summaries. For eight-split replay use scripts/reproduce.py.")
    print_table1()
    print_table2_and_table3()
    print_internals_summary()


if __name__ == "__main__":
    main()
