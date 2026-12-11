#!/usr/bin/env python3
"""Generate publication-grade Section 5 experiment figures directly from verified JSONs on disk
(strictly 4 benchmarks: OpenSpec-940, RouterBench Full-6, xRouteBench, SPROUT-Hard; NO rb2k_comp5):
  - paper/figures/fig_exp1_plugin.pdf        (10 SOTA routers + 70-config gains + Prefix-4)
  - paper/figures/fig_exp2_pareto.pdf        (4-benchmark full-cost Pareto frontiers)
  - paper/figures/fig_exp3_lomo_controls.pdf (Zero-label LOMO + Same-forward controls + H200 latency)
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
OUT_DIR = ROOT / "figures_out"
SCRATCH = OUT_DIR / "png"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SCRATCH.mkdir(parents=True, exist_ok=True)

SPLITS7 = [
    ("openspec", "ID"), ("openspec", "OOD"),
    ("rb2k_full6", "ID"), ("rb2k_full6", "OOD"),
    ("xrb", "ID"), ("xrb", "OOD"),
    ("sprout_hard", "ID"),
]

# Unified editorial palette matching Figures 3 & 4
C_TEAL = "#0F766E"
C_TEAL_L = "#14B8A6"
C_ORANGE = "#D95F02"
C_CRIMSON = "#B91C1C"
C_NAVY = "#1E293B"
C_SLATE = "#64748B"
C_SLATE_L = "#CBD5E1"
C_AMBER = "#D97706"

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.72,
    "font.size": 6.8,
    "figure.dpi": 300,
})


def clean_spines(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def make_fig_exp1_plugin() -> None:
    P3 = json.loads((RES / "moer_capmap_v3_10router_plugin_results.json").read_text())
    GS = json.loads((RES / "grand_slam_results.json").read_text())
    rnames_raw = list(P3["openspec"]["splits"]["ID"]["routers"].keys())
    short_names = {
        "Avengers-Pro (minmax)": "Avengers-Pro (mm)",
        "Avengers-Pro (raw)": "Avengers-Pro (raw)",
        "JiSi-Retrieval (kNN)": "JiSi-Retrieval",
        "RouteLLM (Pairwise)": "RouteLLM",
        "RouterDC (Contrast.)": "RouterDC",
        "IRT-Router (ACL'25)": "IRT-Router",
        "EmbedLLM (ICLR'25)": "EmbedLLM",
        "GraphRouter (ICLR'25)": "GraphRouter",
        "CARROT / HybridLLM": "CARROT / Hybrid",
        "RouterBench MLP": "RouterBench MLP",
    }

    # Per-router 7-split mean AIQ
    rows = []
    for rn in rnames_raw:
        b_v = np.mean([P3[b]["splits"][sp]["routers"][rn]["base"]["aiq_bs"] for b, sp in SPLITS7])
        c_v = np.mean([P3[b]["splits"][sp]["routers"][rn]["ctrl_emb_jenc"]["aiq_bs"] for b, sp in SPLITS7])
        m1_v = np.mean([P3[b]["splits"][sp]["routers"][rn]["plugin_m1_v3_0emb"]["aiq_bs"] for b, sp in SPLITS7])
        m2_v = np.mean([P3[b]["splits"][sp]["routers"][rn]["plugin_m2_v3_1moe"]["aiq_bs"] for b, sp in SPLITS7])
        rows.append((short_names[rn], b_v, c_v, m1_v, m2_v))
    rows.sort(key=lambda r: r[3])  # sort by Mode 1 AIQ ascending so strongest at top

    # Macro 70-config summary
    def macro_70(mk):
        aiqs = [P3[b]["splits"][sp]["routers"][rn][mk]["aiq_bs"] for b, sp in SPLITS7 for rn in rnames_raw]
        ood_a = [P3[b]["splits"][sp]["routers"][rn][mk]["aiq_bs"] for b, sp in SPLITS7 if sp == "OOD" for rn in rnames_raw]
        ml = [P3[b]["splits"][sp]["routers"][rn][mk]["macro_auroc"] for b, sp in SPLITS7 for rn in rnames_raw]
        s95 = [P3[b]["splits"][sp]["routers"][rn][mk]["save_95bs"] for b, sp in SPLITS7 for rn in rnames_raw
               if P3[b]["splits"][sp]["routers"][rn][mk]["save_95bs"] is not None]
        return np.mean(aiqs), np.mean(ood_a), np.mean(ml), np.mean(s95)

    m_base = macro_70("base")
    m_ctrl = macro_70("ctrl_emb_jenc")
    m_m1 = macro_70("plugin_m1_v3_0emb")
    m_m2 = macro_70("plugin_m2_v3_1moe")

    fig = plt.figure(figsize=(7.05, 2.22))
    gs = gridspec.GridSpec(
        1, 3, figure=fig, width_ratios=[1.28, 1.12, 0.96],
        left=0.135, right=0.992, top=0.79, bottom=0.18, wspace=0.30,
    )

    # ---- Panel (a): 10 Unmodified SOTA Routers (Horizontal dumbbell / lollipop) ----
    ax_a = fig.add_subplot(gs[0])
    y = np.arange(len(rows))
    ax_a.grid(axis="x", color="#E2E8F0", lw=0.48, ls="--", zorder=0)
    ax_a.set_axisbelow(True)
    for i, (lbl, bv, cv, m1v, m2v) in enumerate(rows):
        ax_a.plot([bv, m2v], [i, i], color="#94A3B8", lw=1.15, zorder=2)
        ax_a.plot([m1v, m2v], [i, i], color=C_TEAL, lw=1.45, alpha=0.75, zorder=2)
    ax_a.scatter([r[1] for r in rows], y, s=22, color=C_SLATE_L, edgecolor=C_NAVY, lw=0.55, marker="o", zorder=4, label="Base (Emb-4B)")
    ax_a.scatter([r[2] for r in rows], y, s=20, color=C_SLATE, edgecolor=C_NAVY, lw=0.50, marker="s", zorder=4, label="Cost Ctrl")
    ax_a.scatter([r[3] for r in rows], y, s=24, color=C_ORANGE, edgecolor=C_NAVY, lw=0.50, marker="D", zorder=5, label="Mode 1 (0-Emb)")
    ax_a.scatter([r[4] for r in rows], y, s=30, color=C_TEAL, edgecolor=C_NAVY, lw=0.55, marker="o", zorder=6, label="Mode 2 (Adapter)")
    ax_a.set_yticks(y)
    ax_a.set_yticklabels([r[0] for r in rows], fontsize=5.8, fontweight="bold", color=C_NAVY)
    ax_a.set_xlim(67.8, 73.3)
    ax_a.set_xticks([68, 69, 70, 71, 72, 73])
    ax_a.set_xlabel("7-Split Mean AIQ (%)", fontsize=6.4, fontweight="bold", color=C_NAVY, labelpad=2.5)
    ax_a.set_title("(a) Zero-Call Plug-In Across 10 SOTA Routers", fontsize=7.0, fontweight="bold", color="#0F172A", pad=6.5)
    ax_a.tick_params(axis="x", labelsize=5.9, pad=2)
    ax_a.tick_params(axis="y", length=2, pad=2)
    clean_spines(ax_a)

    # ---- Panel (b): 70-Config Macro Metrics ----
    ax_b = fig.add_subplot(gs[1])
    xb = np.arange(4)
    bw = 0.19
    offs = [-1.5 * bw, -0.5 * bw, 0.5 * bw, 1.5 * bw]
    ax_b.grid(axis="y", color="#E2E8F0", lw=0.48, ls="--", zorder=0)
    ax_b.set_axisbelow(True)
    series = [
        ("Base (Emb-4B)", m_base, C_SLATE_L),
        ("Cost Ctrl", m_ctrl, C_SLATE),
        ("Mode 1 (0-Emb)", m_m1, C_ORANGE),
        ("Mode 2 (Adapter)", m_m2, C_TEAL),
    ]
    for (lbl, vals, col), off in zip(series, offs):
        ax_b.bar(xb + off, vals, bw, color=col, edgecolor=C_NAVY, lw=0.48, label=lbl, zorder=3)
    gains = [m_m2[i] - m_base[i] for i in range(4)]
    tops = [max(s[1][i] for s in series) for i in range(4)]
    for i, (g, t) in enumerate(zip(gains, tops)):
        ax_b.text(
            xb[i], t + 1.8, f"+{g:.1f}", ha="center", va="bottom",
            fontsize=5.3, fontweight="bold", color=C_TEAL,
            bbox=dict(boxstyle="round,pad=0.09", fc="#F0FDFA", ec="#99F6E4", lw=0.45), zorder=6,
        )
    ax_b.text(0.02, 0.97, "Badges: Mode 2 gain vs. Base (pp)",
              transform=ax_b.transAxes, ha="left", va="top", fontsize=4.8, style="italic", color=C_TEAL)
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(["All\nAIQ", "OOD\nAIQ", "ML-\nAUROC", "Cost\nSav95%"], fontsize=5.8, fontweight="bold", color=C_NAVY)
    ax_b.set_ylim(25, 88)
    ax_b.set_yticks([30, 45, 60, 75])
    ax_b.set_ylabel("Macro Mean (%)", fontsize=6.4, fontweight="bold", color=C_NAVY, labelpad=2.5)
    ax_b.set_title("(b) 70-Config Zero-Call Summary", fontsize=7.0, fontweight="bold", color="#0F172A", pad=6.5)
    ax_b.tick_params(labelsize=5.9, pad=2)
    clean_spines(ax_b)

    # ---- Panel (c): Prefix-4 Early-Execution Plug-In (60 Configs, 45.6K Queries) ----
    ax_c = fig.add_subplot(gs[2])
    gs60 = GS["global_60_summary"]
    p_labels = ["Emb-4B", "Dense-7B", "MoER\n(1-MoE)", "MoER\n(Dual)"]
    p_vals = [
        gs60["pfx_emb4_mean_delta_pp"],
        gs60["pfx_dense_qwen25_mean_delta_pp"],
        gs60["pfx_moe_mean_delta_pp"],
        gs60["pfx_joint_mean_delta_pp"],
    ]
    p_cols = [C_SLATE_L, C_SLATE, C_TEAL, "#0D9488"]
    xc = np.arange(4)
    ax_c.grid(axis="y", color="#E2E8F0", lw=0.48, ls="--", zorder=0)
    ax_c.set_axisbelow(True)
    ax_c.bar(xc, p_vals, 0.56, color=p_cols, edgecolor=C_NAVY, lw=0.52, zorder=3)
    for i, v in enumerate(p_vals):
        col = C_TEAL if i >= 2 else C_NAVY
        ax_c.text(xc[i], v + 0.09, f"+{v:.2f}", ha="center", va="bottom", fontsize=5.5, fontweight="bold", color=col)
    ax_c.annotate(
        "5.3\u00d7 Emb-4B\n(58/60 wins)", xy=(2, p_vals[2] + 0.30), xytext=(0.85, 2.75),
        fontsize=5.2, fontweight="bold", color=C_TEAL, ha="center",
        bbox=dict(boxstyle="round,pad=0.14", fc="#F0FDFA", ec="#99F6E4", lw=0.45),
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.75, connectionstyle="arc3,rad=-0.12"),
    )
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(p_labels, fontsize=5.4, fontweight="bold", color=C_NAVY)
    ax_c.set_xlabel("4-Token Prefix Verifier", fontsize=6.0, fontweight="bold", color=C_NAVY, labelpad=2.5)
    ax_c.set_ylim(0, 3.35)
    ax_c.set_yticks([0, 1, 2, 3])
    ax_c.set_ylabel("Mean Grade Gain (pp)", fontsize=6.4, fontweight="bold", color=C_NAVY, labelpad=2.5)
    ax_c.set_title("(c) Prefix-4 Plug-In (60 Configs)", fontsize=7.0, fontweight="bold", color="#0F172A", pad=6.5)
    ax_c.tick_params(labelsize=5.9, pad=2)
    clean_spines(ax_c)

    # Unified top legend over (a) and (b)
    hb, lb = ax_b.get_legend_handles_labels()
    fig.legend(
        hb, lb, loc="upper center", bbox_to_anchor=(0.45, 0.995), ncol=4, frameon=False,
        fontsize=6.1, handlelength=1.15, columnspacing=1.05, handletextpad=0.35, labelcolor=C_NAVY,
    )

    out_pdf = OUT_DIR / "fig_exp1_plugin.pdf"
    out_png = SCRATCH / "fig_exp1_plugin.png"
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"Saved {out_pdf}")


def make_fig_exp2_pareto() -> None:
    OC = json.loads((RES / "occam_final_paper_results.json").read_text())
    AV = json.loads((RES / "avengers_pro_pareto_curves.json").read_text())

    panels = [
        ("openspec", "OOD", "(a) OpenSpec-940 (OOD)", (61.5, 76.2)),
        ("rb2k_full6", "ID", "(b) RouterBench (ID)", (58.0, 77.2)),
        ("xrb", "OOD", "(c) xRouteBench (OOD)", (61.0, 80.5)),
        ("sprout_hard", "ID", "(d) SPROUT-Hard (ID)", (69.0, 86.5)),
    ]
    C_PURPLE = "#6D5CAE"
    # (method_key, policy_key, label, color, ls, lw, zorder)
    curves_spec = [
        ("Avengers_Pro",         None,          "Avengers-Pro",           C_PURPLE,  (0, (3.2, 1.4)), 1.20, 4),
        ("Emb4B_v2_QueryOnly",   "T1",          "Query-Only (Emb-4B)",    C_SLATE,   "--",            1.10, 3),
        ("CheapFirst_Occam_1MoE","CheapFirst_T3","Cheap-First Cascade",    C_ORANGE,  ":",             1.15, 2),
        ("Emb4B_v2_Cascade",     "ProgConf_T3", "Emb-4B Verifier (T=3)",  "#475569", "-.",            1.10, 3),
        ("MoER_SingleMoE_O2",    "ProgConf_T3", "MoER (Single-MoE)",      C_TEAL,    "-",             1.65, 5),
        ("MoER_MultiMoE_O2",     "ProgConf_T3", "MoER (Multi-MoE)",       C_CRIMSON, "-",             1.50, 6),
    ]

    fig = plt.figure(figsize=(7.05, 1.95))
    gs = gridspec.GridSpec(
        1, 4, figure=fig,
        left=0.058, right=0.992, top=0.755, bottom=0.205, wspace=0.25,
    )

    legend_handles = []
    for idx, (b, sp, title, ylim) in enumerate(panels):
        ax = fig.add_subplot(gs[idx])
        sk = f"{b}_{sp}"
        ps = OC["per_split"][sk]
        bs_acc = ps["split_meta"]["best_single_acc"]
        bs_lbl = f"{bs_acc + 1e-9:.1f}%"
        ax.grid(True, color="#E2E8F0", lw=0.45, ls="--", zorder=0)
        ax.set_axisbelow(True)
        ax.axhline(bs_acc, color=C_NAVY, lw=0.75, ls=(0, (2, 2)), alpha=0.55, zorder=1)
        if idx in (0, 1, 2):
            ax.text(3.0, bs_acc + (ylim[1] - ylim[0]) * 0.020, f"Best Single ({bs_lbl})",
                    ha="left", va="bottom", fontsize=4.7, fontweight="bold", color=C_NAVY, alpha=0.78,
                    bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.75), zorder=7)
        else:
            ax.text(98.5, bs_acc + (ylim[1] - ylim[0]) * 0.020, f"Best Single ({bs_lbl})",
                    ha="right", va="bottom", fontsize=4.7, fontweight="bold", color=C_NAVY, alpha=0.78, zorder=7)

        for mk, pk, lbl, col, ls, lw, zo in curves_spec:
            if mk == "Avengers_Pro":
                pts = AV[b][sp]["curve"]
                xs = np.array([p["cost_pct_bs"] for p in pts])
                ys = np.array([p["acc"] for p in pts])
            else:
                pts = ps["cascade"][mk][pk]["curve"]
                xs = np.array([p[0] for p in pts])
                ys = np.array([p[1] for p in pts])
            keep = xs <= 105.0
            if not np.any(keep):
                keep = np.ones_like(xs, dtype=bool)
            xk, yk = xs[keep].tolist(), ys[keep].tolist()
            if xs[-1] > 100.0 and xk[-1] < 100.0:
                y100 = float(np.interp(100.0, xs, ys))
                xk.append(100.0)
                yk.append(y100)
            ln, = ax.plot(xk, yk, color=col, ls=ls, lw=lw, zorder=zo, label=lbl)
            if mk in ("MoER_SingleMoE_O2", "MoER_MultiMoE_O2"):
                ax.scatter([xk[-1]], [yk[-1]], s=11, color=col, edgecolor="white", lw=0.35, zorder=zo + 1)
            if idx == 0:
                legend_handles.append(ln)

        # Compact Sav95 callout badge (Single-MoE T=3 vs Query-Only Emb-4B)
        s95_m = ps["cascade"]["MoER_SingleMoE_O2"]["ProgConf_T3"]["sav95"]
        s95_e = ps["cascade"]["Emb4B_v2_QueryOnly"]["T1"]["sav95"]
        if s95_m is not None and s95_e is not None:
            ax.text(
                0.97, 0.06, f"Sav95%: {s95_m:.0f}%\n(Emb: {s95_e:.0f}%)",
                transform=ax.transAxes, ha="right", va="bottom",
                fontsize=4.9, fontweight="bold", color=C_TEAL,
                bbox=dict(boxstyle="round,pad=0.16", fc="#F0FDFA", ec="#99F6E4", lw=0.45), zorder=7,
            )

        ax.set_xlim(0, 105)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_ylim(*ylim)
        ax.set_xlabel("Cost $C_{\\mathrm{ext+ver}}$ (% Best Single)", fontsize=5.8, fontweight="bold", color=C_NAVY, labelpad=2.2)
        if idx == 0:
            ax.set_ylabel("Mean Selected Score (%)", fontsize=6.0, fontweight="bold", color=C_NAVY, labelpad=2.5)
        ax.set_title(title, fontsize=6.7, fontweight="bold", color="#0F172A", pad=5.5)
        ax.tick_params(labelsize=5.6, pad=2)
        clean_spines(ax)

    fig.legend(
        legend_handles, [c[2] for c in curves_spec],
        loc="upper center", bbox_to_anchor=(0.52, 0.995), ncol=6, frameon=False,
        fontsize=5.45, handlelength=1.40, columnspacing=0.68, handletextpad=0.26, labelcolor=C_NAVY,
    )

    out_pdf = OUT_DIR / "fig_exp2_pareto.pdf"
    out_png = SCRATCH / "fig_exp2_pareto.png"
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"Saved {out_pdf}")


def make_fig_exp3_lomo_controls() -> None:
    L2 = json.loads((RES / "moer_lomo_v2_results.json").read_text())
    IN = json.loads((RES / "qwen3_30b_standalone_internals_eval.json").read_text())
    LT = json.loads((RES / "sprint11a_latency.json").read_text())

    fig = plt.figure(figsize=(7.05, 2.08))
    gs = gridspec.GridSpec(
        1, 3, figure=fig, width_ratios=[1.18, 1.12, 0.92],
        left=0.055, right=0.992, top=0.77, bottom=0.22, wspace=0.39,
    )

    # ---- Panel (a): Zero-Label New-Model Onboarding (LOMO, 4 splits) ----
    ax_a = fig.add_subplot(gs[0])
    l_splits = [
        ("openspec", "ID", "OpenSpec\nID"),
        ("openspec", "OOD", "OpenSpec\nOOD"),
        ("rb2k_full6", "ID", "RouterB.\nID (GPT-4)"),
        ("rb2k_full6", "OOD", "RouterB.\nOOD (GPT-4)"),
    ]
    xa = np.arange(4)
    bw = 0.162
    offs = [-2.0 * bw, -1.0 * bw, 0.0, 1.0 * bw, 2.0 * bw]
    v_none  = [L2[b]["splits"][sp]["no_new_strongest"] for b, sp, _ in l_splits]
    v_emb   = [L2[b]["splits"][sp]["methods"]["Emb4B_PeerBlend (Fair)"]["strongest_acc"] for b, sp, _ in l_splits]
    v_den   = [L2[b]["splits"][sp]["methods"]["FullDense_2Fam_PeerBlend"]["strongest_acc"] for b, sp, _ in l_splits]
    v_moeb  = [L2[b]["splits"][sp]["methods"]["MoE_2Fam_v2_PeerBlend"]["strongest_acc"] for b, sp, _ in l_splits]
    v_moer  = [L2[b]["splits"][sp]["methods"]["MoE_2Fam_v2_Peer"]["strongest_acc"] for b, sp, _ in l_splits]
    v_orac  = [L2[b]["splits"][sp]["oracle"] for b, sp, _ in l_splits]

    ax_a.grid(axis="y", color="#E2E8F0", lw=0.45, ls="--", zorder=0)
    ax_a.set_axisbelow(True)
    l_series = [
        ("No New", v_none, C_SLATE_L),
        ("Emb-4B (Blend)", v_emb, C_SLATE),
        ("Full-Dense (Blend)", v_den, C_ORANGE),
        ("MoER (Blend)", v_moeb, "#5EEAD4"),
        ("MoER (Peer-Only)", v_moer, C_TEAL),
    ]
    for (lbl, vals, col), off in zip(l_series, offs):
        ax_a.bar(xa + off, vals, bw, color=col, edgecolor=C_NAVY, lw=0.45, label=lbl, zorder=3)
    for i, ov in enumerate(v_orac):
        ax_a.plot([xa[i] - 0.42, xa[i] + 0.42], [ov, ov], color=C_NAVY, lw=1.0, ls="--", zorder=6)
        gain = v_moeb[i] - v_emb[i]
        ax_a.text(
            xa[i], max(ov, v_moer[i]) + 0.9, f"+{gain:.1f}", ha="center", va="bottom",
            fontsize=5.0, fontweight="bold", color=C_TEAL,
            bbox=dict(boxstyle="round,pad=0.08", fc="#F0FDFA", ec="#99F6E4", lw=0.42), zorder=7,
        )
    ax_a.text(0.02, 0.97, "Badges: MoER (Blend) vs. Emb-4B (Blend)",
              transform=ax_a.transAxes, ha="left", va="top", fontsize=4.6, style="italic", color=C_TEAL)
    ax_a.set_xticks(xa)
    ax_a.set_xticklabels([t for _, _, t in l_splits], fontsize=5.4, fontweight="bold", color=C_NAVY)
    ax_a.set_ylim(55, 82.0)
    ax_a.set_yticks([55, 65, 75])
    ax_a.set_ylabel("Mean Selected Grade (0–100)", fontsize=6.0, fontweight="bold", color=C_NAVY, labelpad=2.5)
    ax_a.set_title("(a) Zero-Label Onboarding (LOMO)", fontsize=6.8, fontweight="bold", color="#0F172A", pad=6.0)
    ax_a.tick_params(labelsize=5.7, pad=2)
    clean_spines(ax_a)

    # ---- Panel (b): Standalone Same-Forward Internal Signals on Qwen3-30B-A3B (4-Split & OOD VerAUC) ----
    ax_b = fig.add_subplot(gs[1])
    def avg_ver(sig_key, splits=("ID", "OOD")):
        vals = [IN["benchmarks"][b]["splits"][sp][sig_key]["pure_ver_auroc"]
                for b in ("openspec", "rb2k_full6") for sp in splits]
        return float(np.mean(vals))

    sig_items = [
        ("LM-Head\nVocabEnt", "lm_vent_only",    C_SLATE_L),
        ("LM-Head\nFull",     "lm_head_full",    C_SLATE),
        ("48L Res.\nDyn.",    "res_dynamics",    C_AMBER),
        ("16\u00d7 Dense\n(2048d)", "last_dense_2048", C_ORANGE),
        ("MoER\nmlp.gate",    "moe_gate_full",   C_TEAL),
    ]
    xb = np.arange(len(sig_items))
    w_b = 0.36
    all4 = [avg_ver(k, ("ID", "OOD")) for _, k, _ in sig_items]
    ood2 = [avg_ver(k, ("OOD",)) for _, k, _ in sig_items]
    cols_b = [c for _, _, c in sig_items]

    ax_b.grid(axis="y", color="#E2E8F0", lw=0.45, ls="--", zorder=0)
    ax_b.set_axisbelow(True)
    ax_b.bar(xb - w_b / 2, all4, w_b, color=cols_b, edgecolor=C_NAVY, lw=0.45, zorder=3)
    ax_b.bar(xb + w_b / 2, ood2, w_b, color=cols_b, alpha=0.42, edgecolor=C_NAVY, lw=0.45, hatch="///", zorder=3)
    for i, (a, o) in enumerate(zip(all4, ood2)):
        col_t = C_TEAL if i == 4 else C_NAVY
        ax_b.text(xb[i] - w_b / 2, a + 0.55, f"{a:.1f}", ha="center", va="bottom", fontsize=4.6, fontweight="bold", color=col_t)
        ax_b.text(xb[i] + w_b / 2, o + 0.55, f"{o:.1f}", ha="center", va="bottom", fontsize=4.4, fontweight="bold", color="#475569")
    ax_b.text(0.02, 0.97, "Solid: 4-Split Mean  |  Hatched: OOD",
              transform=ax_b.transAxes, ha="left", va="top", fontsize=4.5, style="italic", color="#475569")
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([n for n, _, _ in sig_items], fontsize=4.9, fontweight="bold", color=C_NAVY)
    ax_b.set_ylim(52, 87.5)
    ax_b.set_yticks([55, 65, 75, 85])
    ax_b.set_ylabel("Verification AUROC (%)", fontsize=6.1, fontweight="bold", color=C_NAVY, labelpad=2.5)
    ax_b.set_title("(b) Same-Forward Signals (Qwen3-30B)", fontsize=6.8, fontweight="bold", color="#0F172A", pad=6.0)
    ax_b.tick_params(labelsize=5.7, pad=2)
    clean_spines(ax_b)

    # ---- Panel (c): Live H200 Single-Answer Prefill vs. Decoded Judge Latency ----
    ax_c = fig.add_subplot(gs[2])
    def get_ms(model, mode, batch=1):
        for r in LT["models"][model]["rows"]:
            if r["mode"] == mode and r["batch"] == batch:
                return r["mean_ms"]
        raise KeyError((model, mode, batch))

    # Judge JSON logs both orders combined; divide by 2 for apples-to-apples 1-pass per-order latency
    lat_rows = [
        ("Gen. Judge\n(Qwen3.6, B=1)", get_ms("qwen36_35b_a3b", "judge", 1) / 2.0, C_CRIMSON),
        ("Gen. Judge\n(Gemma-4, B=1)", get_ms("gemma4_26b_a4b", "judge", 1) / 2.0, "#DC2626"),
        ("MoER Prefill\n(Qwen3.6, B=1)", get_ms("qwen36_35b_a3b", "solo", 1), C_TEAL),
        ("MoER Prefill\n(Gemma-4, B=1)", get_ms("gemma4_26b_a4b", "solo", 1), "#14B8A6"),
        ("MoER Prefill\n(Gemma-4, B=16)", get_ms("gemma4_26b_a4b", "solo", 16), "#5EEAD4"),
        ("MoER Prefill\n(Qwen3.6, B=16)", get_ms("qwen36_35b_a3b", "solo", 16), "#99F6E4"),
    ]
    yc = np.arange(len(lat_rows))
    ax_c.grid(axis="x", color="#E2E8F0", lw=0.45, ls="--", zorder=0)
    ax_c.set_axisbelow(True)
    ax_c.barh(yc, [r[1] for r in lat_rows], height=0.60, color=[r[2] for r in lat_rows], edgecolor=C_NAVY, lw=0.48, zorder=3)
    ax_c.set_xscale("log")
    ax_c.set_xlim(10, 26000)
    ax_c.set_xticks([20, 100, 1000, 5000])
    ax_c.set_xticklabels(["20ms", "0.1s", "1s", "5s"], fontsize=5.5)
    for i, (_, ms, col) in enumerate(lat_rows):
        txt = f"{ms/1000:.1f}s" if ms >= 1000 else f"{ms:.0f}ms"
        ax_c.text(ms * 1.18, i, txt, va="center", ha="left", fontsize=5.1, fontweight="bold", color=C_NAVY)
    ax_c.text(
        0.96, 0.34, "53\u00d7\u201370\u00d7 faster\n(per pass, B=1)",
        transform=ax_c.transAxes, ha="right", va="center",
        fontsize=4.9, fontweight="bold", color=C_TEAL,
        bbox=dict(boxstyle="round,pad=0.14", fc="#F0FDFA", ec="#99F6E4", lw=0.45), zorder=7,
    )
    ax_c.set_yticks(yc)
    ax_c.set_yticklabels([r[0] for r in lat_rows], fontsize=4.8, fontweight="bold", color=C_NAVY)
    ax_c.invert_yaxis()
    ax_c.set_xlabel("H200 Latency / Pass (log)", fontsize=6.0, fontweight="bold", color=C_NAVY, labelpad=2.5)
    ax_c.set_title("(c) Live Verification Latency", fontsize=6.8, fontweight="bold", color="#0F172A", pad=6.0)
    ax_c.tick_params(axis="y", length=2, pad=2)
    clean_spines(ax_c)

    # Top legend for Panel (a)
    ha, la = ax_a.get_legend_handles_labels()
    ha.append(Line2D([0], [0], color=C_NAVY, lw=1.0, ls="--"))
    la.append("Supervised Router")
    fig.legend(
        ha, la, loc="upper center", bbox_to_anchor=(0.38, 0.995), ncol=6, frameon=False,
        fontsize=5.1, handlelength=0.95, columnspacing=0.52, handletextpad=0.22, labelcolor=C_NAVY,
    )

    out_pdf = OUT_DIR / "fig_exp3_lomo_controls.pdf"
    out_png = SCRATCH / "fig_exp3_lomo_controls.png"
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"Saved {out_pdf}")


if __name__ == "__main__":
    make_fig_exp1_plugin()
    make_fig_exp2_pareto()
    make_fig_exp3_lomo_controls()
