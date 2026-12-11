#!/usr/bin/env python3
"""Generate Appendix Figure 7: Asymmetric Multi-Hop Scaling (T=1->4) & Verifier Comparison
directly from verified `results/expert_mapping/occam_final_paper_results.json`.
"""
from __future__ import annotations

import json
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results/occam_final_paper_results.json"
OUT_PDF = ROOT / "figures_out/fig_app_multihop_occam.pdf"
OUT_PNG = ROOT / "figures_out/png/fig_app_multihop_occam.png"
OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
OUT_PNG.parent.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.7,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_NAVY = "#1E293B"
C_SLATE = "#64748B"
C_TEAL = "#0F766E"
C_TEAL_L = "#5EEAD4"
C_CRIMSON = "#B91C1C"
C_AMBER = "#D97706"
C_BLUE = "#1D4E89"


def clean_spines(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#475569")
    ax.spines["bottom"].set_color("#475569")


def main():
    D = json.loads(RES.read_text())
    cm = D["cascade_macro"]
    vm = D["ver_macro"]
    bs = D["best_single_7split_mean"]

    fig = plt.figure(figsize=(7.05, 2.25))
    gs = gridspec.GridSpec(1, 3, figure=fig, width_ratios=[1.05, 1.05, 1.35],
                           left=0.062, right=0.992, top=0.80, bottom=0.22, wspace=0.32)

    hops = [1, 2, 3, 4]
    def series(mk, t1_key, metric):
        return [
            cm[t1_key]["T1"][metric],
            cm[mk]["ProgConf_T2"][metric],
            cm[mk]["ProgConf_T3"][metric],
            cm[mk]["ProgConf_T4"][metric],
        ]

    lines_cfg = [
        ("Emb4B_Occam_O2",    "Step1_Emb4B_0Train",  "Emb-4B (0-HP O2)",     "#94A3B8", "--", "s", 1.25),
        ("Emb4B_v2_Cascade",  "Emb4B_v2_QueryOnly",  "Emb-4B (Trained v2)",  C_SLATE,   "-.", "^", 1.30),
        ("MoER_SingleMoE_O2", "Step1_MoER_0Train",   "MoER (Single-MoE)",    C_TEAL,    "-",  "o", 1.75),
        ("MoER_MultiMoE_O2",  "Step1_MoER_0Train",   "MoER (Multi-MoE)",     C_CRIMSON, "-",  "D", 1.75),
    ]

    # Panel (a): AIQ vs Max Hops T
    ax1 = fig.add_subplot(gs[0])
    ax1.grid(True, color="#E2E8F0", lw=0.45, ls="--", zorder=0)
    handles = []
    for mk, t1k, lbl, col, ls, mkr, lw in lines_cfg:
        ys = series(mk, t1k, "aiq_bs")
        ln, = ax1.plot(hops, ys, color=col, ls=ls, lw=lw, marker=mkr, ms=4.2, mec="white", mew=0.45, label=lbl, zorder=4)
        handles.append(ln)
    ax1.annotate("+1.79 pp (T1$\\to$T3)", xy=(3, cm["MoER_MultiMoE_O2"]["ProgConf_T3"]["aiq_bs"]),
                 xytext=(1.08, 75.28), fontsize=4.9, fontweight="bold", color=C_CRIMSON,
                 arrowprops=dict(arrowstyle="->", color=C_CRIMSON, lw=0.75, connectionstyle="arc3,rad=-0.12"))
    ax1.annotate("+0.28 pp\n(stalls)", xy=(3, cm["Emb4B_v2_Cascade"]["ProgConf_T3"]["aiq_bs"]),
                 xytext=(2.32, 72.98), fontsize=4.8, fontweight="bold", color=C_SLATE,
                 arrowprops=dict(arrowstyle="->", color=C_SLATE, lw=0.65))
    ax1.set_xticks(hops)
    ax1.set_xticklabels(["T=1\n(Query)", "T=2\n(A$\\to$B)", "T=3\n(A$\\to$B$\\to$C)", "T=4"], fontsize=5.4, fontweight="bold", color=C_NAVY)
    ax1.set_ylim(71.6, 75.55)
    ax1.set_ylabel("7-Split Mean AIQ (%)", fontsize=6.2, fontweight="bold", color=C_NAVY)
    ax1.set_title("(a) Asymmetric Multi-Hop AIQ", fontsize=6.8, fontweight="bold", color="#0F172A", pad=5)
    ax1.tick_params(labelsize=5.7, pad=2)
    clean_spines(ax1)

    # Panel (b): Score@BS vs Max Hops T
    ax2 = fig.add_subplot(gs[1])
    ax2.grid(True, color="#E2E8F0", lw=0.45, ls="--", zorder=0)
    ax2.axhline(bs, color=C_NAVY, lw=0.8, ls=":", alpha=0.65, zorder=2)
    ax2.text(3.95, bs - 0.14, f"Best-Single ({bs:.2f}%)", ha="right", va="top", fontsize=4.7, fontweight="bold", color=C_NAVY, alpha=0.85,
             bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.75))
    for mk, t1k, lbl, col, ls, mkr, lw in lines_cfg:
        ys = series(mk, t1k, "acc_at_bs_cost")
        ax2.plot(hops, ys, color=col, ls=ls, lw=lw, marker=mkr, ms=4.2, mec="white", mew=0.45, zorder=4)
    ax2.set_xticks(hops)
    ax2.set_xticklabels(["T=1\n(Query)", "T=2\n(A$\\to$B)", "T=3\n(A$\\to$B$\\to$C)", "T=4"], fontsize=5.4, fontweight="bold", color=C_NAVY)
    ax2.set_ylim(74.4, 79.1)
    ax2.set_ylabel("7-Split Mean Score@BS (%)", fontsize=6.2, fontweight="bold", color=C_NAVY)
    ax2.set_title("(b) Asymmetric Multi-Hop Score@BS", fontsize=6.8, fontweight="bold", color="#0F172A", pad=5)
    ax2.tick_params(labelsize=5.7, pad=2)
    clean_spines(ax2)

    # Panel (c): Verifier Comparison (All7 VerAUC & OOD3 VerAUC)
    ax3 = fig.add_subplot(gs[2])
    ax3.grid(axis="y", color="#E2E8F0", lw=0.45, ls="--", zorder=0)
    ax3.set_axisbelow(True)
    spec_items = [
        ("Emb-4B\n(0-HP)",   "Emb4B_Occam_O2",           "#94A3B8"),
        ("NW\n(0-Tr)",       "MoER_SingleMoE_O0_NW",     "#5EEAD4"),
        ("NCA\n(1-Mat)",     "MoER_MultiMoE_O1_NCA",     C_AMBER),
        ("Linear\n(0-HP)",   "MoER_MultiMoE_O3_Linear",  C_BLUE),
        ("1-MoE\n(0-HP)",    "MoER_SingleMoE_O2",        C_TEAL),
        ("2-MoE\n(0-HP)",    "MoER_MultiMoE_O2",         C_CRIMSON),
    ]
    x3 = np.arange(len(spec_items))
    w = 0.36
    all7 = [vm[k]["ver_auc"] for _, k, _ in spec_items]
    ood3 = [vm[k]["ood_ver_auc"] for _, k, _ in spec_items]
    cols = [c for _, _, c in spec_items]

    b1 = ax3.bar(x3 - w / 2, all7, w, color=cols, edgecolor=C_NAVY, lw=0.45, zorder=3, label="7-Split VerAUC")
    b2 = ax3.bar(x3 + w / 2, ood3, w, color=cols, alpha=0.42, edgecolor=C_NAVY, lw=0.45, hatch="///", zorder=3, label="OOD VerAUC")
    for i, (a, o) in enumerate(zip(all7, ood3)):
        ax3.text(x3[i] - w / 2, a + 0.6, f"{a:.1f}", ha="center", va="bottom", fontsize=4.6, fontweight="bold", color=C_NAVY)
        ax3.text(x3[i] + w / 2, o + 0.6, f"{o:.1f}", ha="center", va="bottom", fontsize=4.4, fontweight="bold", color="#475569")
    ax3.set_xticks(x3)
    ax3.set_xticklabels([n for n, _, _ in spec_items], fontsize=4.9, fontweight="bold", color=C_NAVY)
    ax3.set_ylim(50, 91.5)
    ax3.set_ylabel("Verification AUROC (%)", fontsize=6.2, fontweight="bold", color=C_NAVY)
    ax3.set_title("(c) Verifier Comparison (Solid: All-7, Hatched: OOD)", fontsize=6.5, fontweight="bold", color="#0F172A", pad=5)
    ax3.tick_params(labelsize=5.7, pad=2)
    clean_spines(ax3)

    fig.legend(
        handles, [c[2] for c in lines_cfg],
        loc="upper center", bbox_to_anchor=(0.35, 0.99), ncol=4, frameon=False,
        fontsize=5.5, handlelength=1.5, columnspacing=0.85, handletextpad=0.30, labelcolor=C_NAVY,
    )

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"Saved {OUT_PDF} and {OUT_PNG}")


if __name__ == "__main__":
    main()
