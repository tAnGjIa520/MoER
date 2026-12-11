#!/usr/bin/env python3
"""Generate publication-grade Backbone Model Scaling Law figure:
  `paper/figures/fig_exp_scaling.pdf`
Directly from verified `results/expert_mapping/model_scaling_results.json`.

3-Panel Shared-X-Axis Layout (Active Parameters per Token, log scale, 0.6B -> 8.0B):
  (a) Step 1 Query-Side Scaling (Matched RBF Head, 2-Benchmark OOD ML-AUROC)
  (b) Step 2 Controlled Verifier Scaling (Shared Emb-4B Prior, 4-Split Pure Verifier AUROC)
  (c) End-to-End Full-Cost Cascade Scaling (4-Split Mean Full-Cost AIQ, charging C_plot)
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "results/model_scaling_results.json"
OUT_PDF = ROOT / "figures_out/fig_exp_scaling.pdf"
SCRATCH_PNG = ROOT / "figures_out/png/fig_exp_scaling.png"
OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
SCRATCH_PNG.parent.mkdir(parents=True, exist_ok=True)

# Unified editorial palette matching Figures 3–6 of paper/main.tex
C_TEAL = "#0F766E"       # Fine-grained 128E/256E MoEs & primary MoER curve
C_TEAL_M = "#2A9D8F"     # Coarse 64E MoEs
C_CRIMSON = "#B91C1C"    # Dense Qwen3-Embedding (64-tok / query)
C_AMBER = "#D97706"      # Dense Qwen3-Embedding (512-tok full answer)
C_PURPLE = "#6D5CAE"     # Dense LLM control (Qwen2.5-7B-Dense)
C_SLATE = "#64748B"
C_NAVY = "#1E293B"
C_GRID = "#E2E8F0"

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.72,
    "font.size": 6.8,
    "figure.dpi": 300,
})

SPLITS4 = [("openspec", "ID"), ("openspec", "OOD"), ("rb2k_full6", "ID"), ("rb2k_full6", "OOD")]
SPLITS_OOD = [("openspec", "OOD"), ("rb2k_full6", "OOD")]


def clean_ax(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.grid(True, linestyle="--", linewidth=0.45, color=C_GRID, alpha=0.85, zorder=0)
    ax.set_xscale("log")
    ax.set_xlim(0.46, 12.2)
    ax.set_xticks([0.6, 1.3, 3.0, 4.0, 8.0])
    ax.set_xticklabels(["0.6B", "1.3B", "3B", "4B", "8B"], fontsize=6.3)
    ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax.tick_params(axis="y", labelsize=6.3)


def main():
    D = json.loads(DATA_PATH.read_text())
    B = D["benchmarks"]

    def avg_qa(key: str, field: str, splits=SPLITS_OOD) -> float:
        return float(np.mean([B[b]["splits"][sp]["track_a_query"][key][field] for b, sp in splits]))

    def avg_b1(key: str, field: str, splits=SPLITS4) -> float:
        return float(np.mean([B[b]["splits"][sp]["track_b1_controlled"][key][field] for b, sp in splits]))

    def avg_b2(key: str, field: str, splits=SPLITS4) -> float:
        return float(np.mean([B[b]["splits"][sp]["track_b2_native_e2e"][key][field] for b, sp in splits]))

    fig, axes = plt.subplots(1, 3, figsize=(7.10, 2.58), gridspec_kw={"wspace": 0.25})
    fig.subplots_adjust(left=0.068, right=0.988, top=0.77, bottom=0.18)

    emb_x = [0.6, 4.0, 8.0]
    e512_x = [0.6, 8.0]

    # =========================================================================
    # PANEL (a): Step 1 Query-Side 0-Call Scaling (Matched RBF Head, OOD ML-AUROC)
    # =========================================================================
    ax = axes[0]
    clean_ax(ax)

    emb_ood_auc = [avg_qa(k, "ml_auroc", SPLITS_OOD) for k in ("qwen3_emb_0.6b__rbf", "qwen3_emb_4b_fp16__rbf", "qwen3_emb_8b__rbf")]
    ax.plot(emb_x, emb_ood_auc, color=C_CRIMSON, lw=1.6, ls="--", marker="s", ms=4.4,
            mec="white", mew=0.6, zorder=4)

    # Dense LLM control (Qwen2.5-7B-Dense k0 & k4)
    d7_k0 = avg_qa("qwen25_7b_dense_k0__rbf", "ml_auroc", SPLITS_OOD)
    d7_k4 = avg_qa("qwen25_7b_dense_k4__rbf", "ml_auroc", SPLITS_OOD)
    ax.scatter([7.6], [d7_k0], color=C_PURPLE, marker="^", s=28, edgecolor="white", lw=0.6, zorder=5)
    ax.scatter([7.6], [d7_k4], color=C_PURPLE, marker="^", s=34, edgecolor=C_NAVY, lw=0.45, zorder=5)

    # Frozen MoE Scouts k=0 (matched RBF) + MoER Step 1
    y_ol = avg_qa("olmoe_1b_7b_k0__rbf", "ml_auroc", SPLITS_OOD)
    y_mn = avg_qa("moonlight_16b_a3b_k0__rbf", "ml_auroc", SPLITS_OOD)
    y_q3k0 = avg_qa("qwen3_30b_a3b_k0__rbf", "ml_auroc", SPLITS_OOD)
    y_q3s1 = avg_qa("qwen3_30b_a3b_canon_s1", "ml_auroc", SPLITS_OOD)

    ax.scatter([1.3, 2.8], [y_ol, y_mn], color=C_TEAL_M, marker="o", s=34, edgecolor="white", lw=0.7, zorder=6)
    ax.scatter([3.3], [y_q3k0], color=C_TEAL, marker="D", s=36, edgecolor="white", lw=0.7, zorder=6)
    ax.scatter([3.3], [y_q3s1], color=C_TEAL, marker="*", s=78, edgecolor="white", lw=0.5, zorder=7)
    ax.plot([3.3, 3.3], [y_q3k0, y_q3s1], color=C_TEAL, lw=0.9, ls=":", zorder=4)

    # Clean, non-overlapping annotations strictly inside axes
    ax.annotate("Emb-0.6B", (0.6, emb_ood_auc[0]), xytext=(3, -10), textcoords="offset points",
                fontsize=5.5, color=C_CRIMSON)
    ax.annotate("Emb-4B", (4.0, emb_ood_auc[1]), xytext=(-2, -11), textcoords="offset points",
                fontsize=5.5, color=C_CRIMSON, ha="center")
    ax.annotate("Emb-8B\n(47.7%)", (8.0, emb_ood_auc[2]), xytext=(-2, -16), textcoords="offset points",
                fontsize=5.5, color=C_CRIMSON, fontweight="bold", ha="center")

    ax.annotate("Qwen2.5-7B\nDense (k=0/4)", (7.6, d7_k4), xytext=(-2, 6), textcoords="offset points",
                fontsize=5.2, color=C_PURPLE, ha="center")

    ax.annotate("OLMoE-7B\n(1.3B, 64E)", (1.3, y_ol), xytext=(0, 7), textcoords="offset points",
                fontsize=5.4, color=C_TEAL_M, ha="center", fontweight="bold")
    ax.annotate("Moonlight\n(2.8B)", (2.8, y_mn), xytext=(-7, -14), textcoords="offset points",
                fontsize=5.3, color=C_TEAL_M, ha="right")
    ax.annotate("Qwen3-30B (k=0)", (3.3, y_q3k0), xytext=(6, -2), textcoords="offset points",
                fontsize=5.3, color=C_TEAL, ha="left")
    ax.annotate("MoER Step 1\n(58.7%)", (3.3, y_q3s1), xytext=(6, 0), textcoords="offset points",
                fontsize=5.6, color=C_TEAL, fontweight="bold", ha="left")

    ax.axhline(50.0, color=C_SLATE, lw=0.6, ls=":", alpha=0.75, zorder=1)
    ax.text(0.49, 50.35, "chance (50%)", fontsize=5.1, color=C_SLATE, style="italic")

    ax.set_ylim(44.6, 62.0)
    ax.set_ylabel("OOD Multi-Label AUROC (%)", fontsize=6.7, fontweight="bold", color=C_NAVY)
    ax.set_xlabel("Active Params / Token (log)", fontsize=6.5, color=C_NAVY)
    ax.set_title("(a) Step 1 Query-Side (0-Call, OOD)", fontsize=7.0, fontweight="bold", color=C_NAVY, pad=5)

    # =========================================================================
    # PANEL (b): Step 2 Controlled Verifier Scaling (4-Split Pure Verifier AUROC)
    # =========================================================================
    ax = axes[1]
    clean_ax(ax)

    e64_y = [avg_b1(k, "pure_ver_auroc") for k in ("qwen3_emb_0.6b_r64", "qwen3_emb_4b_fp16_r64", "qwen3_emb_8b_r64")]
    e512_y = [avg_b1(k, "pure_ver_auroc") for k in ("qwen3_emb_0.6b_r512", "qwen3_emb_8b_r512")]

    ax.plot(emb_x, e64_y, color=C_CRIMSON, lw=1.6, ls="--", marker="s", ms=4.2,
            mec="white", mew=0.6, zorder=4)
    ax.plot(e512_x, e512_y, color=C_AMBER, lw=1.45, ls="-.", marker="s", ms=3.9,
            mec="white", mew=0.6, zorder=4)

    # Shaded 128E–256E fine-grained MoE band
    ax.axhspan(79.0, 82.5, color=C_TEAL, alpha=0.07, zorder=0)

    # 64-Expert MoEs
    y_ol_b = avg_b1("olmoe_1b_7b", "pure_ver_auroc")
    y_mn_b = avg_b1("moonlight_16b_a3b", "pure_ver_auroc")
    y_er_b = avg_b1("ernie45_21b_a3b", "pure_ver_auroc")
    y_gl_b = avg_b1("glm47_flash", "pure_ver_auroc")

    ax.scatter([1.3, 2.8, 3.0, 3.0], [y_ol_b, y_mn_b, y_er_b, y_gl_b],
               color=C_TEAL_M, marker="o", s=34, edgecolor="white", lw=0.7, zorder=6)

    # 128E/256E Fine-Grained MoEs
    y_q36_b = avg_b1("qwen36_35b_a3b", "pure_ver_auroc")
    y_q3_b  = avg_b1("qwen3_30b_a3b", "pure_ver_auroc")
    y_g4_b  = avg_b1("gemma4_26b_a4b", "pure_ver_auroc")

    ax.scatter([3.0, 3.3, 4.0], [y_q36_b, y_q3_b, y_g4_b],
               color=C_TEAL, marker="D", s=38, edgecolor="white", lw=0.7, zorder=7)

    # Zero-overlap annotations for Panel (b)
    ax.annotate("OLMoE-7B\n(1.3B, 64E)", (1.3, y_ol_b), xytext=(-6, 8), textcoords="offset points",
                fontsize=5.3, color=C_TEAL_M, ha="center", fontweight="bold")
    ax.annotate("Moonlight / ERNIE", (2.82, 0.5 * (y_mn_b + y_er_b)), xytext=(1.35, 75.5),
                textcoords="data", fontsize=5.1, color=C_TEAL_M, ha="center",
                arrowprops=dict(arrowstyle="-", color=C_TEAL_M, lw=0.55, alpha=0.75))
    ax.annotate("GLM-4.7 (30B, 64E)", (3.0, y_gl_b), xytext=(12, 1), textcoords="offset points",
                fontsize=5.2, color=C_TEAL_M, ha="left", fontweight="bold")

    ax.annotate("Qwen3.6-35B\n(256E)", (3.0, y_q36_b), xytext=(-8, -8), textcoords="offset points",
                fontsize=5.3, color=C_TEAL, ha="right", fontweight="bold")
    ax.annotate("Qwen3-30B (128E)", (3.3, y_q3_b), xytext=(-2, 8), textcoords="offset points",
                fontsize=5.4, color=C_TEAL, ha="center", fontweight="bold")
    ax.annotate("Gemma-4-26B\n(128E)", (4.0, y_g4_b), xytext=(6, -15), textcoords="offset points",
                fontsize=5.3, color=C_TEAL, ha="left", fontweight="bold")

    # Phase-transition vertical arrow (GLM-4.7 64E -> Qwen3-30B 128E)
    ax.annotate("", xy=(3.15, y_q3_b - 0.55), xytext=(3.15, y_gl_b + 0.65),
                arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.15))
    ax.text(3.45, 75.8, "+9.2 pp\n" + r"($64\mathrm{E}\!\rightarrow\!128\mathrm{E}$)",
            fontsize=5.2, color=C_TEAL, fontweight="bold", ha="left", va="center")

    # Embedding labels cleanly placed
    ax.annotate("Emb-0.6B (64)", (0.6, e64_y[0]), xytext=(3, -9), textcoords="offset points",
                fontsize=5.2, color=C_CRIMSON)
    ax.annotate("Emb-8B (64)", (8.0, e64_y[2]), xytext=(2, -10), textcoords="offset points",
                fontsize=5.2, color=C_CRIMSON, ha="right")
    ax.annotate("Emb-8B (512)", (8.0, e512_y[1]), xytext=(2, 6), textcoords="offset points",
                fontsize=5.2, color=C_AMBER, ha="right", fontweight="bold")

    ax.set_ylim(62.2, 84.8)
    ax.set_ylabel("Pure Verifier AUROC (%, 4-Split)", fontsize=6.7, fontweight="bold", color=C_NAVY)
    ax.set_xlabel("Active Params / Token (log)", fontsize=6.5, color=C_NAVY)
    ax.set_title("(b) Step 2 Verifier (Shared Prior)", fontsize=7.0, fontweight="bold", color=C_NAVY, pad=5)

    # =========================================================================
    # PANEL (c): End-to-End Full-Cost Cascade Scaling (4-Split Mean AIQ)
    # =========================================================================
    ax = axes[2]
    clean_ax(ax)

    e2e_64 = [avg_b2(k, "aiq_bs") for k in ("qwen3_emb_0.6b_r64", "qwen3_emb_4b_fp16_r64", "qwen3_emb_8b_r64")]
    e2e_512 = [avg_b2(k, "aiq_bs") for k in ("qwen3_emb_0.6b_r512", "qwen3_emb_8b_r512")]

    ax.plot(emb_x, e2e_64, color=C_CRIMSON, lw=1.6, ls="--", marker="s", ms=4.2,
            mec="white", mew=0.6, zorder=4)
    ax.plot(e512_x, e2e_512, color=C_AMBER, lw=1.45, ls="-.", marker="s", ms=3.9,
            mec="white", mew=0.6, zorder=4)
    ax.axhline(e2e_512[1], color=C_AMBER, lw=0.7, ls=":", alpha=0.72, zorder=1)

    # Native 1-Scout self-contained MoE E2E curve
    nat_x = [1.3, 2.8, 3.3]
    nat_y = [avg_b2(k, "aiq_bs") for k in ("native_olmoe_1b_7b", "native_moonlight_16b_a3b", "native_qwen3_30b_a3b")]
    ax.plot(nat_x, nat_y, color=C_TEAL, lw=1.65, ls="-", zorder=5)
    ax.scatter(nat_x[:2], nat_y[:2], color=C_TEAL_M, marker="o", s=34, edgecolor="white", lw=0.7, zorder=6)
    ax.scatter([nat_x[2]], [nat_y[2]], color=C_TEAL, marker="*", s=82, edgecolor="white", lw=0.5, zorder=8)

    # Additional 4 MoE scouts with MoER Step-1
    y_er_c  = avg_b2("moer_s1_plus_ernie45_21b_a3b", "aiq_bs")
    y_gl_c  = avg_b2("moer_s1_plus_glm47_flash", "aiq_bs")
    y_g4_c  = avg_b2("moer_s1_plus_gemma4_26b_a4b", "aiq_bs")
    y_q36_c = avg_b2("moer_s1_plus_qwen36_35b_a3b", "aiq_bs")

    ax.scatter([3.0, 3.0], [y_er_c, y_gl_c], color=C_TEAL_M, marker="o", s=30, edgecolor="white", lw=0.65, zorder=7)
    ax.scatter([4.0, 3.0], [y_g4_c, y_q36_c], color=C_TEAL, marker="D", s=36, edgecolor="white", lw=0.65, zorder=7)

    # Zero-overlap annotations for Panel (c)
    ax.annotate("OLMoE-7B\n(1.3B, E2E)", (1.3, nat_y[0]), xytext=(-4, 9), textcoords="offset points",
                fontsize=5.2, color=C_TEAL_M, ha="center", fontweight="bold")
    ax.annotate("Moonlight (E2E)", (2.8, nat_y[1]), xytext=(6, -1), textcoords="offset points",
                fontsize=5.1, color=C_TEAL_M, ha="left")
    ax.annotate("ERNIE-21B", (3.0, y_er_c), xytext=(-7, -3), textcoords="offset points",
                fontsize=5.1, color=C_TEAL_M, ha="right")
    ax.annotate("GLM-4.7", (3.0, y_gl_c), xytext=(-7, 5), textcoords="offset points",
                fontsize=5.1, color=C_TEAL_M, ha="right")

    ax.annotate("Qwen3.6\n(256E)", (3.0, y_q36_c), xytext=(-7, -1), textcoords="offset points",
                fontsize=5.2, color=C_TEAL, ha="right", fontweight="bold")
    ax.annotate("Qwen3-30B (72.0%, Sav95 86%)", (3.3, nat_y[2]), xytext=(8, 10), textcoords="offset points",
                fontsize=5.2, color=C_TEAL, ha="center", fontweight="bold")
    ax.annotate("Gemma-4\n(128E)", (4.0, y_g4_c), xytext=(2, -16), textcoords="offset points",
                fontsize=5.2, color=C_TEAL, ha="center", fontweight="bold")

    ax.annotate("Emb-0.6B", (0.6, e2e_64[0]), xytext=(3, -9), textcoords="offset points",
                fontsize=5.2, color=C_CRIMSON)
    ax.annotate("Emb-8B\n(70.7%, Sav95 72%)", (8.0, e2e_512[1]), xytext=(8, -17), textcoords="offset points",
                fontsize=5.2, color=C_CRIMSON, ha="right", fontweight="bold")

    # Clean gap arrow strictly to the right of Gemma-4 & Moonlight labels
    ax.annotate("", xy=(9.6, nat_y[2]), xytext=(9.6, e2e_512[1] + 0.04),
                arrowprops=dict(arrowstyle="<->", color=C_NAVY, lw=0.85))
    ax.text(9.0, 71.20, "+1.34 pp\nAIQ", fontsize=5.2,
            color=C_NAVY, fontweight="bold", ha="right", va="center")

    ax.set_ylim(69.85, 72.62)
    ax.set_ylabel("Full-Cost Cascade AIQ (%, 4-Split)", fontsize=6.7, fontweight="bold", color=C_NAVY)
    ax.set_xlabel("Active Params / Token (log)", fontsize=6.5, color=C_NAVY)
    ax.set_title("(c) End-to-End Cascade (Full Cost)", fontsize=7.0, fontweight="bold", color=C_NAVY, pad=5)

    # =========================================================================
    # Shared Clean Top Legend
    # =========================================================================
    handles = [
        Line2D([0], [0], color=C_CRIMSON, lw=1.6, ls="--", marker="s", ms=4.2, mec="white", label="Qwen3-Emb (64-tok / Query)"),
        Line2D([0], [0], color=C_AMBER, lw=1.45, ls="-.", marker="s", ms=3.9, mec="white", label="Qwen3-Emb (512-tok full)"),
        Line2D([0], [0], color="none", marker="^", ms=4.8, mfc=C_PURPLE, mec="white", label="Qwen2.5-7B Dense"),
        Line2D([0], [0], color="none", marker="o", ms=5.0, mfc=C_TEAL_M, mec="white", label="Frozen MoEs (64E)"),
        Line2D([0], [0], color="none", marker="D", ms=4.8, mfc=C_TEAL, mec="white", label="Frozen MoEs (128E–256E)"),
        Line2D([0], [0], color=C_TEAL, lw=1.6, marker="*", ms=6.8, mfc=C_TEAL, mec="white", label="MoER Native Single-MoE"),
    ]
    fig.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.52, 0.99),
        ncol=3, frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1",
        fontsize=6.1, handlelength=1.9, columnspacing=1.2, handletextpad=0.5, borderpad=0.35,
    )

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(SCRATCH_PNG, dpi=240, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"Saved {OUT_PDF} and {SCRATCH_PNG}")


if __name__ == "__main__":
    main()
