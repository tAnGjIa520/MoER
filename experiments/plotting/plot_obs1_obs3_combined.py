#!/usr/bin/env python3
"""Generate publication-grade Figure 3 (`paper/figures/fig_obs1_obs3_combined.pdf`):
Balanced 2x2 symmetric grid merging Observation 1 (all 4 scatter panels: Coarse Domains +
Within Code) and Observation 3 (Model Style Bias across 4 benchmarks + Debiasing Gains on
OpenSpec-940). Every panel (a)-(d) has identical width and height for top-conference polish.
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
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score

ROOT = Path(__file__).resolve().parents[2]
OUT_PDF = ROOT / "figures_out/fig_obs1_obs3_combined.pdf"
OUT_PNG = ROOT / "figures_out/png/fig_obs1_obs3_combined.png"
OBS3_JSON = ROOT / "results/obs3_fast_verified.json"


def l2_norm(X: np.ndarray) -> np.ndarray:
    X = np.nan_to_num(X.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)


def matched_pca(X: np.ndarray, dim: int = 64) -> np.ndarray:
    Xc = l2_norm(X)
    Xc = l2_norm(Xc - Xc.mean(axis=0, keepdims=True))
    return l2_norm(PCA(n_components=dim, random_state=42).fit_transform(Xc))


def main() -> None:
    # ---- Obs 1 Data (exact matched PCA-64, deterministic seed=42) ----
    lab = np.load(ROOT / "benchmarks/openspec940/labels.npz", allow_pickle=True)
    keep = ~lab["probe"].astype(bool)
    doms = lab["domains"][keep].astype(str)
    tasks = [json.loads(line) for line in open(ROOT / "benchmarks/openspec940/openspec_1000_tasks.jsonl")]
    sub = np.array([
        "mbpp" if "mbpp" in t.get("source", "").lower()
        else ("humaneval" if "humaneval" in t.get("source", "").lower() else "other")
        for t in tasks
    ])[keep]
    code_mask = doms == "code"
    sub_code = sub[code_mask]

    E = np.nan_to_num(np.load(ROOT / "results/openspec/features/qwen3_emb_4b.npz")["embedding"][keep].astype(np.float32))
    r0 = np.nan_to_num(np.load(ROOT / "results/openspec/features/qwen3_30b_a3b.npz")["raw_0"][keep].astype(np.float32))
    M_feat = np.sqrt(np.maximum(r0, 0.0)).reshape(len(r0), -1).astype(np.float32)

    E_dom, M_dom = matched_pca(E, 64), matched_pca(M_feat, 64)
    E_code, M_code = matched_pca(E[code_mask], 64), matched_pca(M_feat[code_mask], 64)

    sil_ed = silhouette_score(E_dom, doms, metric="cosine")
    sil_md = silhouette_score(M_dom, doms, metric="cosine")
    sil_ec = silhouette_score(E_code, sub_code, metric="cosine")
    sil_mc = silhouette_score(M_code, sub_code, metric="cosine")
    ratio_code = sil_mc / sil_ec

    ts_ed = TSNE(n_components=2, metric="cosine", perplexity=30, init="pca", learning_rate="auto", random_state=42).fit_transform(E_dom)
    ts_md = TSNE(n_components=2, metric="cosine", perplexity=30, init="pca", learning_rate="auto", random_state=42).fit_transform(M_dom)
    ts_ec = TSNE(n_components=2, metric="cosine", perplexity=20, init="pca", learning_rate="auto", random_state=42).fit_transform(E_code)
    ts_mc = TSNE(n_components=2, metric="cosine", perplexity=20, init="pca", learning_rate="auto", random_state=42).fit_transform(M_code)
    for arr in (ts_ec, ts_mc):
        if arr[sub_code == "mbpp", 0].mean() > arr[sub_code == "humaneval", 0].mean():
            arr[:, 0] *= -1.0

    # ---- Obs 3 Data ----
    D3 = json.loads(OBS3_JSON.read_text())

    # ---- Publication typography & palette harmonized with Figure 4 ----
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

    C_TEAL = "#0F766E"
    C_ORANGE = "#D95F02"
    C_SLATE = "#64748B"
    C_SLATE_L = "#CBD5E1"
    C_NAVY = "#1E293B"
    C_CRIMSON = "#B91C1C"

    # Balanced 2x2 symmetric grid: every panel (a), (b), (c), (d) has IDENTICAL width & height!
    fig = plt.figure(figsize=(7.05, 3.04))
    gs = gridspec.GridSpec(
        2, 2, figure=fig,
        height_ratios=[1.0, 1.04],
        width_ratios=[1.0, 1.0],
        left=0.068, right=0.992, top=0.908, bottom=0.095,
        wspace=0.185, hspace=0.69,
    )

    dom_specs = [
        ("math", "Math", "#E09F3E"),
        ("code", "Code", "#C85A53"),
        ("science", "Science", "#7570B3"),
        ("chinese", "Chinese", "#3B7EA1"),
        ("logic_constraint", "Logic", "#2A9D8F"),
    ]
    code_specs = [
        ("mbpp", "NL-to-Code (MBPP)", "#D4744A", "o"),
        ("humaneval", "Code Completion (HumanEval)", "#2E6F95", "s"),
    ]

    def style_scatter_ax(ax):
        ax.set_facecolor("#FAFBFD")
        ax.set_xticks([]); ax.set_yticks([])
        for side in ("top", "right"):
            ax.spines[side].set_color("#E2E8F0"); ax.spines[side].set_linewidth(0.55)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#94A3B8"); ax.spines[side].set_linewidth(0.68)
        ax.margins(0.085)

    # =========================================================================
    # Panel (a): Obs 1 — Coarse Domains (5 Task Types), 1x2 twin scatter
    # =========================================================================
    gs_a = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[0, 0], wspace=0.065)
    ax_a0, ax_a1 = fig.add_subplot(gs_a[0, 0]), fig.add_subplot(gs_a[0, 1])
    for ax, coords, ttl, col in [
        (ax_a0, ts_ed, f"Text Emb. (Sil = {sil_ed:.2f})", "#475569"),
        (ax_a1, ts_md, f"Frozen MoE (Sil = {sil_md:.2f})", C_TEAL),
    ]:
        style_scatter_ax(ax)
        for k, lb, c in dom_specs:
            m = doms == k
            ax.scatter(coords[m, 0], coords[m, 1], s=5.8, c=c, alpha=0.88,
                       edgecolors="white", lw=0.16, label=lb)
        ax.set_title(ttl, fontsize=6.3, fontweight="bold", color=col, pad=2.8)
    ax_a0.set_ylabel("t-SNE\n(PCA-64)", fontsize=6.4, fontweight="bold", color=C_NAVY, labelpad=3.5)

    ax_a_hdr = fig.add_subplot(gs[0, 0], frameon=False)
    ax_a_hdr.set_xticks([]); ax_a_hdr.set_yticks([])
    ax_a_hdr.set_title("(a) Coarse Domains — 5 Task Types (Obs. 1)", fontsize=7.5, fontweight="bold", color="#0F172A", pad=15.0)

    # =========================================================================
    # Panel (b): Obs 1 — Within Code (2 Sub-tasks), 1x2 twin scatter
    # =========================================================================
    gs_b = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[0, 1], wspace=0.065)
    ax_b0, ax_b1 = fig.add_subplot(gs_b[0, 0]), fig.add_subplot(gs_b[0, 1])
    for ax, coords, ttl, col in [
        (ax_b0, ts_ec, f"Text Emb. (Sil = {sil_ec:.2f})", "#B4533C"),
        (ax_b1, ts_mc, f"Frozen MoE (Sil = {sil_mc:.2f}, {ratio_code:.1f}\u00d7)", C_TEAL),
    ]:
        style_scatter_ax(ax)
        for k, lb, c, mk in code_specs:
            m = sub_code == k
            ax.scatter(coords[m, 0], coords[m, 1], s=8.2, c=c, marker=mk, alpha=0.90,
                       edgecolors="white", lw=0.26, label=lb)
        ax.set_title(ttl, fontsize=6.3, fontweight="bold", color=col, pad=2.8)
    ax_b0.set_ylabel("t-SNE\n(PCA-64)", fontsize=6.4, fontweight="bold", color=C_NAVY, labelpad=3.5)

    ax_b_hdr = fig.add_subplot(gs[0, 1], frameon=False)
    ax_b_hdr.set_xticks([]); ax_b_hdr.set_yticks([])
    ax_b_hdr.set_title("(b) Within Code — 2 Sub-Tasks (Obs. 1)", fontsize=7.5, fontweight="bold", color="#0F172A", pad=15.0)

    # Exact panel centers from axis bounding boxes for pixel-accurate alignment
    pos_a0, pos_a1 = ax_a0.get_position(), ax_a1.get_position()
    pos_b0, pos_b1 = ax_b0.get_position(), ax_b1.get_position()
    cx_a = 0.5 * (pos_a0.x0 + pos_a1.x1)
    cx_b = 0.5 * (pos_b0.x0 + pos_b1.x1)
    cx_all = 0.5 * (pos_a0.x0 + pos_b1.x1)
    y_row1_bot = pos_a0.y0

    # Row-1 inline legends tucked right beneath (a) and (b)
    ha, la = ax_a0.get_legend_handles_labels()
    fig.legend(
        ha, la, loc="upper center", bbox_to_anchor=(cx_a, y_row1_bot - 0.008), ncol=5, frameon=False,
        fontsize=5.9, markerscale=1.18, handletextpad=0.16, columnspacing=0.62, labelcolor="#334155",
    )
    hb, lb = ax_b0.get_legend_handles_labels()
    fig.legend(
        hb, lb, loc="upper center", bbox_to_anchor=(cx_b, y_row1_bot - 0.008), ncol=2, frameon=False,
        fontsize=5.9, markerscale=0.96, handletextpad=0.22, columnspacing=0.80, labelcolor="#334155",
    )

    # Subtle hairline separator cleanly dividing Row 1 (Obs. 1) from Row 2 (Obs. 3)
    y_sep = y_row1_bot - 0.068
    fig.add_artist(Line2D([pos_a0.x0 - 0.045, pos_b1.x1], [y_sep, y_sep],
                          transform=fig.transFigure, color="#E2E8F0", lw=0.75, ls="-"))

    # =========================================================================
    # Panel (c): Obs 3 — Model-Identity Style Bias Across 4 Benchmarks
    # =========================================================================
    MODES = [
        ("raw", "Raw $p$", C_SLATE_L),
        ("hel", "Hellinger", C_SLATE),
        ("zscore", "Z-score", C_ORANGE),
        ("hel_ds", "Hellinger $-\\bar{z}_m$", C_TEAL),
    ]
    BENCHES = ["openspec", "rb2k_full6", "xrb", "sprout_hard"]
    BLABELS = ["OpenSpec\n(5 LLMs)", "RouterBench\n(6 LLMs)", "xRouteBench\n(6 LLMs)", "SPROUT\n(6 LLMs)"]
    bw = 0.185
    offs = [-1.5 * bw, -0.5 * bw, 0.5 * bw, 1.5 * bw]

    ax_c = fig.add_subplot(gs[1, 0])
    x = np.arange(4)
    ax_c.grid(axis="y", color="#E2E8F0", lw=0.48, ls="--", zorder=0)
    ax_c.set_axisbelow(True)
    for (mk, lbl, col), off in zip(MODES, offs):
        vals = [D3[b]["scouts"]["qwen3_30b_a3b"]["modes"][mk]["MidID"] for b in BENCHES]
        ax_c.bar(x + off, vals, bw, color=col, edgecolor=C_NAVY, lw=0.52, label=lbl, zorder=3)
    for i, b in enumerate(BENCHES):
        ch = D3[b]["chance"]
        ax_c.plot([x[i] - 0.41, x[i] + 0.41], [ch, ch], color=C_NAVY, lw=0.95, ls="--", zorder=5)
        cv = D3[b]["scouts"]["qwen3_30b_a3b"]["cos_w_style"]
        tv = max(D3[b]["scouts"]["qwen3_30b_a3b"]["modes"][mk]["MidID"] for mk, _, _ in MODES)
        ax_c.text(
            x[i], tv + 3.2, f"cos = {cv:.2f}", ha="center", va="bottom",
            fontsize=5.6, fontweight="bold", color=C_CRIMSON,
            bbox=dict(boxstyle="round,pad=0.11", fc="#FEF2F2", ec="#FECACA", lw=0.50), zorder=6,
        )
        ds_val = D3[b]["scouts"]["qwen3_30b_a3b"]["modes"]["hel_ds"]["MidID"]
        ax_c.text(
            x[i] + offs[3] + 0.01, ds_val + 2.4, f"{ds_val:.0f}%",
            ha="center", va="bottom", fontsize=5.3, fontweight="bold", color=C_TEAL, zorder=6,
        )
    ax_c.text(0.02, 0.96, "Badges: style\u2013quality alignment $\\cos(w_{\\mathrm{raw}}, v_{\\mathrm{style}})$",
              transform=ax_c.transAxes, ha="left", va="top", fontsize=5.4, style="italic", color=C_CRIMSON)
    ax_c.set_xticks(x)
    ax_c.set_xticklabels(BLABELS, fontsize=5.9, fontweight="bold", color=C_NAVY)
    ax_c.set_ylim(0, 107); ax_c.set_yticks([0, 25, 50, 75, 100])
    ax_c.set_ylabel("Model-ID Acc. (%)", fontsize=6.5, fontweight="bold", color=C_NAVY, labelpad=3.0)
    ax_c.set_title("(c) Model Style Bias Across 4 Benchmarks (Obs. 3)", fontsize=7.5, fontweight="bold", color="#0F172A", pad=5.5)
    ax_c.tick_params(labelsize=6.0, pad=2)
    for sp in ("top", "right"): ax_c.spines[sp].set_visible(False)

    # =========================================================================
    # Panel (d): Obs 3 — Style-Debiasing Gains on OpenSpec-940
    # =========================================================================
    ax_d = fig.add_subplot(gs[1, 1])
    m_os = D3["openspec"]["scouts"]["qwen3_30b_a3b"]["modes"]
    metrics = [
        ("Same-Query\n(1,1) vs (1,0)", lambda m: m["WQ11"]),
        ("Weak > Strong\n(ID)",         lambda m: m["ID"]["WBS"]),
        ("OOD Acc.\n(LODO)",            lambda m: m["OOD"]["Acc"]),
        ("OOD Lone-Win\n(W = 1)",       lambda m: m["OOD"]["W1"]),
    ]
    xc = np.arange(4)
    ax_d.grid(axis="y", color="#E2E8F0", lw=0.48, ls="--", zorder=0)
    ax_d.set_axisbelow(True)
    for (mk, lbl, col), off in zip(MODES, offs):
        ax_d.bar(xc + off, [fn(m_os[mk]) for _, fn in metrics], bw, color=col, edgecolor=C_NAVY, lw=0.52, zorder=3)
    for i, (_, fn) in enumerate(metrics):
        gh = fn(m_os["hel_ds"]) - fn(m_os["hel"])
        tv = max(fn(m_os[mk]) for mk, _, _ in MODES)
        ax_d.text(
            xc[i], tv + 2.0, f"+{gh:.1f} pp", ha="center", va="bottom",
            fontsize=5.6, fontweight="bold", color=C_TEAL,
            bbox=dict(boxstyle="round,pad=0.11", fc="#F0FDFA", ec="#99F6E4", lw=0.50), zorder=6,
        )
    ax_d.text(0.02, 0.96, "Badges: gain over un-debiased Hellinger",
              transform=ax_d.transAxes, ha="left", va="top", fontsize=5.4, style="italic", color=C_TEAL)
    ax_d.set_xticks(xc)
    ax_d.set_xticklabels([t for t, _ in metrics], fontsize=5.8, fontweight="bold", color=C_NAVY)
    ax_d.set_ylim(28, 88); ax_d.set_yticks([30, 50, 70])
    ax_d.set_ylabel("AUROC / Acc. (%)", fontsize=6.5, fontweight="bold", color=C_NAVY, labelpad=3.0)
    ax_d.set_title("(d) Style-Debiasing Gains on OpenSpec-940 (Obs. 3)", fontsize=7.5, fontweight="bold", color="#0F172A", pad=5.5)
    ax_d.tick_params(labelsize=6.0, pad=2)
    for sp in ("top", "right"): ax_d.spines[sp].set_visible(False)

    # Row-2 shared 1-line legend cleanly below the hairline divider & above (c)+(d) titles
    y_row2_top = ax_c.get_position().y1
    h3, l3 = ax_c.get_legend_handles_labels()
    h3.append(Line2D([0], [0], color=C_NAVY, lw=1.05, ls="--"))
    l3.append("Random chance")
    fig.legend(
        h3, l3, loc="center", bbox_to_anchor=(cx_all, 0.5 * (y_sep + y_row2_top) + 0.025), ncol=5, frameon=False,
        fontsize=6.2, handlelength=1.25, columnspacing=1.05, handletextpad=0.35, labelcolor=C_NAVY,
    )

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"Saved balanced 2x2 Figure 3 to {OUT_PDF}")


if __name__ == "__main__":
    main()
