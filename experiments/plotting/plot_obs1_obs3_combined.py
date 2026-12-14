#!/usr/bin/env python3
"""Generate sleek, print-legible side-by-side double-2x2 ("双田字") Figure 3
(`paper/figures/fig_obs1_obs3_combined.pdf`):
  - Compact canvas: 6.65 x 2.88 in with proportionally enlarged, print-adapted fonts.
  - Left 2x2 Grid (Obs. 1 Query Task Geometry — 4 t-SNE scatter plots):
      Top:    (a) Coarse Domains — Text Emb. (0.30) | Frozen MoE (0.39)
      Bottom: (b) Within Code    — Text Emb. (0.10) | Frozen MoE (0.72, 7.2x)
  - Right 2x2 Grid (Cross-Benchmark Bar Audits — Obs. 1-3):
      Top:    (c) Top-5 vs. Bot-5 (Obs. 1-2)  |  (d) 15NN-AUC (Obs. 1-2)
      Bottom: (e) Model Style Bias (Obs. 3)   |  (f) Debiasing Gains (Obs. 3)
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score

ROOT = Path(__file__).resolve().parents[2]
OUT_PDF = ROOT / "figures_out/fig_obs1_obs3_combined.pdf"
OUT_PNG = ROOT / "figures_out/png/fig_obs1_obs3_combined.png"
OBS3_JSON = ROOT / "results/obs3_fast_verified.json"
T1_JSON = ROOT / "results/table1_crossquery_audit.json"


def l2_norm(X: np.ndarray) -> np.ndarray:
    X = np.nan_to_num(X.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)


def matched_pca(X: np.ndarray, dim: int = 64) -> np.ndarray:
    Xc = l2_norm(X)
    Xc = l2_norm(Xc - Xc.mean(axis=0, keepdims=True))
    return l2_norm(PCA(n_components=dim, random_state=42).fit_transform(Xc))


def main() -> None:
    # ---- Obs 1 Data ----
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

    # ---- Cross-Query & Obs 3 Data ----
    D1 = json.loads(T1_JSON.read_text())
    D3 = json.loads(OBS3_JSON.read_text())

    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.72,
        "font.size": 6.6,
        "figure.dpi": 300,
    })

    C_TEAL = "#0F766E"
    C_ORANGE = "#D95F02"
    C_SLATE = "#64748B"
    C_SLATE_L = "#CBD5E1"
    C_NAVY = "#1E293B"
    C_CRIMSON = "#B91C1C"
    C_Q_S0 = "#649BB8"
    C_Q_S04 = "#2E6F95"
    C_R_EMB = "#E59866"

    # Compact sleek canvas with larger adapted typography
    fig = plt.figure(figsize=(6.65, 2.94))
    gs_lr = gridspec.GridSpec(
        1, 2, figure=fig,
        width_ratios=[0.98, 1.40],
        left=0.048, right=0.994, top=0.878, bottom=0.105,
        wspace=0.155,
    )

    gs_left = gridspec.GridSpecFromSubplotSpec(
        2, 1, subplot_spec=gs_lr[0],
        height_ratios=[1.0, 1.0],
        hspace=0.58,
    )
    gs_right = gridspec.GridSpecFromSubplotSpec(
        2, 2, subplot_spec=gs_lr[1],
        height_ratios=[1.02, 1.00],
        width_ratios=[1.04, 1.00],
        wspace=0.28, hspace=0.68,
    )

    dom_specs = [
        ("math", "Math", "#E09F3E"),
        ("code", "Code", "#C85A53"),
        ("science", "Science", "#7570B3"),
        ("chinese", "Chinese", "#3B7EA1"),
        ("logic_constraint", "Logic", "#2A9D8F"),
    ]
    code_specs = [
        ("mbpp", "MBPP (NL-to-Code)", "#D4744A", "o"),
        ("humaneval", "HumanEval (Compl.)", "#2E6F95", "s"),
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
    # LEFT 田字 (Top): (a) Coarse Domains (Obs. 1)
    # =========================================================================
    gs_a = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_left[0], wspace=0.06)
    ax_a0, ax_a1 = fig.add_subplot(gs_a[0, 0]), fig.add_subplot(gs_a[0, 1])
    for ax, coords, ttl, col in [
        (ax_a0, ts_ed, f"Text Emb. (Sil={sil_ed:.2f})", "#475569"),
        (ax_a1, ts_md, f"Frozen MoE (Sil={sil_md:.2f})", C_TEAL),
    ]:
        style_scatter_ax(ax)
        for k, lb, c in dom_specs:
            m = doms == k
            ax.scatter(coords[m, 0], coords[m, 1], s=4.4, c=c, alpha=0.88,
                       edgecolors="white", lw=0.14, label=lb)
        ax.set_title(ttl, fontsize=6.0, fontweight="bold", color=col, pad=2.2)
    ax_a0.set_ylabel("t-SNE\n(PCA-64)", fontsize=6.1, fontweight="bold", color=C_NAVY, labelpad=2.2)

    ax_a_hdr = fig.add_subplot(gs_left[0], frameon=False)
    ax_a_hdr.set_xticks([]); ax_a_hdr.set_yticks([])
    ax_a_hdr.set_title("(a) Coarse Domains — 5 Tasks (Obs. 1)", fontsize=7.0, fontweight="bold", color="#0F172A", pad=13.5)

    # =========================================================================
    # LEFT 田字 (Bottom): (b) Within Code (Obs. 1)
    # =========================================================================
    gs_b = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_left[1], wspace=0.06)
    ax_b0, ax_b1 = fig.add_subplot(gs_b[0, 0]), fig.add_subplot(gs_b[0, 1])
    for ax, coords, ttl, col in [
        (ax_b0, ts_ec, f"Text Emb. (Sil={sil_ec:.2f})", "#B4533C"),
        (ax_b1, ts_mc, f"MoE (Sil={sil_mc:.2f}, {ratio_code:.1f}\u00d7)", C_TEAL),
    ]:
        style_scatter_ax(ax)
        for k, lb, c, mk in code_specs:
            m = sub_code == k
            ax.scatter(coords[m, 0], coords[m, 1], s=6.0, c=c, marker=mk, alpha=0.90,
                       edgecolors="white", lw=0.20, label=lb)
        ax.set_title(ttl, fontsize=6.0, fontweight="bold", color=col, pad=2.2)
    ax_b0.set_ylabel("t-SNE\n(PCA-64)", fontsize=6.1, fontweight="bold", color=C_NAVY, labelpad=2.2)

    ax_b_hdr = fig.add_subplot(gs_left[1], frameon=False)
    ax_b_hdr.set_xticks([]); ax_b_hdr.set_yticks([])
    ax_b_hdr.set_title("(b) Within Code — 2 Sub-Tasks (Obs. 1)", fontsize=7.0, fontweight="bold", color="#0F172A", pad=13.5)

    pos_a0, pos_a1 = ax_a0.get_position(), ax_a1.get_position()
    pos_b0, pos_b1 = ax_b0.get_position(), ax_b1.get_position()
    cx_left = 0.5 * (pos_a0.x0 + pos_a1.x1)

    ha, la = ax_a0.get_legend_handles_labels()
    fig.legend(
        ha, la, loc="upper center", bbox_to_anchor=(cx_left, pos_a0.y0 - 0.008), ncol=5, frameon=False,
        fontsize=5.5, markerscale=1.08, handletextpad=0.10, columnspacing=0.38, labelcolor="#334155",
    )
    hb, lb = ax_b0.get_legend_handles_labels()
    fig.legend(
        hb, lb, loc="upper center", bbox_to_anchor=(cx_left, pos_b0.y0 - 0.008), ncol=2, frameon=False,
        fontsize=5.6, markerscale=0.94, handletextpad=0.16, columnspacing=0.62, labelcolor="#334155",
    )

    # =========================================================================
    # RIGHT 田字 (Top): (c) Top-5 vs Bot-5 & (d) 15NN-AUC (Obs. 1-2)
    # =========================================================================
    BENCHES = ["openspec", "rb2k_full6", "xrb", "sprout_hard"]
    BSHORT5 = ["OS", "RB", "xRB", "SP", "Avg"]
    BSHORT4 = ["OS", "RB", "xRB", "SP"]

    CQ_METHODS = [
        ("q_emb",     "Q-Emb",          C_SLATE_L),
        ("q_moe_s0",  "Q-MoE $S_0$",    C_Q_S0),
        ("q_moe_s04", "Q-MoE $S_{0+4}$", C_Q_S04),
        ("r_emb",     "R-Emb",          C_R_EMB),
        ("r_moe",     "R-MoE (128d)",   C_TEAL),
    ]

    def cq_series(key: str, idx: int) -> np.ndarray:
        vals = [float(D1[b][key][idx]) for b in BENCHES]
        vals.append(float(np.mean(vals)))
        return np.array(vals, dtype=np.float64)

    rand_vals = np.array([float(D1[b]["rand"]) for b in BENCHES] + [float(np.mean([D1[b]["rand"] for b in BENCHES]))])
    bot5_rmoe = cq_series("r_moe", 1)

    ax_c = fig.add_subplot(gs_right[0, 0])
    ax_d = fig.add_subplot(gs_right[0, 1])
    ax_e = fig.add_subplot(gs_right[1, 0])
    ax_f = fig.add_subplot(gs_right[1, 1])

    x5 = np.arange(5, dtype=np.float64)
    x5[-1] += 0.16
    bw5 = 0.160
    offs5 = np.array([-2, -1, 0, 1, 2], dtype=np.float64) * bw5

    for ax in (ax_c, ax_d):
        ax.axvspan(x5[-1] - 0.46, x5[-1] + 0.46, color="#F0FDFA", alpha=0.95, zorder=0)
        ax.axvline(3.58, color="#CBD5E1", lw=0.72, ls="-", zorder=1)

    for ax in (ax_c, ax_d, ax_e, ax_f):
        ax.grid(axis="y", color="#E2E8F0", lw=0.45, ls="--", zorder=0)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)

    # --- (c) Top-5 Nearest vs. Bot-5 Farthest Agreement ---
    top5_data = {k: cq_series(k, 0) for k, _, _ in CQ_METHODS}
    for (mk, lbl, col), off in zip(CQ_METHODS, offs5):
        lw = 0.56 if mk == "r_moe" else 0.36
        ax_c.bar(x5 + off, top5_data[mk], bw5, color=col, edgecolor=C_NAVY, lw=lw, zorder=3)
    for i in range(5):
        ax_c.plot([x5[i] - 0.42, x5[i] + 0.42], [rand_vals[i], rand_vals[i]],
                  color=C_NAVY, lw=0.90, ls="--", zorder=5)
        bx = x5[i] + offs5[4]
        ax_c.scatter([bx], [bot5_rmoe[i]], marker="v", s=14, color=C_CRIMSON,
                     edgecolors="white", linewidths=0.35, zorder=6)
    d_top5 = top5_data["r_moe"][4] - top5_data["r_emb"][4]
    ax_c.text(
        x5[4], top5_data["r_moe"][4] + 2.8, f"+{d_top5:.1f}", ha="center", va="bottom",
        fontsize=5.3, fontweight="bold", color=C_TEAL,
        bbox=dict(boxstyle="round,pad=0.09", fc="#F0FDFA", ec="#5EEAD4", lw=0.48), zorder=7,
    )
    ax_c.text(x5[4] + offs5[4], bot5_rmoe[4] - 2.6, f"{bot5_rmoe[4]:.0f}", ha="center", va="top",
              fontsize=4.9, fontweight="bold", color=C_CRIMSON,
              bbox=dict(boxstyle="round,pad=0.05", fc="white", ec="none", alpha=0.92), zorder=7)
    ax_c.set_xticks(x5)
    ax_c.set_xticklabels(BSHORT5, fontsize=5.9, fontweight="bold", color=C_NAVY)
    ax_c.set_xlim(-0.52, x5[-1] + 0.50)
    ax_c.set_ylim(40, 86.5)
    ax_c.set_yticks([40, 60, 80])
    ax_c.set_ylabel("Agree. (%)", fontsize=6.1, fontweight="bold", color=C_NAVY, labelpad=2.0)
    ax_c.set_title("(c) Top-5 vs. Bot-5 (Obs. 1–2)", fontsize=6.9, fontweight="bold", color="#0F172A", pad=3.5)
    ax_c.tick_params(labelsize=5.7, pad=1.8)

    # --- (d) Zero-Parameter 15NN-AUC ---
    auc_data = {k: cq_series(k, 2) for k, _, _ in CQ_METHODS}
    for (mk, lbl, col), off in zip(CQ_METHODS, offs5):
        lw = 0.56 if mk == "r_moe" else 0.36
        ax_d.bar(x5 + off, auc_data[mk], bw5, color=col, edgecolor=C_NAVY, lw=lw, zorder=3)
    for i in range(5):
        tv = auc_data["r_moe"][i]
        dv = round(float(tv - auc_data["r_emb"][i]) + 1e-9, 1)
        ax_d.text(
            x5[i] + 0.14, tv + 1.6, f"+{dv:.1f}", ha="center", va="bottom",
            fontsize=4.9 if i < 4 else 5.2, fontweight="bold", color=C_TEAL,
            bbox=dict(boxstyle="round,pad=0.08", fc="#F0FDFA", ec="#5EEAD4", lw=0.46), zorder=7,
        )
    ax_d.set_xticks(x5)
    ax_d.set_xticklabels(BSHORT5, fontsize=5.9, fontweight="bold", color=C_NAVY)
    ax_d.set_xlim(-0.52, x5[-1] + 0.50)
    ax_d.set_ylim(65, 95.5)
    ax_d.set_yticks([65, 75, 85])
    ax_d.set_ylabel("15NN-AUC", fontsize=6.1, fontweight="bold", color=C_NAVY, labelpad=2.0)
    ax_d.set_title("(d) 15NN-AUC (Obs. 1–2)", fontsize=6.9, fontweight="bold", color="#0F172A", pad=3.5)
    ax_d.tick_params(labelsize=5.7, pad=1.8)

    # =========================================================================
    # RIGHT 田字 (Bottom): (e) Model Style Bias & (f) Debiasing Gains (Obs. 3)
    # Restored 4 bars: Raw p, Hellinger, Z-score, Hellinger - z_bar_m
    # =========================================================================
    MODES = [
        ("raw", "Raw $p$", C_SLATE_L),
        ("hel", "Hellinger", C_SLATE),
        ("zscore", "Z-score", C_ORANGE),
        ("hel_ds", "Hellinger $-\\bar{z}_m$", C_TEAL),
    ]
    x4 = np.arange(4, dtype=np.float64)
    bw4 = 0.19
    offs4 = np.array([-1.5, -0.5, 0.5, 1.5], dtype=np.float64) * bw4

    for (mk, lbl, col), off in zip(MODES, offs4):
        vals = [D3[b]["scouts"]["qwen3_30b_a3b"]["modes"][mk]["MidID"] for b in BENCHES]
        ax_e.bar(x4 + off, vals, bw4, color=col, edgecolor=C_NAVY, lw=0.46, label=lbl, zorder=3)
    for i, b in enumerate(BENCHES):
        ch = D3[b]["chance"]
        ax_e.plot([x4[i] - 0.42, x4[i] + 0.42], [ch, ch], color=C_NAVY, lw=0.90, ls="--", zorder=5)
        tv = max(D3[b]["scouts"]["qwen3_30b_a3b"]["modes"][mk]["MidID"] for mk, _, _ in MODES)
        ds_val = D3[b]["scouts"]["qwen3_30b_a3b"]["modes"]["hel_ds"]["MidID"]
        cv = D3[b]["scouts"]["qwen3_30b_a3b"]["cos_w_style"]
        ax_e.text(x4[i] + offs4[3] - 0.04, ds_val + 2.4, f"{ds_val:.0f}%", ha="left", va="bottom",
                  fontsize=4.75, fontweight="bold", color=C_TEAL, zorder=6)
        ax_e.text(x4[i], tv + 4.0, f"cos={cv:.2f}", ha="center", va="bottom",
                  fontsize=4.55, fontweight="bold", color=C_CRIMSON,
                  bbox=dict(boxstyle="round,pad=0.07", fc="#FEF2F2", ec="#FECACA", lw=0.42), zorder=6)
    ax_e.set_xticks(x4)
    ax_e.set_xticklabels(BSHORT4, fontsize=5.9, fontweight="bold", color=C_NAVY)
    ax_e.set_xlim(-0.55, 3.55)
    ax_e.set_ylim(0, 108); ax_e.set_yticks([0, 25, 50, 75, 100])
    ax_e.set_ylabel("Model-ID (%)", fontsize=6.1, fontweight="bold", color=C_NAVY, labelpad=2.0)
    ax_e.set_title("(e) Model Style Bias (Obs. 3)", fontsize=6.9, fontweight="bold", color="#0F172A", pad=3.5)
    ax_e.tick_params(labelsize=5.7, pad=1.8)

    m_os = D3["openspec"]["scouts"]["qwen3_30b_a3b"]["modes"]
    metrics = [
        ("(1,1)\nvs(1,0)", lambda m: m["WQ11"]),
        ("W>S\n(ID)",      lambda m: m["ID"]["WBS"]),
        ("OOD\nAcc.",      lambda m: m["OOD"]["Acc"]),
        ("OOD\nW=1",       lambda m: m["OOD"]["W1"]),
    ]
    for (mk, lbl, col), off in zip(MODES, offs4):
        ax_f.bar(x4 + off, [fn(m_os[mk]) for _, fn in metrics], bw4, color=col, edgecolor=C_NAVY, lw=0.46, zorder=3)
    for i, (_, fn) in enumerate(metrics):
        gh = fn(m_os["hel_ds"]) - fn(m_os["hel"])
        tv = max(fn(m_os[mk]) for mk, _, _ in MODES)
        ax_f.text(
            x4[i], tv + 2.4, f"+{gh:.1f}", ha="center", va="bottom",
            fontsize=5.2, fontweight="bold", color=C_TEAL,
            bbox=dict(boxstyle="round,pad=0.09", fc="#F0FDFA", ec="#99F6E4", lw=0.46), zorder=6,
        )
    ax_f.set_xticks(x4)
    ax_f.set_xticklabels([t for t, _ in metrics], fontsize=5.5, fontweight="bold", color=C_NAVY)
    ax_f.set_xlim(-0.55, 3.55)
    ax_f.set_ylim(28, 88); ax_f.set_yticks([30, 50, 70])
    ax_f.set_ylabel("AUROC / Acc.", fontsize=6.1, fontweight="bold", color=C_NAVY, labelpad=2.0)
    ax_f.set_title("(f) Debiasing Gains (Obs. 3)", fontsize=6.9, fontweight="bold", color="#0F172A", pad=3.5)
    ax_f.tick_params(labelsize=5.7, pad=1.8)

    # =========================================================================
    # Clean Dividers & Right-Grid Inline Legends (zero text touching)
    # =========================================================================
    pos_c, pos_d = ax_c.get_position(), ax_d.get_position()
    pos_e, pos_f = ax_e.get_position(), ax_f.get_position()
    cx_right = 0.5 * (pos_c.x0 + pos_d.x1)

    # Vertical divider squarely in the clean white gutter between Left 田字 and Right 田字
    x_vsep = pos_a1.x1 + 0.28 * (pos_c.x0 - pos_a1.x1)
    fig.add_artist(Line2D([x_vsep, x_vsep], [pos_b0.y0 - 0.068, 0.992],
                          transform=fig.transFigure, color="#CBD5E1", lw=0.85, ls="-"))

    # Horizontal hairlines cleanly positioned below legends & well above lower titles
    y_lsep = pos_a0.y0 - 0.062
    fig.add_artist(Line2D([pos_a0.x0 - 0.036, x_vsep - 0.012], [y_lsep, y_lsep],
                          transform=fig.transFigure, color="#E2E8F0", lw=0.70, ls="-"))
    y_rsep = pos_c.y0 - 0.072
    fig.add_artist(Line2D([x_vsep + 0.014, pos_d.x1], [y_rsep, y_rsep],
                          transform=fig.transFigure, color="#E2E8F0", lw=0.70, ls="-"))

    # Top legend over Right 田字 (c)-(d)
    p_map = {k: Patch(facecolor=col, edgecolor=C_NAVY, linewidth=0.48, label=lbl) for k, lbl, col in CQ_METHODS}
    h_rand = Line2D([0], [0], color=C_NAVY, lw=0.95, ls="--", label="Chance")
    h_bot5 = Line2D([0], [0], marker="v", color="none", markerfacecolor=C_CRIMSON,
                    markeredgecolor="white", markeredgewidth=0.35, markersize=4.8, label="Bot-5 (R-MoE)")
    h_cd = [p_map["q_emb"], p_map["r_emb"], p_map["q_moe_s0"], p_map["r_moe"], p_map["q_moe_s04"], h_bot5, h_rand]
    fig.legend(
        handles=h_cd, loc="lower center", bbox_to_anchor=(cx_right, pos_c.y1 + 0.048),
        ncol=4, frameon=False, fontsize=5.45, handlelength=1.0,
        handletextpad=0.25, columnspacing=0.68, labelspacing=0.20, labelcolor=C_NAVY,
    )

    # Middle legend cleanly between y_rsep and (e)-(f) titles (all 4 bars + Chance)
    h_ef = [
        Patch(facecolor=C_SLATE_L, edgecolor=C_NAVY, linewidth=0.46, label="Raw $p$"),
        Patch(facecolor=C_SLATE, edgecolor=C_NAVY, linewidth=0.46, label="Hellinger"),
        Patch(facecolor=C_ORANGE, edgecolor=C_NAVY, linewidth=0.46, label="Z-score"),
        Patch(facecolor=C_TEAL, edgecolor=C_NAVY, linewidth=0.46, label="Hellinger$-\\bar{z}_m$"),
        Line2D([0], [0], color=C_NAVY, lw=0.95, ls="--", label="Chance"),
    ]
    fig.legend(
        handles=h_ef, loc="center", bbox_to_anchor=(cx_right, 0.5 * (y_rsep + pos_e.y1) + 0.020),
        ncol=5, frameon=False, fontsize=5.2, handlelength=0.92,
        handletextpad=0.22, columnspacing=0.62, labelcolor=C_NAVY,
    )

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"Saved compact font-adapted double-2x2 Figure 3 to {OUT_PDF}")


if __name__ == "__main__":
    main()
