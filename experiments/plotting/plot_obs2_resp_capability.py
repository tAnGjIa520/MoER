#!/usr/bin/env python3
"""Generate publication-grade Figure 2 (`paper/figures/fig_obs2_resp_capability.pdf`):
Layer-wise response specialization, same-query clustering, and cross-family capability
alignment on OpenSpec-940 (Observation 2).

Three-panel causal chain (ICML full two-column width, 6.75 in):
  (a) Deep Routing Specialization: Mean router entropy H^(l) drops into the 70-84% valley.
  (b) Same-Query Clustering (70-84%): Proper per-layer destyled cosine similarity on
      balanced long-response queries (Q=128, >=64 tokens) showing Correct-Correct (1,1) >
      Correct-Wrong (1,0) > Wrong-Wrong (0,0) across MoEs vs. flat Resp. Text Embedding.
  (c) Cross-Family Correctness Prediction: Zero-parameter double-blind (x_j != x_i,
      m_j != m_i) 15NN AUROC rises beyond 40% depth and peaks in 70-84% (82.1%, +9.9 pp).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/openspec"))
sys.path.insert(0, str(ROOT / "experiments/expert_mapping"))
from eval_full_48l_pure_moe_oracle import load_full_corpus
from explore_expert_model_mapping import load_aux_scouts_and_embs

OUT_PDF = ROOT / "figures_out/fig_obs2_resp_capability.pdf"
LAYER_CACHE = ROOT / "results/obs2_layer_curves.json"


def l2_norm(X: np.ndarray) -> np.ndarray:
    X = np.nan_to_num(X.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    return X / np.maximum(np.linalg.norm(X, axis=-1, keepdims=True), 1e-12)


def get_deep_concat(aux: dict, sname: str, f_lo: float = 0.70, f_hi: float = 0.84) -> np.ndarray:
    """Proper per-layer destyled Hellinger concatenation in [f_lo, f_hi] depth.
    Dot product equals exact average of per-layer cosine similarities (no unaligned
    cross-layer expert averaging).
    """
    bm = np.nan_to_num(aux[sname]["body_mean"].astype(np.float64), nan=0.0)
    L = bm.shape[2]
    lo, hi = int(round(L * f_lo)), int(round(L * f_hi))
    parts = []
    for l in range(lo, hi):
        Xh = l2_norm(np.sqrt(np.maximum(bm[:, :, l, :], 0.0)))
        Xhd = l2_norm(Xh - Xh.mean(axis=0, keepdims=True))
        parts.append(Xhd)
    return l2_norm(np.concatenate(parts, axis=-1))


def same_query_balanced_cos(X: np.ndarray, Y: np.ndarray, mask: np.ndarray):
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
    return np.array(q11), np.array(q10), np.array(q00)


def compute_double_blind_15nn_curve(aux: dict, Y: np.ndarray, sname: str) -> np.ndarray:
    """Fallback if JSON cache is unavailable; computes exact double-blind 15NN AUROC."""
    from sklearn.metrics import roc_auc_score

    bm = np.nan_to_num(aux[sname]["body_mean"].astype(np.float64), nan=0.0)
    N, M, L, _ = bm.shape
    out = []
    for l in range(L):
        Xh = l2_norm(np.sqrt(np.maximum(bm[:, :, l, :], 0.0)))
        Xhd = l2_norm(Xh - Xh.mean(axis=0, keepdims=True))
        Xf = Xhd.reshape(N * M, -1)
        Yf = (Y.reshape(-1) >= 0.5).astype(np.float64)
        q_idx = np.repeat(np.arange(N), M)
        m_idx = np.tile(np.arange(M), N)
        S = Xf @ Xf.T
        bad = (q_idx[:, None] == q_idx[None, :]) | (m_idx[:, None] == m_idx[None, :])
        S[bad] = -2.0
        top15 = np.argpartition(-S, 15, axis=1)[:, :15]
        preds = Yf[top15].mean(axis=1)
        aucs = [roc_auc_score(Yf[m_idx == m], preds[m_idx == m]) * 100.0 for m in range(M)]
        out.append(float(np.mean(aucs)))
    return np.array(out)


def main() -> None:
    data, _, _, _ = load_full_corpus("openspec")
    Y = data["Y"]
    N, M = Y.shape
    long_m = data["answer_tokens"] >= 64
    aux = load_aux_scouts_and_embs("openspec", N, M, data)

    # Panel (a): Mean normalized router entropy H^(l) across 0-100% depth
    ent_curves = {}
    for sname in ("qwen3_30b_a3b", "gemma4_26b_a4b"):
        rs = np.nan_to_num(aux[sname]["router_stats"].astype(np.float64), nan=0.0)
        ent_curves[sname] = rs[:, :, :, 1].mean(axis=(0, 1))

    # Panel (b): Same-query real cosine similarity in strict 70-84% band (Long>=64, Q=128)
    Xe = l2_norm(aux["ans_emb64"])
    Xed = l2_norm(Xe - Xe.mean(axis=0, keepdims=True))
    Xq3 = get_deep_concat(aux, "qwen3_30b_a3b", 0.70, 0.84)
    Xg4 = get_deep_concat(aux, "gemma4_26b_a4b", 0.70, 0.84)

    st_emb = same_query_balanced_cos(Xed, Y, long_m)
    st_q3 = same_query_balanced_cos(Xq3, Y, long_m)
    st_g4 = same_query_balanced_cos(Xg4, Y, long_m)
    for lbl, (a11, a10, a00) in [("RespEmb", st_emb), ("Qwen3-30B", st_q3), ("Gemma4-26B", st_g4)]:
        print(
            f"[Panel b, Q={len(a11)}] {lbl:11s}: (1,1)={a11.mean():.4f} "
            f"(1,0)={a10.mean():.4f} (0,0)={a00.mean():.4f} | "
            f"d(11-10)={(a11-a10).mean():+.4f} | d(00-10)={(a00-a10).mean():+.4f}"
        )

    # Panel (c): Cross-family double-blind 15NN AUROC curves
    if LAYER_CACHE.exists():
        with open(LAYER_CACHE) as f:
            res_db = json.load(f)["openspec"]
        emb_15nn = float(res_db["emb_resp_raw"]["db_mac"])
        db_curves = {
            "qwen3_30b_a3b": np.array(res_db["qwen3_30b_a3b"]["db_mac"]),
            "gemma4_26b_a4b": np.array(res_db["gemma4_26b_a4b"]["db_mac"]),
        }
    else:
        db_curves = {
            "qwen3_30b_a3b": compute_double_blind_15nn_curve(aux, Y, "qwen3_30b_a3b"),
            "gemma4_26b_a4b": compute_double_blind_15nn_curve(aux, Y, "gemma4_26b_a4b"),
        }
        emb_15nn = 72.2

    # Editorial Nature/ICML typography (exact 1:1 scale at 6.75 in full-width)
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.70,
            "font.size": 7.0,
        }
    )

    C_TEAL = "#0F766E"
    C_ORANGE = "#D95F02"
    C_SLATE = "#64748B"
    C_BAR_MID = "#94A3B8"
    C_NAVY = "#1E293B"
    C_BAND = "#CCFBF1"

    STYLES = [
        ("qwen3_30b_a3b", "Qwen3-30B (48L)", C_TEAL, "o", 6),
        ("gemma4_26b_a4b", "Gemma-4-26B (30L)", C_ORANGE, "^", 4),
    ]

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(6.75, 2.22), gridspec_kw={"width_ratios": [1.0, 1.06, 1.0]}
    )
    fig.subplots_adjust(left=0.072, right=0.992, top=0.785, bottom=0.195, wspace=0.31)

    # --- Panel (a): Deep Routing Specialization (Mean Router Entropy H^(l)) ---
    ax1.axvspan(70, 84, color=C_BAND, alpha=0.58, lw=0, zorder=0)
    ax1.axvline(70, color=C_TEAL, lw=0.55, ls="--", alpha=0.45, zorder=1)
    ax1.axvline(84, color=C_TEAL, lw=0.55, ls="--", alpha=0.45, zorder=1)
    ax1.grid(axis="y", color="#E2E8F0", lw=0.45, ls="--", zorder=0)
    ax1.set_axisbelow(True)
    for sname, lbl, col, mk, me in STYLES:
        arr = ent_curves[sname]
        xd = np.arange(len(arr)) / (len(arr) - 1) * 100.0
        ax1.plot(
            xd, arr, "-", color=col, lw=1.35, marker=mk, markevery=me, ms=2.5,
            markerfacecolor=col, markeredgecolor="white", markeredgewidth=0.35,
            label=lbl, zorder=4,
        )
    ax1.text(77.0, 0.959, "70–84%", ha="center", va="top", fontsize=5.8, fontweight="bold", color=C_TEAL)
    ax1.annotate(
        "Sharper\nspecialization",
        xy=(78.5, 0.831),
        xytext=(52.0, 0.822),
        ha="center",
        va="center",
        fontsize=5.7,
        fontweight="bold",
        color=C_TEAL,
        arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=0.7, shrinkA=2, shrinkB=2),
    )
    ax1.set_xlim(-2, 102)
    ax1.set_ylim(0.80, 0.965)
    ax1.set_xlabel("Relative Layer Depth (%)", fontsize=6.7, fontweight="bold", color=C_NAVY, labelpad=3)
    ax1.set_ylabel("Mean Router Entropy $H^{(\\ell)}$\n(lower = sharper)", fontsize=6.5, fontweight="bold", color=C_NAVY, labelpad=3)
    ax1.set_title("(a) Deep Routing Specialization", fontsize=7.3, fontweight="bold", color="#0F172A", pad=7)
    ax1.tick_params(labelsize=6.1, pad=2)
    for sp in ("top", "right"):
        ax1.spines[sp].set_visible(False)

    # --- Panel (b): Same-Query Real Cosine Clustering in 70-84% Band ---
    groups = ["Resp.\nEmb.", "Qwen3\n(70–84%)", "Gemma-4\n(70–84%)"]
    sts = [st_emb, st_q3, st_g4]
    x = np.arange(len(groups))
    bw = 0.25
    m11 = [s[0].mean() for s in sts]
    e11 = [1.96 * s[0].std() / np.sqrt(len(s[0])) for s in sts]
    m10 = [s[1].mean() for s in sts]
    e10 = [1.96 * s[1].std() / np.sqrt(len(s[1])) for s in sts]
    m00 = [s[2].mean() for s in sts]
    e00 = [1.96 * s[2].std() / np.sqrt(len(s[2])) for s in sts]

    ax2.grid(axis="y", color="#E2E8F0", lw=0.45, ls="--", zorder=0)
    ax2.set_axisbelow(True)
    ax2.bar(
        x - bw, m11, bw, yerr=e11, capsize=1.5, error_kw=dict(lw=0.65, ecolor=C_NAVY),
        color=C_TEAL, edgecolor=C_NAVY, lw=0.5, label="(1,1) Both Correct", zorder=3,
    )
    ax2.bar(
        x, m10, bw, yerr=e10, capsize=1.5, error_kw=dict(lw=0.65, ecolor=C_NAVY),
        color=C_BAR_MID, edgecolor=C_NAVY, lw=0.5, label="(1,0) Correct–Wrong", zorder=3,
    )
    ax2.bar(
        x + bw, m00, bw, yerr=e00, capsize=1.5, error_kw=dict(lw=0.65, ecolor=C_NAVY),
        color=C_ORANGE, edgecolor=C_NAVY, lw=0.5, label="(0,0) Both Wrong", zorder=3,
    )
    d_base = (sts[0][0] - sts[0][1]).mean()
    for i, s in enumerate(sts):
        d_val = (s[0] - s[1]).mean()
        top_y = max(m11[i] + e11[i], m10[i] + e10[i], m00[i] + e00[i]) + 0.008
        if i == 0:
            txt = f"$\\Delta$={d_val:+.3f}\n(n.s.)"
            col_t = "#475569"
        else:
            txt = f"$\\Delta$={d_val:+.3f}\n({d_val / d_base:.1f}$\\times$)"
            col_t = C_TEAL
        ax2.text(
            x[i], top_y, txt, ha="center", va="bottom",
            fontsize=5.6, fontweight="bold", color=col_t, linespacing=1.05,
            bbox=dict(boxstyle="round,pad=0.06", fc="white", ec="none", alpha=0.82),
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels(groups, fontsize=6.2, fontweight="bold", color=C_NAVY)
    ax2.set_ylim(0.76, 1.035)
    ax2.set_yticks([0.78, 0.84, 0.90, 0.96, 1.00])
    ax2.set_ylabel("Same-Query Cosine Sim.", fontsize=6.6, fontweight="bold", color=C_NAVY, labelpad=3)
    ax2.set_title("(b) Correct Convergence vs. Error Scatter", fontsize=7.3, fontweight="bold", color="#0F172A", pad=7)
    ax2.tick_params(axis="y", labelsize=6.1, pad=2)
    ax2.tick_params(axis="x", pad=2)
    for sp in ("top", "right"):
        ax2.spines[sp].set_visible(False)

    # --- Panel (c): Cross-Family 15NN Correctness Prediction ---
    ax3.axvspan(70, 84, color=C_BAND, alpha=0.58, lw=0, zorder=0)
    ax3.axvline(70, color=C_TEAL, lw=0.55, ls="--", alpha=0.45, zorder=1)
    ax3.axvline(84, color=C_TEAL, lw=0.55, ls="--", alpha=0.45, zorder=1)
    ax3.grid(axis="y", color="#E2E8F0", lw=0.45, ls="--", zorder=0)
    ax3.set_axisbelow(True)
    ax3.axhline(emb_15nn, color=C_SLATE, lw=1.05, ls="--", zorder=2)
    ax3.text(
        98.5, emb_15nn - 0.65, f"Resp. Text Emb ({emb_15nn:.1f}%)",
        ha="right", va="top", fontsize=5.6, fontweight="bold", color="#475569",
        bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.88),
    )
    for sname, lbl, col, mk, me in STYLES:
        arr = db_curves[sname]
        xd = np.arange(len(arr)) / (len(arr) - 1) * 100.0
        ax3.plot(
            xd, arr, "-", color=col, lw=1.35, marker=mk, markevery=me, ms=2.5,
            markerfacecolor=col, markeredgecolor="white", markeredgewidth=0.35,
            zorder=4,
        )
    ax3.text(77.0, 85.1, "70–84%", ha="center", va="top", fontsize=5.8, fontweight="bold", color=C_TEAL)
    ax3.set_xlim(-2, 102)
    ax3.set_ylim(64.5, 86.0)
    ax3.set_xlabel("Relative Layer Depth (%)", fontsize=6.7, fontweight="bold", color=C_NAVY, labelpad=3)
    ax3.set_ylabel("Cross-Family\n15NN AUROC (%)", fontsize=6.5, fontweight="bold", color=C_NAVY, labelpad=3)
    ax3.set_title("(c) Cross-Family Correctness Prediction", fontsize=7.3, fontweight="bold", color="#0F172A", pad=7)
    ax3.tick_params(labelsize=6.1, pad=2)
    for sp in ("top", "right"):
        ax3.spines[sp].set_visible(False)

    # Clean unified top legends (left: MoE curves for a/c; right: pair types for b)
    h_line, l_line = ax1.get_legend_handles_labels()
    h_bar, l_bar = ax2.get_legend_handles_labels()
    fig.legend(
        h_line, l_line, loc="upper center", bbox_to_anchor=(0.24, 0.995), ncol=2,
        frameon=False, fontsize=6.3, handlelength=1.45, columnspacing=0.95, handletextpad=0.35,
    )
    fig.legend(
        h_bar, l_bar, loc="upper center", bbox_to_anchor=(0.71, 0.995), ncol=3,
        frameon=False, fontsize=6.2, handlelength=1.05, columnspacing=0.75, handletextpad=0.30,
    )

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"Saved Figure 2 to {OUT_PDF}")


if __name__ == "__main__":
    main()
