"""Evaluation metrics for cost-aware LLM routing and cascading (Section 5.1).

Implements:
- Upper concave Pareto frontier A(c)
- AIQ: normalized area under A(c) on [c_lo, c_BS]
- Score@BS: A(c_BS)
- Sav95%: cost reduction relative to Best-Single at 0.95 * a_BS
- Within-model ranking AUROC (ML-AUROC / VerAUC)
- Paired query-level bootstrap confidence intervals
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from sklearn.metrics import roc_auc_score

from moer.cascade import CascadePolicy, MoERCascade


def compute_pareto_frontier(costs: Sequence[float], scores: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    """Compute monotone upper concave Pareto envelope A(c) over (cost, score) operating points."""
    c_arr = np.asarray(costs, dtype=np.float64)
    s_arr = np.asarray(scores, dtype=np.float64)
    order = np.argsort(c_arr, kind="mergesort")
    c_s, s_s = c_arr[order], s_arr[order]

    # Step 1: non-decreasing upper envelope
    env_c: list[float] = []
    env_s: list[float] = []
    best_s = -np.inf
    for ci, si in zip(c_s, s_s):
        if si > best_s + 1e-12:
            if env_c and abs(ci - env_c[-1]) <= 1e-12:
                env_s[-1] = si
            else:
                env_c.append(float(ci))
                env_s.append(float(si))
            best_s = si

    # Step 2: upper concave hull (allowing randomized mixtures of policies)
    hull_c: list[float] = []
    hull_s: list[float] = []
    for ci, si in zip(env_c, env_s):
        while len(hull_c) >= 2:
            c1, s1 = hull_c[-2], hull_s[-2]
            c2, s2 = hull_c[-1], hull_s[-1]
            # Remove middle point if slope (c2->ci) >= slope (c1->c2)
            if (s2 - s1) * (ci - c2) <= (si - s2) * (c2 - c1) + 1e-15:
                hull_c.pop()
                hull_s.pop()
            else:
                break
        hull_c.append(ci)
        hull_s.append(si)

    return np.asarray(hull_c, dtype=np.float64), np.asarray(hull_s, dtype=np.float64)


def _eval_frontier(hull_c: np.ndarray, hull_s: np.ndarray, c_query: float) -> float:
    if len(hull_c) == 0:
        return 0.0
    if c_query <= hull_c[0]:
        return float(hull_s[0])
    if c_query >= hull_c[-1]:
        return float(hull_s[-1])
    return float(np.interp(c_query, hull_c, hull_s))


def score_at_budget(hull_c: np.ndarray, hull_s: np.ndarray, budget: float) -> float:
    """Evaluate A(budget), e.g., Score@BS when budget = c_BS."""
    return _eval_frontier(hull_c, hull_s, float(budget))


def aiq(hull_c: np.ndarray, hull_s: np.ndarray, c_lo: float, c_bs: float, n_grid: int = 512) -> float:
    """Normalized area under the cost-score frontier A(c) on [c_lo, c_bs]."""
    if c_bs <= c_lo + 1e-12:
        return _eval_frontier(hull_c, hull_s, c_bs)
    grid = np.linspace(c_lo, c_bs, n_grid)
    vals = np.interp(grid, hull_c, hull_s, left=hull_s[0], right=hull_s[-1])
    area = float(np.trapezoid(vals, grid) if hasattr(np, "trapezoid") else np.trapz(vals, grid))
    return area / (c_bs - c_lo)


def sav95(hull_c: np.ndarray, hull_s: np.ndarray, a_bs: float, c_bs: float) -> float | None:
    """Cost saved (%) relative to Best-Single at 0.95 * a_BS (None if target unreached)."""
    target = 0.95 * float(a_bs)
    if len(hull_s) == 0 or hull_s[-1] < target - 1e-12 or c_bs <= 0.0:
        return None
    if hull_s[0] >= target:
        c_req = float(hull_c[0])
    else:
        idx = int(np.searchsorted(hull_s, target, side="left"))
        s0, s1 = hull_s[idx - 1], hull_s[idx]
        c0, c1 = hull_c[idx - 1], hull_c[idx]
        frac = (target - s0) / max(s1 - s0, 1e-12)
        c_req = float(c0 + frac * (c1 - c0))
    return max(0.0, 100.0 * (1.0 - c_req / float(c_bs)))


def within_model_auroc(scores: np.ndarray, grades: np.ndarray, threshold: float = 0.5) -> float:
    """Mean within-model AUROC across all candidate models (ML-AUROC or VerAUC)."""
    s = np.asarray(scores, dtype=np.float64)
    y = (np.asarray(grades, dtype=np.float64) >= threshold).astype(int)
    aucs: list[float] = []
    for m in range(y.shape[1]):
        if len(np.unique(y[:, m])) >= 2:
            aucs.append(float(roc_auc_score(y[:, m], s[:, m])))
    return float(np.mean(aucs)) if aucs else 0.5


def paired_bootstrap_ci(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    n_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Paired query-level bootstrap CI for mean(scores_a - scores_b)."""
    diff = np.asarray(scores_a, dtype=np.float64) - np.asarray(scores_b, dtype=np.float64)
    n = len(diff)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot = diff[idx].mean(axis=1)
    lo = float(np.quantile(boot, alpha / 2.0))
    hi = float(np.quantile(boot, 1.0 - alpha / 2.0))
    return float(diff.mean()), lo, hi


def evaluate_cascade_grid(
    p_step1: np.ndarray,
    c_step1: np.ndarray,
    p_verify: np.ndarray,
    grades_true: np.ndarray,
    costs_true: np.ndarray,
    verify_costs_true: np.ndarray,
    verify_costs_hat: np.ndarray,
    max_hops: int = 3,
) -> dict[str, float | None | np.ndarray]:
    """Sweep the canonical Table 7 policy grid and return AIQ, Score@BS, Sav95%, and frontier."""
    mean_scores = grades_true.mean(axis=0)
    mean_costs = costs_true.mean(axis=0)
    bs_idx = int(np.argmax(mean_scores))
    a_bs, c_bs = float(mean_scores[bs_idx]), float(mean_costs[bs_idx])
    c_lo = float(mean_costs.min())
    c_scale = max(c_bs, 1e-8)

    pts_c: list[float] = []
    pts_s: list[float] = []

    # Query-only frontier (T=1)
    lam_q = np.concatenate([[0.0], np.geomspace(1e-4, 1e3, 60)]) / c_scale
    for l1 in lam_q:
        pol = CascadePolicy(lam1=float(l1), lam2=0.0, lam3=0.0, theta1=0.0, theta2=0.0, max_hops=1)
        res = MoERCascade.run_policy(p_step1, c_step1, p_verify, grades_true, costs_true, verify_costs_true, verify_costs_hat, pol)
        pts_c.append(float(res["cost"]))
        pts_s.append(float(res["score"]))

    if max_hops >= 2:
        lam1_grid = np.concatenate([[0.0], np.geomspace(5e-3, 25.0, 12)]) / c_scale
        rho_lams = (0.0, 0.15, 0.40, 0.80)
        theta1s = (0.45, 0.58, 0.68, 0.76, 0.83, 0.89, 0.94, 0.98)
        rho_thetas = (0.60, 0.80, 0.95) if max_hops >= 3 else (0.0,)
        tau_skips = (0.88, 0.96, 1.01)
        for l1 in lam1_grid:
            for rl in rho_lams:
                l2 = rl * l1
                l3 = 0.15 * l2
                for t1 in theta1s:
                    for rt in rho_thetas:
                        t2 = rt * t1
                        for ts in tau_skips:
                            pol = CascadePolicy(
                                lam1=float(l1),
                                lam2=float(l2),
                                lam3=float(l3),
                                theta1=float(t1),
                                theta2=float(t2),
                                tau_skip=float(ts),
                                max_hops=max_hops,
                            )
                            res = MoERCascade.run_policy(
                                p_step1, c_step1, p_verify, grades_true, costs_true, verify_costs_true, verify_costs_hat, pol
                            )
                            pts_c.append(float(res["cost"]))
                            pts_s.append(float(res["score"]))

    hull_c, hull_s = compute_pareto_frontier(pts_c, pts_s)
    return {
        "best_single_score": 100.0 * a_bs,
        "best_single_cost": c_bs,
        "ver_auc": 100.0 * within_model_auroc(p_verify, grades_true),
        "aiq": 100.0 * aiq(hull_c, hull_s, c_lo, c_bs),
        "score_at_bs": 100.0 * score_at_budget(hull_c, hull_s, c_bs),
        "sav95": sav95(hull_c, hull_s, a_bs, c_bs),
        "hull_costs": hull_c,
        "hull_scores": hull_s,
    }
