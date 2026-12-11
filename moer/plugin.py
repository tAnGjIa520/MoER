"""MoE-Router Plug-In (Section 4.1 & Appendix B.3, Eqs. 3, 9, and 11).

Replaces prompt text embeddings in any existing predictive LLM router with compact
frozen MoE query routing patterns [g_0^(l), g_k^(l), Delta g^(l)], weighted via
linear CKA against training-fold quality/cost targets and compressed via SVD.
"""

from __future__ import annotations

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import Ridge

from moer.bank import hellinger, l2_normalize, normalized_entropy


def _linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    """Fast linear centered kernel alignment between (N, d) features and (N, M) targets."""
    xc = x.astype(np.float64) - x.mean(axis=0, keepdims=True)
    yc = y.astype(np.float64) - y.mean(axis=0, keepdims=True)
    xy = xc.T @ yc
    num = float(np.sum(xy * xy))
    xx = xc.T @ xc
    yy = yc.T @ yc
    den = float(np.sqrt(max(np.sum(xx * xx) * np.sum(yy * yy), 1e-18)))
    return max(num / den, 0.0)


class MoEPlugInEncoder:
    """Section 4.1 zero-embedding query representation builder phi_q(x) -> SVD features."""

    def __init__(self, svd_dim: int = 160, seed: int = 42) -> None:
        self.svd_dim = int(svd_dim)
        self.seed = int(seed)
        self.w_g0_: np.ndarray | None = None
        self.w_gk_: np.ndarray | None = None
        self.w_dg_: np.ndarray | None = None
        self.svd_: TruncatedSVD | None = None

    def _layer_blocks(
        self,
        p_prompt: np.ndarray,
        p_draft: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute Hellinger g_0, g_k, Delta g = g_k - g_0, and summary stats s_q(x)."""
        g0 = hellinger(p_prompt)  # (N, L, E)
        gk = hellinger(p_draft)   # (N, L, E)
        dg = gk - g0
        h0 = normalized_entropy(p_prompt)  # (N, L)
        hk = normalized_entropy(p_draft)   # (N, L)
        shift_norm = np.linalg.norm(dg, axis=-1)  # (N, L)
        sq = np.concatenate([h0, hk, shift_norm], axis=-1).astype(np.float32)
        return g0, gk, dg, sq

    def _assemble(self, g0: np.ndarray, gk: np.ndarray, dg: np.ndarray, sq: np.ndarray) -> np.ndarray:
        assert self.w_g0_ is not None and self.w_gk_ is not None and self.w_dg_ is not None
        n = g0.shape[0]
        b0 = (g0 * np.sqrt(self.w_g0_)[None, :, None]).reshape(n, -1)
        bk = (gk * np.sqrt(self.w_gk_)[None, :, None]).reshape(n, -1)
        bd = (dg * np.sqrt(self.w_dg_)[None, :, None]).reshape(n, -1)
        return np.concatenate([b0, bk, bd, sq], axis=-1).astype(np.float32)

    def fit(
        self,
        p_prompt_tr: np.ndarray,
        p_draft_tr: np.ndarray,
        targets_tr: np.ndarray,
    ) -> "MoEPlugInEncoder":
        """Fit CKA layer weights and SVD compression strictly inside the training fold."""
        g0, gk, dg, sq = self._layer_blocks(p_prompt_tr, p_draft_tr)
        n_layers = g0.shape[1]
        y = np.asarray(targets_tr, dtype=np.float64)
        if y.ndim == 1:
            y = y[:, None]

        w0 = np.array([_linear_cka(g0[:, l, :], y) for l in range(n_layers)], dtype=np.float32)
        wk = np.array([_linear_cka(gk[:, l, :], y) for l in range(n_layers)], dtype=np.float32)
        wd = np.array([_linear_cka(dg[:, l, :], y) for l in range(n_layers)], dtype=np.float32)
        self.w_g0_ = w0 / max(float(w0.mean()), 1e-6)
        self.w_gk_ = wk / max(float(wk.mean()), 1e-6)
        self.w_dg_ = wd / max(float(wd.mean()), 1e-6)

        phi = self._assemble(g0, gk, dg, sq)
        k = min(self.svd_dim, phi.shape[0] - 1, phi.shape[1] - 1)
        if k >= 1:
            self.svd_ = TruncatedSVD(n_components=k, random_state=self.seed).fit(phi)
        else:
            self.svd_ = None
        return self

    def transform(self, p_prompt: np.ndarray, p_draft: np.ndarray) -> np.ndarray:
        """Return compact L2-normalized MoE query embeddings ready to drop into any base router."""
        g0, gk, dg, sq = self._layer_blocks(p_prompt, p_draft)
        phi = self._assemble(g0, gk, dg, sq)
        if self.svd_ is not None:
            phi = self.svd_.transform(phi)
        return l2_normalize(phi)

    def fit_transform(
        self,
        p_prompt_tr: np.ndarray,
        p_draft_tr: np.ndarray,
        targets_tr: np.ndarray,
    ) -> np.ndarray:
        return self.fit(p_prompt_tr, p_draft_tr, targets_tr).transform(p_prompt_tr, p_draft_tr)


class JensenCostHead:
    """Jensen-corrected log-cost estimator (Appendix B.3, Eq. 11).

    Predicts scaled log cost mu_hat_m(x) ~= log(1 + c_m / c_sc) via ridge regression and
    inverts with the log-normal residual variance correction:
        c_hat_m(x) = rho_m * c_sc * (exp(mu_hat_m(x) + 0.5 * sigma_hat_m^2) - 1)_+.
    """

    def __init__(self, alpha: float = 10.0) -> None:
        self.alpha = float(alpha)
        self.c_sc_: float = 1.0
        self.reg_: Ridge | None = None
        self.sigma2_: np.ndarray | None = None
        self.rho_: np.ndarray | None = None

    def fit(self, x_tr: np.ndarray, costs_tr: np.ndarray) -> "JensenCostHead":
        c = np.maximum(np.asarray(costs_tr, dtype=np.float64), 0.0)
        pos = c[c > 0]
        self.c_sc_ = float(np.median(pos)) if len(pos) > 0 else 1.0
        y_log = np.log1p(c / self.c_sc_)
        self.reg_ = Ridge(alpha=self.alpha).fit(x_tr, y_log)
        mu_tr = self.reg_.predict(x_tr)
        resid = y_log - mu_tr
        self.sigma2_ = np.clip(np.var(resid, axis=0), 0.0, 2.5)
        raw_pred = self.c_sc_ * np.maximum(np.expm1(mu_tr + 0.5 * self.sigma2_[None, :]), 0.0)
        self.rho_ = np.clip(c.mean(axis=0) / np.maximum(raw_pred.mean(axis=0), 1e-12), 0.5, 2.0)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        if self.reg_ is None or self.sigma2_ is None or self.rho_ is None:
            raise RuntimeError("JensenCostHead must be fit before predict.")
        mu = self.reg_.predict(x)
        raw = self.c_sc_ * np.maximum(np.expm1(mu + 0.5 * self.sigma2_[None, :]), 0.0)
        return np.maximum(raw * self.rho_[None, :], 0.0)
