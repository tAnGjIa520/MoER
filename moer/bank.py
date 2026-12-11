"""Offline Routing Bank and zero-label routing geometry (Eqs. 2, 4a, and 5).

Implements:
- Normalized routing Shannon entropy H(p) (Eq. 2)
- Hellinger simplex embedding sqrt(p)
- Step 1 query encoding with coordinate centering & IDF scaling (Eq. 4a)
- Step 2 style debiasing: per-model mean centering + 0-label regularized ZCA whitening (Eq. 5)
- Shared OfflineRoutingBank holding fold-internal statistics without label leakage
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np


def normalize_prob(raw: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Ensure routing probabilities are non-negative and sum to 1 along the last axis."""
    x = np.nan_to_num(np.asarray(raw, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    x = np.maximum(x, 0.0)
    s = x.sum(axis=-1, keepdims=True)
    uniform = np.float32(1.0 / max(x.shape[-1], 1))
    return np.where(s > eps, x / np.maximum(s, eps), uniform)


def hellinger(p: np.ndarray) -> np.ndarray:
    """Map probability simplex distributions onto the Hellinger sphere sqrt(p)."""
    return np.sqrt(np.maximum(normalize_prob(p), np.float32(0.0)))


def l2_normalize(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Row-wise / last-axis L2 unit normalization."""
    arr = np.nan_to_num(np.asarray(x, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    norm = np.linalg.norm(arr, axis=-1, keepdims=True)
    return arr / np.maximum(norm, np.float32(eps))


def normalized_entropy(p: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Normalized Shannon entropy H(p) in [0, 1] (Eq. 2).

    Args:
        p: Routing probabilities with shape (..., E).

    Returns:
        Array of shape (...) where lower values indicate sharper expert specialization.
    """
    probs = normalize_prob(p)
    e = probs.shape[-1]
    if e <= 1:
        return np.zeros(probs.shape[:-1], dtype=np.float32)
    ent = -np.sum(probs * np.log(np.maximum(probs, eps)), axis=-1)
    return (ent / np.log(float(e))).astype(np.float32)


def _fast_top_pca(x_centered: np.ndarray, max_dim: int, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Compute top-k covariance eigenvalues and eigenvectors via exact eigendecomp or randomized SVD."""
    n_obs, dim = x_centered.shape
    k_use = min(max_dim, dim, n_obs)
    if dim <= 768:
        cov = (x_centered.T @ x_centered).astype(np.float64) / max(n_obs, 1)
        evals, evecs = np.linalg.eigh(cov)
        order = np.argsort(evals)[::-1][:k_use]
        return np.maximum(evals[order], 0.0), evecs[:, order].astype(np.float32)

    sub = x_centered if n_obs <= 4500 else x_centered[np.linspace(0, n_obs - 1, 4500, dtype=int)]
    ns = len(sub)
    proj_dim = min(k_use + 24, dim, ns)
    rng = np.random.default_rng(seed)
    omega = rng.standard_normal((dim, proj_dim)).astype(np.float32)
    q_basis, _ = np.linalg.qr(sub @ omega, mode="reduced")
    b_mat = q_basis.T @ sub
    _, singular_vals, vt = np.linalg.svd(b_mat, full_matrices=False)
    evals = (singular_vals[:k_use].astype(np.float64) ** 2) / max(ns, 1)
    evecs = vt[:k_use].T.astype(np.float32)
    return np.maximum(evals, 0.0), evecs


class QueryEncoder:
    """Step 1 query routing encoder (Eq. 4a).

    Concatenates Hellinger prompt (S0) and short-draft (Sk) routing vectors from the
    deeper half (50%-100%) of a frozen MoE, centers coordinates, applies zero-label
    inverse-std IDF scaling (sigma_tr^{-idf_pow}), and L2-normalizes to unit length.
    """

    def __init__(
        self,
        idf_pow: float = 0.80,
        deep_start_frac: float = 0.50,
        eps: float = 1e-6,
    ) -> None:
        self.idf_pow = float(idf_pow)
        self.deep_start_frac = float(deep_start_frac)
        self.eps = float(eps)
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None

    def _concat_hellinger(
        self,
        p_prompt: np.ndarray,
        p_draft: np.ndarray | None = None,
    ) -> np.ndarray:
        """Build raw u(x) = [sqrt(p(S0)), sqrt(p(Sk))] over deep layers l >= L/2.

        Accepts either 3D (N, L, E) layer tensors or pre-flattened 2D (N, D) vectors.
        """
        def _prep(arr: np.ndarray) -> np.ndarray:
            arr = np.asarray(arr, dtype=np.float32)
            if arr.ndim == 3:
                start = int(round(arr.shape[1] * self.deep_start_frac))
                g = hellinger(arr[:, start:, :])
                return g.reshape(arr.shape[0], -1)
            return np.sqrt(np.maximum(arr, np.float32(0.0)))

        parts = [_prep(p_prompt)]
        if p_draft is not None:
            parts.append(_prep(p_draft))
        return parts[0] if len(parts) == 1 else np.concatenate(parts, axis=-1)

    def fit(self, p_prompt: np.ndarray, p_draft: np.ndarray | None = None) -> "QueryEncoder":
        u = self._concat_hellinger(p_prompt, p_draft)
        self.mean_ = u.mean(axis=0, keepdims=True).astype(np.float32)
        std = u.std(axis=0, keepdims=True).astype(np.float32)
        if self.idf_pow > 0.0:
            self.scale_ = np.power(np.maximum(std, np.float32(self.eps)), np.float32(-self.idf_pow))
        else:
            self.scale_ = np.ones_like(std, dtype=np.float32)
        return self

    def transform(self, p_prompt: np.ndarray, p_draft: np.ndarray | None = None) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("QueryEncoder must be fit before transform.")
        u = self._concat_hellinger(p_prompt, p_draft)
        return l2_normalize((u - self.mean_) * self.scale_)

    def fit_transform(self, p_prompt: np.ndarray, p_draft: np.ndarray | None = None) -> np.ndarray:
        return self.fit(p_prompt, p_draft).transform(p_prompt, p_draft)


class ResponseDebiaser:
    """Step 2 style debiasing and zero-label ZCA whitening (Eq. 5).

    Extracts deep-layer [52%, 94%) Hellinger routing patterns over answer body and
    ending tokens (end_16), subtracts each answering model's training-fold mean
    z_bar_m (Obs. 3), applies top-d regularized whitening
        W = (Lambda_d + nu_bar * I)^{-1/2} U_d^T
    fit strictly on unlabeled training responses, and L2-normalizes to unit length.
    """

    def __init__(
        self,
        deep_band: tuple[float, float] = (0.52, 0.94),
        max_dim: int = 320,
        per_model_center: bool = True,
        use_whitening: bool = True,
        seed: int = 42,
    ) -> None:
        self.deep_band = deep_band
        self.max_dim = int(max_dim)
        self.per_model_center = bool(per_model_center)
        self.use_whitening = bool(use_whitening)
        self.seed = int(seed)
        self.mu_models_: np.ndarray | None = None  # (1, M, D) or (1, 1, D)
        self.whitening_: np.ndarray | None = None  # (D, k)

    def _build_hellinger(
        self,
        p_body: np.ndarray,
        p_end16: np.ndarray | None = None,
    ) -> np.ndarray:
        """Build deep Hellinger vector z from (N, M, L, E) or pre-flattened (N, M, D)."""
        def _slice_and_sqrt(arr: np.ndarray) -> np.ndarray:
            arr = np.asarray(arr, dtype=np.float32)
            if arr.ndim == 4:
                n_layers = arr.shape[2]
                lo = int(round(self.deep_band[0] * n_layers))
                hi = max(lo + 1, int(round(self.deep_band[1] * n_layers)))
                g = hellinger(arr[:, :, lo:hi, :])
                return g.reshape(arr.shape[0], arr.shape[1], -1)
            return np.sqrt(np.maximum(arr, np.float32(0.0)))

        parts = [_slice_and_sqrt(p_body)]
        if p_end16 is not None:
            parts.append(_slice_and_sqrt(p_end16))
        return parts[0] if len(parts) == 1 else np.concatenate(parts, axis=-1)

    def fit(
        self,
        p_body: np.ndarray,
        p_end16: np.ndarray | None = None,
    ) -> "ResponseDebiaser":
        """Fit per-model means z_bar_m and zero-label whitening W on unlabeled training answers."""
        z = self._build_hellinger(p_body, p_end16)  # (N_tr, M, D)
        n_tr, m_models, dim = z.shape
        mu = z.mean(axis=0, keepdims=True, dtype=np.float64).astype(np.float32)
        if not self.per_model_center:
            mu = mu.mean(axis=1, keepdims=True).astype(np.float32)
        self.mu_models_ = mu

        if self.use_whitening:
            max_q = max(1, 4500 // max(m_models, 1))
            sub_idx = np.arange(n_tr) if n_tr <= max_q else np.linspace(0, n_tr - 1, max_q, dtype=int)
            xc = (z[sub_idx] - mu).reshape(len(sub_idx) * m_models, dim)
            evals, evecs = _fast_top_pca(xc, self.max_dim, seed=self.seed)
            nu_bar = max(float(evals.mean()), 1e-8)
            inv_sqrt = np.power(evals + nu_bar, -0.5).astype(np.float32)
            self.whitening_ = (evecs * inv_sqrt[None, :]).astype(np.float32)
        else:
            self.whitening_ = None
        return self

    def transform(
        self,
        p_body: np.ndarray,
        p_end16: np.ndarray | None = None,
        model_idx: int | None = None,
    ) -> np.ndarray:
        """Transform full (N, M, ...) batch or single-model (N, ...) responses into z_tilde."""
        if self.mu_models_ is None:
            raise RuntimeError("ResponseDebiaser must be fit before transform.")

        if model_idx is not None:
            # Single candidate model: promote to (N, 1, ...)
            pb = np.asarray(p_body, dtype=np.float32)[:, None, ...]
            pe = None if p_end16 is None else np.asarray(p_end16, dtype=np.float32)[:, None, ...]
            z = self._build_hellinger(pb, pe)[:, 0, :]  # (N, D)
            mu = self.mu_models_[0, 0 if not self.per_model_center else model_idx]
            xc = z - mu[None, :]
            if self.whitening_ is not None:
                xc = xc @ self.whitening_
            return l2_normalize(xc)

        z = self._build_hellinger(p_body, p_end16)  # (N, M, D)
        n_q, m_models, dim = z.shape
        xc = (z - self.mu_models_).reshape(n_q * m_models, dim)
        if self.whitening_ is not None:
            xc = xc @ self.whitening_
            return l2_normalize(xc).reshape(n_q, m_models, -1)
        return l2_normalize(xc).reshape(n_q, m_models, dim)

    def fit_transform(
        self,
        p_body: np.ndarray,
        p_end16: np.ndarray | None = None,
    ) -> np.ndarray:
        return self.fit(p_body, p_end16).transform(p_body, p_end16)

    def transform_unseen_model(
        self,
        p_body_new: np.ndarray,
        p_end16_new: np.ndarray | None = None,
        p_body_probes: np.ndarray | None = None,
        p_end16_probes: np.ndarray | None = None,
    ) -> np.ndarray:
        """Zero-label style centering for an unseen newcomer using its unlabeled probe mean."""
        if self.mu_models_ is None:
            raise RuntimeError("ResponseDebiaser must be fit on seen peers first.")
        pb_new = np.asarray(p_body_new, dtype=np.float32)[:, None, ...]
        pe_new = None if p_end16_new is None else np.asarray(p_end16_new, dtype=np.float32)[:, None, ...]
        z_new = self._build_hellinger(pb_new, pe_new)[:, 0, :]
        if p_body_probes is not None:
            pb_pr = np.asarray(p_body_probes, dtype=np.float32)[:, None, ...]
            pe_pr = None if p_end16_probes is None else np.asarray(p_end16_probes, dtype=np.float32)[:, None, ...]
            mu_new = self._build_hellinger(pb_pr, pe_pr)[:, 0, :].mean(axis=0, keepdims=True)
        else:
            mu_new = z_new.mean(axis=0, keepdims=True)
        xc = z_new - mu_new
        if self.whitening_ is not None:
            xc = xc @ self.whitening_
        return l2_normalize(xc)


@dataclass
class OfflineRoutingBank:
    """Shared Offline Routing Bank M_train (Section 4).

    Stores fold-internal query encodings q_j, style-debiased response encodings z_tilde_j
    for one (Single-MoE) or multiple (Multi-MoE) frozen MoE backbones, historical grades r,
    serving costs c, per-model mean scores r_bar_m, and expected verification costs v_hat_m.
    """

    query_encoder: QueryEncoder
    response_debiasers: list[ResponseDebiaser]
    q_train: np.ndarray                 # (N_tr, D_q)
    z_train_list: list[np.ndarray]      # S x (N_tr, M, D_z)
    grades: np.ndarray                  # (N_tr, M) in [0, 1]
    costs: np.ndarray                   # (N_tr, M) >= 0
    verify_costs_hat: np.ndarray        # (M,) expected verification cost per model
    model_names: list[str] = field(default_factory=list)

    @property
    def n_queries(self) -> int:
        return int(self.grades.shape[0])

    @property
    def n_models(self) -> int:
        return int(self.grades.shape[1])

    @property
    def mean_grades(self) -> np.ndarray:
        return self.grades.mean(axis=0).astype(np.float64)

    @classmethod
    def build(
        cls,
        p_prompt_tr: np.ndarray,
        p_draft_tr: np.ndarray | None,
        resp_body_list_tr: Sequence[np.ndarray],
        resp_end16_list_tr: Sequence[np.ndarray | None] | None,
        grades_tr: np.ndarray,
        costs_tr: np.ndarray,
        verify_costs_tr: np.ndarray | None = None,
        model_names: list[str] | None = None,
        idf_pow: float = 0.80,
        deep_band: tuple[float, float] = (0.52, 0.94),
        max_dim: int = 320,
        per_model_center: bool = True,
        use_whitening: bool = True,
    ) -> "OfflineRoutingBank":
        """Fit all fold-internal statistics strictly on training-fold logs."""
        grades = np.asarray(grades_tr, dtype=np.float64)
        costs = np.asarray(costs_tr, dtype=np.float64)
        n_tr, m_models = grades.shape

        q_enc = QueryEncoder(idf_pow=idf_pow)
        q_train = q_enc.fit_transform(p_prompt_tr, p_draft_tr)

        end_list = (
            [None] * len(resp_body_list_tr)
            if resp_end16_list_tr is None
            else list(resp_end16_list_tr)
        )
        debiasers: list[ResponseDebiaser] = []
        z_train_list: list[np.ndarray] = []
        for pb, pe in zip(resp_body_list_tr, end_list):
            deb = ResponseDebiaser(
                deep_band=deep_band,
                max_dim=max_dim,
                per_model_center=per_model_center,
                use_whitening=use_whitening,
            )
            z_tr = deb.fit_transform(pb, pe)
            debiasers.append(deb)
            z_train_list.append(z_tr)

        if verify_costs_tr is None:
            v_hat = np.zeros(m_models, dtype=np.float64)
        else:
            v_arr = np.asarray(verify_costs_tr, dtype=np.float64)
            v_hat = v_arr.mean(axis=0) if v_arr.ndim == 2 else v_arr.reshape(m_models)

        names = model_names or [f"model_{i}" for i in range(m_models)]
        return cls(
            query_encoder=q_enc,
            response_debiasers=debiasers,
            q_train=q_train,
            z_train_list=z_train_list,
            grades=grades,
            costs=costs,
            verify_costs_hat=v_hat,
            model_names=names,
        )
