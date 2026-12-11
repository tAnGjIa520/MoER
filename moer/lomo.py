"""Zero-Label Onboarding of New Models (Section 4.3, Eq. 8).

Onboards an unseen newcomer model without any labeled grades for the newcomer by:
1. Standardizing seen-peer answer routing vectors (clipped to [-12, 12], unit-normalized).
2. Fitting a zero-intercept CV ridge predictor f_Delta mapping pairwise routing vector
   differences (Delta z) between graded peers on the same query to grade differences.
3. Estimating the newcomer's grade on unlabeled probe queries by averaging peer-anchored
   predictions across all graded peers S:
       r_tilde_new(x) = clip_{[0,1]}( (1/|S|) * sum_{m' in S} [r_{m'} + f_Delta(Delta z_{m'})] ).
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from sklearn.linear_model import Ridge

from moer.bank import l2_normalize


class ZeroLabelLOMO:
    """Peer-anchored zero-label grade estimator for unseen newcomer LLMs (Eq. 8)."""

    def __init__(
        self,
        alphas: Sequence[float] = (2.0, 8.0, 25.0, 80.0, 250.0),
        clip_std: float = 12.0,
        slope_bounds: tuple[float, float] = (0.8, 1.5),
    ) -> None:
        self.alphas = tuple(float(a) for a in alphas)
        self.clip_std = float(clip_std)
        self.slope_bounds = slope_bounds

        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.model_: Ridge | None = None
        self.slope_: float = 1.0
        self.best_alpha_: float = 25.0

    def _standardize(self, z: np.ndarray) -> np.ndarray:
        assert self.mean_ is not None and self.std_ is not None
        zs = np.clip((z.astype(np.float32) - self.mean_) / self.std_, -self.clip_std, self.clip_std)
        return l2_normalize(zs)

    @staticmethod
    def _build_pairs(z_std: np.ndarray, grades: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Construct all ordered same-query peer pairs (m1 != m2) on seen models."""
        n_q, m_seen, dim = z_std.shape
        dx_list, dy_list, q_list = [], [], []
        for i in range(m_seen):
            for j in range(m_seen):
                if i == j:
                    continue
                dx_list.append(z_std[:, i, :] - z_std[:, j, :])
                dy_list.append(grades[:, i] - grades[:, j])
                q_list.append(np.arange(n_q, dtype=np.int64))
        return (
            np.concatenate(dx_list, axis=0),
            np.concatenate(dy_list, axis=0),
            np.concatenate(q_list, axis=0),
        )

    def fit(self, z_seen: np.ndarray, grades_seen: np.ndarray) -> "ZeroLabelLOMO":
        """Fit standardization and zero-intercept ridge f_Delta on graded seen peers.

        Args:
            z_seen: Response routing features of seen peers, shape (N_tr, M_seen, D).
            grades_seen: Observed grades of seen peers, shape (N_tr, M_seen).
        """
        z = np.asarray(z_seen, dtype=np.float32)
        y = np.asarray(grades_seen, dtype=np.float64)
        flat = z.reshape(-1, z.shape[-1])
        self.mean_ = flat.mean(axis=0, keepdims=True).astype(np.float32)
        self.std_ = np.maximum(flat.std(axis=0, keepdims=True).astype(np.float32), np.float32(1e-6))

        z_std = self._standardize(z)
        dx, dy, q_ids = self._build_pairs(z_std, y)

        # 3-fold query-grouped CV for alpha and calibration slope
        folds = q_ids % 3
        best_mse = np.inf
        best_alpha = self.alphas[0]
        best_oof = np.zeros_like(dy)

        for alpha in self.alphas:
            oof = np.zeros_like(dy)
            for fk in range(3):
                va = folds == fk
                reg = Ridge(alpha=alpha, fit_intercept=False).fit(dx[~va], dy[~va])
                oof[va] = reg.predict(dx[va])
            mse = float(np.mean((oof - dy) ** 2))
            if mse < best_mse:
                best_mse = mse
                best_alpha = alpha
                best_oof = oof

        self.best_alpha_ = best_alpha
        denom = float(np.dot(best_oof, best_oof))
        raw_slope = float(np.dot(best_oof, dy) / denom) if denom > 1e-12 else 1.0
        self.slope_ = float(np.clip(raw_slope, self.slope_bounds[0], self.slope_bounds[1]))
        self.model_ = Ridge(alpha=self.best_alpha_, fit_intercept=False).fit(dx, dy)
        return self

    def predict_newcomer_grades(
        self,
        z_new_probes: np.ndarray,
        z_seen_probes: np.ndarray,
        grades_seen_probes: np.ndarray,
    ) -> np.ndarray:
        """Estimate newcomer grades r_tilde_new(x) via Eq. (8) using zero newcomer labels.

        Args:
            z_new_probes: Unlabeled newcomer probe response vectors, shape (N_probe, D).
            z_seen_probes: Graded peer response vectors on the same probes, shape (N_probe, M_seen, D).
            grades_seen_probes: Peer grades on the same probes, shape (N_probe, M_seen).

        Returns:
            Estimated newcomer grades of shape (N_probe,) in [0, 1].
        """
        if self.model_ is None:
            raise RuntimeError("ZeroLabelLOMO must be fit before predict_newcomer_grades.")
        z_new = self._standardize(np.asarray(z_new_probes, dtype=np.float32))
        z_peers = self._standardize(np.asarray(z_seen_probes, dtype=np.float32))
        y_peers = np.asarray(grades_seen_probes, dtype=np.float64)

        n_p, m_seen, _ = z_peers.shape
        preds = np.zeros((n_p, m_seen), dtype=np.float64)
        for m in range(m_seen):
            delta_z = z_new - z_peers[:, m, :]
            delta_r = self.slope_ * self.model_.predict(delta_z)
            preds[:, m] = y_peers[:, m] + delta_r
        return np.clip(preds.mean(axis=1), 0.0, 1.0)
