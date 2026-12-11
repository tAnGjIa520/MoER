"""Standalone MoER 3-Hop Cascade (Section 4.2, Algorithm 1, Eqs. 3, 4b, 6, and 7).

Implements:
- Step 1: Training-free Nadaraya-Watson query retrieval (Eq. 4b) & initial dispatch (Eq. 3)
- Step 2:
    * SingleKernelVerifier: 0-HP closed-form single-kernel verifier (Eq. 6; Single-MoE & Multi-MoE)
    * NadarayaWatsonVerifier: 100% training-free self-tuning local-scale kNN verifier (MoER-NW)
    * LinearVerifier: Default L2 logistic regression verifier (MoER-Linear)
- Step 3: Progressive 3-hop cascade A -> B -> C with confidence bypass & realized billing (Eq. 7, Alg. 1)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression

from moer.bank import OfflineRoutingBank, l2_normalize


def _clip_logit(p: np.ndarray, eps: float = 1e-3) -> np.ndarray:
    return logit(np.clip(p, eps, 1.0 - eps))


def _safe_cholesky_solve(a_mat: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    a_sym = 0.5 * (a_mat + a_mat.T)
    eye = np.eye(a_sym.shape[0], dtype=np.float64)
    for jitter in (1e-3, 1e-2, 1e-1, 1.0):
        try:
            return cho_solve(cho_factor(a_sym + jitter * eye, overwrite_a=False), rhs)
        except np.linalg.LinAlgError:
            continue
    return np.linalg.lstsq(a_sym + 1e-2 * eye, rhs, rcond=None)[0]


class QueryRetriever:
    """Step 1 training-free Nadaraya-Watson query retrieval (Eq. 4b & Eq. 3)."""

    def __init__(self, tau_q: float = 0.08) -> None:
        if tau_q <= 0.0:
            raise ValueError("tau_q must be strictly positive.")
        self.tau_q = float(tau_q)

    def predict(
        self,
        q_query: np.ndarray,
        q_bank: np.ndarray,
        grades_bank: np.ndarray,
        costs_bank: np.ndarray,
        exclude_self: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Estimate (p_hat^(0)_m(x), c_hat_m(x)) for each query and candidate model."""
        q_query = np.asarray(q_query, dtype=np.float32)
        q_bank = np.asarray(q_bank, dtype=np.float32)
        sim = (q_query @ q_bank.T).astype(np.float64) / self.tau_q
        if exclude_self and sim.shape[0] == sim.shape[1]:
            np.fill_diagonal(sim, -1e9)
        sim = sim - sim.max(axis=1, keepdims=True)
        w = np.exp(np.clip(sim, -50.0, 0.0))
        w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
        p_hat = w @ np.asarray(grades_bank, dtype=np.float64)
        c_hat = w @ np.asarray(costs_bank, dtype=np.float64)
        return np.clip(p_hat, 0.0, 1.0), np.maximum(c_hat, 0.0)

    @staticmethod
    def select_initial(
        p_hat: np.ndarray,
        c_hat: np.ndarray,
        lam1: float,
    ) -> np.ndarray:
        """Eq. (3): m_1 = argmax_m [p_hat_m(x) - lam1 * c_hat_m(x)]."""
        return np.argmax(p_hat - float(lam1) * c_hat, axis=-1)


class SingleKernelVerifier:
    """Zero-tuned-hyperparameter single-kernel answer verifier (Eq. 6).

    Kernel:
        K_j = (1 + exp(-gamma_q * ||q - q_j||_2)) * exp(-gamma_r * ||z_tilde - z_tilde_j||_2)
    with canonical median Euclidean bandwidths (gamma_q = 1 / median(d_q),
    gamma_r = 1 / median(d_r)) and ridge regularization lam_reg = 1.0.
    For Multi-MoE, response similarities are averaged across backbones inside ||z - z_j||_2
    with zero extra parameters.
    """

    def __init__(
        self,
        m_landmarks: int = 1600,
        lam_reg: float = 1.0,
        use_query_factor: bool = True,
        gamma_r: float | str = "median",
        gamma_q: float | str = "median",
        seed: int = 42,
    ) -> None:
        self.m_landmarks = int(m_landmarks)
        self.lam_reg = float(lam_reg)
        self.use_query_factor = bool(use_query_factor)
        self.gamma_r_spec = gamma_r
        self.gamma_q_spec = gamma_q
        self.seed = int(seed)

        self.alpha_: np.ndarray | None = None
        self.r_bar_m_: np.ndarray | None = None
        self.gamma_r_: float = 1.0
        self.gamma_q_: float = 1.0
        self.q_land_: np.ndarray | None = None
        self.z_land_list_: list[np.ndarray] = []

    def _select_landmarks(self, n_tr: int, m_models: int) -> np.ndarray:
        n_obs = n_tr * m_models
        m_u = min(self.m_landmarks, n_obs)
        if n_obs <= m_u:
            return np.arange(n_obs, dtype=np.int64)
        rng = np.random.default_rng(self.seed)
        per_m = max(1, m_u // m_models)
        idx_parts = [
            rng.choice(n_tr, size=min(per_m, n_tr), replace=False) * m_models + m
            for m in range(m_models)
        ]
        return np.sort(np.concatenate(idx_parts)).astype(np.int64)

    def _pairwise_resp_dist(
        self,
        z_query_list: Sequence[np.ndarray],
        z_land_list: Sequence[np.ndarray],
    ) -> np.ndarray:
        inv_s = np.float32(1.0 / len(z_query_list))
        sim = np.zeros((z_query_list[0].shape[0], z_land_list[0].shape[0]), dtype=np.float32)
        for zq, zl in zip(z_query_list, z_land_list):
            sim += inv_s * (zq.astype(np.float32) @ zl.T.astype(np.float32))
        return np.sqrt(np.maximum(np.float32(2.0) - np.float32(2.0) * sim, np.float32(0.0)))

    def fit(
        self,
        z_train_list: Sequence[np.ndarray],
        grades_train: np.ndarray,
        q_train: np.ndarray | None = None,
        return_oof: bool = False,
    ) -> "SingleKernelVerifier" | tuple["SingleKernelVerifier", np.ndarray]:
        """Fit closed-form kernel weights alpha_j strictly on training-fold data.

        Args:
            z_train_list: List of S arrays, each of shape (N_tr, M, D_s).
            grades_train: Ground-truth grades of shape (N_tr, M).
            q_train: Optional normalized query vectors of shape (N_tr, D_q).
            return_oof: If True, also return query-grouped 5-fold block-Gram OOF predictions.
        """
        y_tr = np.asarray(grades_train, dtype=np.float64)
        n_tr, m_models = y_tr.shape
        n_obs = n_tr * m_models
        land = self._select_landmarks(n_tr, m_models)
        m_u = len(land)

        z_flat_list = [np.asarray(z, dtype=np.float32).reshape(n_obs, -1) for z in z_train_list]
        self.z_land_list_ = [zf[land] for zf in z_flat_list]
        dr_tr = self._pairwise_resp_dist(z_flat_list, self.z_land_list_)

        dr_ll = dr_tr[land, :]
        med_r = float(np.median(dr_ll[dr_ll > 1e-4])) if np.any(dr_ll > 1e-4) else 1.0
        self.gamma_r_ = (1.0 / med_r) if self.gamma_r_spec == "median" else float(self.gamma_r_spec)
        k_tr = np.exp(np.float32(-self.gamma_r_) * dr_tr)

        if self.use_query_factor and q_train is not None:
            qt = np.asarray(q_train, dtype=np.float32)
            self.q_land_ = qt[land // m_models]
            dq_tr = np.sqrt(np.maximum(np.float32(2.0) - np.float32(2.0) * (qt @ self.q_land_.T), np.float32(0.0)))
            dq_ll = dq_tr[land // m_models, :]
            med_q = float(np.median(dq_ll[dq_ll > 1e-4])) if np.any(dq_ll > 1e-4) else 1.0
            self.gamma_q_ = (1.0 / med_q) if self.gamma_q_spec == "median" else float(self.gamma_q_spec)
            kq_tr = np.repeat(np.exp(np.float32(-self.gamma_q_) * dq_tr), m_models, axis=0)
            k_tr = (np.float32(1.0) + kq_tr) * k_tr
        else:
            self.q_land_ = None

        self.r_bar_m_ = y_tr.mean(axis=0, keepdims=True)
        y_res = (y_tr - self.r_bar_m_).reshape(n_obs).astype(np.float64)

        k_ll = k_tr[land, :].astype(np.float64)
        k_ll = 0.5 * (k_ll + k_ll.T)
        gram = np.zeros((m_u, m_u), dtype=np.float64)
        rhs = np.zeros(m_u, dtype=np.float64)
        for s0 in range(0, n_obs, 4096):
            e0 = min(n_obs, s0 + 4096)
            blk = k_tr[s0:e0].astype(np.float64)
            gram += blk.T @ blk
            rhs += blk.T @ y_res[s0:e0]
        gram = 0.5 * (gram + gram.T)

        self.alpha_ = _safe_cholesky_solve(gram + self.lam_reg * k_ll, rhs)

        if not return_oof:
            return self

        q_folds = np.arange(n_tr) % 5
        qf_flat = np.repeat(q_folds, m_models)
        p_oof = np.zeros((n_tr, m_models), dtype=np.float64)
        for fk in range(5):
            va_q = q_folds == fk
            va_f = qf_flat == fk
            rb_f = y_tr[~va_q].mean(axis=0, keepdims=True)
            yc_f = (y_tr - rb_f).reshape(n_obs).astype(np.float64)
            kv = k_tr[va_f].astype(np.float64)
            gram_f = gram - (kv.T @ kv)
            rhs_f = np.zeros(m_u, dtype=np.float64)
            tr_idx = np.flatnonzero(~va_f)
            for s0 in range(0, len(tr_idx), 4096):
                sl = tr_idx[s0 : s0 + 4096]
                rhs_f += k_tr[sl].astype(np.float64).T @ yc_f[sl]
            alpha_f = _safe_cholesky_solve(gram_f + self.lam_reg * k_ll, rhs_f)
            p_oof[va_q] = np.clip((kv @ alpha_f).reshape(-1, m_models) + rb_f, 0.0, 1.0)
        return self, p_oof

    def predict(
        self,
        z_test_list: Sequence[np.ndarray],
        q_test: np.ndarray | None = None,
        model_idx: int | None = None,
        fallback_mean: float | None = None,
    ) -> np.ndarray:
        """Predict verification score P_hat(x, m, y_m) in [0, 1] (Eq. 6).

        Supports both batched (N_te, M, D_s) evaluation and single-model (N_te, D_s)
        online verification (passing `model_idx`, or `fallback_mean` for unseen newcomers).
        """
        if self.alpha_ is None or self.r_bar_m_ is None:
            raise RuntimeError("SingleKernelVerifier must be fit before predict.")

        single_mode = z_test_list[0].ndim == 2
        if single_mode:
            n_te = z_test_list[0].shape[0]
            z_flat = [np.asarray(z, dtype=np.float32) for z in z_test_list]
            dr = self._pairwise_resp_dist(z_flat, self.z_land_list_)
            k_te = np.exp(np.float32(-self.gamma_r_) * dr)
            if self.use_query_factor and self.q_land_ is not None and q_test is not None:
                qe = np.asarray(q_test, dtype=np.float32)
                dq = np.sqrt(np.maximum(np.float32(2.0) - np.float32(2.0) * (qe @ self.q_land_.T), np.float32(0.0)))
                k_te = (np.float32(1.0) + np.exp(np.float32(-self.gamma_q_) * dq)) * k_te
            if model_idx is not None:
                base = float(self.r_bar_m_[0, model_idx])
            elif fallback_mean is not None:
                base = float(fallback_mean)
            else:
                base = float(self.r_bar_m_.mean())
            return np.clip((k_te @ self.alpha_.astype(np.float32)).astype(np.float64) + base, 0.0, 1.0)

        n_te, m_models = z_test_list[0].shape[:2]
        z_flat = [np.asarray(z, dtype=np.float32).reshape(n_te * m_models, -1) for z in z_test_list]
        dr = self._pairwise_resp_dist(z_flat, self.z_land_list_)
        k_te = np.exp(np.float32(-self.gamma_r_) * dr)
        if self.use_query_factor and self.q_land_ is not None and q_test is not None:
            qe = np.asarray(q_test, dtype=np.float32)
            dq = np.sqrt(np.maximum(np.float32(2.0) - np.float32(2.0) * (qe @ self.q_land_.T), np.float32(0.0)))
            kq = np.repeat(np.exp(np.float32(-self.gamma_q_) * dq), m_models, axis=0)
            k_te = (np.float32(1.0) + kq) * k_te
        scores = (k_te @ self.alpha_.astype(np.float32)).astype(np.float64).reshape(n_te, m_models) + self.r_bar_m_
        return np.clip(scores, 0.0, 1.0)


class NadarayaWatsonVerifier:
    """100% training-free MoER-NW verifier (Zelnik-Manor & Perona local scale + Bayes shift)."""

    def __init__(self, k_neighbors: int = 32, self_tune: bool = True, tau: float = 0.08) -> None:
        self.k_neighbors = int(k_neighbors)
        self.self_tune = bool(self_tune)
        self.tau = float(tau)
        self.z_bank_list_: list[np.ndarray] = []
        self.grades_bank_: np.ndarray | None = None

    def fit(self, z_train_list: Sequence[np.ndarray], grades_train: np.ndarray) -> "NadarayaWatsonVerifier":
        self.z_bank_list_ = [np.asarray(z, dtype=np.float32) for z in z_train_list]
        self.grades_bank_ = np.asarray(grades_train, dtype=np.float32)
        return self

    def _vote(self, score: np.ndarray, y_vec: np.ndarray) -> np.ndarray:
        n_cols = score.shape[1]
        k_use = min(self.k_neighbors, n_cols)
        idx = np.argpartition(score, n_cols - k_use, axis=1)[:, -k_use:]
        rows = np.arange(score.shape[0])[:, None]
        sv = score[rows, idx]
        if self.self_tune:
            sv_sorted = np.sort(sv, axis=1)[:, ::-1]
            tau_loc = np.maximum(sv_sorted[:, 0:1] - sv_sorted[:, k_use // 2 : k_use // 2 + 1], np.float32(1e-3))
            logits = (sv - sv_sorted[:, 0:1]) / tau_loc
        else:
            logits = (sv - sv.max(axis=1, keepdims=True)) / np.float32(self.tau)
        w = np.exp(np.clip(logits, -40.0, 0.0))
        w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
        return np.sum(w * y_vec[idx], axis=1).astype(np.float64)

    def predict(self, z_test_list: Sequence[np.ndarray]) -> np.ndarray:
        if self.grades_bank_ is None:
            raise RuntimeError("NadarayaWatsonVerifier must be fit before predict.")
        n_tr, m_models = self.grades_bank_.shape
        n_te = z_test_list[0].shape[0]
        n_bank = n_tr * m_models
        inv_s = np.float32(1.0 / len(self.z_bank_list_))

        y_flat = self.grades_bank_.reshape(n_bank)
        logit_shift = _clip_logit(self.grades_bank_.mean(axis=0, keepdims=True)) - _clip_logit(
            np.array([[float(self.grades_bank_.mean())]])
        )
        z_flat_bank = [z.reshape(n_bank, -1) for z in self.z_bank_list_]

        p_all = np.zeros((n_te, m_models), dtype=np.float64)
        for s0 in range(0, n_te, 128):
            e0 = min(n_te, s0 + 128)
            bs = e0 - s0
            sim = np.zeros((bs * m_models, n_bank), dtype=np.float32)
            for zb, zq in zip(z_flat_bank, z_test_list):
                sim += inv_s * (zq[s0:e0].reshape(bs * m_models, -1) @ zb.T)
            p_raw = self._vote(sim, y_flat).reshape(bs, m_models)
            p_all[s0:e0] = expit(_clip_logit(p_raw) + logit_shift)

        p_same = np.zeros((n_te, m_models), dtype=np.float64)
        for m in range(m_models):
            sim_m = np.zeros((n_te, n_tr), dtype=np.float32)
            for zb, zq in zip(self.z_bank_list_, z_test_list):
                sim_m += inv_s * (zq[:, m] @ zb[:, m].T)
            p_same[:, m] = self._vote(sim_m, self.grades_bank_[:, m])

        return 0.5 * p_same + 0.5 * p_all


class LinearVerifier:
    """Default L2 logistic regression verifier on [z_tilde, one-hot(m)] (MoER-Linear)."""

    def __init__(self, c_reg: float = 1.0) -> None:
        self.c_reg = float(c_reg)
        self.clf_: LogisticRegression | None = None
        self.n_models_: int = 0

    def _featurize(self, z_list: Sequence[np.ndarray]) -> np.ndarray:
        z = l2_normalize(np.concatenate(z_list, axis=-1)) if len(z_list) > 1 else np.asarray(z_list[0], dtype=np.float32)
        n_q, m_models = z.shape[:2]
        oh = np.tile(np.eye(m_models, dtype=np.float32)[None, :, :], (n_q, 1, 1))
        return np.concatenate([z, oh], axis=-1).reshape(n_q * m_models, -1)

    def fit(self, z_train_list: Sequence[np.ndarray], grades_train: np.ndarray) -> "LinearVerifier":
        self.n_models_ = int(grades_train.shape[1])
        x = self._featurize(z_train_list)
        y = (np.asarray(grades_train).reshape(-1) >= 0.5).astype(int)
        self.clf_ = LogisticRegression(C=self.c_reg, solver="lbfgs", max_iter=250).fit(x, y)
        return self

    def predict(self, z_test_list: Sequence[np.ndarray]) -> np.ndarray:
        if self.clf_ is None:
            raise RuntimeError("LinearVerifier must be fit before predict.")
        n_te = z_test_list[0].shape[0]
        x = self._featurize(z_test_list)
        return self.clf_.predict_proba(x)[:, 1].reshape(n_te, self.n_models_)


@dataclass(frozen=True)
class CascadePolicy:
    """Threshold configuration for Algorithm 1 (Standalone MoER 3-Hop Cascade)."""

    lam1: float
    lam2: float
    lam3: float
    theta1: float
    theta2: float
    tau_skip: float = 1.01
    max_hops: int = 3


class MoERCascade:
    """Algorithm 1: Standalone MoER Progressive 3-Hop Cascade (A -> B -> C)."""

    def __init__(
        self,
        bank: OfflineRoutingBank,
        verifier: SingleKernelVerifier | NadarayaWatsonVerifier | LinearVerifier,
        tau_q: float = 0.08,
    ) -> None:
        self.bank = bank
        self.retriever = QueryRetriever(tau_q=tau_q)
        self.verifier = verifier

    def predict_step1(
        self,
        p_prompt: np.ndarray,
        p_draft: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Encode queries and run Step 1 training-free retrieval -> (q, p_hat^(0), c_hat)."""
        q = self.bank.query_encoder.transform(p_prompt, p_draft)
        p0, c0 = self.retriever.predict(q, self.bank.q_train, self.bank.grades, self.bank.costs)
        return q, p0, c0

    def verify_batch(
        self,
        q: np.ndarray,
        resp_body_list: Sequence[np.ndarray],
        resp_end16_list: Sequence[np.ndarray | None] | None = None,
    ) -> np.ndarray:
        """Compute Step 2 verification scores P_hat(x, m, y_m) for a full (N, M) batch."""
        end_list = [None] * len(resp_body_list) if resp_end16_list is None else list(resp_end16_list)
        z_list = [
            deb.transform(pb, pe)
            for deb, pb, pe in zip(self.bank.response_debiasers, resp_body_list, end_list)
        ]
        if isinstance(self.verifier, SingleKernelVerifier):
            return self.verifier.predict(z_list, q_test=q)
        return self.verifier.predict(z_list)

    @staticmethod
    def run_policy(
        p_step1: np.ndarray,
        c_step1: np.ndarray,
        p_verify: np.ndarray,
        grades_true: np.ndarray,
        costs_true: np.ndarray,
        verify_costs_true: np.ndarray,
        verify_costs_hat: np.ndarray,
        policy: CascadePolicy,
    ) -> dict[str, np.ndarray | float]:
        """Simulate Algorithm 1 with exact realized billing C_{ext+ver}."""
        n_q, m_models = p_step1.shape
        v_hat = np.broadcast_to(np.asarray(verify_costs_hat, dtype=np.float64), (n_q, m_models))
        v_true = np.broadcast_to(np.asarray(verify_costs_true, dtype=np.float64), (n_q, m_models))

        m1 = np.argmax(p_step1 - policy.lam1 * c_step1, axis=1)
        rows = np.arange(n_q)
        p1_s1 = p_step1[rows, m1]

        selected_model = m1.copy()
        realized_cost = costs_true[rows, m1].copy()
        verified = np.zeros(n_q, dtype=bool)
        esc2 = np.zeros(n_q, dtype=bool)
        esc3 = np.zeros(n_q, dtype=bool)

        if policy.max_hops <= 1:
            return {
                "selected_model": selected_model,
                "score": float(grades_true[rows, selected_model].mean()),
                "cost": float(realized_cost.mean()),
                "scores_per_query": grades_true[rows, selected_model],
                "costs_per_query": realized_cost,
                "verify_rate": 0.0,
                "esc2_rate": 0.0,
                "esc3_rate": 0.0,
            }

        # Step 2: Verify m1 unless bypassed by tau_skip
        need_v = p1_s1 < policy.tau_skip
        verified[need_v] = True
        realized_cost[need_v] += v_true[need_v, m1[need_v]]

        best_p = np.where(need_v, p_verify[rows, m1], np.inf)
        best_m = m1.copy()

        # Hop h = 1 -> backup m2* (Eq. 7)
        need_h2 = need_v & (best_p < policy.theta1)
        if np.any(need_h2) and m_models >= 2:
            util2 = p_step1 - policy.lam2 * (c_step1 + v_hat)
            util2[rows, m1] = -np.inf
            m2 = np.argmax(util2, axis=1)
            idx2 = np.flatnonzero(need_h2)
            esc2[idx2] = True
            realized_cost[idx2] += costs_true[idx2, m2[idx2]] + v_true[idx2, m2[idx2]]
            p2 = p_verify[idx2, m2[idx2]]
            better2 = p2 > best_p[idx2]
            best_m[idx2[better2]] = m2[idx2[better2]]
            best_p[idx2] = np.maximum(best_p[idx2], p2)

            # Hop h = 2 -> backup m3* (Eq. 7)
            if policy.max_hops >= 3 and m_models >= 3:
                need_h3 = need_h2 & (best_p < policy.theta2)
                if np.any(need_h3):
                    util3 = p_step1 - policy.lam3 * (c_step1 + v_hat)
                    util3[rows, m1] = -np.inf
                    util3[rows, m2] = -np.inf
                    m3 = np.argmax(util3, axis=1)
                    idx3 = np.flatnonzero(need_h3)
                    esc3[idx3] = True
                    realized_cost[idx3] += costs_true[idx3, m3[idx3]] + v_true[idx3, m3[idx3]]
                    p3 = p_verify[idx3, m3[idx3]]
                    better3 = p3 > best_p[idx3]
                    best_m[idx3[better3]] = m3[idx3[better3]]
                    best_p[idx3] = np.maximum(best_p[idx3], p3)

        selected_model = best_m
        scores_q = grades_true[rows, selected_model]
        return {
            "selected_model": selected_model,
            "score": float(scores_q.mean()),
            "cost": float(realized_cost.mean()),
            "scores_per_query": scores_q,
            "costs_per_query": realized_cost,
            "verify_rate": float(verified.mean()),
            "esc2_rate": float(esc2.mean()),
            "esc3_rate": float(esc3.mean()),
        }
