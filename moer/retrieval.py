"""Eight-split MoER retrieval and two-hop verification plug-ins."""

import numpy as np
from scipy.optimize import minimize_scalar

from .bank import l2_normalize

TAUS = (0.02, 0.03, 0.04, 0.06, 0.08, 0.12, 0.18, 0.25)


def _array(x, shape=None):
    a = np.asarray(x, dtype=float)
    if (
        a.ndim != 2
        or (shape is not None and a.shape != shape)
        or not np.isfinite(a).all()
    ):
        raise ValueError("Expected finite 2D matrix of matching shape")
    return a


class RetrievalPlugin:
    """Blend a frozen router with a fold-local kernel bank.

    Features are [sqrt(P0), sqrt(Pk)] flattened over the last half of layers.
    Supply genuinely out-of-fold base probabilities to fit, never fitted values.
    """

    def __init__(self, block_size=512):
        if block_size < 1:
            raise ValueError("Invalid block size")
        self.block_size = block_size

    def _encode(self, q):
        return l2_normalize((q.astype(np.float32) - self.mean_) * self.scale_)

    def _memory(self, q, taus, loo):
        p = {t: np.empty((len(q), self.y_.shape[1])) for t in taus}
        c = {t: np.empty_like(p[t]) for t in taus}
        for start in range(0, len(q), self.block_size):
            part = slice(start, start + self.block_size)
            sim = q[part] @ self.bank_.T
            if loo:
                ii = np.arange(len(sim))
                sim[ii, ii + start] = -np.inf
            sim -= sim.max(axis=1, keepdims=True)
            for t in taus:
                w = np.exp(np.maximum(-40, sim * np.float32(1 / t)))
                if loo:
                    w[ii, ii + start] = 0
                w /= w.sum(1, keepdims=True)
                p[t][part] = w @ self.y_
                c[t][part] = w @ self.cost_
        return p, c

    def fit(self, features, quality, cost, base_oof):
        """Train on a single reference fold. All targets have shape (queries, models)."""
        q = _array(features).astype(np.float32)
        y = _array(quality)
        c = _array(cost, y.shape)
        b = _array(base_oof, y.shape)
        if (
            len(y) != len(q)
            or len(y) < 2
            or not y.shape[1]
            or not q.shape[1]
            or np.min(c) < 0
        ):
            raise ValueError("Invalid training bank")
        if np.any((y < 0) | (y > 1) | (b < 0) | (b > 1)):
            raise ValueError("Grades and probabilities must lie in [0,1]")
        self.mean_ = q.mean(0, dtype=float).astype("f4")
        std = np.sqrt(np.mean((q - self.mean_).astype(float) ** 2, axis=0))
        self.scale_ = np.maximum(std, 1e-3).astype("f4") ** np.float32(-0.8)
        self.bank_ = self._encode(q)
        self.y_, self.cost_ = y.astype("f4"), c.astype("f4")
        self.bar_ = c.mean(0)
        p, mem_cost = self._memory(self.bank_, TAUS, True)
        b = np.clip(b, 1e-6, 1 - 1e-6)
        norm = np.maximum(self.bar_, 1e-9)
        dt = (c - self.bar_) / norm
        best_bce = best_mse = np.inf
        for t in TAUS:
            gap = np.clip(p[t], 1e-6, 1 - 1e-6) - b

            def loss(a, gap=gap):
                estimate = b + a * gap
                return -(y * np.log(estimate) + (1 - y) * np.log1p(-estimate)).mean()

            a = minimize_scalar(loss, bounds=(0, 1), method="bounded").x
            a = min((a, 0.0, 1.0), key=loss)
            if loss(a) < best_bce:
                best_bce, self.alpha_, self.tau_q_ = loss(a), float(a), t
            dp = (mem_cost[t] - self.bar_) / norm
            denom = (dp * dp).sum()
            beta = (
                float(np.clip((dt * dp).sum() / denom, 0, 1)) if denom > 1e-18 else 0.0
            )
            mse = np.mean((dt - beta * dp) ** 2)
            if mse < best_mse:
                best_mse, self.beta_, self.tau_c_ = mse, beta, t
        return self

    def predict(self, features, base):
        """Return fused probabilities and predicted costs for new queries."""
        if not hasattr(self, "alpha_"):
            raise RuntimeError("Call fit before predict")
        x = _array(features)
        if x.shape[1] != self.bank_.shape[1]:
            raise ValueError("Feature width changed")
        b = _array(base, (len(x), len(self.bar_)))
        if np.any((b < 0) | (b > 1)):
            raise ValueError("Invalid base probability")
        p, c = self._memory(self._encode(x), {self.tau_q_, self.tau_c_}, False)
        return (
            np.clip(
                (1 - self.alpha_) * b + self.alpha_ * p[self.tau_q_], 1e-6, 1 - 1e-6
            ),
            (1 - self.beta_) * self.bar_ + self.beta_ * c[self.tau_c_],
        )


def verification_plugin(first, train_quality, answer, verify, threshold):
    """Run one query. answer(model_id) generates a response, verify(model_id, text) scores it.

    Return the selected model, response and all attempted (model, score) pairs.
    """
    q = _array(train_quality)
    if (
        not len(q)
        or not 0 <= first < q.shape[1]
        or q.shape[1] < 2
        or not np.isfinite(threshold)
    ):
        raise ValueError("Invalid first choice, training bank or threshold")
    order = q.mean(0)
    order[first] = -np.inf
    winner = None
    trace = []
    for model in (first, int(order.argmax())):
        text = answer(model)
        score = float(verify(model, text))
        if not 0 <= score <= 1:
            raise ValueError("Invalid verifier score")
        trace.append((model, score))
        if winner is None or score > winner[0]:
            winner = score, model, text
        if score >= threshold:
            break
    return winner[1], winner[2], trace
