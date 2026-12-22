"""Reconstruct the historical OpenSpec verifier from frozen expert traces."""

import argparse
from pathlib import Path

import numpy as np
from reproduce import ROOT, asset

from moer.replay import cascade, frontier


def l2(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def whit(x, tr):
    a = x[tr]
    d = a.shape[-1]
    mu = a.mean(axis=0, dtype=float).astype("f4")
    idx = np.linspace(0, len(a) - 1, min(len(a), 4500 // a.shape[1]), dtype=int)
    b = (a[idx] - mu).reshape(-1, d)
    r = np.random.default_rng(42).normal(size=(d, 344)).astype("f4")
    u = np.linalg.qr(b @ r)[0]
    for i in range(2):
        u = np.linalg.qr(b @ (b.T @ u))[0]
    _, sig, w = np.linalg.svd(u.T @ b, full_matrices=False)
    lam = sig[:320].astype(float) ** 2 / len(b)
    proj = w[:320].T * ((lam + lam.mean()) ** (-0.5)).astype("f4")
    return l2((x - mu).reshape(-1, d) @ proj).reshape(len(x), x.shape[1], 320)


def rbf(s, a):
    d = np.sqrt(np.maximum(2 - 2 * s, 0))
    u = d[a]
    return np.exp(-np.float32(1 / np.median(u[u > 1e-4])) * d)


def rebuild(Q, X, Y, C, tr, te):
    n = len(tr)
    m = Y.shape[1]
    mu = Q[tr].mean(0)
    q = l2((Q - mu) / np.maximum(Q[tr].std(0), 0.001) ** np.float32(0.8))
    rg = np.random.default_rng(42)
    a = np.sort(
        np.concatenate(
            [rg.choice(n, 1600 // m, replace=False) * m + j for j in range(m)]
        )
    )
    u = tr[a // m]
    v = a % m
    rows = (tr[:, None] * m + np.arange(m)).ravel()
    cols = (te[:, None] * m + np.arange(m)).ravel()
    kq = 1 + rbf(q @ q[u].T, u)
    weights = q[te] @ q[tr].T
    weights *= np.float32(12.5)
    weights = np.exp(weights - weights.max(axis=1, keepdims=True))
    weights /= weights.sum(1, keepdims=True)
    p, h = weights @ Y[tr].astype("f4"), weights @ C[tr].astype("f4")
    zz = []
    sim = 0
    avg = Y[tr].mean(0)
    for j, x in enumerate(X):
        Z = whit(x, tr)
        sim = sim + Z.reshape(-1, 320) @ Z[u, v].T
        K = rbf(sim / (j + 1), u * m + v).reshape(len(Y), m, -1)
        K *= kq[:, None, :]
        K = K.reshape(len(Y) * m, -1)
        A = K[rows].astype(float)
        G = A.T @ A + A[a]
        G = (G + G.T) * 0.5
        G.flat[:: len(a) + 1] += 0.001
        coef = np.linalg.solve(G, A.T @ (Y[tr] - avg).astype("f4").ravel())
        zz.append(np.clip((K[cols] @ coef.astype("f4")).reshape(-1, m) + avg, 0, 1))

    return p, h, zz


def probs(x):
    x = np.maximum(np.nan_to_num(x.astype("f4")), 0)
    return np.sqrt(x / np.maximum(x.sum(-1, keepdims=True), 1e-9))


def run(gates, path):
    with np.load(gates, allow_pickle=False) as z:
        Q = np.hstack(
            [probs(z[k][:, 24:]).reshape(940, -1) for k in ("raw_0", "raw_8")]
        )
        np.testing.assert_array_equal(Q, z["Q"])
        X = []
        for model in ("qwen", "gemma"):
            parts = []
            for k in ("body_mean", "end_16"):
                tensor = z[model + "_" + k]
                depth = tensor.shape[2]
                parts.append(
                    probs(
                        tensor[:, :, round(0.52 * depth) : round(0.94 * depth)]
                    ).reshape(940, 5, -1)
                )
            X.append(np.concatenate(parts, axis=-1))
        tokens = np.minimum(z["qwen_answer_tokens"], 1024).astype(float)
    with np.load(path, allow_pickle=False) as g:
        ids = g["te_idx"]
        np.testing.assert_array_equal(np.sort(ids), np.arange(940))
        order = np.argsort(ids)
        Y, C = [g[k][order].astype(float) for k in ("Y_te", "C_te")]
        folds = g["fold_ids"][order]
        p = np.empty_like(Y)
        h = np.empty_like(Y)
        expected_tokens = np.empty_like(Y)
        pred = [np.empty_like(Y), np.empty_like(Y)]
        for fold in np.unique(folds):
            tr = np.flatnonzero(folds != fold)
            te = np.flatnonzero(folds == fold)
            print("Fitting fold", fold, flush=True)
            p[te], h[te], (pred[0][te], pred[1][te]) = rebuild(Q, X, Y, C, tr, te)
            expected_tokens[te] = tokens[tr].mean(0)
        for name, score, active in zip(("Single", "Multi"), pred, (3, 7)):
            fee = 0.25 * active * tokens + 0.25 * active * 160
            v = 0.25 * active * (160 + expected_tokens)
            vals = frontier(Y, C, cascade(Y, C, p, h, score, v, fee, 70), 500)
            print(name, "AIQ, S@BS, Sav95", *[round(float(x), 4) for x in vals])
            print(
                "Max absolute verifier difference",
                np.abs(score[ids] - g[name + "_z"]).max(),
            )
            np.testing.assert_allclose(score[ids], g[name + "_z"], rtol=0, atol=1e-3)
        np.testing.assert_allclose(p[ids], g["p"], rtol=0, atol=1e-4)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=ROOT / "out/data")
    ap.add_argument("--download", action="store_true")
    ap.add_argument(
        "--split", choices=["openspec_ID", "openspec_OOD"], default="openspec_ID"
    )
    args = ap.parse_args()
    run(
        asset("openspec_gates.npz", args.data, args.download),
        asset(args.split + ".npz", args.data, args.download),
    )
