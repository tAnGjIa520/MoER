"""Offline replay of the eight-split study. Inputs are held-out outputs, with no model calls."""

import numpy as np
from sklearn.metrics import roc_auc_score


def query(y, c, p, h, steps=180):
    i = np.arange(len(y))
    s = np.median(c.mean(0))
    for penalty in np.r_[0, np.geomspace(0.0001 / s, 1000 / s, steps)]:
        m = (p - h * penalty).argmax(1)
        yield c[i, m].mean(), y[i, m].mean()


def frontier(y, c, pts, grid=400, ordered=False):
    idx = y.mean(0).argmax()
    bs = y.mean(0)[idx]
    costs = c.mean(0)
    B = costs[idx]
    u, v = np.array(list(pts)).T
    ix = np.argsort(u) if grid == 400 and not ordered else np.lexsort((-v, u))
    k = []
    for j in ix:
        if not k or v[j] > v[k[-1]] + (1e-9 if grid == 400 and not ordered else 1e-11):
            k.append(j)
    a, b = u[k], v[k]
    x = np.linspace(costs.min(), B, grid)
    area = np.mean((np.interp(x[:-1], a, b) + np.interp(x[1:], a, b)) * 0.5)
    sav = None if b[-1] < 0.95 * bs else 100 * (1 - np.interp(0.95 * bs, b, a) / B)
    return [area * 100, 100 * np.interp(B, a, b), sav]


def cascade(y, c, p, h, z, v, fee, steps):
    yield from query(y, c, p, h, steps)
    s = np.median(c.mean(0))
    i = np.arange(len(y))
    cost2 = h + v
    for t in np.r_[0, np.geomspace(0.005 / s, 25 / s, 12)]:
        m = (p - t * h).argmax(1)
        for ratio in [0, 0.15, 0.4, 0.8]:
            a = p - (t * ratio) * cost2
            a[i, m] = -np.inf
            n = a.argmax(1)
            b = p - (0.15 * (t * ratio)) * cost2
            b[i, m] = b[i, n] = -np.inf
            o = b.argmax(1)
            y1, y2, y3 = y[i, m], y[i, n], y[i, o]
            c1, c2, c3 = c[i, m], c[i, n], c[i, o]
            z1, z2, z3 = z[i, m], z[i, n], z[i, o]
            win2 = np.where(z2 > z1, y2, y1)
            best = np.maximum(z1, z2)
            win3 = np.where(z3 > best, y3, win2)
            for skip in [0.88, 0.96, 1.01]:
                verify = p[i, m] < skip
                for th in [0.45, 0.58, 0.68, 0.76, 0.83, 0.89, 0.94, 0.98]:
                    esc = verify & (z1 < th)
                    base = c1 + verify * fee[i, m] + esc * (c2 + fee[i, n])
                    q = np.where(esc, win2, y1)
                    yield base.mean(), q.mean()
                    for r in [0.60, 0.80, 0.95]:
                        third = esc & (best < th * r)
                        yield (
                            (base + third * (c3 + fee[i, o])).mean(),
                            np.where(third, win3, q).mean(),
                        )


THRESHOLDS = [
    0,
    0.1,
    0.2,
    0.25,
    0.3,
    0.35,
    0.4,
    0.425,
    0.45,
    0.475,
    0.5,
    0.525,
    0.55,
    0.575,
    0.6,
    0.625,
    0.65,
    0.675,
    0.7,
    0.725,
    0.75,
    0.775,
    0.8,
    0.82,
    0.84,
    0.86,
    0.88,
    0.9,
    0.915,
    0.93,
    0.945,
    0.96,
    0.97,
    0.98,
    0.99,
    0.995,
    1,
    1.01,
]


def generative(g, y, c, mode, fee):
    """Evaluate every saved first choice with its fixed training-fold backup."""
    plain = []
    full = []
    i = np.arange(len(y))
    v = g["P_moe_te_tr"].astype(float)
    for a, h in zip(g[mode + "__m1_te_all"], g[mode + "__mbak_te_tr_all"], strict=True):
        if (a == h).any():
            raise ValueError("Invalid backup")
        ca, ya, va = c[i, a], y[i, a], v[i, a]
        cb, yb, vb = c[i, h], y[i, h], v[i, h]
        plain.append((ca.mean(), ya.mean()))
        for th in THRESHOLDS:
            esc = va < th
            full.append(
                (
                    (ca + fee[i, a] + esc * (cb + fee[i, h])).mean(),
                    np.where(esc & (vb > va), yb, ya).mean(),
                )
            )
    return [frontier(y, c, pts, ordered=True) for pts in (plain, plain + full)]


def replay(path, split, section="all", cost="legacy"):
    """Compute metrics from one public NPZ, without consulting reported scores."""
    if cost not in {"external", "legacy"}:
        raise ValueError(f"Unknown cost protocol: {cost}")
    external = cost == "external"
    with np.load(path, allow_pickle=False) as g:
        y = g["Y_te"].astype(float)
        c = g["C_te"].astype(float)
        if y.shape != c.shape or len(set(g["te_idx"])) != len(y):
            raise ValueError("Misaligned test arrays")
        ref = y.mean(0).argmax()
        result = {
            "split": split,
            "rows": len(y),
            "folds": len(set(g["fold_ids"])),
            "bs": float(100 * y.mean(0)[ref]),
            "methods": {},
            "frozen": {},
        }
        methods = result["methods"]
        old = split.startswith(("openspec_", "xrb_"))
        if section in ("all", "query"):
            for name, key in [
                ("Draft-4 Dense", "dense"),
                ("Step 1", "step"),
                ("Query only", "emb"),
            ]:
                if key == "dense":
                    methods[name] = frontier(
                        y,
                        c,
                        query(
                            y, c, g["dense_p"].astype(float), g["dense_c"].astype(float)
                        ),
                    )
                else:
                    p, h = ("p", "h") if key == "step" else ("emb_p", "emb_c")
                    labels = y if old else y.astype("f4").astype(float)
                    methods[name] = frontier(
                        labels,
                        c,
                        query(
                            labels,
                            c,
                            g[p].astype(float),
                            g[h].astype(float),
                            70 if old else 180,
                        ),
                        500,
                    )
        if section in ("all", "predictive"):
            # The two newer datasets stored these labels in float32.
            labels = y if old else y.astype("f4").astype(float)
            for key in ("base", "plugin"):
                h = g[key + "_c"].astype(float)
                for name, p in zip(g["routers"], g[key + "_p"], strict=True):
                    methods[key + "/" + str(name)] = frontier(
                        labels, c, query(labels, c, p.astype(float), h)
                    )
        if section in ("all", "generative"):
            fee = (
                0.75 * (160 + np.minimum(g["ans_tok_te"].astype(float), 1024))
                if split.startswith("openspec_")
                else np.full_like(y, 0.0103 * 3.5 / 3600)
            )
            if external:
                fee = np.zeros_like(y)
            for mode in ["llm_cost_aware", "arch_cost_aware"]:
                for arm, values in zip(
                    ["NoPlugin", "MoER-Full"], generative(g, y, c, mode, fee)
                ):
                    methods[mode + "/" + arm] = values
                    # The archived frozen policies were selected with verifier fees.
                    if external:
                        continue
                    for budget in [50, 100]:
                        prefix = f"{mode}__c_ext_ver__budget_{budget}bs__{arm}__"
                        result["frozen"][mode + "/" + arm + "/" + str(budget)] = [
                            float(100 * g[prefix + "y"].astype(float).mean()),
                            float(
                                100
                                * g[prefix + "c_ext_ver"].astype(float).mean()
                                / c[:, ref].mean()
                            ),
                        ]
        if section in ("all", "cascade"):
            for name in ("Single", "Multi"):
                z = g[name + "_z"].astype(float)
                labels = y if old else y.astype("f4").astype(float)
                auc = (
                    np.mean([roc_auc_score(t >= 0.5, w) for t, w in zip(labels.T, z.T)])
                    * 100
                )
                # Fees affect both backup selection and the realized bill.
                estimate = (
                    np.zeros_like(c) if external else g[name + "_v"].astype(float)
                )
                fee = np.zeros_like(c) if external else g[name + "_fee"].astype(float)
                pts = cascade(
                    labels,
                    c,
                    g["p"].astype(float),
                    g["h"].astype(float),
                    z,
                    estimate,
                    fee,
                    70 if old else 180,
                )
                methods[name] = frontier(labels, c, pts, 500) + [auc]
        if not methods:
            raise ValueError("Unknown replay section")
        return result
