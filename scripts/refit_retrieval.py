"""Refit the 12 OpenSpec retrieval plug-ins using frozen base training predictions."""

import argparse
from pathlib import Path

import numpy as np
from reproduce import ROOT, asset

from moer import RetrievalPlugin


def run(gates, archive, oof):
    with np.load(gates, allow_pickle=False) as z:
        features = z["Q"]
    with (
        np.load(archive, allow_pickle=False) as z,
        np.load(oof, allow_pickle=False) as base,
    ):
        ids = z["te_idx"]
        x = features[ids]
        folds = z["fold_ids"]
        y, c = z["Y_te"], z["C_te"]
        raw = z["base_p"]
        fused = np.zeros_like(raw, dtype=float)
        costs = np.zeros_like(c, dtype=float)
        for k in np.unique(folds):
            # Out-of-fold base predictions use ascending original training indices.
            tr = np.argsort(ids)[folds[np.argsort(ids)] != k]
            te = np.flatnonzero(folds == k)
            oof_fold = base[f"{archive.stem}_{k:02d}"]
            for r in range(len(z["routers"])):
                model = RetrievalPlugin().fit(x[tr], y[tr], c[tr], oof_fold[r])
                fused[r, te], costs[te] = model.predict(x[te], raw[r, te])
            print("Fitted fold", k, "for", len(raw), "routers", flush=True)
        print(
            "Max absolute probability difference", np.abs(fused - z["plugin_p"]).max()
        )
        print(
            "Max relative cost difference",
            np.max(np.abs(costs - z["plugin_c"]) / np.maximum(1e-9, z["plugin_c"])),
        )
        np.testing.assert_allclose(fused, z["plugin_p"], atol=1e-4, rtol=0)
        np.testing.assert_allclose(costs, z["plugin_c"], rtol=1e-4, atol=1e-10)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=ROOT / "out/data")
    ap.add_argument("--download", action="store_true")
    ap.add_argument(
        "--split", choices=["openspec_ID", "openspec_OOD"], default="openspec_ID"
    )
    args = ap.parse_args()
    run(
        *(
            asset(name, args.data, args.download)
            for name in [
                "openspec_gates.npz",
                args.split + ".npz",
                "openspec_base_oof.npz",
            ]
        )
    )
