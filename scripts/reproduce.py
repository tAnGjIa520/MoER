"""Validate release inputs, then replay decisions from held-out arrays."""

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
import shutil
import sys
import tempfile
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np

from moer.replay import replay

LOG = ROOT / "logs"
TABLES = ROOT / "results/eight_split"
FILES = json.loads((LOG / "assets.json").read_text())
URL = "https://github.com/tAnGjIa520/MoER/releases/download/v1.1.0/"
TAGS = {
    "openspec": "OpenSpec_940",
    "rb36k": "RB_36481",
    "xrb": "xRB_8217",
    "sprout_full": "SPROUT_Full",
}
SPLITS = [f"{t}_{g}" for t in TAGS for g in ("ID", "OOD")]


def verify(path):
    ref = FILES[path.name]
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    if path.stat().st_size != ref["bytes"] or digest.hexdigest() != ref["sha256"]:
        raise ValueError(
            f"Integrity check failed for {path}. Move it aside before downloading again."
        )


def asset(name, cache, download):
    if name not in FILES:
        raise ValueError(name)
    path = cache / name
    if not path.exists() and (LOG / "sample" / name).exists():
        path = LOG / "sample" / name
    if not path.exists():
        if not download:
            raise FileNotFoundError(
                f"{name} is missing. Pass --download or supply --data DIR."
            )
        cache.mkdir(parents=True, exist_ok=True)
        print("Downloading", name, flush=True)
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            tmpfile = Path(tmp) / name
            with (
                urllib.request.urlopen(URL + name, timeout=180) as r,
                tmpfile.open("wb") as f,
            ):
                shutil.copyfileobj(r, f)
            verify(tmpfile)
            os.replace(tmpfile, path)
    verify(path)
    return path


def inspect_log(log, archive):
    """Validate all saved first choices against the independent JSONL export."""
    with np.load(archive, allow_pickle=False) as z:
        indices = {
            (int(k), int(x)): j
            for j, (k, x) in enumerate(zip(z["fold_ids"], z["te_idx"]))
        }
        pred = {
            m: z[m + "__m1_te_all"]
            for m in ["llm_original", "llm_cost_aware", "arch_original"]
        }
    seen = set()
    missing = 0
    with gzip.open(log, "rt", encoding="utf8") as f:
        for line in f:
            r = json.loads(line)
            j = indices[r["fold"], r["te_idx"]]
            mode, k = r["mode"], r["point"]
            tag = (mode, k, j)
            if tag in seen or k < 0 or pred[mode][k, j] != r["selection"]:
                raise ValueError(f"Invalid log record {tag}")
            seen.add(tag)
            missing += r["raw_output"] is None
    if len(seen) != sum(a.size for a in pred.values()):
        raise ValueError("Incomplete log")
    print(log.name, len(seen), "selections matched,", missing, "raw strings withheld")


def rows(name):
    with open(TABLES / name, encoding="utf8") as f:
        return list(csv.DictReader(f))


def reference(split, cost="legacy"):
    t, g = split.rsplit("_", 1)
    dk = (
        TAGS[t]
        + "_"
        + g
        + ("_micro" if g == "OOD" and t in ["rb36k", "sprout_full"] else "")
    )
    ref = {}
    for r in rows("predictive.csv"):
        if r["split"] == split:
            ref[r["arm"] + "/" + r["router"]] = [
                r[k] for k in ["aiq", "s_at_bs", "sav95"]
            ]
    for r in rows("table_retrospective_per_split_8split.csv"):
        if r["split"] == split and r["billing"] == "C_ext+ver":
            ref[r["mode"] + "/" + r["arm"]] = [
                r[k] for k in ["compat_aiq", "strict_s_at_bs", "sav95_pct"]
            ]
    for r in rows("table_frozen_per_split_8split.csv"):
        if r["split"] == split and r["billing"] == "C_ext+ver":
            ref[
                r["mode"]
                + "/"
                + r["arm"]
                + "/"
                + r["target"].split("_")[1].removesuffix("bs")
            ] = [r["score_pct"], r["c_ext_ver_pct_bs"]]
    d = next(r for r in rows("per_split_8split.csv") if r["split"] == dk)
    ref["BS"] = [d["best_single_acc"]]
    ref["Draft-4 Dense"] = [
        d[k] for k in ["aiq_bs_cext", "acc_at_bs_cost_cext", "sav95_cext"]
    ]
    for name, method in [
        ("Single", "MoER_SingleMoE_T3"),
        ("Multi", "MoER_MultiMoE_T3"),
        ("Step 1", "Step1_TF_MoE_IDF80_T1"),
        ("Query only", "QueryOnly_Emb4B_0Train_T1"),
    ]:
        r = next(
            x
            for x in rows("main_scale_up_cascade.csv")
            if x["split"] == dk and x["method"] == method
        )
        ref[name] = [r[k] for k in ["aiq_bs", "acc_at_bs_cost", "sav95"]]
        if name in ["Single", "Multi"]:
            ref[name].append(r["ver_auc"])
    if cost == "external":
        mapping = {
            "llm": "llm_cost_aware/MoER-Full",
            "arch": "arch_cost_aware/MoER-Full",
            "Single": "Single",
            "Multi": "Multi",
        }
        records = {
            row["method"]: row
            for row in rows("external_only.csv")
            if row["split"] == dk
        }
        for key, name in mapping.items():
            # Verification AUROC is unchanged by billing.
            ref[name][:3] = [records[key][k] for k in ("AIQ", "S@BS", "Sav95")]
    return ref


def compare(result, cost="legacy"):
    ref = reference(result["split"], cost)
    errors = []
    for name, values in {
        "BS": [result["bs"]],
        **result["methods"],
        **result["frozen"],
    }.items():
        for i, (actual, reported) in enumerate(zip(values, ref[name], strict=True)):
            if reported == "" and actual is None:
                continue
            if (
                actual is None
                or reported == ""
                or not math.isfinite(actual)
                or abs(actual - float(reported)) > 0.01
            ):
                errors.append(
                    f"{result['split']} {name} field {i} computed {actual} vs reported {reported}"
                )
    return errors


def aggregate(results):
    methods = {}
    for m in results[0]["methods"]:
        columns = list(zip(*(r["methods"][m] for r in results), strict=True))
        methods[m] = [
            mean(x for x in col if x is not None)
            if any(x is not None for x in col)
            else None
            for col in columns
        ]
    out = {
        "bs": mean(r["bs"] for r in results),
        "methods": methods,
        "sav95_coverage": {
            m: sum(r["methods"][m][2] is not None for r in results) for m in methods
        },
    }
    if "Multi" in methods:
        out["multi_wins"] = sum(
            bool(r["methods"]["Multi"][1] > r["bs"]) for r in results
        )
    if any(k.startswith("base/") for k in methods):
        diff = {
            m[5:]: methods["plugin/" + m[5:]][0] - v[0]
            for m, v in methods.items()
            if m.startswith("base/")
        }
        out["gains_pp"] = diff
        out["cell_wins"] = sum(
            bool(r["methods"]["plugin/" + n][0] > r["methods"]["base/" + n][0])
            for n in diff
            for r in results
        )
    return out


def displayed_savings(results, method):
    """Match Table 1's two-stage rounding. Keep raw values in mean.methods."""
    values = [
        Decimal(str(round(r["methods"][method][2], 2)))
        for r in results
        if r["methods"][method][2] is not None
    ]
    if not values:
        return None
    return float(mean(values).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", choices=SPLITS + ["all"], default="openspec_ID")
    ap.add_argument(
        "--section",
        choices=["all", "query", "cascade", "predictive", "generative"],
        default="all",
    )
    ap.add_argument(
        "--cost",
        choices=["external", "legacy"],
        default="legacy",
        help="external: revised Table 1, all candidate calls only. "
        "legacy (default): v1.1 generation plus verification.",
    )
    ap.add_argument("--data", type=Path, default=ROOT / "out" / "data")
    ap.add_argument("--download", action="store_true")
    ap.add_argument(
        "--logs",
        action="store_true",
        help="Also check JSONL row coverage and first choices",
    )
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    keys = SPLITS if args.split == "all" else [args.split]
    paths = []
    for key in keys:
        p = asset(key + ".npz", args.data, args.download)
        paths.append(p)
        if args.logs:
            inspect_log(asset(key + ".jsonl.gz", args.data, args.download), p)
    with ProcessPoolExecutor(max_workers=min(len(keys), args.jobs)) as pool:
        results = list(
            pool.map(
                replay, paths, keys, [args.section] * len(keys), [args.cost] * len(keys)
            )
        )
    print("Cost protocol:", args.cost)
    avg = aggregate(results)
    print(
        sum(r["rows"] for r in results),
        "evaluation rows across",
        sum(r["folds"] for r in results),
        "folds",
    )
    print(f"Best-Single {avg['bs']:.2f}")
    print(f"{'Method':<40} AIQ     S@BS    Sav95   VerAUC")
    if args.cost == "external":
        avg["display_sav95"] = {
            name: displayed_savings(results, name) for name in avg["methods"]
        }
    for name, metrics in avg["methods"].items():
        if args.cost == "external":
            metrics = [*metrics[:2], avg["display_sav95"][name], *metrics[3:]]
        print(
            f"{name:<40}",
            " ".join(f"{x:7.2f}" if x is not None else "     NA" for x in metrics),
        )
    if "gains_pp" in avg:
        d = avg["gains_pp"].values()
        print(
            f"Retrieval AIQ wins {sum(x > 0 for x in d)}/{len(d)} routers, {avg['cell_wins']}/{len(keys) * len(d)} cells. Range {min(d):.2f} to {max(d):.2f} pp."
        )
    if "multi_wins" in avg:
        print(
            f"Multi vs BS {avg['multi_wins']}/{len(keys)}, mean gain {avg['methods']['Multi'][1] - avg['bs']:.2f} pp"
        )
    errors = [e for r in results for e in compare(r, args.cost)]
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(
                {
                    "cost": args.cost,
                    "per_split": results,
                    "mean": avg,
                    "errors": errors,
                },
                indent=2,
                allow_nan=False,
            )
            + "\n"
        )
    if errors:
        raise SystemExit("\n".join(errors))
    print("PASS. Replayed metrics agree with saved split tables within 0.01 pp.")


if __name__ == "__main__":
    main()
