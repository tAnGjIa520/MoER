#!/usr/bin/env python3
"""Verify Tables 2, 5, 7, 8, 9, 10, and 11 from compact records and optional v1.2.0 traces.

Offline default (no download, no GPU, no API keys) checks compact sanitized CSV/JSON records
under ``results/audit7/`` and ``logs/audit7_assets.json``. Passing ``--data DIR`` (and optionally
``--download`` to fetch the four deterministic ``v1.2.0`` tarballs) additionally recomputes
per-table metrics, Table 9 paired bootstrap CIs (2,000 resamples, seed=42), Table 10 64-token
fractions & Panel B VerAUCs, Table 7 retained/rebuilt ML-AUROC checks, and Table 11 recovery
rates directly from the released NPZ archives.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
AUDIT_DIR = ROOT / "results" / "audit7"
LOGS_DIR = ROOT / "logs"
ASSETS_PATH = LOGS_DIR / "audit7_assets.json"
SUMS_PATH = LOGS_DIR / "audit7_SHA256SUMS"

H200_USD_PER_SEC = 3.50 / 3600.0
SPLIT_ORDER_7 = [
    "openspec_ID",
    "openspec_OOD",
    "rb2k_full6_ID",
    "rb2k_full6_OOD",
    "xrb_ID",
    "xrb_OOD",
    "sprout_hard_ID",
]
T11_SETTINGS = ["openspec_ID", "openspec_OOD", "rb2k_full6_ID", "rb2k_full6_OOD"]
T7_PQ_SPLITS = ["openspec_ID", "openspec_OOD", "xrb_ID", "xrb_OOD", "sprout_hard_ID"]
T7_ROUTER_KEYS = {
    "Avengers-Pro (minmax)": "Avengers_Pro__minmax_",
    "Avengers-Pro (raw)": "Avengers_Pro__raw_",
    "JiSi-Retrieval (kNN)": "JiSi_Retrieval__kNN_",
    "RouteLLM (Pairwise)": "RouteLLM__Pairwise_",
    "RouterDC (Contrast.)": "RouterDC__Contrast__",
    "IRT-Router (ACL'25)": "IRT_Router__ACL_25_",
    "EmbedLLM (ICLR'25)": "EmbedLLM__ICLR_25_",
    "GraphRouter (ICLR'25)": "GraphRouter__ICLR_25_",
    "CARROT / HybridLLM": "CARROT___HybridLLM",
    "RouterBench MLP": "RouterBench_MLP",
    "UniRoute (ICLR'26)": "UniRoute__ICLR_26_",
    "EquiRouter (NeurIPS'26)": "EquiRouter__NeurIPS_26_",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_sha256_manifest(sums_path: Path = SUMS_PATH, root: Path = ROOT) -> dict[str, Any]:
    """Verify committed compact files listed in logs/audit7_SHA256SUMS."""
    checked = 0
    errors: list[str] = []
    for raw_line in sums_path.read_text(encoding="utf8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        expected, rel = line.split("  ", 1)
        if rel.startswith("release-v1.2.0/"):
            continue
        fp = root / rel
        if not fp.is_file():
            errors.append(f"missing: {rel}")
            continue
        actual = sha256_file(fp)
        if actual != expected:
            errors.append(f"sha256 mismatch: {rel} ({actual} != {expected})")
        checked += 1
    return {"checked": checked, "errors": errors}


def load_assets(assets_path: Path = ASSETS_PATH) -> dict[str, dict[str, Any]]:
    return json.loads(assets_path.read_text(encoding="utf8"))


def safe_extract_tar(archive: Path, dest: Path) -> int:
    """Safely extract a tar.gz archive, rejecting path traversal and links."""
    dest_resolved = dest.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    count = 0
    with tarfile.open(archive, mode="r:gz") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                raise ValueError(f"Refusing non-regular archive entry: {member.name}")
            if member.name.startswith("/") or ".." in Path(member.name).parts:
                raise ValueError(f"Refusing unsafe archive path: {member.name}")
            target = (dest_resolved / member.name).resolve()
            if not target.is_relative_to(dest_resolved):
                raise ValueError(f"Archive path escapes target dir: {member.name}")
            target.parent.mkdir(parents=True, exist_ok=True)
            src = tf.extractfile(member)
            if src is None:
                raise ValueError(f"Unreadable archive member: {member.name}")
            with src, target.open("wb") as out:
                shutil.copyfileobj(src, out)
            count += 1
    return count


def fetch_and_extract_assets(
    data_dir: Path,
    download: bool = False,
    assets_path: Path = ASSETS_PATH,
) -> dict[str, Any]:
    """Ensure all four v1.2.0 archives are present (or already extracted) and hash-verified."""
    assets = load_assets(assets_path)
    data_dir.mkdir(parents=True, exist_ok=True)
    status: dict[str, Any] = {}
    for name, meta in assets.items():
        extracted_dir = data_dir / meta["extracts_to"]
        if extracted_dir.is_dir() and len(list(extracted_dir.iterdir())) >= meta["members"]:
            status[name] = {"state": "already_extracted", "members": meta["members"]}
            continue
        tar_path = data_dir / name
        if not tar_path.exists():
            if not download:
                raise FileNotFoundError(
                    f"{name} missing in {data_dir}. Pass --download or extract v1.2.0 archives there."
                )
            print(f"Downloading {name} ({meta['bytes'] / 1048576:.2f} MB)...", flush=True)
            with tempfile.TemporaryDirectory(dir=data_dir) as tmp:
                tmpfile = Path(tmp) / name
                with urllib.request.urlopen(meta["url"], timeout=300) as resp, tmpfile.open("wb") as fh:
                    shutil.copyfileobj(resp, fh)
                if tmpfile.stat().st_size != meta["bytes"] or sha256_file(tmpfile) != meta["sha256"]:
                    raise ValueError(f"Integrity check failed for downloaded {name}")
                os.replace(tmpfile, tar_path)
        if tar_path.stat().st_size != meta["bytes"] or sha256_file(tar_path) != meta["sha256"]:
            raise ValueError(f"Integrity check failed for {tar_path}")
        n = safe_extract_tar(tar_path, data_dir)
        status[name] = {"state": "extracted", "members": n}
    return status


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf8", newline="") as fh:
        return list(csv.DictReader(fh))


def within_model_auroc_pct(scores: np.ndarray, grades: np.ndarray) -> float:
    y = (np.asarray(grades, dtype=np.float64) >= 0.5).astype(int)
    s = np.asarray(scores, dtype=np.float64)
    aucs = []
    for m in range(y.shape[1]):
        if len(np.unique(y[:, m])) >= 2:
            aucs.append(float(roc_auc_score(y[:, m], s[:, m])))
    return 100.0 * float(np.mean(aucs)) if aucs else 50.0


def paired_bootstrap_ci_pp(
    a: np.ndarray,
    b: np.ndarray,
    n_resamples: int = 2000,
    seed: int = 42,
) -> list[float]:
    diff = (np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)) * 100.0
    n = len(diff)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot = diff[idx].mean(axis=1)
    return [
        round(float(diff.mean()), 2),
        round(float(np.quantile(boot, 0.025)), 2),
        round(float(np.quantile(boot, 0.975)), 2),
    ]


def _resolve_split_files(trace_dir: Path, split: str) -> list[Path]:
    files = sorted(trace_dir.glob(f"{split}_[0-9][0-9].npz"))
    if not files:
        raise FileNotFoundError(f"No fold traces found for {split} in {trace_dir}")
    return files


def verify_tables_2_8(
    audit_dir: Path = AUDIT_DIR,
    data_dir: Path | None = None,
) -> dict[str, Any]:
    rows2 = read_csv(audit_dir / "tables02_08_09_10_occam" / "table02_exp_ablation_diff.csv")
    rows8 = read_csv(audit_dir / "tables02_08_09_10_occam" / "table08_app_ablation_diff.csv")
    exact2 = sum(
        float(r["diff_ver_vs_paper"]) == 0.0
        and float(r["diff_aiq_vs_paper"]) == 0.0
        and float(r["diff_ood_vs_paper"]) == 0.0
        and float(r["diff_sbs_vs_paper"]) == 0.0
        and float(r["diff_sav95_vs_paper"]) == 0.0
        for r in rows2
    )
    exact8 = sum(
        float(r["diff_ver_vs_paper"]) == 0.0
        and float(r["diff_aiq_vs_paper"]) == 0.0
        and float(r["diff_ood_vs_paper"]) == 0.0
        and float(r["diff_sbs_vs_paper"]) == 0.0
        and float(r["diff_sav95_vs_paper"]) == 0.0
        for r in rows8
    )
    diffs8 = [
        {
            "variant": r["variant"],
            "policy": r["policy"],
            "diff_ver": float(r["diff_ver_vs_paper"]),
            "diff_aiq": float(r["diff_aiq_vs_paper"]),
            "diff_ood": float(r["diff_ood_vs_paper"]),
            "diff_sbs": float(r["diff_sbs_vs_paper"]),
            "diff_sav95": float(r["diff_sav95_vs_paper"]),
        }
        for r in rows8
        if any(
            float(r[k]) != 0.0
            for k in (
                "diff_ver_vs_paper",
                "diff_aiq_vs_paper",
                "diff_ood_vs_paper",
                "diff_sbs_vs_paper",
                "diff_sav95_vs_paper",
            )
        )
    ]
    out: dict[str, Any] = {
        "provenance": "recomputed_from_archived_features",
        "table2_rows": len(rows2),
        "table2_exact_0_00": exact2,
        "table8_rows": len(rows8),
        "table8_exact_0_00": exact8,
        "discrepancies": diffs8,
        "errors": [],
    }
    if data_dir is not None:
        trace_dir = data_dir / "tables02_08_09_10_occam" / "per_query_traces"
        key_map = {
            "Emb4B_Occam_O2": "preds__Emb4B_Occam_O2",
            "CheapFirst_Occam_1MoE": "preds__MoER_SingleMoE_O2",
            "Step1_MoER_0Train": "P_s1_moe",
            "MoER_MultiMoE_O2_BodyOnly": "preds__MoER_MultiMoE_O2_BodyOnly",
            "MoER_MultiMoE_O2_NoZCA": "preds__MoER_MultiMoE_O2_NoZCA",
            "MoER_MultiMoE_O2_NoQuery": "preds__MoER_MultiMoE_O2_NoQuery",
            "MoER_MultiMoE_O2_NoModelCenter": "preds__MoER_MultiMoE_O2_NoModelCenter",
            "MoER_MultiMoE_O2_UnitBW": "preds__MoER_MultiMoE_O2_UnitBW",
            "MoER_SingleMoE_O0_NW": "preds__MoER_SingleMoE_O0_NW",
            "MoER_MultiMoE_O1_NCA": "preds__MoER_MultiMoE_O1_NCA",
            "MoER_MultiMoE_O3_Linear": "preds__MoER_MultiMoE_O3_Linear",
            "MoER_SingleMoE_O2": "preds__MoER_SingleMoE_O2",
            "MoER_MultiMoE_O2": "preds__MoER_MultiMoE_O2",
        }
        split_data: dict[str, dict[str, np.ndarray]] = {}
        for sp in SPLIT_ORDER_7:
            files = _resolve_split_files(trace_dir, sp)
            arrays: dict[str, list[np.ndarray]] = {}
            for fp in files:
                with np.load(fp, allow_pickle=False) as z:
                    for k in ("Y_te", *set(key_map.values())):
                        if k in z.files:
                            arrays.setdefault(k, []).append(z[k])
            split_data[sp] = {k: np.concatenate(v, axis=0) for k, v in arrays.items()}
        max_ver_diff = 0.0
        for r in rows8:
            arr_key = key_map.get(r["variant"])
            if not arr_key:
                continue
            per_sp = []
            for sp in SPLIT_ORDER_7:
                if arr_key in split_data[sp]:
                    per_sp.append(round(within_model_auroc_pct(split_data[sp][arr_key], split_data[sp]["Y_te"]), 2))
            if len(per_sp) == 7:
                recomp = round(float(np.mean(per_sp)), 2)
                d = abs(recomp - float(r["recomp_ver_auc"]))
                max_ver_diff = max(max_ver_diff, d)
                if d > 0.01:
                    out["errors"].append(f"T8 VerAUC mismatch {r['variant']}: {recomp} vs {r['recomp_ver_auc']}")
        out["trace_recomputed_ver_auc_max_diff_pp"] = round(max_ver_diff, 6)
        out["trace_folds_verified"] = sum(len(_resolve_split_files(trace_dir, sp)) for sp in SPLIT_ORDER_7)
    return out


def verify_table_5(audit_dir: Path = AUDIT_DIR) -> dict[str, Any]:
    d = audit_dir / "table05_workloads_latency"
    rows = read_csv(d / "table05_provenance_and_diff.csv")
    p3 = json.loads((d / "phase3_latency_excerpt.json").read_text(encoding="utf8"))
    s11 = json.loads((d / "sprint11a_latency_excerpt.json").read_text(encoding="utf8"))
    orig_rows = [r for r in rows if r["provenance"] == "original_log"]
    bill_rows = [r for r in rows if r["provenance"] == "billing_assumption"]
    errors: list[str] = []
    if len(orig_rows) != 8 or len(bill_rows) != 3:
        errors.append(f"Unexpected provenance split: original_log={len(orig_rows)}, billing_assumption={len(bill_rows)}")
    # Check USD computation from paper_b16_ms and raw e2e_ms
    raw_usd_top4: list[float] = []
    for r in rows[:4]:
        raw_b16 = float(r["raw_b16_e2e_ms"])
        paper_b16 = float(r["paper_b16_ms"])
        if abs(round(raw_b16, 1) - paper_b16) > 1e-9:
            errors.append(f"T5 top-4 1dp mismatch {r['checkpoint_mode']}: {raw_b16} vs {paper_b16}")
        raw_usd_top4.append(round((raw_b16 / 1000.0) * H200_USD_PER_SEC * 1e5, 4))
    for r in bill_rows:
        calc = (float(r["paper_b16_ms"]) / 1000.0) * H200_USD_PER_SEC * 1e5
        if abs(calc - float(r["calc_usd_x1e5"])) > 0.001:
            errors.append(f"T5 billing USD mismatch {r['checkpoint_mode']}: {calc:.4f} vs {r['calc_usd_x1e5']}")
    # Confirm bottom-4 matches sprint11a_latency_excerpt.json
    s11_lookup = {
        (m, row["batch"], row["mode"], row["streams"]): row["mean_ms"]
        for m, md in s11["models"].items()
        for row in md["rows"]
    }
    expected_bottom = [
        (("qwen36_35b_a3b", 16, "solo", 0), ("gemma4_26b_a4b", 16, "solo", 0), 1.0, "20.9 / 29.8"),
        (("qwen36_35b_a3b", 1, "solo", 0), ("gemma4_26b_a4b", 1, "solo", 0), 1.0, "99.6 / 68.4"),
        (("qwen36_35b_a3b", 1, "decisive2", 4), ("gemma4_26b_a4b", 1, "decisive2", 4), 1.0, "299.5 / 231.9"),
        (("qwen36_35b_a3b", 1, "judge", 0), ("gemma4_26b_a4b", 1, "judge", 0), 0.001, "10.5 / 9.6"),
    ]
    for (k1, k2, scale, paper_pair) in expected_bottom:
        disp = f"{s11_lookup[k1] * scale:.1f} / {s11_lookup[k2] * scale:.1f}"
        if disp != paper_pair:
            errors.append(f"T5 bottom-4 excerpt mismatch: {disp} vs {paper_pair}")
    return {
        "provenance": "original_log (8 rows) + billing_assumption (3 rows)",
        "original_log_rows": len(orig_rows),
        "billing_assumption_rows": [r["checkpoint_mode"] for r in bill_rows],
        "phase3_source_sha256": p3["source_sha256"],
        "sprint11a_source_sha256": s11["source_sha256"],
        "top4_raw_usd_x1e5": raw_usd_top4,
        "errors": errors,
    }


def verify_table_7(
    audit_dir: Path = AUDIT_DIR,
    data_dir: Path | None = None,
) -> dict[str, Any]:
    d = audit_dir / "table07_plugin_12router_prefix4"
    macro_left = read_csv(d / "table07_left_12router_macro_diff.csv")
    cells84 = read_csv(d / "table07_left_84cells_diff.csv")
    right = read_csv(d / "table07_right_prefix4_diff.csv")
    os_pfx = read_csv(d / "table07_right_prefix4_openspec_recomp_diff.csv")
    gs_ref = json.loads((ROOT / "results" / "grand_slam_results.json").read_text(encoding="utf8"))["global_60_summary"]
    errors: list[str] = []
    if len(macro_left) != 12 or len(cells84) != 84:
        errors.append(f"T7 left shape mismatch: routers={len(macro_left)}, cells={len(cells84)}")
    if gs_ref["pfx_moe_wins"] != 58 or gs_ref["total_configs"] != 60:
        errors.append(f"T7 Prefix-4 summary mismatch: {gs_ref['pfx_moe_wins']}/{gs_ref['total_configs']}")
    os_wins_recomp = sum(float(r["recomp_moe4_dpp"]) > 0.0 for r in os_pfx)
    os_wins_ref = sum(float(r["ref_moe4_dpp"]) > 0.0 for r in os_pfx)
    out: dict[str, Any] = {
        "provenance": "mixed: original_log (84 plain_swap) + recomputed_from_archived_features (60/84 left, 20/60 right) + summary_only (24/84 rb2k_full6, 40/60 right)",
        "left_routers": len(macro_left),
        "left_cells_total": len(cells84),
        "left_cells_recomputed": sum(r["provenance_ctrl_0emb"] == "recomputed_from_archived_features" for r in cells84),
        "left_cells_summary_only": sum(r["provenance_ctrl_0emb"].startswith("summary_only") for r in cells84),
        "right_prefix4_configs": gs_ref["total_configs"],
        "right_prefix4_wins": gs_ref["pfx_moe_wins"],
        "right_prefix4_mean_delta_pp": round(float(gs_ref["pfx_moe_mean_delta_pp"]), 2),
        "right_openspec_wins_recomp_vs_ref": f"{os_wins_recomp}/{len(os_pfx)} vs {os_wins_ref}/{len(os_pfx)}",
        "right_summary_rows": len(right),
        "errors": errors,
    }
    if data_dir is not None:
        ps_dir = data_dir / "table07_plugin_12router_prefix4" / "retained_plain_swap_base"
        ps_files = sorted(ps_dir.glob("*.npz"))
        if len(ps_files) != 84:
            errors.append(f"Expected 84 retained plain_swap NPZs, found {len(ps_files)}")
        for fp in ps_files:
            with np.load(fp, allow_pickle=False) as z:
                if not np.isfinite(z["pred"]).all():
                    errors.append(f"Non-finite pred in {fp.name}")
        pq_dir = data_dir / "table07_plugin_12router_prefix4" / "per_query_12router"
        auc_diffs: list[float] = []
        for sp in T7_PQ_SPLITS:
            with np.load(pq_dir / f"{sp}_12router.npz", allow_pickle=False) as z:
                Y = z["Y"]
                for rname, rkey in T7_ROUTER_KEYS.items():
                    row = next(r for r in cells84 if r["split"] == sp and r["router"] == rname)
                    base_auc = within_model_auroc_pct(z[f"P_base__{rkey}"], Y)
                    emb_auc = within_model_auroc_pct(z[f"P_0emb__{rkey}"], Y)
                    auc_diffs.append(abs(round(base_auc, 2) - float(row["recomp_base_auc"])))
                    auc_diffs.append(abs(round(emb_auc, 2) - float(row["recomp_0emb_auc"])))
        max_auc_diff = max(auc_diffs) if auc_diffs else 0.0
        if max_auc_diff > 0.02:
            errors.append(f"T7 12-router ML-AUROC mismatch: max diff {max_auc_diff:.4f} pp")
        out["plain_swap_npzs_verified"] = len(ps_files)
        out["per_query_12router_max_auc_diff_pp"] = round(max_auc_diff, 4)
    return out


def verify_table_9(
    audit_dir: Path = AUDIT_DIR,
    data_dir: Path | None = None,
) -> dict[str, Any]:
    d = audit_dir / "tables02_08_09_10_occam"
    rows9 = read_csv(d / "table09_app_prospective_diff.csv")
    macro9 = read_csv(d / "table09_app_prospective_macro.csv")
    cis_ref = json.loads((d / "table09_paired_bootstrap_cis.json").read_text(encoding="utf8"))
    exact_rows = sum(float(r["diff_m1_score_vs_paper"]) == 0.0 and float(r["diff_m1_cost_vs_occam"]) == 0.0 for r in rows9)
    out: dict[str, Any] = {
        "provenance": "recomputed_from_archived_features",
        "bootstrap_resamples": cis_ref["bootstrap_resamples"],
        "bootstrap_seed": cis_ref["bootstrap_seed"],
        "rows_total": len(rows9),
        "rows_exact_0_00": exact_rows,
        "macro_rows": len(macro9),
        "errors": [],
    }
    if data_dir is not None:
        trace_dir = data_dir / "tables02_08_09_10_occam" / "per_query_traces"
        ci_exact = 0
        ci_total = 0
        ci_ties: list[str] = []
        max_metric_diff = 0.0
        for regime in ("50bs", "100bs", "t95"):
            for sp in SPLIT_ORDER_7:
                files = _resolve_split_files(trace_dir, sp)
                for arm_key in ("MoER_SingleMoE_O2_T3", "MoER_MultiMoE_O2_T3"):
                    ys, cs, bs_y, emb_y, rand_y = [], [], [], [], []
                    for fp in files:
                        with np.load(fp, allow_pickle=False) as z:
                            ys.append(z[f"prosp__{arm_key}__{regime}__y"])
                            cs.append(z[f"prosp__{arm_key}__{regime}__c"])
                            bs_y.append(z[f"prosp__BestSingle_tr__{regime}__y"])
                            emb_y.append(z[f"prosp__QueryOnly_Emb4B_RBF__{regime}__y"])
                            rand_y.append(z[f"prosp__{arm_key}__{regime}__rand_y"])
                    y = np.concatenate(ys)
                    yb = np.concatenate(bs_y)
                    ye = np.concatenate(emb_y)
                    yr = np.concatenate(rand_y)
                    ref_cis = cis_ref["per_split"][regime][sp][arm_key]
                    for label, ref_arr in (
                        ("vs_BestSingle", yb),
                        ("vs_Emb4B_RBF_Q", ye),
                        ("Adap_vs_Rand", yr),
                    ):
                        got = paired_bootstrap_ci_pp(y, ref_arr, n_resamples=2000, seed=42)
                        exp = ref_cis[label]
                        ci_total += 1
                        if got == exp:
                            ci_exact += 1
                        else:
                            max_d = max(abs(g - e) for g, e in zip(got, exp, strict=True))
                            ci_ties.append(f"{regime} {sp} {arm_key} {label}: {got} vs {exp}")
                            if max_d > 0.011:
                                out["errors"].append(f"T9 CI mismatch {regime} {sp} {arm_key} {label}: {got} vs {exp}")
                    if regime in ("50bs", "100bs"):
                        row = next(r for r in rows9 if r["regime"] == regime and r["split"] == sp)
                        score_col = "m1_score" if arm_key.startswith("MoER_Single") else "mm_score"
                        diff_s = abs(round(100.0 * float(y.mean()), 2) - float(row[score_col]))
                        max_metric_diff = max(max_metric_diff, diff_s)
                        if diff_s > 0.011:
                            out["errors"].append(f"T9 score mismatch {regime} {sp} {arm_key}: diff={diff_s}")
        out["bootstrap_cis_exact"] = f"{ci_exact}/{ci_total}"
        out["bootstrap_half_tie_notes"] = ci_ties
        out["max_score_diff_pp"] = round(max_metric_diff, 6)
    return out


def verify_table_10(
    audit_dir: Path = AUDIT_DIR,
    data_dir: Path | None = None,
) -> dict[str, Any]:
    d = audit_dir / "tables02_08_09_10_occam"
    rows_a = read_csv(d / "table10_panelA_cend_diff.csv")
    rows_b = read_csv(d / "table10_panelB_controls_diff.csv")
    errors: list[str] = []
    # Forensic catch #1: Break-Even C_q prints 1M (Single-MoE), xrb_ID 247 vs 246 ms
    xrb_id = next(r for r in rows_a if r["split"] == "xrb_ID")
    if xrb_id["paper_breakeven_disp"] != "246 ms" or xrb_id["recomp_m1_breakeven_disp"] != "247 ms":
        errors.append("Unexpected T10A xrb_ID break-even reference values")
    mean7 = next(r for r in rows_a if r["split"] == "MEAN_7")
    if mean7["paper_breakeven_disp"] != mean7["recomp_m1_breakeven_disp"]:
        errors.append("T10A MEAN_7 Break-Even C_q does not match Single-MoE (1M)")
    # Forensic catch #2: Panel B Emb-4B 64-tok matches Diff, not Resp
    diff_row = next(r for r in rows_b if r["cascade_key"] == "Ctrl64_Emb4B_Diff")
    resp_row = next(r for r in rows_b if r["cascade_key"] == "Ctrl64_Emb4B_Resp")
    out: dict[str, Any] = {
        "provenance": "recomputed_from_archived_features",
        "panelA_mean7_cend": {
            "emb_qonly": float(mean7["recomp_emb_qonly_cend"]),
            "single_moe": float(mean7["recomp_m1_cend"]),
            "multi_moe": float(mean7["recomp_mm_cend"]),
            "paper_breakeven_matches": "MoER_SingleMoE_O2_T3 (1M, 9.7x-188.7x; Multi-MoE is 9.9x-188.7x)",
            "xrb_id_breakeven_note": "recomp 247 ms vs occam/paper 246 ms (+1 ms rounding)",
        },
        "panelB_forensic_catch": {
            "printed_row_matches": "Ctrl64_Emb4B_Diff",
            "diff_ver_auc": float(diff_row["recomp_ver_auc"]),
            "resp_ver_auc": float(resp_row["recomp_ver_auc"]),
            "paper_ver_auc": float(diff_row["paper_ver_auc"]),
        },
        "errors": errors,
    }
    if data_dir is not None:
        trace_dir = data_dir / "tables02_08_09_10_occam" / "per_query_traces"
        key_map = {
            "Step1_MoER_0Train": "P_s1_moe",
            "Ctrl64_Emb4B_Diff": "preds__Ctrl64_Emb4B_Diff",
            "Ctrl64_Emb4B_Resp": "preds__Ctrl64_Emb4B_Resp",
            "Ctrl64_MoE_4L": "preds__Ctrl64_MoE_4L",
            "Ctrl64_MoE_3L_Deep": "preds__Ctrl64_MoE_3L_Deep",
            "MoER_SingleMoE_O2": "preds__MoER_SingleMoE_O2",
            "Step1_Emb4B_0Train": "P_s1_emb",
            "Step1_MoER_PlainQ": "P_s1_pln",
        }
        max_ver_diff = 0.0
        for r in rows_b:
            k = key_map.get(r["cascade_key"])
            if not k:
                continue
            vals = []
            for sp in SPLIT_ORDER_7:
                ys, ps = [], []
                for fp in _resolve_split_files(trace_dir, sp):
                    with np.load(fp, allow_pickle=False) as z:
                        ys.append(z["Y_te"])
                        ps.append(z[k])
                vals.append(round(within_model_auroc_pct(np.concatenate(ps), np.concatenate(ys)), 2))
            got = round(float(np.mean(vals)), 2)
            d_val = abs(got - float(r["recomp_ver_auc"]))
            max_ver_diff = max(max_ver_diff, d_val)
            if d_val > 0.01:
                errors.append(f"T10B VerAUC mismatch {r['cascade_key']}: {got} vs {r['recomp_ver_auc']}")
        # Recompute frac_ans_gt_64tok_pct from labels_costs_*.npz
        summary = json.loads((d / "occam_tables_02_08_09_10_summary.json").read_text(encoding="utf8"))["splits"]
        frac_checked = {}
        for bench in ("openspec", "rb2k_full6", "xrb", "sprout_hard"):
            with np.load(trace_dir / f"labels_costs_{bench}.npz", allow_pickle=False) as z:
                frac = round(100.0 * float((z["ans_tok"] > 64).mean()), 1)
                frac_checked[bench] = frac
        if abs(frac_checked["openspec"] - summary["openspec_ID"]["frac_ans_gt_64tok_pct"]) > 0.1:
            errors.append(f"T10A openspec frac>64 mismatch: {frac_checked['openspec']}")
        out["panelB_trace_ver_auc_max_diff_pp"] = round(max_ver_diff, 6)
        out["frac_ans_gt_64tok_pct"] = frac_checked
    return out


def compute_lomo_recovery(rows: list[dict[str, float]]) -> tuple[float, float]:
    """Return (pooled_recovery_pct, mean_of_ratios_pct)."""
    peer_gain = sum(r["moer_peer"] - r["no_new"] for r in rows)
    sup_gain = sum(r["sup"] - r["no_new"] for r in rows)
    pooled = 100.0 * peer_gain / sup_gain if abs(sup_gain) > 1e-12 else float("nan")
    ratios = [
        100.0 * (r["moer_peer"] - r["no_new"]) / (r["sup"] - r["no_new"])
        for r in rows
        if abs(r["sup"] - r["no_new"]) > 1e-12
    ]
    return pooled, float(np.mean(ratios)) if ratios else float("nan")


def verify_table_11(
    audit_dir: Path = AUDIT_DIR,
    data_dir: Path | None = None,
) -> dict[str, Any]:
    rows = read_csv(audit_dir / "table11_lomo_onboarding" / "table11_app_lomo_diff.csv")
    split_rows = [r for r in rows if r["setting"] in T11_SETTINGS]
    errors: list[str] = []
    if len(split_rows) != 4:
        errors.append(f"Expected 4 Table 11 settings, got {len(split_rows)}")
    summary_only_dense = [
        r["setting"] for r in split_rows if r["provenance_dense_blend"].startswith("summary_only")
    ]
    out: dict[str, Any] = {
        "provenance": "recomputed_from_archived_features (OS 8/8, RB2K 7/8 cols) + summary_only (RB2K Dense Blend)",
        "settings": len(split_rows),
        "dense_blend_summary_only": summary_only_dense,
        "errors": errors,
    }
    if data_dir is not None:
        pq_dir = data_dir / "table11_lomo_onboarding" / "per_query"
        recomp_rows: list[dict[str, float]] = []
        max_diff = 0.0
        for sp in T11_SETTINGS:
            row = next(r for r in split_rows if r["setting"] == sp)
            with np.load(pq_dir / f"{sp}_lomo_best_m.npz", allow_pickle=False) as z:
                Y = z["Y"]
                bm = int(z["best_m"])
                idx = np.arange(len(Y))
                p_nn = z["P_oracle"].copy()
                p_nn[:, bm] = -np.inf
                vals = {
                    "no_new": 100.0 * float(Y[idx, p_nn.argmax(axis=1)].mean()),
                    "alw_new": 100.0 * float(Y.mean(axis=0).max()),
                    "sup": 100.0 * float(Y[idx, z["P_oracle"].argmax(axis=1)].mean()),
                    "peer_mean": 100.0 * float(Y[idx, z["P_test__Peer-Mean"].argmax(axis=1)].mean()),
                    "emb_blend": 100.0 * float(Y[idx, z["P_test__Emb_Blend"].argmax(axis=1)].mean()),
                    "moer_blend": 100.0 * float(Y[idx, z["P_test__MoER_Blend"].argmax(axis=1)].mean()),
                    "moer_peer": 100.0 * float(Y[idx, z["P_test__MoER_Peer"].argmax(axis=1)].mean()),
                }
                for key, val in vals.items():
                    exp = float(row[f"recomp_{key}"])
                    d_val = abs(round(val, 2) - exp)
                    max_diff = max(max_diff, d_val)
                    if d_val > 0.011:
                        errors.append(f"T11 {sp} {key}: {val:.2f} vs {exp:.2f}")
                recomp_rows.append(vals)
                db_path = pq_dir / f"{sp}_dense_blend.npz"
                if db_path.exists():
                    with np.load(db_path, allow_pickle=False) as dz:
                        db = 100.0 * float(Y[idx, dz["P_test__Dense_Blend"].argmax(axis=1)].mean())
                    exp_db = float(row["recomp_dense_blend"])
                    if abs(round(db, 2) - exp_db) > 0.01:
                        errors.append(f"T11 {sp} dense_blend: {db:.2f} vs {exp_db:.2f}")
        pooled_rec, mean_ratio_rec = compute_lomo_recovery(recomp_rows)
        out["unrounded_mean4"] = {
            k: round(float(np.mean([r[k] for r in recomp_rows])), 4)
            for k in ("no_new", "alw_new", "sup", "peer_mean", "emb_blend", "moer_blend", "moer_peer")
        }
        out["pooled_recovery_pct"] = round(pooled_rec, 2)
        out["mean_of_ratios_recovery_pct"] = round(mean_ratio_rec, 2)
        out["max_col_diff_pp"] = round(max_diff, 4)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--table",
        choices=["all", "2", "5", "7", "8", "9", "10", "11"],
        default="all",
        help="Verify one table or all seven audited tables",
    )
    ap.add_argument(
        "--data",
        type=Path,
        default=None,
        help="Directory holding extracted v1.2.0 archives (or audit7_tables layout) for full NPZ recomputation",
    )
    ap.add_argument(
        "--download",
        action="store_true",
        help="Download and SHA-256-verify v1.2.0 tarballs into --data (defaults to out/audit7_data)",
    )
    ap.add_argument("--skip-manifest", action="store_true", help="Skip logs/audit7_SHA256SUMS check")
    ap.add_argument("--output", type=Path, default=None, help="Optional JSON output path")
    args = ap.parse_args(argv)

    data_dir = args.data
    asset_status: dict[str, Any] | None = None
    if args.download and data_dir is None:
        data_dir = ROOT / "out" / "audit7_data"
    if data_dir is not None:
        asset_status = fetch_and_extract_assets(data_dir, download=args.download)

    report: dict[str, Any] = {
        "mode": "full_trace_recompute" if data_dir is not None else "summary_only_offline",
        "assets": asset_status,
        "tables": {},
    }
    all_errors: list[str] = []

    if not args.skip_manifest and SUMS_PATH.exists():
        m = verify_sha256_manifest()
        report["compact_manifest"] = m
        all_errors.extend(m["errors"])
        print(f"[manifest] checked {m['checked']} compact files ({len(m['errors'])} errors)")

    selected = ["2", "5", "7", "8", "9", "10", "11"] if args.table == "all" else [args.table]
    dispatch = {
        "2": lambda: verify_tables_2_8(AUDIT_DIR, data_dir),
        "8": lambda: verify_tables_2_8(AUDIT_DIR, data_dir),
        "5": lambda: verify_table_5(AUDIT_DIR),
        "7": lambda: verify_table_7(AUDIT_DIR, data_dir),
        "9": lambda: verify_table_9(AUDIT_DIR, data_dir),
        "10": lambda: verify_table_10(AUDIT_DIR, data_dir),
        "11": lambda: verify_table_11(AUDIT_DIR, data_dir),
    }
    ran_28 = False
    for t in selected:
        if t in ("2", "8") and ran_28:
            continue
        res = dispatch[t]()
        label = "2_8" if t in ("2", "8") else t
        if t in ("2", "8"):
            ran_28 = True
        report["tables"][label] = res
        all_errors.extend(res["errors"])
        print(f"[Table {label}] {res['provenance']} | errors={len(res['errors'])}")
        for k, v in res.items():
            if k not in ("provenance", "errors", "discrepancies", "bootstrap_half_tie_notes"):
                print(f"  {k}: {v}")
        if res.get("bootstrap_half_tie_notes"):
            print(f"  bootstrap_half_tie_notes: {res['bootstrap_half_tie_notes']}")

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")

    if all_errors:
        print("\nFAIL:", *all_errors, sep="\n- ", file=sys.stderr)
        return 1
    print(f"PASS ({report['mode']}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
