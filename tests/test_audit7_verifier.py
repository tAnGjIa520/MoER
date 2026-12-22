"""Hermetic tests for scripts/verify_audit7_tables.py (Tables 2, 5, 7, 8, 9, 10, 11)."""

from __future__ import annotations

import importlib.util
import io
import tarfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "verify_audit7_tables.py"


def _load_verifier():
    spec = importlib.util.spec_from_file_location("verify_audit7_tables", SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


v = _load_verifier()


def test_offline_summary_cli_passes() -> None:
    rc = v.main(["--table", "all"])
    assert rc == 0


def test_assets_manifest_schema_and_v120_urls() -> None:
    assets = v.load_assets()
    assert len(assets) == 4
    for name, meta in assets.items():
        assert name.endswith(".tar.gz")
        assert "/releases/download/v1.2.0/" in meta["url"]
        assert "v1.1.0" not in meta["url"]
        assert len(meta["sha256"]) == 64
        assert meta["bytes"] > 0 and meta["members"] > 0


def test_table5_provenance_and_billing_flags() -> None:
    res = v.verify_table_5()
    assert res["errors"] == []
    assert res["original_log_rows"] == 8
    assert len(res["billing_assumption_rows"]) == 3
    assert res["top4_raw_usd_x1e5"] == [0.9524, 1.4859, 2.4639, 3.4202]


def test_table10_forensic_catches() -> None:
    res = v.verify_table_10()
    assert res["errors"] == []
    assert "SingleMoE" in res["panelA_mean7_cend"]["paper_breakeven_matches"]
    assert res["panelB_forensic_catch"]["printed_row_matches"] == "Ctrl64_Emb4B_Diff"
    assert res["panelB_forensic_catch"]["diff_ver_auc"] == 70.37
    assert res["panelB_forensic_catch"]["resp_ver_auc"] == 68.98


def test_table11_recovery_math() -> None:
    rows = [
        {"no_new": 65.96, "sup": 70.96, "moer_peer": 71.28},
        {"no_new": 62.66, "sup": 68.19, "moer_peer": 68.40},
        {"no_new": 65.07, "sup": 75.11, "moer_peer": 72.75},
        {"no_new": 59.62, "sup": 71.98, "moer_peer": 69.61},
    ]
    pooled, mean_ratio = v.compute_lomo_recovery(rows)
    assert pooled == pytest.approx(87.25, abs=0.01)
    assert mean_ratio == pytest.approx(91.90, abs=0.05)


def test_paired_bootstrap_ci_matches_seed42() -> None:
    a = np.array([1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0])
    b = np.zeros_like(a)
    ci = v.paired_bootstrap_ci_pp(a, b, n_resamples=2000, seed=42)
    assert ci[0] == 75.0
    assert ci[1] <= ci[0] <= ci[2]


def test_safe_extract_tar_rejects_traversal(tmp_path: Path) -> None:
    bad_tar = tmp_path / "bad.tar.gz"
    with tarfile.open(bad_tar, "w:gz") as tf:
        data = b"evil"
        info = tarfile.TarInfo(name="../escape.txt")
        info.size = len(data)
        tf.addfile(info, io.BytesIO(data))
    with pytest.raises(ValueError, match="unsafe archive path"):
        v.safe_extract_tar(bad_tar, tmp_path / "out")


def test_fetch_and_extract_assets_detects_sha_mismatch(tmp_path: Path) -> None:
    first_name = next(iter(v.load_assets()))
    bad = tmp_path / first_name
    bad.write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="Integrity check failed"):
        v.fetch_and_extract_assets(tmp_path, download=False)


def test_compact_manifest_sha256_all_valid() -> None:
    res = v.verify_sha256_manifest()
    assert res["checked"] >= 26
    assert res["errors"] == []


def test_verify_table11_synthetic_npz(tmp_path: Path) -> None:
    # Minimal smoke check that NPZ loader computes columns faithfully
    pq = tmp_path / "table11_lomo_onboarding" / "per_query"
    pq.mkdir(parents=True)
    y = np.array([[0, 0, 1], [0, 1, 0]], dtype=np.float32)
    p = np.array([[0.1, 0.2, 0.9], [0.2, 0.8, 0.3]], dtype=np.float32)
    for sp in v.T11_SETTINGS:
        np.savez(
            pq / f"{sp}_lomo_best_m.npz",
            Y=y,
            best_m=np.int32(2),
            P_oracle=p,
            **{
                "P_test__Peer-Mean": p,
                "P_test__Emb_Blend": p,
                "P_test__MoER_Blend": p,
                "P_test__MoER_Peer": p,
            },
        )
    res = v.verify_table_11(data_dir=tmp_path)
    # Synthetic values deliberately mismatch real CSV refs -> errors populated, no crash
    assert any("T11 openspec_ID" in e for e in res["errors"])
