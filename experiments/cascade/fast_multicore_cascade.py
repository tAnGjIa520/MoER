#!/usr/bin/env python3
"""Blazing-Fast Multi-Core Engine & Compact Float32 Cache for MoER Cascade Experiments.

Designed for 12-core Apple Silicon (32 GB Unified Memory):
  1. Compact uncompressed float32 mmap cache in `/tmp/moer_fast_cache/` covering all
     4 paper benchmarks (`openspec`, `rb2k_full6`, `xrb`, `sprout_hard`), all 4 full-layer
     MoE scouts (`qwen3_30b_a3b`, `qwen3_30b_a3b_thinking`, `qwen36_35b_a3b`, `gemma4_26b_a4b`),
     and `Emb-4B` query/response representations.
  2. Spawn-safe `ProcessPoolExecutor` with thread-capped worker initializer
     (`OMP/OPENBLAS/VECLIB/MKL=1`) and Longest-Processing-Time-First (LPT) fold scheduling
     across all 42 folds (14 xrb -> 5 sprout -> 13 rb2k -> 10 openspec).
  3. Vectorized `sweep_unified_cascade_points_fast` (bit-faithful to the original sweep,
     10-30x faster) with optional causal decision-rule upgrades:
       - `P_rescue`: fold-internal conditional rescue probability P(r_m2=1 | r_m1=0, x)
       - `trust2_grid`: Skip-2nd-Verify threshold when p1_ex < tau_trust2
       - `Pair_win`: zero-extra-cost pairwise preference score on (z_m2 - z_m1)
  4. Built-in `--sanity-check` reproducing `TF_1MoE_RespComb` and `SkillMap_v2` (1-Scout & Multi-Scout)
     across all 7 paper splits and reporting exact wall-clock speedups.
"""
from __future__ import annotations

import os

# Enforce single-threaded BLAS BEFORE numpy/scipy import in main & spawned workers
for _env_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_env_var] = "1"

import argparse
import gc
import json
import multiprocessing as mp
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
for _p in (
    ROOT / "experiments/openspec",
    ROOT / "experiments/motivation",
    ROOT / "experiments/expert_mapping",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

CACHE_DIR = Path("/tmp/moer_fast_cache")
CACHE_VERSION = 1
BENCHMARKS = ["openspec", "rb2k_full6", "xrb", "sprout_hard"]
ALL_SCOUTS = [
    "qwen3_30b_a3b",
    "qwen3_30b_a3b_thinking",
    "qwen36_35b_a3b",
    "gemma4_26b_a4b",
]
FULL_DIR = ROOT / "results/pure_moe_oracle/full_48l"
H200_USD_PER_SEC = 3.50 / 3600.0

# Honest per-scout billing table: (active_B_params, measured_H200_sec_per_answer)
SCOUT_COSTS: dict[str, tuple[float, float]] = {
    "qwen3_30b_a3b":          (3.0, 0.0103),
    "qwen3_30b_a3b_thinking": (3.0, 0.0103),
    "qwen36_35b_a3b":         (3.0, 0.0103),
    "gemma4_26b_a4b":         (4.0, 0.0108),
}


def worker_init() -> None:
    """Guarantee single-threaded Accelerate/OpenBLAS in every worker process."""
    for v in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[v] = "1"
    warnings.filterwarnings("ignore")


# =============================================================================
# HONEST COST BILLING
# =============================================================================
def compute_custom_scout_cost(tag: str, ans_tok: np.ndarray, scouts: list[str] | tuple[str, ...]) -> np.ndarray:
    """Exact honest billing for ANY subset of local MoE scouts.
    - openspec: sum(active_b) * 0.25 * (160 + min(ans_tok, 1024))
    - USD benchmarks: sum(sec_per_ans) * H200_USD_PER_SEC
    Matches `compute_scout_cost_matrix` identically for 1-scout (3B) and 2-scout (3B+4B).
    """
    active_b = sum(SCOUT_COSTS[s][0] for s in scouts)
    sec_per_ans = sum(SCOUT_COSTS[s][1] for s in scouts)
    if tag == "openspec":
        return (active_b * 0.25 * (160.0 + np.minimum(ans_tok, 1024.0))).astype(np.float64)
    return np.full_like(ans_tok, sec_per_ans * H200_USD_PER_SEC, dtype=np.float64)


def compute_emb4b_cost(tag: str, ans_tok: np.ndarray) -> np.ndarray:
    """Exact Emb-4B 64-token verifier cost matching `run_unified_skill_cascade_v2.py`."""
    if tag == "openspec":
        return (4.0 * 0.25 * (160.0 + np.minimum(ans_tok, 64.0))).astype(np.float64)
    return np.full_like(ans_tok, 0.0060 * H200_USD_PER_SEC, dtype=np.float64)


# =============================================================================
# COMPACT FLOAT32 CACHE EXTRACTION & MMAP LOADING
# =============================================================================
def _extract_one_benchmark_cache(tag: str, force: bool = False) -> tuple[str, float]:
    worker_init()
    t0 = time.time()
    bdir = CACHE_DIR / tag
    done_flag = bdir / f"_DONE_v{CACHE_VERSION}.json"
    if done_flag.exists() and not force:
        return tag, 0.0
    bdir.mkdir(parents=True, exist_ok=True)

    from explore_capability_mapping_moer import (
        build_rich_worker_resp_vec,
        load_worker_response_experts,
    )
    from explore_cost_aware_moer import build_moer_features, load_benchmark
    from run_moer_capmap_v3_10router_plugin import to_12band_hell
    from run_unified_skill_cascade_v2 import load_emb4b_response_features

    d = load_benchmark(tag)
    Y = d["Y"].astype(np.float64)
    C = d["C"].astype(np.float64)
    N, M = Y.shape

    np.save(bdir / "Y.npy", Y)
    np.save(bdir / "C.npy", C)

    emb4b = np.nan_to_num(d["emb4b"].astype(np.float32), nan=0.0)
    np.save(bdir / "emb4b.npy", emb4b)

    emb_resp64, _ = load_emb4b_response_features(tag, N, M, emb4b)
    np.save(bdir / "emb4b_resp64.npy", emb_resp64.astype(np.float32))
    del emb_resp64

    # Query MoE raw distributions + precomputed v2 Step-1 arrays
    q3_r0 = np.nan_to_num(d["q3_r0"].astype(np.float32), nan=0.0)
    q3_r4 = np.nan_to_num(d["q3_r4"].astype(np.float32), nan=0.0)
    np.save(bdir / "q3_r0.npy", q3_r0)
    np.save(bdir / "q3_r4.npy", q3_r4)

    wr = load_worker_response_experts(tag, N, M)
    has_q8 = wr["q_r8"] is not None
    if has_q8:
        q_draft_raw = np.nan_to_num(wr["q_r8"].astype(np.float32), nan=0.0)
        np.save(bdir / "q3_r8.npy", q_draft_raw)
    else:
        q_draft_raw = q3_r4

    q3_f = build_moer_features(d["q3_r0"], q_draft_raw, d["q3_disp"], d["q3_eos"], top_k=8, include_self4=True)
    np.save(bdir / "q3_ent0.npy", q3_f["ent0"].astype(np.float32))
    np.save(bdir / "q3_ent4.npy", q3_f["ent4"].astype(np.float32))

    W_rich = build_rich_worker_resp_vec(wr)
    Q_12b = to_12band_hell(q_draft_raw)
    W_12b = 0.5 * to_12band_hell(wr["s4"]) + 0.5 * to_12band_hell(wr["body"])
    np.save(bdir / "W_rich.npy", W_rich.astype(np.float32))
    np.save(bdir / "Q_12b.npy", Q_12b.astype(np.float32))
    np.save(bdir / "W_12b.npy", W_12b.astype(np.float32))
    del wr, W_rich, Q_12b, W_12b, q3_f, q3_r0, q3_r4, q_draft_raw
    gc.collect()

    # Extract compact features for ALL 4 scouts
    scout_meta = {}
    prefix = "rb2k" if tag == "rb2k_full6" else tag
    keep_openspec = None
    if tag == "openspec":
        keep_openspec = ~np.load(ROOT / "results/openspec/labels.npz")["probe"].astype(bool)

    for sc in ALL_SCOUTS:
        fz = np.load(FULL_DIR / f"{prefix}_full_{sc}.npz")

        def rsh(k: str) -> np.ndarray:
            arr = fz[k]
            if tag == "openspec":
                return arr.reshape(1000, M, *arr.shape[1:])[keep_openspec]
            elif tag == "rb2k_full6":
                return arr.reshape(2000, 6, *arr.shape[1:])
            else:
                return arr.reshape(N, M, *arr.shape[1:])

        body = rsh("body_mean").astype(np.float32)
        e16 = rsh("end_16").astype(np.float32)
        s4 = rsh("start_4").astype(np.float32)
        last1 = rsh("last_1").astype(np.float32)
        rs = np.nan_to_num(rsh("router_stats").astype(np.float32), nan=0.0)
        ans_tok = np.nan_to_num(rsh("answer_tokens").astype(np.float64), nan=0.0)

        L, E = int(body.shape[2]), int(body.shape[3])
        l_sh_hi = max(2, int(L * 0.30))
        l_lo, l_hi = int(L * 0.50), max(int(L * 0.94), int(L * 0.50) + 1)
        l_pk_lo, l_pk_hi = int(L * 0.68), max(int(L * 0.86), int(L * 0.68) + 1)
        l_tf_lo = int(round(L * 0.70))
        l_tf_hi = max(l_tf_lo + 1, int(round(L * 0.84)))
        l_65_lo = int(round(L * 0.65))
        l_65_hi = max(l_65_lo + 1, int(round(L * 0.88)))
        l_deep_hi = min(L, max(int(L * 0.96), l_hi))

        def norm_prob(arr: np.ndarray) -> np.ndarray:
            sub = np.nan_to_num(arr, nan=0.0)
            sub = np.maximum(sub, 0.0)
            sub /= np.maximum(sub.sum(axis=-1, keepdims=True), 1e-9)
            return sub

        def band_hell(arr: np.ndarray, a: int, b: int) -> np.ndarray:
            sub = norm_prob(arr[:, :, a:b, :])
            return np.sqrt(np.maximum(sub.mean(axis=2), 0.0)).astype(np.float32)

        def band_ent(arr: np.ndarray, a: int, b: int) -> np.ndarray:
            sub = np.maximum(np.nan_to_num(arr[:, :, a:b, :].astype(np.float64), nan=0.0), 1e-9)
            sub /= sub.sum(axis=-1, keepdims=True)
            return (-(sub * np.log(sub)).sum(axis=-1) / np.log(E)).mean(axis=-1).astype(np.float64)

        # Exact v2 features (bit-identical to `load_scout_execution_features_v2`)
        b_shallow = band_hell(body, 0, l_sh_hi)
        edges = np.linspace(l_lo, l_hi, 4, dtype=int)
        b_parts = [band_hell(body, int(edges[i]), max(int(edges[i]) + 1, int(edges[i + 1]))) for i in range(3)]
        b_peak_body = band_hell(body, l_pk_lo, l_pk_hi)
        b_peak_e16 = band_hell(e16, l_pk_lo, l_pk_hi)
        b_peak_s4 = band_hell(s4, l_pk_lo, l_pk_hi)
        b_vel = (b_peak_e16 - b_peak_s4).astype(np.float32)

        p_pk = np.maximum(b_peak_body.astype(np.float64) ** 2, 1e-6)
        lp = np.log(p_pk)
        clr_pk = (lp - lp.mean(axis=-1, keepdims=True)).astype(np.float32)

        H_body = band_ent(body, l_pk_lo, l_pk_hi)
        H_end16 = band_ent(e16, l_pk_lo, l_pk_hi)
        H_body_50_92 = band_ent(body, l_lo, l_hi)
        H_body_65_88 = band_ent(body, l_65_lo, l_65_hi)
        H_end16_65_88 = band_ent(e16, l_65_lo, l_65_hi)

        local_raw = np.concatenate([b_peak_body, b_peak_e16, b_vel * 0.85], axis=-1).astype(np.float32)
        rs_deep = rs[:, :, l_lo:l_hi, :].reshape(N, M, -1).astype(np.float32)
        exec_deep = np.concatenate(
            b_parts + [b_peak_e16, b_peak_s4, b_vel * 0.85, clr_pk * 0.25], axis=-1
        ).astype(np.float32)

        # Normalized probability slice for flexible deep-band TF experiments (50%..96%)
        body_deep_p = norm_prob(body[:, :, l_lo:l_deep_hi, :]).astype(np.float32)

        # Compact pooled deep bands for end_16, start_4, last_1
        e16_70_84 = band_hell(e16, l_tf_lo, l_tf_hi)
        e16_65_88 = band_hell(e16, l_65_lo, l_65_hi)
        e16_50_92 = band_hell(e16, l_lo, l_hi)
        s4_70_84 = band_hell(s4, l_tf_lo, l_tf_hi)
        s4_65_88 = band_hell(s4, l_65_lo, l_65_hi)
        s4_50_92 = band_hell(s4, l_lo, l_hi)
        last1_70_84 = band_hell(last1, l_tf_lo, l_tf_hi)
        last1_65_88 = band_hell(last1, l_65_lo, l_65_hi)

        np.save(bdir / f"{sc}_ans_tok.npy", ans_tok)
        np.save(bdir / f"{sc}_shallow.npy", b_shallow)
        np.save(bdir / f"{sc}_deep_hell.npy", b_peak_body)
        np.save(bdir / f"{sc}_local_raw.npy", local_raw)
        np.save(bdir / f"{sc}_exec_deep.npy", exec_deep)
        np.save(bdir / f"{sc}_rs_deep.npy", rs_deep)
        np.save(bdir / f"{sc}_H_body.npy", H_body)
        np.save(bdir / f"{sc}_H_end16.npy", H_end16)
        np.save(bdir / f"{sc}_H_body_50_92.npy", H_body_50_92)
        np.save(bdir / f"{sc}_H_body_65_88.npy", H_body_65_88)
        np.save(bdir / f"{sc}_H_end16_65_88.npy", H_end16_65_88)
        np.save(bdir / f"{sc}_body_deep_p.npy", body_deep_p)
        np.save(bdir / f"{sc}_e16_70_84.npy", e16_70_84)
        np.save(bdir / f"{sc}_e16_65_88.npy", e16_65_88)
        np.save(bdir / f"{sc}_e16_50_92.npy", e16_50_92)
        np.save(bdir / f"{sc}_s4_70_84.npy", s4_70_84)
        np.save(bdir / f"{sc}_s4_65_88.npy", s4_65_88)
        np.save(bdir / f"{sc}_s4_50_92.npy", s4_50_92)
        np.save(bdir / f"{sc}_last1_70_84.npy", last1_70_84)
        np.save(bdir / f"{sc}_last1_65_88.npy", last1_65_88)

        scout_meta[sc] = {
            "L": L,
            "E": E,
            "l_lo": l_lo,
            "l_hi": l_hi,
            "l_deep_hi": l_deep_hi,
            "l_pk_lo": l_pk_lo,
            "l_pk_hi": l_pk_hi,
            "l_tf_lo": l_tf_lo,
            "l_tf_hi": l_tf_hi,
            "l_65_lo": l_65_lo,
            "l_65_hi": l_65_hi,
        }
        del fz, body, e16, s4, last1, rs, body_deep_p
        gc.collect()

    splits_ser = {
        sp: [[tr.tolist(), te.tolist()] for tr, te in folds]
        for sp, folds in d["splits"].items()
    }
    meta = {
        "version": CACHE_VERSION,
        "tag": tag,
        "name": d["name"],
        "N": N,
        "M": M,
        "has_q8": has_q8,
        "splits": splits_ser,
        "scouts": scout_meta,
    }
    (bdir / "meta.json").write_text(json.dumps(meta))
    done_flag.write_text(json.dumps({"version": CACHE_VERSION, "seconds": round(time.time() - t0, 2)}))
    return tag, time.time() - t0


def ensure_fast_cache(benchmarks: list[str] = BENCHMARKS, force: bool = False, max_workers: int = 4) -> float:
    """Ensure compact float32 mmap cache exists in `/tmp/moer_fast_cache/` (parallel across benchmarks)."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    todo = [t for t in benchmarks if force or not (CACHE_DIR / t / f"_DONE_v{CACHE_VERSION}.json").exists()]
    if not todo:
        return 0.0
    t0 = time.time()
    print(f"[FastCache] Extracting compact float32 caches for {todo} into {CACHE_DIR}...", flush=True)
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=min(max_workers, len(todo)), mp_context=ctx, initializer=worker_init) as ex:
        futs = {ex.submit(_extract_one_benchmark_cache, tag, force): tag for tag in todo}
        for fut in as_completed(futs):
            tag, sec = fut.result()
            print(f"  [FastCache] {tag:12s} ready in {sec:.1f}s", flush=True)
    dt = time.time() - t0
    print(f"[FastCache] All caches ready in {dt:.1f}s.", flush=True)
    return dt


class FastBenchCache:
    """Zero-copy mmap reader for a cached benchmark in `/tmp/moer_fast_cache/{tag}/`."""

    def __init__(self, tag: str):
        self.tag = tag
        self.bdir = CACHE_DIR / tag
        self.meta = json.loads((self.bdir / "meta.json").read_text())
        self.name: str = self.meta["name"]
        self.N: int = int(self.meta["N"])
        self.M: int = int(self.meta["M"])
        self.has_q8: bool = bool(self.meta["has_q8"])
        self.scouts: dict = self.meta["scouts"]
        self.splits: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {
            sp: [(np.asarray(tr, dtype=np.int64), np.asarray(te, dtype=np.int64)) for tr, te in folds]
            for sp, folds in self.meta["splits"].items()
        }
        self._handles: dict[str, np.ndarray] = {}

    def get(self, key: str, mmap: bool = True) -> np.ndarray:
        if key not in self._handles:
            path = self.bdir / f"{key}.npy"
            self._handles[key] = np.load(path, mmap_mode="r" if mmap else None)
        return self._handles[key]

    def load_emb_delta64(self, idx: np.ndarray | slice | None = None) -> np.ndarray:
        emb = self.get("emb4b")
        r64 = self.get("emb4b_resp64")
        if idx is not None:
            emb = np.asarray(emb[idx], dtype=np.float32)
            r64 = np.asarray(r64[idx], dtype=np.float32)
        else:
            emb = np.asarray(emb, dtype=np.float32)
            r64 = np.asarray(r64, dtype=np.float32)
        q_n = emb / np.maximum(np.linalg.norm(emb, axis=-1, keepdims=True), 1e-8)
        return (r64 - q_n[:, None, :]).astype(np.float32)

    def get_scout_band_body(
        self,
        scout: str,
        lo_frac: float = 0.70,
        hi_frac: float = 0.84,
        mode: str = "perlayer_hell",
        idx: np.ndarray | None = None,
        n_subbands: int = 4,
    ) -> np.ndarray:
        """Instant flexible deep-layer extraction from cached normalized probability slice."""
        sm = self.scouts[scout]
        L = sm["L"]
        l_base = sm["l_lo"]
        l_max = sm["l_deep_hi"]
        lo = max(l_base, int(round(L * lo_frac)))
        hi = min(l_max, max(lo + 1, int(round(L * hi_frac))))
        a, b = lo - l_base, hi - l_base

        arr = self.get(f"{scout}_body_deep_p")
        sub = np.asarray(arr[idx, :, a:b, :] if idx is not None else arr[:, :, a:b, :], dtype=np.float32)
        n_q, M, n_l, E = sub.shape

        if mode == "perlayer_hell":
            return np.sqrt(np.maximum(sub, 0.0)).reshape(n_q, M, -1).astype(np.float32)
        elif mode == "pooled_hell":
            return np.sqrt(np.maximum(sub.mean(axis=2), 0.0)).astype(np.float32)
        elif mode == "pooled_clr":
            p = np.maximum(sub.mean(axis=2).astype(np.float64), 1e-6)
            lp = np.log(p)
            return (lp - lp.mean(axis=-1, keepdims=True)).astype(np.float32)
        elif mode == "perlayer_clr":
            p = np.maximum(sub.astype(np.float64), 1e-6)
            lp = np.log(p)
            return (lp - lp.mean(axis=-1, keepdims=True)).reshape(n_q, M, -1).astype(np.float32)
        elif mode == "subbands_hell":
            edges = np.linspace(0, n_l, n_subbands + 1, dtype=int)
            parts = []
            for i in range(n_subbands):
                s0 = int(edges[i])
                s1 = max(s0 + 1, int(edges[i + 1]))
                s1 = min(s1, n_l)
                parts.append(np.sqrt(np.maximum(sub[:, :, s0:s1, :].mean(axis=2), 0.0)))
            return np.concatenate(parts, axis=-1).astype(np.float32)
        elif mode == "perlayer_hell_clr":
            h = np.sqrt(np.maximum(sub, 0.0)).reshape(n_q, M, -1).astype(np.float32)
            p = np.maximum(sub.mean(axis=2).astype(np.float64), 1e-6)
            lp = np.log(p)
            c = (lp - lp.mean(axis=-1, keepdims=True)).astype(np.float32)
            # Match RMS scale before concatenating
            h_n = h / np.maximum(np.linalg.norm(h, axis=-1, keepdims=True), 1e-8)
            c_n = c / np.maximum(np.linalg.norm(c, axis=-1, keepdims=True), 1e-8)
            return np.concatenate([h_n, c_n * 0.5], axis=-1).astype(np.float32)
        raise ValueError(f"Unknown body mode: {mode}")


# Per-worker cache of FastBenchCache instances (avoids re-opening mmap handles per fold)
_WORKER_CACHE: dict[str, FastBenchCache] = {}


def get_bench_cache(tag: str) -> FastBenchCache:
    if tag not in _WORKER_CACHE:
        _WORKER_CACHE[tag] = FastBenchCache(tag)
    return _WORKER_CACHE[tag]


# =============================================================================
# PARALLEL LPT FOLD RUNNER
# =============================================================================
def build_lpt_fold_specs(benchmarks: list[str] = BENCHMARKS) -> list[tuple[str, str, int]]:
    """Return all (tag, sp_name, fold_idx) ordered heaviest-first (xrb -> sprout -> rb2k -> openspec)."""
    order = {"xrb": 0, "sprout_hard": 1, "rb2k_full6": 2, "openspec": 3}
    b_sorted = sorted(benchmarks, key=lambda t: order.get(t, 99))
    specs = []
    for tag in b_sorted:
        bc = FastBenchCache(tag)
        # Put OOD before ID on xrb since OOD folds have ~7.5k tr vs ID 4.5k tr
        for sp in sorted(bc.splits.keys(), key=lambda s: 0 if s == "OOD" else 1):
            for fi in range(len(bc.splits[sp])):
                specs.append((tag, sp, fi))
    return specs


def run_fold_tasks_parallel(
    fold_worker_fn: Callable[..., Any],
    benchmarks: list[str] = BENCHMARKS,
    max_workers: int = 6,
    shared_config: Any = None,
) -> dict[tuple[str, str, int], Any]:
    """Execute `fold_worker_fn(tag, sp_name, fold_idx, shared_config)` across all folds in parallel."""
    specs = build_lpt_fold_specs(benchmarks)
    results: dict[tuple[str, str, int], Any] = {}
    if max_workers <= 1:
        for tag, sp, fi in specs:
            results[(tag, sp, fi)] = fold_worker_fn(tag, sp, fi, shared_config)
        return results

    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=min(max_workers, len(specs)),
        mp_context=ctx,
        initializer=worker_init,
    ) as ex:
        futs = {
            ex.submit(fold_worker_fn, tag, sp, fi, shared_config): (tag, sp, fi)
            for tag, sp, fi in specs
        }
        for fut in as_completed(futs):
            key = futs[fut]
            results[key] = fut.result()
    return results


# =============================================================================
# VECTORIZED PARETO & CASCADE POLICY ENGINE (EXACT + CAUSAL UPGRADES)
# =============================================================================
def evaluate_pareto_frontier(
    points: list[tuple[float, float, float]],
    c_lo: float,
    c_bs: float,
    bs_acc: float,
) -> dict:
    """Exact upper-left non-dominated Pareto envelope metrics matching `run_unified_skill_cascade.py`."""
    pts = sorted(points, key=lambda x: (x[0], -x[1]))
    env = []
    best_a = -1e9
    for c, a, calls in pts:
        if a > best_a + 1e-9:
            env.append((c, a, calls))
            best_a = a
    ec = np.array([p[0] for p in env], dtype=np.float64)
    ea = np.array([p[1] for p in env], dtype=np.float64)
    grid = np.linspace(c_lo, c_bs, 500)
    aiq_bs = float(np.trapezoid(np.interp(grid, ec, ea, left=ea[0], right=ea[-1]), grid) / max(c_bs - c_lo, 1e-12))
    acc_at_bs = float(np.interp(c_bs, ec, ea, left=ea[0], right=ea[-1]))

    def sav_at(frac: float) -> float | None:
        tgt = frac * bs_acc
        if ea[-1] < tgt:
            return None
        if ea[0] >= tgt:
            c_req = ec[0]
        else:
            c_req = float(np.interp(tgt, ea, ec))
        return round((1.0 - c_req / c_bs) * 100.0, 2)

    step = max(1, len(env) // 25)
    curve_small = [
        {"cost_pct_bs": round(c / c_bs * 100.0, 2), "acc": round(a, 2), "avg_calls": round(cl, 3)}
        for c, a, cl in (env[::step] + ([env[-1]] if env[-1] not in env[::step] else []))
    ]
    return {
        "aiq_bs": round(aiq_bs, 2),
        "acc_at_bs_cost": round(acc_at_bs, 2),
        "max_acc": round(float(ea[-1]), 2),
        "max_calls": round(float(env[-1][2]), 3),
        "sav95": sav_at(0.95),
        "sav98": sav_at(0.98),
        "sav99": sav_at(0.99),
        "sav100": sav_at(1.00),
        "curve": curve_small,
    }


def ver_auroc_macro(Y_ev: np.ndarray, P_mat: np.ndarray) -> float:
    yb = (Y_ev >= 0.5).astype(int)
    M = Y_ev.shape[1]
    aucs = [roc_auc_score(yb[:, m], P_mat[:, m]) * 100.0 for m in range(M) if len(np.unique(yb[:, m])) == 2]
    return round(float(np.mean(aucs)), 2) if aucs else 50.0


def sweep_pre_route_points_fast(
    Y_ev: np.ndarray, C_ev: np.ndarray, P_hat: np.ndarray, C_hat: np.ndarray
) -> list[tuple[float, float, float]]:
    c_scale = max(float(np.median(C_ev.mean(0))), 1e-9)
    lams = np.concatenate([[0.0], np.geomspace(1e-4 / c_scale, 1e3 / c_scale, 70)])
    # Vectorized over all 71 lambdas: (L, N, M)
    scores = P_hat[None, :, :] - lams[:, None, None] * C_hat[None, :, :]
    ch = scores.argmax(axis=2)  # (L, N)
    N = Y_ev.shape[0]
    idx = np.arange(N)[None, :]
    costs = C_ev[idx, ch].mean(axis=1)
    accs = Y_ev[idx, ch].mean(axis=1) * 100.0
    return [(float(costs[i]), float(accs[i]), 1.0) for i in range(len(lams))]


def sweep_unified_cascade_points_fast(
    Y_ev: np.ndarray,
    C_ev: np.ndarray,
    C_scout: np.ndarray,
    P_s1: np.ndarray,
    C_hat: np.ndarray,
    P_exec: np.ndarray,
    C_scout_hat: np.ndarray | None = None,
    P_rescue: np.ndarray | None = None,
    trust2_grid: tuple[float, ...] = (-1.0,),
    Pair_win: np.ndarray | None = None,
    skip_grid: tuple[float, ...] = (0.88, 0.96, 1.01),
    compute_rand: bool = False,
) -> tuple[list[tuple[float, float, float]], list[tuple[float, float, float]]]:
    """Vectorized 2-Step Expected-Utility Cascade Sweep (exact match to original when
    P_rescue=None, trust2_grid=(-1.0,), Pair_win=None; 10-30x faster!).

    Causal Upgrades (all strictly single-answer causal & honestly billed):
      - `P_rescue`: (N, M, M) where `P_rescue[i, m1, m2] = P_hat(r_m2 = 1 | r_m1 = 0, x_i)`.
        Replaces independence assumption `(1 - p1_ex) * P_s1[i, m2]` with
        `(1 - p1_ex) * P_rescue[i, m1, m2]`.
      - `trust2_grid`: Skip-2nd-Verify threshold `tau_trust2`. When `p1_ex < tau_trust2`,
        accept backup `m2` directly (`Y_ev[i, m2]`) WITHOUT paying `C_scout[i, m2]`!
        Ex-ante expected backup cost is also reduced to `C_hat[i, m2]` (causal since `p1_ex` is known).
      - `Pair_win`: (N, M, M) boolean or float (>0.5 means prefer m2 over m1) computed ONLY
        from already-prefilled solo vectors `(z_m1, z_m2)` when 2nd verify IS run. Zero extra forward pass!
    """
    N, M = Y_ev.shape
    idx = np.arange(N)
    V_hat = C_scout if C_scout_hat is None else C_scout_hat
    CV_full = C_hat + V_hat  # (N, M)
    c_scale = max(float(np.median(C_ev.mean(0))), 1e-9)

    pts = sweep_pre_route_points_fast(Y_ev, C_ev, P_s1, C_hat)
    rand_pts = list(pts) if compute_rand else []

    lam1_grid = np.concatenate([[0.0], np.geomspace(5e-3 / c_scale, 25.0 / c_scale, 14)])
    lam2_grid = np.concatenate([[0.0], np.geomspace(1e-3 / c_scale, 60.0 / c_scale, 18)])
    skip_arr = np.asarray(skip_grid, dtype=np.float64)  # (S,)
    L2 = len(lam2_grid)
    S = len(skip_arr)
    idx_2d = idx[None, :]  # (1, N)

    # Deduplicate identical m1 assignments across lam1_grid for extra speed
    seen_m1: set[bytes] = set()
    for lam1 in lam1_grid:
        m1 = (P_s1 - lam1 * C_hat).argmax(axis=1)  # (N,)
        key = m1.tobytes()
        if key in seen_m1:
            continue
        seen_m1.add(key)

        p1_s1 = P_s1[idx, m1]      # (N,)
        p1_ex = P_exec[idx, m1]    # (N,)
        y1 = Y_ev[idx, m1]         # (N,)
        c1 = C_ev[idx, m1]         # (N,)
        sc1 = C_scout[idx, m1]     # (N,)
        c1_ver = c1 + sc1          # (N,)

        # Effective rescue probability matrix for this m1: (N, M)
        P_r = P_s1 if P_rescue is None else P_rescue[idx, m1, :]

        # Worst-case escalation check (does not depend on p1_ex):
        # If trust2_grid has any >= 0 threshold, worst-case (p1_ex=0) skips 2nd verify, so cost is C_hat!
        skip_mask_s = p1_s1[None, :] < skip_arr[:, None]  # (S, N)

        for tau_t2 in trust2_grid:
            skip_v2 = p1_ex < tau_t2  # (N,) boolean: known causally right after verifying m1!
            # Expected marginal cost of escalating to m2
            eff_cost = np.where(skip_v2[:, None], C_hat, CV_full)  # (N, M)
            # Worst-case cost at p1_ex=0: if 0 < tau_t2 then C_hat else CV_full
            wc_cost = C_hat if (0.0 < tau_t2) else CV_full

            # Vectorized over all L2 values of lam2: (L2, N, M)
            u_esc = (1.0 - p1_ex)[None, :, None] * P_r[None, :, :] - lam2_grid[:, None, None] * eff_cost[None, :, :]
            u_esc[:, idx, m1] = -1e18
            m2 = u_esc.argmax(axis=2)          # (L2, N)
            best_u = u_esc[np.arange(L2)[:, None], idx_2d, m2]  # (L2, N)

            u_wc = P_r[None, :, :] - lam2_grid[:, None, None] * wc_cost[None, :, :]
            u_wc[:, idx, m1] = -1e18
            can_ever_esc = u_wc.max(axis=2) > 0.0  # (L2, N)

            y_m2 = Y_ev[idx_2d, m2]      # (L2, N)
            c_m2 = C_ev[idx_2d, m2]      # (L2, N)
            sc_m2 = C_scout[idx_2d, m2]  # (L2, N)

            if Pair_win is None:
                prefer_m2_v2 = P_exec[idx_2d, m2] > p1_ex[None, :]
            else:
                prefer_m2_v2 = Pair_win[idx_2d, m1[None, :], m2] > 0.5

            # When skip_v2 is True, directly accept m2 without paying sc_m2!
            prefer_m2 = np.where(skip_v2[None, :], True, prefer_m2_v2)
            y2_win = np.where(prefer_m2, y_m2, y1[None, :])
            c2_tot = c1_ver[None, :] + c_m2 + np.where(skip_v2[None, :], 0.0, sc_m2)

            # Broadcast across skip_grid (S, L2, N)
            verify = can_ever_esc[None, :, :] & skip_mask_s[:, None, :]
            esc = verify & (best_u[None, :, :] > 0.0)
            tot_c = np.where(esc, c2_tot[None, :, :], np.where(verify, c1_ver[None, None, :], c1[None, None, :]))
            tot_y = np.where(esc, y2_win[None, :, :], y1[None, None, :])

            mean_c = tot_c.mean(axis=2)          # (S, L2)
            mean_y = tot_y.mean(axis=2) * 100.0  # (S, L2)
            mean_esc = esc.mean(axis=2)          # (S, L2)

            for si in range(S):
                for li in range(L2):
                    r = float(mean_esc[si, li])
                    pts.append((float(mean_c[si, li]), float(mean_y[si, li]), 1.0 + r))
                    if compute_rand and 0.0 < r < 1.0:
                        rc = float((1.0 - r) * c1_ver.mean() + r * c2_tot[li].mean())
                        ra = float(((1.0 - r) * y1.mean() + r * y2_win[li].mean()) * 100.0)
                        rand_pts.append((rc, ra, 1.0 + r))
    return pts, rand_pts


# =============================================================================
# PROSPECTIVE FROZEN POLICY EVALUATION & FAST SELECTION (STRICTLY TRAIN-FOLD LOO!)
# =============================================================================
def eval_policy_v3(
    Y: np.ndarray,
    C: np.ndarray,
    C_sc: np.ndarray,
    P_s1: np.ndarray,
    C_hat: np.ndarray,
    P_ex: np.ndarray | None,
    V_hat: np.ndarray,
    policy: tuple,
    P_rescue: np.ndarray | None = None,
    Pair_win: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate a single frozen policy on held-out queries (100% causal, zero test peeking)."""
    N = len(Y)
    idx = np.arange(N)
    if policy[0] == "pre":
        m1 = (P_s1 - policy[1] * C_hat).argmax(axis=1)
        return Y[idx, m1], C[idx, m1], np.zeros(N), np.zeros(N)

    _, lam1, lam2, tau_skip, tau_t2 = policy
    m1 = (P_s1 - lam1 * C_hat).argmax(axis=1)
    p1_s1 = P_s1[idx, m1]
    p1_ex = P_ex[idx, m1]
    y1, c1, sc1 = Y[idx, m1], C[idx, m1], C_sc[idx, m1]
    P_r = P_s1 if P_rescue is None else P_rescue[idx, m1, :]

    skip_v2 = p1_ex < tau_t2
    eff_cost = np.where(skip_v2[:, None], C_hat, C_hat + V_hat)
    wc_cost = C_hat if (0.0 < tau_t2) else (C_hat + V_hat)

    u_esc = (1.0 - p1_ex)[:, None] * P_r - lam2 * eff_cost
    u_esc[idx, m1] = -1e18
    m2 = u_esc.argmax(axis=1)
    best_u = u_esc[idx, m2]

    u_wc = P_r - lam2 * wc_cost
    u_wc[idx, m1] = -1e18
    can_ever_esc = u_wc.max(axis=1) > 0.0
    ver = can_ever_esc & (p1_s1 < tau_skip)
    esc = ver & (best_u > 0.0)

    if Pair_win is None:
        prefer_m2_v2 = P_ex[idx, m2] > p1_ex
    else:
        prefer_m2_v2 = Pair_win[idx, m1, m2] > 0.5
    prefer_m2 = np.where(skip_v2, True, prefer_m2_v2)

    y2_win = np.where(prefer_m2, Y[idx, m2], y1)
    c2_tot = c1 + sc1 + C[idx, m2] + np.where(skip_v2, 0.0, C_sc[idx, m2])
    return (
        np.where(esc, y2_win, y1),
        np.where(esc, c2_tot, np.where(ver, c1 + sc1, c1)),
        ver.astype(float),
        esc.astype(float),
    )


def select_prospective_policies_fast(
    Y_tr: np.ndarray,
    C_tr: np.ndarray,
    C_sc_tr: np.ndarray,
    P_s1_loo: np.ndarray,
    C_hat_loo: np.ndarray,
    P_ex_loo: np.ndarray | None,
    V_hat_tr: np.ndarray,
    allow_cascade: bool = True,
    P_rescue_loo: np.ndarray | None = None,
    Pair_win_loo: np.ndarray | None = None,
    trust2_grid: tuple[float, ...] = (-1.0,),
    budget_fracs: tuple[float, ...] = (0.50, 1.00),
) -> dict[float, tuple]:
    """Vectorized prospective frozen-policy selection strictly on training-fold LOO predictions."""
    m_accs = Y_tr.mean(0) * 100.0
    m_costs = C_tr.mean(0)
    bs_tr = int(np.argmax(m_accs))
    c_bs_tr = float(m_costs[bs_tr])
    c_scale_tr = max(float(np.median(m_costs)), 1e-9)

    N_tr = len(Y_tr)
    idx = np.arange(N_tr)
    idx_2d = idx[None, :]

    cand: list[tuple[tuple, float, float]] = []
    # Pre-routing candidates (vectorized)
    l1_pre = np.concatenate([[0.0], np.geomspace(1e-3 / c_scale_tr, 60.0 / c_scale_tr, 60)])
    ch = (P_s1_loo[None, :, :] - l1_pre[:, None, None] * C_hat_loo[None, :, :]).argmax(axis=2)
    pc = C_tr[idx_2d, ch].mean(axis=1)
    py = Y_tr[idx_2d, ch].mean(axis=1) * 100.0
    for i, l1 in enumerate(l1_pre):
        cand.append((("pre", float(l1)), float(pc[i]), float(py[i])))

    if allow_cascade and P_ex_loo is not None:
        CV_full = C_hat_loo + V_hat_tr
        lam1_grid = np.concatenate([[0.0], np.geomspace(5e-3 / c_scale_tr, 25.0 / c_scale_tr, 12)])
        lam2_grid = np.concatenate([[0.0], np.geomspace(1e-3 / c_scale_tr, 60.0 / c_scale_tr, 14)])
        skip_arr = np.asarray([0.88, 0.96, 1.01], dtype=np.float64)
        L2, S = len(lam2_grid), len(skip_arr)
        seen_m1: set[bytes] = set()

        for l1 in lam1_grid:
            m1 = (P_s1_loo - l1 * C_hat_loo).argmax(axis=1)
            kb = m1.tobytes()
            if kb in seen_m1:
                continue
            seen_m1.add(kb)
            p1_s1 = P_s1_loo[idx, m1]
            p1_ex = P_ex_loo[idx, m1]
            y1, c1, sc1 = Y_tr[idx, m1], C_tr[idx, m1], C_sc_tr[idx, m1]
            c1_ver = c1 + sc1
            P_r = P_s1_loo if P_rescue_loo is None else P_rescue_loo[idx, m1, :]
            skip_mask_s = p1_s1[None, :] < skip_arr[:, None]

            for tau_t2 in trust2_grid:
                skip_v2 = p1_ex < tau_t2
                eff_cost = np.where(skip_v2[:, None], C_hat_loo, CV_full)
                wc_cost = C_hat_loo if (0.0 < tau_t2) else CV_full

                u_esc = (1.0 - p1_ex)[None, :, None] * P_r[None, :, :] - lam2_grid[:, None, None] * eff_cost[None, :, :]
                u_esc[:, idx, m1] = -1e18
                m2 = u_esc.argmax(axis=2)
                best_u = u_esc[np.arange(L2)[:, None], idx_2d, m2]

                u_wc = P_r[None, :, :] - lam2_grid[:, None, None] * wc_cost[None, :, :]
                u_wc[:, idx, m1] = -1e18
                can_ever_esc = u_wc.max(axis=2) > 0.0

                if Pair_win_loo is None:
                    prefer_m2_v2 = P_ex_loo[idx_2d, m2] > p1_ex[None, :]
                else:
                    prefer_m2_v2 = Pair_win_loo[idx_2d, m1[None, :], m2] > 0.5
                prefer_m2 = np.where(skip_v2[None, :], True, prefer_m2_v2)

                y2_win = np.where(prefer_m2, Y_tr[idx_2d, m2], y1[None, :])
                c2_tot = c1_ver[None, :] + C_tr[idx_2d, m2] + np.where(skip_v2[None, :], 0.0, C_sc_tr[idx_2d, m2])

                ver = can_ever_esc[None, :, :] & skip_mask_s[:, None, :]
                esc = ver & (best_u[None, :, :] > 0.0)
                tc = np.where(esc, c2_tot[None, :, :], np.where(ver, c1_ver[None, None, :], c1[None, None, :])).mean(axis=2)
                ty = np.where(esc, y2_win[None, :, :], y1[None, None, :]).mean(axis=2) * 100.0
                for si in range(S):
                    for li in range(L2):
                        cand.append(
                            (("casc", float(l1), float(lam2_grid[li]), float(skip_arr[si]), float(tau_t2)),
                             float(tc[si, li]), float(ty[si, li]))
                        )

    out = {}
    for frac in budget_fracs:
        feas = [x for x in cand if x[1] <= frac * c_bs_tr]
        out[frac] = max(feas, key=lambda x: x[2])[0] if feas else min(cand, key=lambda x: x[1])[0]
    return out


# =============================================================================
# 7-SPLIT MACRO SUMMARIZER
# =============================================================================
def summarize_7splits(bench_results: dict[str, dict], method_keys: list[str] | None = None) -> dict[str, dict]:
    """Compute exact 7-split macro averages matching `run_training_free_moer.py`."""
    sp_list = [
        (t, sp, bench_results[t]["splits"][sp])
        for t in BENCHMARKS
        if t in bench_results
        for sp in bench_results[t]["splits"]
    ]
    id_list = [x for x in sp_list if x[1] == "ID"]
    ood_list = [x for x in sp_list if x[1] == "OOD"]
    if method_keys is None:
        method_keys = list(sp_list[0][2]["methods"].keys())

    macro = {}
    for mk in method_keys:
        vau = float(np.mean([sd["methods"][mk]["ver_auroc"] for _, _, sd in sp_list]))
        ai = float(np.mean([sd["methods"][mk]["aiq_bs"] for _, _, sd in sp_list]))
        iai = float(np.mean([sd["methods"][mk]["aiq_bs"] for _, _, sd in id_list])) if id_list else 0.0
        oai = float(np.mean([sd["methods"][mk]["aiq_bs"] for _, _, sd in ood_list])) if ood_list else 0.0
        sbs = float(np.mean([sd["methods"][mk]["acc_at_bs_cost"] for _, _, sd in sp_list]))
        ma = float(np.mean([sd["methods"][mk]["max_acc"] for _, _, sd in sp_list]))
        s95 = [sd["methods"][mk]["sav95"] for _, _, sd in sp_list if sd["methods"][mk]["sav95"] is not None]
        s100 = [sd["methods"][mk]["sav100"] for _, _, sd in sp_list if sd["methods"][mk]["sav100"] is not None]
        ge_bs = sum(1 for _, _, sd in sp_list if sd["methods"][mk]["acc_at_bs_cost"] >= sd["best_single_acc"] - 1e-9)
        macro[mk] = {
            "ver_auroc": round(vau, 2),
            "aiq": round(ai, 2),
            "id_aiq": round(iai, 2),
            "ood_aiq": round(oai, 2),
            "score_at_bs": round(sbs, 2),
            "max_acc": round(ma, 2),
            "sav95": round(float(np.mean(s95)), 1) if s95 else None,
            "sav95_n": len(s95),
            "sav100": round(float(np.mean(s100)), 1) if s100 else None,
            "sav100_n": len(s100),
            "ge_bs": ge_bs,
        }
    return macro


def print_7split_table(macro: dict[str, dict], title: str = "7-SPLIT MACRO SUMMARY") -> None:
    print(f"\n{'='*112}", flush=True)
    print(title, flush=True)
    print(f"{'='*112}", flush=True)
    print(
        f"  {'Method':34s} | {'VerAUC':>6s} | {'AIQ':>6s} | {'ID_AIQ':>6s} | {'OODAIQ':>6s} | {'S@BS':>6s} | {'Sav95% (n)':>11s} | {'>=BS':>4s}",
        flush=True,
    )
    print("  " + "-" * 104, flush=True)
    for mk, m in macro.items():
        s95 = f"{m['sav95']:5.1f}% ({m['sav95_n']})" if m["sav95"] is not None else "   N/A (0)"
        print(
            f"  {mk:34s} | {m['ver_auroc']:5.2f}% | {m['aiq']:5.2f}% | {m['id_aiq']:5.2f}% | "
            f"{m['ood_aiq']:5.2f}% | {m['score_at_bs']:5.2f}% | {s95:>11s} | {m['ge_bs']:d}/7",
            flush=True,
        )


# =============================================================================
# SANITY-CHECK WORKERS: EXACT REPRODUCTION OF TF_1MoE_RespComb & FULL v2
# =============================================================================
def _l2_norm32(X: np.ndarray) -> np.ndarray:
    X = np.nan_to_num(X.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    return X / np.maximum(np.linalg.norm(X, axis=-1, keepdims=True), 1e-8)


def _sanity_tf_fold_worker(tag: str, sp: str, fi: int, cfg: Any) -> dict:
    from run_training_free_moer import (
        extract_query_band_50_100,
        nw_step1_predict,
        prep_query,
        prep_resp,
        tf_step2_fold,
    )

    bc = get_bench_cache(tag)
    tr, te = bc.splits[sp][fi]
    Y = bc.get("Y")
    C = bc.get("C")
    q_r0 = np.asarray(bc.get("q3_r0"), dtype=np.float32)
    q_r4 = np.asarray(bc.get("q3_r4"), dtype=np.float32)
    q_s0 = extract_query_band_50_100(q_r0)
    q_s4 = extract_query_band_50_100(q_r4)
    q_s0s4 = np.hstack([q_s0, q_s4])

    Qs_tr, Qs_te = prep_query(q_s0s4[tr], q_s0s4[te])
    P_s1, C_s1 = nw_step1_predict(Qs_tr, Qs_te, Y[tr], C[tr])

    z_tr = bc.get_scout_band_body("qwen3_30b_a3b", 0.70, 0.84, "perlayer_hell", idx=tr)
    z_te = bc.get_scout_band_body("qwen3_30b_a3b", 0.70, 0.84, "perlayer_hell", idx=te)
    Zt, Ze = prep_resp(z_tr, z_te, "per_model")
    r_q3 = tf_step2_fold(Qs_tr, Qs_te, [Zt], [Ze], Y[tr], include_joint=False)

    ans_tok = bc.get("qwen3_30b_a3b_ans_tok")
    c_sc1_tr = compute_custom_scout_cost(tag, ans_tok[tr], ["qwen3_30b_a3b"])
    return {
        "te": te,
        "P_s1": P_s1,
        "C_s1": C_s1,
        "P_resp_comb": r_q3["resp_comb"],
        "C_sc1_hat": np.broadcast_to(c_sc1_tr.mean(axis=0, keepdims=True), (len(te), bc.M)).copy(),
    }


def _sanity_v2_fold_worker(tag: str, sp: str, fi: int, cfg: Any) -> dict:
    from explore_capability_mapping_moer import fit_shared_competence_V
    from explore_cost_aware_moer import l2_norm_rows, safe_probs
    from probe_moer_v3_breakthrough import (
        compute_layer_weights_train,
        dual_linear_ridge_oof_and_test,
        dual_logistic_multilabel_oof_and_test,
        flatten_weighted_layers,
        jensen_corrected_cost_pred,
        rbf_kernel_oof_and_test,
    )
    from run_moer_capmap_v3_10router_plugin import (
        fast_svd_basis,
        platt_oof_and_test,
        safe_lgt,
        target_skill_alignment_loo_and_test,
        whitened_fisher_loo_and_test,
    )
    from run_unified_skill_cascade_v2 import (
        calibrate_scalar_block_oof,
        compute_local_simk_features,
        fit_demand_and_entropy_signal_v2,
        fit_query_conditioned_experience_kernel,
        fuse_log_odds_oof,
        make_style_confounders,
        shallow_purge_and_whiten,
    )

    bc = get_bench_cache(tag)
    tr, te = bc.splits[sp][fi]
    n_tr, n_te, M = len(tr), len(te), bc.M
    Y = np.asarray(bc.get("Y"), dtype=np.float64)
    C = np.asarray(bc.get("C"), dtype=np.float64)
    Y_tr = Y[tr]
    C_tr = C[tr]

    q3_r0 = np.asarray(bc.get("q3_r0"), dtype=np.float32)
    q_draft = np.asarray(bc.get("q3_r8") if bc.has_q8 else bc.get("q3_r4"), dtype=np.float32)
    P0_tr = np.sqrt(safe_probs(q3_r0[tr])).astype(np.float32)
    P0_te = np.sqrt(safe_probs(q3_r0[te])).astype(np.float32)
    P4_tr = np.sqrt(safe_probs(q_draft[tr])).astype(np.float32)
    P4_te = np.sqrt(safe_probs(q_draft[te])).astype(np.float32)
    Sh_tr, Sh_te = (P4_tr - P0_tr).astype(np.float32), (P4_te - P0_te).astype(np.float32)

    ent0 = bc.get("q3_ent0")
    ent4 = bc.get("q3_ent4")
    ent0_tr, ent0_te = np.asarray(ent0[tr], dtype=np.float32), np.asarray(ent0[te], dtype=np.float32)
    ent4_tr, ent4_te = np.asarray(ent4[tr], dtype=np.float32), np.asarray(ent4[te], dtype=np.float32)
    Q_12b = bc.get("Q_12b")
    Q_12b_tr, Q_12b_te = np.asarray(Q_12b[tr], dtype=np.float32), np.asarray(Q_12b[te], dtype=np.float32)
    W_12b_tr = np.asarray(bc.get("W_12b")[tr], dtype=np.float32)
    W_rich_tr = np.asarray(bc.get("W_rich")[tr], dtype=np.float32)

    Q_moe_q_tr = np.hstack([
        l2_norm_rows(Q_12b_tr.reshape(n_tr, -1)),
        l2_norm_rows(ent0_tr) * 0.3,
        l2_norm_rows(ent4_tr) * 0.3,
    ]).astype(np.float32)
    Q_moe_q_te = np.hstack([
        l2_norm_rows(Q_12b_te.reshape(n_te, -1)),
        l2_norm_rows(ent0_te) * 0.3,
        l2_norm_rows(ent4_te) * 0.3,
    ]).astype(np.float32)

    qv_tr = np.var(Y_tr, axis=1)
    sw_tr = 1.0 + 3.0 * (qv_tr / max(float(qv_tr.mean()), 1e-6))
    c_sc = max(float(np.median(C_tr)), 1e-9)
    logC_tr = np.log1p(np.maximum(C_tr, 0.0) / c_sc)

    # Offline experience distillation
    Psi_flat = W_rich_tr.reshape(-1, W_rich_tr.shape[-1])
    y_flat = Y_tr.reshape(-1)
    qid_flat = np.repeat(tr, M)
    _, s_oof_flat = fit_shared_competence_V(Psi_flat, y_flat, q_ids_tr=qid_flat)
    s_oof_2d = s_oof_flat.reshape(n_tr, M)
    y_soft = np.zeros((n_tr, M), dtype=np.float64)
    for m in range(M):
        sc = np.clip(s_oof_2d[:, m] + (Y_tr[:, m].mean() - s_oof_2d[:, m].mean()), 0.0, 1.0)
        y_soft[:, m] = 0.60 * Y_tr[:, m] + 0.40 * sc

    # Step 1
    lw_q0 = compute_layer_weights_train(P0_tr, y_soft)
    lw_q4 = compute_layer_weights_train(P4_tr, y_soft)
    lw_qs = compute_layer_weights_train(Sh_tr, y_soft)
    Q0_tr, Q0_te = flatten_weighted_layers(P0_tr, lw_q0), flatten_weighted_layers(P0_te, lw_q0)
    Q4_tr, Q4_te = flatten_weighted_layers(P4_tr, lw_q4), flatten_weighted_layers(P4_te, lw_q4)
    Qs_tr, Qs_te = flatten_weighted_layers(Sh_tr, lw_qs), flatten_weighted_layers(Sh_te, lw_qs)

    p_u1_oof_r, p_u1_te_r = rbf_kernel_oof_and_test(
        [Q0_tr, Q4_tr, Qs_tr, ent0_tr, ent4_tr],
        [Q0_te, Q4_te, Qs_te, ent0_te, ent4_te],
        y_soft, [1.2, 1.0, 0.7, 0.35, 0.45], n_landmarks=1200,
    )
    p_u1_oof, p_u1_cal = platt_oof_and_test(p_u1_oof_r, Y_tr, p_u1_te_r)

    m0, m4, ms = Q0_tr.mean(0, keepdims=True), Q4_tr.mean(0, keepdims=True), Qs_tr.mean(0, keepdims=True)
    me0, me4 = ent0_tr.mean(0, keepdims=True), ent4_tr.mean(0, keepdims=True)
    X3_tr = np.hstack([
        l2_norm_rows(Q0_tr - m0) * 1.1, l2_norm_rows(Q4_tr - m4) * 1.0,
        l2_norm_rows(Qs_tr - ms) * 0.75, l2_norm_rows(ent0_tr - me0) * 0.55,
        l2_norm_rows(ent4_tr - me4) * 0.65,
    ]).astype(np.float32)
    X3_te = np.hstack([
        l2_norm_rows(Q0_te - m0) * 1.1, l2_norm_rows(Q4_te - m4) * 1.0,
        l2_norm_rows(Qs_te - ms) * 0.75, l2_norm_rows(ent0_te - me0) * 0.55,
        l2_norm_rows(ent4_te - me4) * 0.65,
    ]).astype(np.float32)
    p_log_oof, p_log_te = dual_logistic_multilabel_oof_and_test(X3_tr, X3_te, Y_tr, y_soft)
    Z384_tr, Z384_te = fast_svd_basis(X3_tr, X3_te, k=384)
    z_dis_oof, z_dis_te = dual_linear_ridge_oof_and_test(Z384_tr, Z384_te, y_soft, sample_weight=sw_tr)
    p_dis_oof, p_dis_cal = platt_oof_and_test(z_dis_oof, Y_tr, z_dis_te)

    s_wf_oof, _, p_wf_te = whitened_fisher_loo_and_test(Q_12b_tr, Q_12b_te, W_12b_tr, Y_tr)
    s_sk_oof, _, p_sk_te = target_skill_alignment_loo_and_test(Q_12b_tr, Q_12b_te, W_12b_tr, Y_tr)
    p_wf_oof, _ = platt_oof_and_test(s_wf_oof, Y_tr, s_wf_oof[:1])
    p_sk_oof, _ = platt_oof_and_test(s_sk_oof, Y_tr, s_sk_oof[:1])

    p_s1_oof = expit(0.38 * safe_lgt(p_u1_oof) + 0.28 * safe_lgt(p_log_oof) + 0.16 * safe_lgt(p_dis_oof) + 0.10 * safe_lgt(p_wf_oof) + 0.08 * safe_lgt(p_sk_oof))
    p_s1_te = expit(0.38 * safe_lgt(p_u1_cal) + 0.28 * safe_lgt(p_log_te) + 0.16 * safe_lgt(p_dis_cal) + 0.10 * safe_lgt(p_wf_te) + 0.08 * safe_lgt(p_sk_te))

    lw_c0 = compute_layer_weights_train(P0_tr, logC_tr)
    lw_c4 = compute_layer_weights_train(P4_tr, logC_tr)
    lc_oof, lc_te = rbf_kernel_oof_and_test(
        [flatten_weighted_layers(P0_tr, lw_c0), flatten_weighted_layers(P4_tr, lw_c4), ent0_tr, ent4_tr],
        [flatten_weighted_layers(P0_te, lw_c0), flatten_weighted_layers(P4_te, lw_c4), ent0_te, ent4_te],
        logC_tr, [1.2, 1.0, 0.5, 0.6], n_landmarks=1100,
    )
    c_s1_te = jensen_corrected_cost_pred(lc_oof, lc_te, C_tr, c_sc)

    def run_scout(sc_name: str):
        ans_tr = np.asarray(bc.get(f"{sc_name}_ans_tok")[tr], dtype=np.float64)
        ans_te = np.asarray(bc.get(f"{sc_name}_ans_tok")[te], dtype=np.float64)
        sh_tr = np.asarray(bc.get(f"{sc_name}_shallow")[tr], dtype=np.float32)
        sh_te = np.asarray(bc.get(f"{sc_name}_shallow")[te], dtype=np.float32)
        dh_tr = np.asarray(bc.get(f"{sc_name}_deep_hell")[tr], dtype=np.float32)
        dh_te = np.asarray(bc.get(f"{sc_name}_deep_hell")[te], dtype=np.float32)
        lr_tr = np.asarray(bc.get(f"{sc_name}_local_raw")[tr], dtype=np.float32)
        lr_te = np.asarray(bc.get(f"{sc_name}_local_raw")[te], dtype=np.float32)
        ed_tr = np.asarray(bc.get(f"{sc_name}_exec_deep")[tr], dtype=np.float32)
        ed_te = np.asarray(bc.get(f"{sc_name}_exec_deep")[te], dtype=np.float32)
        rs_tr = np.asarray(bc.get(f"{sc_name}_rs_deep")[tr], dtype=np.float32)
        rs_te = np.asarray(bc.get(f"{sc_name}_rs_deep")[te], dtype=np.float32)
        hb_tr = np.asarray(bc.get(f"{sc_name}_H_body")[tr], dtype=np.float64)
        hb_te = np.asarray(bc.get(f"{sc_name}_H_body")[te], dtype=np.float64)
        he_tr = np.asarray(bc.get(f"{sc_name}_H_end16")[tr], dtype=np.float64)
        he_te = np.asarray(bc.get(f"{sc_name}_H_end16")[te], dtype=np.float64)

        C_conf_tr = make_style_confounders(n_tr, M, ans_tr, sh_tr)
        C_conf_te = make_style_confounders(n_te, M, ans_te, sh_te)
        dc = C_conf_tr.shape[-1]

        Dp_tr, Dp_te = shallow_purge_and_whiten(
            dh_tr.reshape(-1, dh_tr.shape[-1]), C_conf_tr.reshape(-1, dc),
            dh_te.reshape(-1, dh_te.shape[-1]), C_conf_te.reshape(-1, dc),
            alpha=15.0, whiten_dim=min(128, dh_tr.shape[-1]),
        )
        Dp_tr, Dp_te = Dp_tr.reshape(n_tr, M, -1), Dp_te.reshape(n_te, M, -1)

        Zl_tr, Zl_te = shallow_purge_and_whiten(
            lr_tr.reshape(-1, lr_tr.shape[-1]), C_conf_tr.reshape(-1, dc),
            lr_te.reshape(-1, lr_te.shape[-1]), C_conf_te.reshape(-1, dc),
            alpha=15.0, whiten_dim=192,
        )
        Zl_tr, Zl_te = Zl_tr.reshape(n_tr, M, -1), Zl_te.reshape(n_te, M, -1)

        Zk_tr, Zk_te = shallow_purge_and_whiten(
            ed_tr.reshape(-1, ed_tr.shape[-1]), C_conf_tr.reshape(-1, dc),
            ed_te.reshape(-1, ed_te.shape[-1]), C_conf_te.reshape(-1, dc),
            alpha=15.0, whiten_dim=256,
        )
        Zk_tr, Zk_te = Zk_tr.reshape(n_tr, M, -1), Zk_te.reshape(n_te, M, -1)

        F_loc_tr, F_loc_te = compute_local_simk_features(Q_moe_q_tr, Q_moe_q_te, Zl_tr, Zl_te, Y_tr, K=30)
        p_loc_oof, p_loc_te = calibrate_scalar_block_oof(F_loc_tr, F_loc_te, Y_tr, C_reg=0.8)
        p_dem_oof, p_dem_te = fit_demand_and_entropy_signal_v2(
            Q_12b_tr, Q_12b_te, Dp_tr, Dp_te, hb_tr, hb_te, he_tr, he_te, Y_tr, include_entropy=True
        )
        p_ker_oof, p_ker_te = fit_query_conditioned_experience_kernel(
            Q_moe_q_tr, Q_moe_q_te, Zk_tr, Zk_te, Y_tr, rs_tr=rs_tr, rs_te=rs_te
        )
        return (p_loc_oof, p_loc_te), (p_dem_oof, p_dem_te), (p_ker_oof, p_ker_te)

    (p_l3_o, p_l3_t), (p_d3_o, p_d3_t), (p_k3_o, p_k3_t) = run_scout("qwen3_30b_a3b")
    p_v2_1s_te, _ = fuse_log_odds_oof([p_s1_oof, p_l3_o, p_d3_o, p_k3_o], [p_s1_te, p_l3_t, p_d3_t, p_k3_t], Y_tr)

    (p_l36_o, p_l36_t), (p_d36_o, p_d36_t), (p_k36_o, p_k36_t) = run_scout("qwen36_35b_a3b")
    (p_lg4_o, p_lg4_t), (p_dg4_o, p_dg4_t), (p_kg4_o, p_kg4_t) = run_scout("gemma4_26b_a4b")
    p_ml_o = expit(0.5 * safe_lgt(p_l36_o) + 0.5 * safe_lgt(p_lg4_o))
    p_ml_t = expit(0.5 * safe_lgt(p_l36_t) + 0.5 * safe_lgt(p_lg4_t))
    p_md_o = expit(0.5 * safe_lgt(p_d36_o) + 0.5 * safe_lgt(p_dg4_o))
    p_md_t = expit(0.5 * safe_lgt(p_d36_t) + 0.5 * safe_lgt(p_dg4_t))
    p_mk_o = expit(0.5 * safe_lgt(p_k36_o) + 0.5 * safe_lgt(p_kg4_o))
    p_mk_t = expit(0.5 * safe_lgt(p_k36_t) + 0.5 * safe_lgt(p_kg4_t))
    p_v2_ms_te, _ = fuse_log_odds_oof([p_s1_oof, p_ml_o, p_md_o, p_mk_o], [p_s1_te, p_ml_t, p_md_t, p_mk_t], Y_tr)

    c_sc1_tr = compute_custom_scout_cost(tag, bc.get("qwen3_30b_a3b_ans_tok")[tr], ["qwen3_30b_a3b"])
    c_sc2_tr = compute_custom_scout_cost(tag, bc.get("qwen36_35b_a3b_ans_tok")[tr], ["qwen36_35b_a3b", "gemma4_26b_a4b"])

    return {
        "te": te,
        "P_s1": p_s1_te,
        "C_s1": c_s1_te,
        "P_v2_1s": p_v2_1s_te,
        "P_v2_ms": p_v2_ms_te,
        "C_sc1_hat": np.broadcast_to(c_sc1_tr.mean(axis=0, keepdims=True), (n_te, M)).copy(),
        "C_sc2_hat": np.broadcast_to(c_sc2_tr.mean(axis=0, keepdims=True), (n_te, M)).copy(),
    }


def run_sanity_check(max_workers: int = 6) -> None:
    from run_unified_skill_cascade import sweep_unified_cascade_points

    ensure_fast_cache(BENCHMARKS)

    # 1. Exact TF_1MoE_RespComb reproduction + sweep benchmark
    print(f"\n[Sanity 1] Running Training-Free TF_1MoE_RespComb across all 7 splits (workers={max_workers})...", flush=True)
    t_tf = time.time()
    tf_folds = run_fold_tasks_parallel(_sanity_tf_fold_worker, BENCHMARKS, max_workers=max_workers)
    t_tf_folds = time.time() - t_tf

    tf_res: dict[str, dict] = {}
    t_orig_sweep = 0.0
    t_fast_sweep = 0.0
    max_sweep_diff = 0.0

    for tag in BENCHMARKS:
        bc = FastBenchCache(tag)
        Y, C = np.asarray(bc.get("Y")), np.asarray(bc.get("C"))
        C_sc1 = compute_custom_scout_cost(tag, np.asarray(bc.get("qwen3_30b_a3b_ans_tok")), ["qwen3_30b_a3b"])
        tf_res[tag] = {"splits": {}}
        for sp, folds in bc.splits.items():
            fouts = [tf_folds[(tag, sp, fi)] for fi in range(len(folds))]
            te_all = np.concatenate([f["te"] for f in fouts])
            P_s1 = np.concatenate([f["P_s1"] for f in fouts], axis=0)
            C_s1 = np.concatenate([f["C_s1"] for f in fouts], axis=0)
            P_rc = np.concatenate([f["P_resp_comb"] for f in fouts], axis=0)
            C_sc1_hat = np.concatenate([f["C_sc1_hat"] for f in fouts], axis=0)
            Y_ev, C_ev, C_sc1_ev = Y[te_all], C[te_all], C_sc1[te_all]

            m_accs = Y_ev.mean(axis=0) * 100.0
            m_costs = C_ev.mean(axis=0)
            bs_idx, ch_idx = int(np.argmax(m_accs)), int(np.argmin(m_costs))
            bs_acc, c_bs, c_lo = float(m_accs[bs_idx]), float(m_costs[bs_idx]), float(m_costs[ch_idx])

            t0 = time.time()
            pts_old, _ = sweep_unified_cascade_points(Y_ev, C_ev, C_sc1_ev, P_s1, C_s1, P_rc, C_scout_hat=C_sc1_hat)
            t_orig_sweep += time.time() - t0

            t0 = time.time()
            pts_new, _ = sweep_unified_cascade_points_fast(Y_ev, C_ev, C_sc1_ev, P_s1, C_s1, P_rc, C_scout_hat=C_sc1_hat)
            t_fast_sweep += time.time() - t0

            r_old = evaluate_pareto_frontier(pts_old, c_lo, c_bs, bs_acc)
            r_new = evaluate_pareto_frontier(pts_new, c_lo, c_bs, bs_acc)
            max_sweep_diff = max(
                max_sweep_diff,
                abs(r_old["aiq_bs"] - r_new["aiq_bs"]),
                abs(r_old["acc_at_bs_cost"] - r_new["acc_at_bs_cost"]),
            )
            r_new["ver_auroc"] = ver_auroc_macro(Y_ev, P_rc)

            pts_q = sweep_pre_route_points_fast(Y_ev, C_ev, P_s1, C_s1)
            r_q = evaluate_pareto_frontier(pts_q, c_lo, c_bs, bs_acc)
            r_q["ver_auroc"] = ver_auroc_macro(Y_ev, P_s1)

            tf_res[tag]["splits"][sp] = {
                "best_single_acc": round(bs_acc, 2),
                "methods": {
                    "TF_MoE_QOnly_S0Sk": r_q,
                    "TF_1MoE_RespComb": r_new,
                },
            }

    t_tf_total = time.time() - t_tf - t_orig_sweep
    macro_tf = summarize_7splits(tf_res)
    print(
        f"  TF 7-split fold+fast-sweep runtime: {t_tf_total:.2f}s (folds={t_tf_folds:.2f}s, fast_sweep={t_fast_sweep*1000:.1f}ms vs orig_sweep={t_orig_sweep*1000:.1f}ms -> {t_orig_sweep/max(t_fast_sweep,1e-6):.1f}x sweep speedup, max_diff={max_sweep_diff:.6f})",
        flush=True,
    )
    print_7split_table(macro_tf, "SANITY 1: TF_1MoE_RespComb REPRODUCTION (Expected: 73.75 / 76.59 / 75.9)")

    # 2. Exact Full v2 (1-Scout & Multi-Scout) reproduction
    print(f"\n[Sanity 2] Running Full Supervised v2 (1-Scout & Multi-Scout) across all 7 splits (workers={max_workers})...", flush=True)
    t_v2 = time.time()
    v2_folds = run_fold_tasks_parallel(_sanity_v2_fold_worker, BENCHMARKS, max_workers=max_workers)
    v2_res: dict[str, dict] = {}
    for tag in BENCHMARKS:
        bc = FastBenchCache(tag)
        Y, C = np.asarray(bc.get("Y")), np.asarray(bc.get("C"))
        C_sc1 = compute_custom_scout_cost(tag, np.asarray(bc.get("qwen3_30b_a3b_ans_tok")), ["qwen3_30b_a3b"])
        C_sc2 = compute_custom_scout_cost(tag, np.asarray(bc.get("qwen36_35b_a3b_ans_tok")), ["qwen36_35b_a3b", "gemma4_26b_a4b"])
        v2_res[tag] = {"splits": {}}
        for sp, folds in bc.splits.items():
            fouts = [v2_folds[(tag, sp, fi)] for fi in range(len(folds))]
            te_all = np.concatenate([f["te"] for f in fouts])
            P_s1 = np.concatenate([f["P_s1"] for f in fouts], axis=0)
            C_s1 = np.concatenate([f["C_s1"] for f in fouts], axis=0)
            P_1s = np.concatenate([f["P_v2_1s"] for f in fouts], axis=0)
            P_ms = np.concatenate([f["P_v2_ms"] for f in fouts], axis=0)
            C_sc1_hat = np.concatenate([f["C_sc1_hat"] for f in fouts], axis=0)
            C_sc2_hat = np.concatenate([f["C_sc2_hat"] for f in fouts], axis=0)
            Y_ev, C_ev = Y[te_all], C[te_all]

            m_accs = Y_ev.mean(axis=0) * 100.0
            m_costs = C_ev.mean(axis=0)
            bs_idx, ch_idx = int(np.argmax(m_accs)), int(np.argmin(m_costs))
            bs_acc, c_bs, c_lo = float(m_accs[bs_idx]), float(m_costs[bs_idx]), float(m_costs[ch_idx])

            pts_s1 = sweep_pre_route_points_fast(Y_ev, C_ev, P_s1, C_s1)
            pts_1s, _ = sweep_unified_cascade_points_fast(Y_ev, C_ev, C_sc1[te_all], P_s1, C_s1, P_1s, C_scout_hat=C_sc1_hat)
            pts_ms, _ = sweep_unified_cascade_points_fast(Y_ev, C_ev, C_sc2[te_all], P_s1, C_s1, P_ms, C_scout_hat=C_sc2_hat)

            r_s1 = evaluate_pareto_frontier(pts_s1, c_lo, c_bs, bs_acc)
            r_s1["ver_auroc"] = ver_auroc_macro(Y_ev, P_s1)
            r_1s = evaluate_pareto_frontier(pts_1s, c_lo, c_bs, bs_acc)
            r_1s["ver_auroc"] = ver_auroc_macro(Y_ev, P_1s)
            r_ms = evaluate_pareto_frontier(pts_ms, c_lo, c_bs, bs_acc)
            r_ms["ver_auroc"] = ver_auroc_macro(Y_ev, P_ms)

            v2_res[tag]["splits"][sp] = {
                "best_single_acc": round(bs_acc, 2),
                "methods": {
                    "Step1_PreRoute_0Roll": r_s1,
                    "SkillMap_v2_1Scout": r_1s,
                    "SkillMap_v2_MultiScout": r_ms,
                },
            }

    t_v2_total = time.time() - t_v2
    macro_v2 = summarize_7splits(v2_res)
    print(f"  Full v2 (Step1 + 1-Scout + Multi-Scout) 7-split runtime: {t_v2_total:.2f}s!", flush=True)
    print_7split_table(
        macro_v2,
        "SANITY 2: FULL v2 REPRODUCTION (Expected: 1S=74.02/77.03/77.5, MS=74.22/77.22/76.5)",
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-cache", action="store_true")
    parser.add_argument("--force-cache", action="store_true")
    parser.add_argument("--sanity-check", action="store_true")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    if args.build_cache or args.force_cache:
        ensure_fast_cache(BENCHMARKS, force=args.force_cache)
    if args.sanity_check:
        run_sanity_check(max_workers=args.workers)


if __name__ == "__main__":
    main()
