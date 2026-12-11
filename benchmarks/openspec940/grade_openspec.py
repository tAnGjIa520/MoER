"""Local-only deterministic grading, exhaustive probe selection and aligned exports."""

import argparse
from collections import Counter
from itertools import combinations
from math import comb
import json
from pathlib import Path
import re
import unicodedata
import sys
import numpy as np

from common import (
    LOCAL,
    atomic_file,
    fingerprint,
    prompts_only,
    read_jsonl,
    save_json,
    single_writer,
    write_rows,
)
from run_openspec_workers import (
    WORKERS,
    PROBE_V2,
    LAB,
    candidates,
    cost,
    generation_identity,
    locked_models,
)
from verifiers import verify, verify_code, final_answer, math_equal
from extract_phase3_full import checksum


FENCES = re.compile(r"\x60{3}(?:python3?|py)?[ \t]*\n(.*?)\x60{3}", re.S | re.I)
CHOICE = re.compile(r"(?:选项\s*)?[\(\[]?([a-d])[\)\]]?(?:[\.、:\)]\s*.*)?$", re.I)
FIRST_CHOICE = re.compile(
    r"^(?:选项\s*)?(?:\*\*)?[\(\[]?([A-D])[\)\]]?(?:\*\*)?[\.、:\)\]]", re.I
)
MARKER = re.compile(
    r"(?:\b(?:final answer|answer)\s*(?:is\b|[:：=])|(?:最终答案|答案)\s*[:：为是]|####)",
    re.I,
)
NUMBER = r"[+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)"
LAST_NUMBER = re.compile(
    rf"(?<![\w.]){NUMBER}(?:\s*/\s*{NUMBER})?(?:[eE][+-]?\d+)?%?(?!\w)"
)


def verify_openspec(kind, content, spec):
    """Grade the worker's answer using OpenSpec presentation conventions."""
    if not isinstance(content, str) or not content.strip():
        return False, "empty answer"
    wrapped = re.fullmatch(r"\s*<response>(.*?)</response>\s*", content, re.S | re.I)
    if wrapped:
        content = wrapped[1].strip()
    if not content.strip():
        return False, "empty answer"
    if kind == "code" and spec.get("entry"):
        blocks = FENCES.findall(content)
        if blocks:
            entry = re.compile(r"\bdef\s+" + re.escape(spec["entry"]) + r"\b")
            content = next((b for b in reversed(blocks) if entry.search(b)), blocks[-1])
        return verify_code(content, spec)
    if spec.get("mode") == "choice":

        def clean(line):
            return (
                unicodedata.normalize("NFKC", line)
                .replace("**", "")
                .strip()
                .strip("$")
                .strip()
            )

        markers = list(MARKER.finditer(content))
        answer = clean(final_answer(content))
        match = (
            CHOICE.fullmatch(answer)
            if markers
            or r"\boxed{" in content
            or len(content.strip().splitlines()) == 1
            else None
        )
        if not match:
            if markers:
                tail = content[markers[-1].end() :].strip()
                if tail:
                    match = CHOICE.fullmatch(clean(tail.splitlines()[0]))
        if not match:
            first = clean(content.strip().splitlines()[0])
            match = re.fullmatch(r"([a-d])", first, re.I) or FIRST_CHOICE.match(first)
        return bool(match and match[1].upper() == spec["answer"].upper()), "option " + (
            match[1].upper() if match else "unparsed"
        )
    if kind == "math":
        if math_equal(final_answer(content), spec["answer"]):
            return True, "final answer matched"
        last = (
            unicodedata.normalize("NFKC", content.strip().splitlines()[-1])
            .translate(str.maketrans("", "", "$*[]()"))
            .replace("−", "-")
        )
        nums = LAST_NUMBER.findall(last)
        return bool(
            nums and math_equal(nums[-1], spec["answer"])
        ), "concluding number " + (nums[-1] if nums else "unparsed")
    return verify(kind, content, spec)


def statistics(y, domains, names):
    good = np.asarray(y, float)
    pair = (good.T @ (1 - good)) / len(good)
    per_domain = {}
    for d in sorted(set(domains)):
        acc = good[np.asarray(domains) == d].mean(0)
        per_domain[d] = dict(
            accuracy=acc.tolist(),
            winners=[names[i] for i in np.flatnonzero(acc == acc.max())],
        )
    acc = good.mean(0)
    oracle = good.max(1).mean()
    return dict(
        models=names,
        accuracy=acc.tolist(),
        pairwise_win=pair.tolist(),
        oracle=float(oracle),
        best_single=float(acc.max()),
        headroom=float(oracle - acc.max()),
        per_domain=per_domain,
    )


def choose_pool(y, c, domains, models, *, empty_truncation=None):
    scored = []
    for ix in combinations(range(len(models)), 5):
        names = [models[i] for i in ix]
        stats = statistics(y[:, ix], domains, names)
        if empty_truncation is not None:
            if (
                any(empty_truncation[n] >= 0.10 for n in names)
                or max(Counter(LAB[n] for n in names).values()) > 2
            ):
                continue
            wins = {
                n: sum(n in d["winners"] for d in stats["per_domain"].values())
                for n in names
            }
            if max(wins.values()) > 3:
                continue
            cost_range = float(np.ptp(c[:, ix].mean(0)))
            stats.update(domain_wins=wins, cost_range=cost_range)
            rank = (
                round(stats["headroom"], 12),
                round(stats["oracle"], 12),
                cost_range,
            )
            scored.append((rank, names, stats))
            continue
        # Maximize recoverable headroom; break ties by oracle coverage, pairwise wins and cost.
        rank = (
            round(stats["headroom"], 12),
            round(stats["oracle"], 12),
            round(np.sum(stats["pairwise_win"]), 12),
            -float(c[:, ix].mean()),
        )
        scored.append((rank, names, stats))
    scored.sort(key=lambda v: v[0], reverse=True)
    return scored[0][1] if scored else None, [v[2] for v in scored]


def grade(directory, mode, fallback=False, failed_workers=()):
    if sys.platform != "darwin":
        raise RuntimeError("local Mac grading required for Seatbelt")
    rows = read_jsonl(directory / "openspec_1000_tasks.jsonl")
    probe = read_jsonl(directory / "openspec_probe_60.jsonl")
    probe_ids = {v["id"] for v in probe}
    manifest = json.loads((directory / "benchmark_manifest.json").read_text())
    if (len(rows), len(probe_ids), fingerprint(rows), fingerprint(probe)) != (
        1000,
        60,
        manifest["rows_hash"],
        manifest["probe_hash"],
    ) or not probe_ids <= {r["id"] for r in rows}:
        raise ValueError("invalid benchmark provenance")
    full_hash = fingerprint(prompts_only(rows))
    tasks = probe if mode in ("probe", "probe-v2") else rows
    if mode == "probe-v2":
        if not set(failed_workers) <= set(PROBE_V2[4:]):
            raise ValueError("unexpected failed worker")
        models = [n for n in PROBE_V2 if n not in failed_workers]
    elif mode == "probe":
        models = candidates(fallback)
    else:
        lock = json.loads((directory / "pool.json").read_text())
        models = locked_models(lock)
        if (lock["full_prompts_hash"], lock["probe_hash"]) != (
            full_hash,
            fingerprint(probe),
        ):
            raise ValueError("invalid lock provenance")
    ids = [r["id"] for r in tasks]
    dom = [r["domain"] for r in tasks]
    y = np.zeros((len(ids), len(models)), np.uint8)
    c = np.zeros_like(y, dtype=float)
    lat = np.zeros_like(c)
    columns = []
    truncation = {}
    empties = {}
    length_limited = {}

    for m, name in enumerate(models):
        base = directory / "workers" / ("probe" if mode == "probe-v2" else mode) / name
        responses = read_jsonl(base / "responses.jsonl")
        identity = generation_identity(prompts_only(tasks), name)
        if json.loads((base / "complete.json").read_text()) != dict(
            identity=identity, responses_hash=fingerprint(responses)
        ):
            raise ValueError("invalid generation provenance")
        if [(r["query_id"], r["model"]) for r in responses] != [(i, name) for i in ids]:
            raise ValueError("misaligned responses")
        length_limited[name] = sum(r["finish_reason"] == "length" for r in responses)
        empties[name] = sum(not r["content"].strip() for r in responses)
        truncation[name] = sum(
            not r["content"].strip() and r["finish_reason"] == "length"
            for r in responses
        ) / len(responses)
        for i, (t, r) in enumerate(zip(tasks, responses)):
            y[i, m] = verify_openspec(
                t["verifier_type"], r["content"], t["verifier_spec"]
            )[0]
            c[i, m] = cost(
                WORKERS[name].active_b, r["prompt_tokens"], r["completion_tokens"]
            )
            lat[i, m] = r["latency_ms"]
            if c[i, m] != r["active_flop_cost"] or not (
                0 < c[i, m] and 0 < lat[i, m] < float("inf")
            ):
                raise ValueError("invalid cost")
        columns.append(responses)
    stats = statistics(y, dom, models)
    stats["mean_cost"] = c.mean(0).tolist()
    stats["mean_latency_ms"] = lat.mean(0).tolist()
    if mode == "probe-v2":
        _, alternatives = choose_pool(y, c, dom, models, empty_truncation=truncation)
        stats.update(
            empty_truncation=truncation,
            empty_count=empties,
            length_limited=length_limited,
            failed_workers=list(failed_workers),
            subsets_examined=comb(len(models), 5) if len(models) >= 5 else 0,
            valid_subsets=len(alternatives),
            label_free_prompts_hash=fingerprint(prompts_only(probe)),
            subset_policy=dict(
                max_empty_truncation_exclusive=0.1,
                max_models_per_lab=2,
                max_domain_wins_including_ties=3,
                ranking=[
                    "max headroom",
                    "max oracle accuracy",
                    "max range of per-model mean active-FLOP costs",
                ],
            ),
            top_three=alternatives[:3],
            n=len(tasks),
            domains_n=dict(Counter(dom)),
            outcomes_hash=fingerprint(y.tolist()),
            probe_hash=fingerprint(probe),
        )
        save_json(directory / "probe_v2_report.json", stats)
        return
    if mode == "probe":
        chosen, alternatives = choose_pool(y, c, dom, models)
        stats["subsets"] = alternatives
        lock = dict(
            models=chosen,
            candidates=models,
            full_prompts_hash=full_hash,
            probe_hash=fingerprint(probe),
            outcomes_hash=fingerprint(y.tolist()),
        )
        path = directory / "pool.json"
        if path.is_file() and json.loads(path.read_text()) != lock:
            raise ValueError("existing probe lock differs")
        save_json(path, lock)
    else:
        with atomic_file(directory / "labels.npz") as f:
            np.savez_compressed(
                f,
                ids=ids,
                models=models,
                domains=dom,
                difficulty=[r["difficulty"] for r in tasks],
                Y=y,
                C=c,
                latency_ms=lat,
                probe=[i in probe_ids for i in ids],
            )
        write_rows(directory / "openspec_1000_prompts.jsonl", prompts_only(tasks))
        pairs = [
            dict(
                query_id=t["id"],
                model_idx=j,
                prompt=t["prompt"],
                response_text=columns[j][i]["content"],
            )
            for i, t in enumerate(tasks)
            for j in range(len(models))
        ]
        path = directory / "openspec_worker_answers.jsonl"
        write_rows(path, pairs)
        save_json(
            path.with_suffix(".json"),
            dict(
                corpus="openspec",
                models=models,
                pairs=len(pairs),
                sha256=checksum(path),
            ),
        )
        stats.update(
            empty_count=empties,
            empty_truncation=truncation,
            length_limited=length_limited,
            labels_sha256=checksum(directory / "labels.npz"),
        )
        hold = ~np.isin(ids, list(probe_ids))
        stats["probe_excluded"] = statistics(y[hold], np.array(dom)[hold], models)
    save_json(directory / f"{mode}_grading.json", stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["probe", "probe-v2", "full"], required=True)
    p.add_argument("--directory", type=Path, default=LOCAL)
    p.add_argument("--glm-fallback", action="store_true")
    p.add_argument("--failed-worker", action="append", default=[], choices=PROBE_V2[4:])
    a = p.parse_args()
    with single_writer(a.directory / "grading.lock"):
        grade(a.directory, a.mode, a.glm_fallback, a.failed_worker)
