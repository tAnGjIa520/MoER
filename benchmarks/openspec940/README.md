# OpenSpec-940 Benchmark & Reproducibility Manifest

**OpenSpec-940** is our five-domain, deterministically graded, open-model routing benchmark built with seed `42` from pinned HuggingFace dataset revisions (`benchmark_manifest.json`).

## Composition

- **1,000 total tasks** (200 per domain): **940 evaluation queries** (`188` per domain) + **60 reserved pilot probes** (`12` per domain, `probe == True` in `labels.npz`, excluded from all evaluation folds).
- **5 domains** with deterministic binary `{0, 1}` verification (`1,000/1,000` reference answers pass; `0/3,000` negative controls pass):
  - **Math** (`200`): `100` GSM8K + `100` MATH-500 (Levels 3–5), symbolic math equivalence verifier.
  - **Code** (`200`): `100` MBPP + `100` HumanEval, unit-test execution verifier.
  - **Science** (`200`): `152` MMLU STEM/medicine + `48` ARC-Challenge, exact multiple-choice verifier.
  - **Chinese** (`200`): `200` C-Eval across 17 humanities & STEM subjects, exact multiple-choice verifier.
  - **Logic / Constraint** (`200`): `100` deterministic logic puzzles + `100` programmatic constraint-following tasks.

## 5-Model Open Candidate Pool (`pool.json`)

| Index | Model | Architecture | Cost Metric |
|---:|---|---|---|
| 0 | `Llama-3.1-8B-Instruct` | 8B Dense | Active FLOPs: $P_m^{\text{act}}(n_{\text{out}} + 0.25\,n_{\text{in}})$ |
| 1 | `Mistral-Nemo-12B` | 12B Dense | Active FLOPs |
| 2 | `Gemma-3-27B-IT` | 27B Dense | Active FLOPs |
| 3 | `GLM-4.7-Flash` (non-think) | Sparse MoE (3B active) | Active FLOPs |
| 4 | `LFM2-24B-A2B` | Hybrid MoE (2B active) | Active FLOPs |

## Files in This Directory

| File | Description |
|---|---|
| `benchmark_manifest.json` | Pinned HuggingFace commit hashes, subject counts, SHA-256 dataset digests, and reference/negative-control audit |
| `pool.json` | Candidate pool specification and content hashes |
| `full_grading.json` | Per-model and per-domain pass-rate summary |
| `openspec_1000_tasks.jsonl` | Full 1,000 task specifications (prompt, domain, difficulty, verifier spec, source) |
| `openspec_1000_prompts.jsonl` | Prompt-only view for model inference |
| `openspec_probe_60.jsonl` | 60 reserved pilot-probe tasks |
| `openspec_worker_answers.jsonl` | Complete candidate responses across all 5 pool models |
| `labels.npz` | Ground-truth binary grade matrix `Y` (`1000×5`), active FLOPs `C`, latency, domains, and `probe` mask |
| `build_openspec_1000.py` | Deterministic benchmark builder (seed 42) |
| `grade_openspec.py`, `verifiers.py` | Deterministic symbolic, unit-test, and constraint verifiers |

## Quick Inspection

```python
import numpy as np

lab = np.load("benchmarks/openspec940/labels.npz", allow_pickle=True)
keep = ~lab["probe"].astype(bool)  # 940 evaluation queries
Y, C, domains = lab["Y"][keep], lab["C"][keep], lab["domains"][keep]
for m, name in enumerate(lab["models"]):
    print(f"{name:<22} acc={100*Y[:, m].mean():.2f}%  mean_cost={C[:, m].mean():.1f}")
```
