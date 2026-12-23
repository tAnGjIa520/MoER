# Experimental records

For revised Table 1, see the [external-call replay](replay/external.log) and [split metrics](../results/eight_split/external_only.csv). The earlier [check](replay/check.log) includes legacy verification fees. Both runs use the same public v1.1.0 inputs.

Start with the [first 20 original router decisions](sample/first_20.jsonl), the [five-fold numeric archive](sample/openspec_ID.npz), or the [OpenSpec model answers](../benchmarks/openspec940/openspec_worker_answers.jsonl). See [reproduce.md](../reproduce.md) for the field definitions, matching code and full download.

| Directory | What it contains |
|---|---|
| [runs](runs/) | Original log lines from feature extraction, generative routing, Draft-4 and the RouterBench and SPROUT evaluations. We extracted progress, model version and result lines, omitting environment details. |
| [sample](sample/) | OpenSpec ID data used for the offline check. Test indices are zero-based after removing the 60 pilot probes. |
| [replay](replay/) | Later verification runs. These files record the replay and refits, separately from the original run excerpts. |
| [Split tables](../results/eight_split/) | Archived experiment summaries and a per-router comparison consolidated from the corresponding fold reports. |
| [GitHub Release `v1.1.0`](https://github.com/tAnGjIa520/MoER/releases/tag/v1.1.0) | Eight NPZ files, eight compressed router logs, one OpenSpec expert archive and one out-of-fold base archive. |
| [GitHub Release `v1.2.0`](https://github.com/tAnGjIa520/MoER/releases/tag/v1.2.0) | Four deterministic `.tar.gz` trace archives (`48.16 MB`) for Tables 2, 7, 8, 9, 10, and 11; see [audit7_assets.json](audit7_assets.json), [audit7_SHA256SUMS](audit7_SHA256SUMS), and [audit7_report.md](audit7_report.md). |

[assets.json](assets.json) covers public downloads. [source_sha256.json](source_sha256.json) records the hashes of upstream input files, including full logs before filtering. Keys under `refit/` refer to intermediate reconstructions. Only the public downloads can be compared to the public asset hashes.

The 12 predictive and two generative routers are evaluated separately. The generative logs contain one original LLM decision, five LLM cost preferences and one Arch intent per test row. The Arch penalty sweep reuses each intent. Each archived row represents a recorded output or decision, including cases that triggered fallback.
