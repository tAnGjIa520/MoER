#!/usr/bin/env python3
"""CLI for extracting frozen MoE `mlp.gate` routing features on any JSONL dataset.

Examples:
  # Extract query routing patterns (prompt S0 + 4-token draft Sk)
  python scripts/extract_routing_features.py \
      --mode query \
      --model Qwen/Qwen3-30B-A3B-Instruct-2507 \
      --input benchmarks/openspec940/openspec_1000_prompts.jsonl \
      --output out/query_qwen3_30b.npz \
      --draft-tokens 4

  # Extract decode-free response routing patterns (body_mean + end_16)
  python scripts/extract_routing_features.py \
      --mode response \
      --model Qwen/Qwen3-30B-A3B-Instruct-2507 \
      --input benchmarks/openspec940/openspec_worker_answers.jsonl \
      --output out/resp_qwen3_30b.npz
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from moer.extractor import TorchMoERouterExtractor


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract frozen MoE mlp.gate routing patterns.")
    parser.add_argument("--mode", choices=("query", "response"), required=True)
    parser.add_argument("--model", required=True, help="HuggingFace model ID or local checkpoint path")
    parser.add_argument("--input", type=Path, required=True, help="Input JSONL file")
    parser.add_argument("--output", type=Path, required=True, help="Output .npz path")
    parser.add_argument("--activation", choices=("softmax", "sigmoid"), default="softmax")
    parser.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    parser.add_argument("--draft-tokens", type=int, default=4, help="Short local draft length k (query mode)")
    parser.add_argument("--max-resp-tokens", type=int, default=1024, help="Max answer tokens (response mode)")
    parser.add_argument("--limit", type=int, default=0, help="Optional max rows for smoke test")
    args = parser.parse_args()

    rows = [json.loads(line) for line in args.input.read_text().splitlines() if line.strip()]
    if args.limit > 0:
        rows = rows[: args.limit]

    extractor = TorchMoERouterExtractor(
        args.model, activation=args.activation, torch_dtype=args.dtype
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)

    if args.mode == "query":
        p0_list, pk_list, h0_list = [], [], []
        for idx, row in enumerate(rows):
            feat = extractor.extract_query(row["prompt"], draft_tokens=args.draft_tokens)
            p0_list.append(feat.p_prompt)
            pk_list.append(feat.p_draft)
            h0_list.append(feat.h_prompt)
            if (idx + 1) % 50 == 0 or (idx + 1) == len(rows):
                print(f"[query] {idx + 1}/{len(rows)}")
        np.savez_compressed(
            args.output,
            p_prompt=np.stack(p0_list, axis=0),
            p_draft=np.stack(pk_list, axis=0),
            h_prompt=np.stack(h0_list, axis=0),
        )
    else:
        pb_list, pe_list, hb_list = [], [], []
        for idx, row in enumerate(rows):
            resp_text = row.get("response_text", row.get("response", ""))
            feat = extractor.extract_response(
                row["prompt"], resp_text, max_resp_tokens=args.max_resp_tokens
            )
            pb_list.append(feat.p_body)
            pe_list.append(feat.p_end16)
            hb_list.append(feat.h_body)
            if (idx + 1) % 50 == 0 or (idx + 1) == len(rows):
                print(f"[response] {idx + 1}/{len(rows)}")
        np.savez_compressed(
            args.output,
            p_body=np.stack(pb_list, axis=0),
            p_end16=np.stack(pe_list, axis=0),
            h_body=np.stack(hb_list, axis=0),
        )
    print(f"Saved routing features to {args.output}")


if __name__ == "__main__":
    main()
