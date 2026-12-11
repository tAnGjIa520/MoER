"""Paired fixed-depth H200 latency on 64 real prompts. Layer numbers in output are one-based."""

import argparse
from contextlib import contextmanager, nullcontext
import os
from pathlib import Path
import sys
import time

if __name__ == "__main__" and os.environ.get("CUDA_VISIBLE_DEVICES") != "3":
    sys.exit("Start Python with CUDA_VISIBLE_DEVICES=3")

import numpy as np
import torch
from extract_phase3_full import (
    QWEN,
    MOON,
    DENSE,
    EMB,
    GPFS,
    guard_gpu,
    load_model,
    positions,
    read_jsonl,
    save_json,
    single_writer,
    tokenize_batch,
)

# L13 means execute 13 decoder blocks (zero-based indices 0 through 12).
MODES = {
    QWEN: [
        (0, None),
        (0, 20),
        (1, 13),
        (1, 14),
        (1, None),
        (2, None),
        (4, None),
        (4, 13),
        (8, None),
    ],
    MOON: [(0, None), (1, 23), (4, None), (8, None)],
    DENSE: [(0, None), (4, None), (8, None)],
    EMB: [(0, None), (8, None)],
}


class ReachedLayer(Exception):
    pass


@contextmanager
def observe(layer, capture, truncate, moon):
    handles = []

    def gate(module, args, output):
        score = output.float().sigmoid() if moon else output[0].float().softmax(-1)
        capture.append(score)

    def stop(*_):
        raise ReachedLayer()

    try:
        if hasattr(layer.mlp, "experts"):
            handles.append(layer.mlp.gate.register_forward_hook(gate))
        else:
            handles.append(
                layer.register_forward_hook(
                    lambda module, args, out: capture.append(out)
                )
            )
        if truncate:
            handles.append(layer.register_forward_hook(stop))
        yield
    finally:
        for handle in handles:
            handle.remove()


@torch.inference_mode()
def run_steps(
    model, ids, mask, tag, k, layer_number, truncate, tokens=False, raw_trace=False
):
    """Fixed-work timing includes forward through the kth generated token, even after EOS."""
    if tag == EMB:
        return torch.nn.functional.normalize(
            model(
                input_ids=ids,
                attention_mask=mask.long(),
                position_ids=positions(mask),
                use_cache=False,
            )
            .last_hidden_state[:, -1]
            .float(),
            dim=-1,
        )
    layer = model.model.layers[layer_number - 1]
    captured, generated = [], []
    past = None
    current = ids
    for step in range(k + 1):
        if step:
            generated.append(current[:, 0])
            mask = torch.cat([mask, torch.ones_like(mask[:, :1])], 1)
        pos = positions(mask)[:, -current.shape[1] :]
        final = step == k

        scope = (
            observe(layer, captured, final and truncate, tag == MOON)
            if not tokens and (step or k == 0)
            else nullcontext()
        )
        try:
            with scope:
                out = model.model(
                    input_ids=current,
                    position_ids=pos,
                    attention_mask=mask.long(),
                    past_key_values=past,
                    use_cache=not final,
                )
        except ReachedLayer:
            if not (final and truncate):
                raise
            break
        if not final:
            past = out.past_key_values
            current = model.lm_head(out.last_hidden_state[:, -1]).argmax(
                -1, keepdim=True
            )
    if tokens:
        return torch.stack(generated, 1)
    if raw_trace:
        return captured[-1]
    if k:
        return torch.stack([v.reshape(len(ids), -1) for v in captured]).float().mean(0)
    value = captured[0].reshape(*mask.shape, -1).float()
    return torch.where(mask[:, :, None], value, 0.0).sum(1) / mask.sum(
        1, keepdim=True
    ).clamp_min(1)


def exact_drafts(model, tok, rows):
    eos = model.generation_config.eos_token_id
    eos = set(
        eos if isinstance(eos, list) else [eos if eos is not None else tok.eos_token_id]
    )
    drafts = []
    for start in range(0, len(rows), 16):
        texts = [r["prompt"] for r in rows[start : start + 16]]
        ids, mask, _ = tokenize_batch(tok, texts, QWEN)
        tokens = run_steps(
            model, ids.cuda(), mask.cuda(), QWEN, 8, 13, False, tokens=True
        )
        for row in tokens.tolist():
            end = next((i for i, t in enumerate(row) if t in eos), len(row))
            drafts.append(
                tok.decode(
                    row[:end],
                    skip_special_tokens=False,
                    clean_up_tokenization_spaces=False,
                )
            )
    return drafts


def benchmark(root):
    rows = read_jsonl(root / "data/routerbench_full_36481.jsonl")
    selected = np.random.default_rng(42).choice(len(rows), 144, replace=False)
    rows = [rows[i] for i in selected]
    records, checks = [], []
    drafts = None
    for tag, modes in MODES.items():
        model, tok = load_model(tag, root)
        if tag == QWEN:
            drafts = exact_drafts(model, tok, rows)
        for size in (1, 16):
            for k, exit_layer in modes:
                # Match full and exit readout hooks for the same k, even when truncation is disabled.
                layer = exit_layer or (
                    20 if tag == QWEN and k == 0 else 23 if tag == MOON else 13
                )
                texts = [r["prompt"] for r in rows]
                if tag == EMB and k:
                    texts = [p + "\n\n" + d for p, d in zip(texts, drafts, strict=True)]
                batches = [texts[i : i + size] for i in range(0, 5 * size, size)]
                batches += [texts[i : i + size] for i in range(80, 144, size)]
                walls, events, end_to_end = [], [], []
                for ordinal, prompts in enumerate(batches):
                    total_start = time.perf_counter()
                    ids, mask, _ = tokenize_batch(tok, prompts, tag)
                    ids, mask = ids.cuda(), mask.cuda()
                    if ordinal == 0 and exit_layer:
                        full = run_steps(
                            model, ids, mask, tag, k, layer, False, raw_trace=True
                        )
                        early = run_steps(
                            model, ids, mask, tag, k, layer, True, raw_trace=True
                        )
                        diff = (early - full).abs().max().item()
                        if not diff < 1e-4:
                            raise ValueError(
                                f"{tag} k={k} L{layer} early-exit error {diff}"
                            )
                        checks.append(
                            dict(
                                model=tag,
                                k=k,
                                layer=layer,
                                batch_size=size,
                                max_abs=diff,
                            )
                        )
                    begin, end = (
                        torch.cuda.Event(enable_timing=True),
                        torch.cuda.Event(enable_timing=True),
                    )
                    torch.cuda.synchronize()
                    tic = time.perf_counter()
                    begin.record()
                    feature = run_steps(
                        model, ids, mask, tag, k, layer, exit_layer is not None
                    )
                    end.record()
                    torch.cuda.synchronize()
                    wall = (time.perf_counter() - tic) * 1000
                    feature.to(dtype=torch.float16, device="cpu")
                    total_ms = (time.perf_counter() - total_start) * 1000
                    if ordinal >= 5:
                        end_to_end.append(total_ms)
                        walls.append(wall)
                        events.append(begin.elapsed_time(end))
                records.append(
                    dict(
                        model=tag,
                        k=k,
                        exit_layer=exit_layer,
                        batch_size=size,
                        n=64,
                        wall_ms_per_query=sum(walls) / 64,
                        cuda_ms_per_query=sum(events) / 64,
                        end_to_end_ms_per_query=sum(end_to_end) / 64,
                        batch_end_to_end_ms=end_to_end,
                        batch_wall_ms=walls,
                        batch_cuda_ms=events,
                    )
                )
        del model
        torch.cuda.empty_cache()
    save_json(
        root / "results/phase3/latency.json",
        dict(
            records=records,
            equivalence=checks,
            prompt_ids=[r["id"] for r in rows[80:]],
            warmup_batches=5,
            layer_index_base=1,
            protocol="Fixed k past EOS. Wall/event cover inference and pooling; end-to-end also includes tokenization, transfers and FP16 readback. Draft creation and load are outside both.",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=GPFS)
    args = parser.parse_args()
    guard_gpu()
    with single_writer(args.root / "results/motivation/locks/extraction.lock"):
        benchmark(args.root)
