"""Frozen MoE Internal Router (`mlp.gate`) Extractor.

Extracts compact sparse routing distributions p_t^(l) and normalized entropy H(p)
from off-the-shelf MoE LLMs without modifying weights or reading wide dense hidden
states. Supports:
  - PyTorch / HuggingFace Transformers (NVIDIA GPU, e.g., Qwen3-30B-A3B, Gemma-4-26B-A4B,
    Qwen3.6-35B-A3B, OLMoE-1B-7B)
  - Apple Silicon MLX (`mlx-lm`) for lightweight local extraction

Extracted views:
  - Prompt prefill S_0: per-layer mean routing distribution (L, E) + token-avg entropy (L,)
  - Short local draft S_k (k=4 or 8 tokens): per-layer mean routing distribution (L, E)
  - External response prefill S_resp (decode-free, 1 forward pass):
      * body_mean: (L, E) averaged over response tokens (up to max_resp_tokens=1024)
      * end_16:    (L, E) averaged over the final 16 response tokens
      * entropy:   (L,) token-averaged normalized Shannon entropy over response tokens
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class QueryRoutingFeatures:
    """Query-side routing fingerprint extracted with zero external LLM calls."""

    p_prompt: np.ndarray      # (L, E) float32
    p_draft: np.ndarray       # (L, E) float32 (equals p_prompt if k=0 or empty draft)
    h_prompt: np.ndarray      # (L,) float32 token-averaged normalized entropy
    draft_tokens: int


@dataclass
class ResponseRoutingFeatures:
    """Response-side routing fingerprint extracted in one decode-free prefill pass."""

    p_body: np.ndarray        # (L, E) float32
    p_end16: np.ndarray       # (L, E) float32
    h_body: np.ndarray        # (L,) float32 token-averaged normalized entropy
    resp_tokens: int


def _logits_to_probs(logits: Any, activation: str = "softmax") -> Any:
    """Convert raw router logits (..., E) to normalized probabilities on the simplex."""
    import torch

    x = logits.float()
    if activation == "sigmoid":
        p = torch.sigmoid(x)
        return p / p.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    return torch.softmax(x, dim=-1)


def _find_moe_gates(model: Any) -> list[tuple[str, Any]]:
    """Discover per-layer MoE `mlp.gate` / `router` linear modules in layer order."""
    gates: list[tuple[str, Any]] = []
    for name, module in model.named_modules():
        if name.endswith(("mlp.gate", "block_sparse_moe.gate", "mlp.router", "router.gate")):
            gates.append((name, module))
    if not gates:
        raise ValueError(
            "No MoE router gate modules found (expected module names ending in "
            "'mlp.gate', 'block_sparse_moe.gate', or 'mlp.router')."
        )
    return gates


class TorchMoERouterExtractor:
    """PyTorch / HuggingFace frozen MoE `mlp.gate` extractor (zero fine-tuning)."""

    def __init__(
        self,
        model_name_or_path: str,
        activation: str = "softmax",
        torch_dtype: str = "bfloat16",
        device_map: str = "auto",
        trust_remote_code: bool = True,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        dtype_map = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
        self.activation = activation
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=trust_remote_code)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            torch_dtype=dtype_map.get(torch_dtype, torch.bfloat16),
            device_map=device_map,
            trust_remote_code=trust_remote_code,
        )
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        self.gates = _find_moe_gates(self.model)
        self.num_layers = len(self.gates)

    def _run_prefill_with_hooks(self, input_ids: Any) -> list[Any]:
        """Run one decode-free forward pass and capture per-layer router probabilities (T, E)."""
        import torch

        captured: list[Any] = [None] * self.num_layers
        handles = []

        def _make_hook(layer_idx: int):
            def _hook(_mod: Any, _inp: Any, output: Any) -> None:
                logits = output[0] if isinstance(output, tuple) else output
                if logits.ndim == 3:
                    logits = logits[0]
                probs = _logits_to_probs(logits.detach(), activation=self.activation)
                captured[layer_idx] = probs.cpu()
            return _hook

        for idx, (_, mod) in enumerate(self.gates):
            handles.append(mod.register_forward_hook(_make_hook(idx)))

        try:
            with torch.no_grad():
                self.model(input_ids=input_ids, use_cache=False)
        finally:
            for h in handles:
                h.remove()
        return captured

    @staticmethod
    def _pool_span(probs_per_layer: list[Any], start: int, end: int) -> tuple[np.ndarray, np.ndarray]:
        """Average token routing probabilities and normalized entropy over [start, end)."""
        import torch

        means, ents = [], []
        for p in probs_per_layer:
            sl = p[start:end]
            if sl.shape[0] == 0:
                sl = p[-1:]
            means.append(sl.mean(dim=0).numpy().astype(np.float32))
            e_dim = sl.shape[-1]
            h = -(sl * torch.log(sl.clamp_min(1e-12))).sum(dim=-1) / float(np.log(max(e_dim, 2)))
            ents.append(float(h.mean().item()))
        return np.stack(means, axis=0), np.asarray(ents, dtype=np.float32)

    def extract_query(
        self,
        prompt: str,
        draft_tokens: int = 4,
        max_prompt_tokens: int = 2048,
    ) -> QueryRoutingFeatures:
        """Extract prompt (S_0) and short local draft (S_k) routing patterns (Step 1)."""
        import torch

        device = next(self.model.parameters()).device
        enc = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=max_prompt_tokens)
        prompt_ids = enc["input_ids"].to(device)
        n_prompt = int(prompt_ids.shape[1])

        if draft_tokens > 0:
            with torch.no_grad():
                gen = self.model.generate(
                    input_ids=prompt_ids,
                    max_new_tokens=draft_tokens,
                    do_sample=False,
                    pad_token_id=self.tokenizer.eos_token_id,
                )
            n_total = int(gen.shape[1])
            probs = self._run_prefill_with_hooks(gen)
            p_prompt, h_prompt = self._pool_span(probs, 0, n_prompt)
            n_draft = max(0, n_total - n_prompt)
            if n_draft > 0:
                p_draft, _ = self._pool_span(probs, n_prompt, n_total)
            else:
                p_draft = p_prompt.copy()
            return QueryRoutingFeatures(p_prompt=p_prompt, p_draft=p_draft, h_prompt=h_prompt, draft_tokens=n_draft)

        probs = self._run_prefill_with_hooks(prompt_ids)
        p_prompt, h_prompt = self._pool_span(probs, 0, n_prompt)
        return QueryRoutingFeatures(p_prompt=p_prompt, p_draft=p_prompt.copy(), h_prompt=h_prompt, draft_tokens=0)

    def extract_response(
        self,
        prompt: str,
        response: str,
        max_prompt_tokens: int = 1024,
        max_resp_tokens: int = 1024,
        end_window: int = 16,
    ) -> ResponseRoutingFeatures:
        """Extract decode-free response routing patterns (body_mean + end_16) in 1 prefill pass."""
        import torch

        device = next(self.model.parameters()).device
        p_ids = self.tokenizer.encode(prompt, add_special_tokens=True)[:max_prompt_tokens]
        r_ids = self.tokenizer.encode(response, add_special_tokens=False)[:max_resp_tokens]
        if not r_ids:
            r_ids = [self.tokenizer.eos_token_id or 0]
        full_ids = torch.tensor([p_ids + r_ids], dtype=torch.long, device=device)

        n_prompt = len(p_ids)
        n_total = len(p_ids) + len(r_ids)
        probs = self._run_prefill_with_hooks(full_ids)
        p_body, h_body = self._pool_span(probs, n_prompt, n_total)
        end_start = max(n_prompt, n_total - end_window)
        p_end16, _ = self._pool_span(probs, end_start, n_total)
        return ResponseRoutingFeatures(
            p_body=p_body,
            p_end16=p_end16,
            h_body=h_body,
            resp_tokens=len(r_ids),
        )
