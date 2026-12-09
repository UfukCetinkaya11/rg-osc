"""Decoding configurations and pure-PyTorch presence penalty processor."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from transformers import LogitsProcessor, LogitsProcessorList


@dataclass(frozen=True)
class DecodingConfig:
    """Explicit generation hyperparameters for reproducible evaluation."""

    enable_thinking: bool = True
    max_new_tokens: int = 1024
    do_sample: bool = False
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = 0
    presence_penalty: float = 0.0
    seed: int = 0


def mit_exp8_decoding(max_new_tokens: int = 4096, seed: int = 0) -> DecodingConfig:
    """MIT Experiment 8 / Qwen3.5 thinking-mode decoding protocol."""
    return DecodingConfig(
        enable_thinking=True,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=0.6,
        top_p=0.95,
        top_k=20,
        presence_penalty=1.5,
        seed=seed,
    )


def thinking_off_decoding(max_new_tokens: int = 1024, seed: int = 0) -> DecodingConfig:
    """Non-thinking greedy control decoding (arXiv:2612.05890)."""
    return DecodingConfig(
        enable_thinking=False,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        temperature=1.0,
        top_p=1.0,
        top_k=0,
        presence_penalty=0.0,
        seed=seed,
    )


class PresencePenaltyLogitsProcessor(LogitsProcessor):
    """Exact OpenAI/vLLM-style presence penalty on generated tokens only."""

    def __init__(self, penalty: float, prompt_len: int) -> None:
        if penalty < 0.0:
            raise ValueError(f"presence_penalty must be non-negative, got {penalty}.")
        self.penalty = float(penalty)
        self.prompt_len = int(prompt_len)

    def __call__(
        self,
        input_ids: torch.LongTensor,
        scores: torch.FloatTensor,
    ) -> torch.FloatTensor:
        if self.penalty == 0.0 or input_ids.shape[1] <= self.prompt_len:
            return scores
        gen_tokens = input_ids[:, self.prompt_len :]
        seen_mask = torch.zeros_like(scores, dtype=torch.bool)
        seen_mask.scatter_(1, gen_tokens, True)
        penalized = scores - seen_mask.to(dtype=scores.dtype) * self.penalty
        return penalized  # type: ignore[return-value]


def build_generate_kwargs(
    cfg: DecodingConfig,
    *,
    prompt_len: int,
    pad_token_id: int | None,
) -> dict[str, Any]:
    """Build clean kwargs for HF model.generate() from a DecodingConfig."""
    kwargs: dict[str, Any] = {
        "max_new_tokens": cfg.max_new_tokens,
        "do_sample": cfg.do_sample,
        "pad_token_id": pad_token_id,
    }
    if cfg.do_sample:
        kwargs["temperature"] = cfg.temperature
        kwargs["top_p"] = cfg.top_p
        if cfg.top_k > 0:
            kwargs["top_k"] = cfg.top_k
    if cfg.presence_penalty > 0.0:
        kwargs["logits_processor"] = LogitsProcessorList(
            [PresencePenaltyLogitsProcessor(cfg.presence_penalty, prompt_len=prompt_len)]
        )
    return kwargs
