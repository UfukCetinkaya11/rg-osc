"""Regression guards: WikiText-2 perplexity and IFEval-style format checks."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import nn
from transformers import PreTrainedTokenizerBase

from rg_osc.eval.answers import strip_think_block
from rg_osc.eval.prompts import FormatCheckItem, build_ifeval_checks, count_format_bleed


@dataclass(frozen=True)
class PerplexityResult:
    """Result of sliding-window / chunked language-modeling perplexity evaluation."""

    perplexity: float
    mean_nll: float
    num_tokens: int


@dataclass(frozen=True)
class IFEvalItemResult:
    """Result of one IFEval-style format check."""

    check_id: str
    passed: bool
    output: str


@dataclass(frozen=True)
class IFEvalSummary:
    """Aggregate IFEval-style regression guard result."""

    pass_rate: float
    passed_count: int
    total_count: int
    items: list[IFEvalItemResult]
    format_bleed_count: int = 0


def compute_wikitext_perplexity(
    model: nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    texts: Sequence[str],
    *,
    max_length: int = 512,
    stride: int = 512,
    device: str = "cuda",
) -> PerplexityResult:
    """Compute token-level perplexity over a sequence of texts with fp32 NLL accumulation."""
    joined = "\n\n".join(texts)
    enc = tokenizer(joined, return_tensors="pt", add_special_tokens=False)
    input_ids: torch.Tensor = enc["input_ids"]
    seq_len = int(input_ids.size(1))
    if seq_len < 2:
        return PerplexityResult(perplexity=float("nan"), mean_nll=float("nan"), num_tokens=0)

    target_device = torch.device(
        device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
    )
    total_nll = 0.0
    total_tokens = 0
    prev_end = 0

    model.eval()
    with torch.no_grad():
        for begin in range(0, seq_len, stride):
            end = min(begin + max_length, seq_len)
            trg_len = end - prev_end
            if trg_len <= 1 and begin > 0:
                break
            chunk = input_ids[:, begin:end].to(target_device)
            labels = chunk.clone()
            if begin > 0:
                labels[:, :-trg_len] = -100

            outputs = model(input_ids=chunk, use_cache=False)
            logits = outputs.logits[:, :-1, :].float()
            shift_labels = labels[:, 1:]
            valid_mask = shift_labels != -100
            num_valid = int(valid_mask.sum().item())
            if num_valid > 0:
                loss = torch.nn.functional.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    shift_labels.reshape(-1),
                    ignore_index=-100,
                    reduction="sum",
                )
                total_nll += float(loss.item())
                total_tokens += num_valid

            prev_end = end
            if end == seq_len:
                break

    mean_nll = total_nll / max(total_tokens, 1)
    ppl = math.exp(min(mean_nll, 50.0))
    return PerplexityResult(perplexity=ppl, mean_nll=mean_nll, num_tokens=total_tokens)


def render_chat_prompt(
    tokenizer: PreTrainedTokenizerBase,
    user_prompt: str,
    *,
    enable_thinking: bool = True,
) -> str:
    """Format a user prompt via the tokenizer chat template when available."""
    if getattr(tokenizer, "chat_template", None):
        messages = [{"role": "user", "content": user_prompt}]
        try:
            rendered = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
            if isinstance(rendered, str):
                return rendered
        except TypeError:
            rendered = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            if isinstance(rendered, str):
                return rendered
    return user_prompt


def run_ifeval_checks(
    model: nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    *,
    checks: Sequence[FormatCheckItem] | None = None,
    max_new_tokens: int = 256,
    enable_thinking: bool = False,
    device: str = "cuda",
) -> IFEvalSummary:
    """Run deterministic IFEval-style format-following checks using greedy decoding."""
    suite = list(checks) if checks is not None else build_ifeval_checks()
    target_device = torch.device(
        device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
    )

    prompts = [
        render_chat_prompt(tokenizer, item.prompt, enable_thinking=enable_thinking)
        for item in suite
    ]
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    enc = tokenizer(prompts, return_tensors="pt", padding=True).to(target_device)
    prompt_len = int(enc["input_ids"].shape[1])

    model.eval()
    with torch.no_grad():
        generated = model.generate(  # type: ignore[operator]
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )

    results: list[IFEvalItemResult] = []
    passed = 0
    for idx, item in enumerate(suite):
        gen_ids = generated[idx, prompt_len:]
        raw_out = str(tokenizer.decode(gen_ids, skip_special_tokens=True))
        visible = strip_think_block(raw_out)
        ok = bool(item.verifier(visible))
        if ok:
            passed += 1
        results.append(IFEvalItemResult(check_id=item.check_id, passed=ok, output=visible))

    total = len(suite)
    bleed_cnt = count_format_bleed([r.output for r in results])
    return IFEvalSummary(
        pass_rate=(passed / total) if total > 0 else 0.0,
        passed_count=passed,
        total_count=total,
        items=results,
        format_bleed_count=bleed_cnt,
    )
