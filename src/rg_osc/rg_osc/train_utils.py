"""Shared supervised dataset, collation, LR schedule, and chat-aligned KL helpers."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PreTrainedTokenizerBase

from rg_osc.eval.perplexity import render_chat_prompt
from rg_osc.eval.wall_benchmarks import WallItem, format_wall_prompt
from rg_osc.rg_osc.preservation import PreservationSample


def seed_everything(seed: int) -> None:
    """Deterministically reset Python & PyTorch (CPU + CUDA) RNG state."""
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def enable_grad_checkpointing(model: nn.Module) -> object:
    """Enable non-reentrant gradient checkpointing + input grads for frozen-base hooks."""
    handle: object = None
    gc_enable = getattr(model, "gradient_checkpointing_enable", None)
    if callable(gc_enable):
        try:
            gc_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            gc_enable()
    get_emb = getattr(model, "get_input_embeddings", None)
    if callable(get_emb):
        emb = get_emb()
        if isinstance(emb, nn.Module):
            handle = emb.register_forward_hook(
                lambda _m, _inp, out: out.requires_grad_(True)
                if isinstance(out, torch.Tensor)
                else out
            )
    return handle


def disable_grad_checkpointing(model: nn.Module, handle: object) -> None:
    """Cleanly disable gradient checkpointing and remove input-grad hook."""
    if handle is not None and hasattr(handle, "remove"):
        handle.remove()
    gc_disable = getattr(model, "gradient_checkpointing_disable", None)
    if callable(gc_disable):
        gc_disable()


@dataclass(frozen=True)
class KLTarget:
    """Cached frozen base-model distribution for masked forward-KL anchoring."""

    domain: str
    input_ids: torch.Tensor  # [1, T] long on CPU
    probs: torch.Tensor  # [1, M, V] bfloat16 on CPU
    mask_start: int  # Logit index where KL starts


def _train_only_wrappers(item: WallItem, aug_idx: int) -> str:
    if aug_idx == 0:
        return format_wall_prompt(item, "Std", few_shot_examples=None)
    if aug_idx == 1:
        return f"Input:\n{item.raw_input}\nProvide the exact expected output."
    if aug_idx == 2:
        return f"Process the item below:\n{item.raw_input}\nResponse:"
    return f"Task entry: {item.raw_input}\nReturn the required answer:"


def build_supervised_examples(
    tokenizer: PreTrainedTokenizerBase,
    support_items: Sequence[WallItem],
    *,
    use_wrapper_aug: bool = True,
    enable_thinking: bool = False,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Build (input_ids, labels) pairs with prompt tokens masked to -100."""
    num_aug = 4 if use_wrapper_aug else 1
    eos_id = tokenizer.eos_token_id
    eos_list = [int(eos_id)] if isinstance(eos_id, int) else []

    dataset: list[tuple[torch.Tensor, torch.Tensor]] = []
    for item in support_items:
        target_ids = tokenizer.encode(item.target_response, add_special_tokens=False) + eos_list
        for aug_idx in range(num_aug):
            rendered = render_chat_prompt(
                tokenizer, _train_only_wrappers(item, aug_idx), enable_thinking=enable_thinking
            )
            prompt_ids = tokenizer.encode(rendered, add_special_tokens=False)
            full_ids = prompt_ids + target_ids
            labels = [-100] * len(prompt_ids) + target_ids
            dataset.append(
                (torch.tensor(full_ids, dtype=torch.long), torch.tensor(labels, dtype=torch.long))
            )
    return dataset


def collate_batch(
    batch: Sequence[tuple[torch.Tensor, torch.Tensor]],
    pad_id: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Right-pad a batch of (input_ids, labels) tensors."""
    max_len = max(int(x.numel()) for x, _ in batch)
    bsz = len(batch)
    ids = torch.full((bsz, max_len), pad_id, dtype=torch.long)
    labels = torch.full((bsz, max_len), -100, dtype=torch.long)
    mask = torch.zeros((bsz, max_len), dtype=torch.long)
    for i, (seq_ids, seq_lbl) in enumerate(batch):
        length = int(seq_ids.numel())
        ids[i, :length] = seq_ids
        labels[i, :length] = seq_lbl
        mask[i, :length] = 1
    return ids.to(device), mask.to(device), labels.to(device)


def find_param_name(model: nn.Module, suffix: str) -> str:
    """Locate the full parameter name ending with suffix."""
    for name, _ in model.named_parameters():
        if name.endswith(suffix):
            return name
    raise KeyError(f"Parameter ending with '{suffix}' not found.")


def warmup_cosine_multiplier(step: int, total_steps: int, warmup_steps: int) -> float:
    """Linear warmup followed by cosine decay down to 0.1x."""
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    prog = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(max(prog, 0.0), 1.0)))


def cache_kl_targets(
    model: nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    texts: Sequence[str],
    *,
    max_len: int,
    device: torch.device,
) -> list[KLTarget]:
    """Cache frozen base-model probabilities from raw text strings (Phase 2.1 compatibility)."""
    cached: list[KLTarget] = []
    model.eval()
    with torch.no_grad():
        for txt in texts[:12]:
            ids = tokenizer.encode(txt, add_special_tokens=False)[:max_len]
            if len(ids) < 4:
                continue
            inp = torch.tensor([ids], dtype=torch.long, device=device)
            logits = model(input_ids=inp, use_cache=False).logits.detach()
            probs = F.softmax(logits.float(), dim=-1).to(dtype=torch.bfloat16).cpu()
            cached.append(
                KLTarget(domain="wikitext", input_ids=inp.cpu(), probs=probs, mask_start=0)
            )
    return cached


def cache_balanced_kl_targets(
    model: nn.Module,
    samples: Sequence[PreservationSample],
    *,
    per_domain: int = 6,
    max_kl_tokens: int = 64,
    device: torch.device,
) -> list[KLTarget]:
    """Cache domain- and prior-task-stratified frozen base logits for masked KL anchoring."""
    by_bucket: dict[str, list[PreservationSample]] = {}
    for s in samples:
        bucket = f"{s.domain}:{s.task_tag}" if s.task_tag else str(s.domain)
        by_bucket.setdefault(bucket, []).append(s)

    cached: list[KLTarget] = []
    model.eval()
    with torch.no_grad():
        for bucket in sorted(by_bucket):
            picked = by_bucket[bucket][:per_domain]
            for s in picked:
                if len(s.input_ids) < 4:
                    continue
                ms = min(max(s.kl_mask_start, 0), len(s.input_ids) - 2)
                end = min(len(s.input_ids), ms + max_kl_tokens)
                seq = s.input_ids[:end]
                inp = torch.tensor([seq], dtype=torch.long, device=device)
                logits = model(input_ids=inp, use_cache=False).logits.detach()
                sliced = logits[:, ms:, :].float()
                probs = F.softmax(sliced, dim=-1).to(dtype=torch.bfloat16).cpu()
                cached.append(
                    KLTarget(domain=bucket, input_ids=inp.cpu(), probs=probs, mask_start=ms)
                )
    return cached


def sample_balanced_kl_batch(
    kl_cache: Sequence[KLTarget],
    batch_size: int,
    *,
    generator: torch.Generator | None = None,
) -> list[KLTarget]:
    """Sample a domain-balanced batch of KL targets across all available domains."""
    if not kl_cache or batch_size <= 0:
        return []
    by_dom: dict[str, list[KLTarget]] = {}
    for item in kl_cache:
        by_dom.setdefault(item.domain, []).append(item)

    domains = sorted(by_dom)
    chosen: list[KLTarget] = []
    for idx in range(min(batch_size, len(kl_cache))):
        dom = domains[idx % len(domains)]
        pool = by_dom[dom]
        pick = int(torch.randint(0, len(pool), (1,), generator=generator).item())
        chosen.append(pool[pick])
    return chosen


def compute_masked_kl_loss(logits: torch.Tensor, target: KLTarget) -> torch.Tensor:
    """Compute forward KL(P_base || P_patched) strictly over masked assistant/WikiText tokens."""
    n_tok = int(target.probs.shape[1])
    sliced = logits[:, target.mask_start : target.mask_start + n_tok, :].float()
    log_p = F.log_softmax(sliced, dim=-1)
    probs = target.probs.to(device=logits.device, dtype=torch.float32)
    return F.kl_div(log_p, probs, reduction="sum") / float(max(n_tok, 1))
