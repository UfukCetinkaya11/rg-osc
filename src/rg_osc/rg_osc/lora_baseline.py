"""Matched-budget pure-PyTorch Standard LoRA baseline (no localization or null-space)."""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.hooks import RemovableHandle
from transformers import PreTrainedTokenizerBase

from rg_osc.eval.wall_benchmarks import WallItem
from rg_osc.rg_osc.mlp_adapter import get_mlp_up_spec
from rg_osc.rg_osc.train_utils import (
    KLTarget,
    build_supervised_examples,
    collate_batch,
    compute_masked_kl_loss,
    disable_grad_checkpointing,
    enable_grad_checkpointing,
    find_param_name,
    sample_balanced_kl_batch,
    seed_everything,
    warmup_cosine_multiplier,
)
from rg_osc.weights.editor import build_patch
from rg_osc.weights.hooks import find_transformer_layers
from rg_osc.weights.patch_format import WeightPatch


@dataclass(frozen=True)
class LoRAConfig:
    """Hyperparameters for matched-budget unprojected Standard LoRA (with optional Chat-KL)."""

    rank: int = 12
    alpha: float = 24.0
    steps: int = 48
    lr: float = 3e-4
    warmup_steps: int = 5
    grad_clip: float = 1.0
    batch_size: int = 8
    micro_batch_size: int = 2
    beta_kl: float = 0.0
    kl_batch_size: int = 3
    gradient_checkpointing: bool = False
    use_wrapper_aug: bool = True
    seed: int = 42
    enable_thinking: bool = False


@dataclass(frozen=True)
class LoRAResult:
    """Output of matched-budget Standard LoRA training."""

    patch: WeightPatch
    trainable_params: int
    trainable_pct: float
    initial_loss: float
    final_loss: float
    mean_delta_rms_ratio: float
    wall_time_sec: float


def train_lora_baseline_patch(
    model: nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    support_items: Sequence[WallItem],
    *,
    base_model_id: str,
    config: LoRAConfig | None = None,
    kl_targets: Sequence[KLTarget] | None = None,
    device: str = "cuda",
) -> LoRAResult:
    """Train unprojected Standard LoRA on up_proj + down_proj across all layers."""
    cfg = config or LoRAConfig()
    seed_everything(cfg.seed)
    sft_gen = torch.Generator().manual_seed(cfg.seed)
    kl_gen = torch.Generator().manual_seed(cfg.seed + 10_007)

    target_device = torch.device(
        device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
    )
    layers = find_transformer_layers(model)
    total_model_params = sum(p.numel() for p in model.parameters())
    pad_id = int(tokenizer.pad_token_id) if tokenizer.pad_token_id is not None else 0
    scale = cfg.alpha / float(cfg.rank)

    dataset = build_supervised_examples(
        tokenizer,
        support_items,
        use_wrapper_aug=cfg.use_wrapper_aug,
        enable_thinking=cfg.enable_thinking,
    )

    prev_requires = {n: p.requires_grad for n, p in model.named_parameters()}
    for p in model.parameters():
        p.requires_grad_(False)

    # Create LoRA (A, B) adapters for up_proj/gate_up_proj + down_proj on every layer
    adapters: list[tuple[int, str, nn.Linear, nn.Parameter, nn.Parameter]] = []
    for idx, layer in enumerate(layers):
        mlp = layer.mlp
        up_spec = get_mlp_up_spec(mlp)
        for proj_name, proj in (
            (up_spec.attr_name, up_spec.module),
            ("down_proj", up_spec.down_module),
        ):
            assert isinstance(proj, nn.Linear)
            in_f, out_f = int(proj.in_features), int(proj.out_features)
            a_mat = nn.Parameter(
                torch.empty((cfg.rank, in_f), dtype=torch.float32, device=target_device)
            )
            nn.init.kaiming_uniform_(a_mat, a=math.sqrt(5))
            b_mat = nn.Parameter(
                torch.zeros((out_f, cfg.rank), dtype=torch.float32, device=target_device)
            )
            adapters.append((idx, proj_name, proj, a_mat, b_mat))

    trainable_params = sum(a.numel() + b.numel() for _, _, _, a, b in adapters)
    trainable_pct = 100.0 * trainable_params / max(total_model_params, 1)

    handles: list[RemovableHandle] = []

    def _make_lora_hook(a_mat: nn.Parameter, b_mat: nn.Parameter) -> object:
        def _hook(_mod: nn.Module, inputs: tuple[object, ...], out: torch.Tensor) -> torch.Tensor:
            x = inputs[0]
            assert isinstance(x, torch.Tensor)
            low = F.linear(x.float(), a_mat)
            delta = F.linear(low, b_mat) * scale
            return out + delta.to(dtype=out.dtype)

        return _hook

    params = [p for _, _, _, a, b in adapters for p in (a, b)]
    optimizer = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=0.0)

    t0 = time.perf_counter()
    losses: list[float] = []
    gc_handle: object = enable_grad_checkpointing(model) if cfg.gradient_checkpointing else None
    try:
        for _, _, proj, a_mat, b_mat in adapters:
            handles.append(proj.register_forward_hook(_make_lora_hook(a_mat, b_mat)))  # type: ignore[arg-type]

        model.eval()
        n_data = len(dataset)
        mbs = max(cfg.micro_batch_size, 1)
        kl_cache = list(kl_targets) if (cfg.beta_kl > 0.0 and kl_targets) else []
        for step in range(cfg.steps):
            mult = warmup_cosine_multiplier(step, cfg.steps, cfg.warmup_steps)
            for group in optimizer.param_groups:
                group["lr"] = cfg.lr * mult

            perm = torch.randperm(n_data, generator=sft_gen).tolist()[: min(cfg.batch_size, n_data)]
            optimizer.zero_grad(set_to_none=True)
            chunks = [perm[i : i + mbs] for i in range(0, len(perm), mbs)]
            step_loss = 0.0
            for chunk in chunks:
                ids, attn_mask, lbls = collate_batch(
                    [dataset[i] for i in chunk], pad_id=pad_id, device=target_device
                )
                logits = model(input_ids=ids, attention_mask=attn_mask, use_cache=False).logits
                micro_loss = F.cross_entropy(
                    logits[:, :-1, :].float().reshape(-1, logits.size(-1)),
                    lbls[:, 1:].reshape(-1),
                    ignore_index=-100,
                ) / float(len(chunks))
                micro_loss.backward()  # type: ignore[no-untyped-call]
                step_loss += float(micro_loss.item())

            if cfg.beta_kl > 0.0 and kl_cache:
                kl_batch = sample_balanced_kl_batch(kl_cache, cfg.kl_batch_size, generator=kl_gen)
                for kt in kl_batch:
                    k_logits = model(
                        input_ids=kt.input_ids.to(target_device), use_cache=False
                    ).logits
                    kl_val = compute_masked_kl_loss(k_logits, kt)
                    (cfg.beta_kl * kl_val / float(len(kl_batch))).backward()  # type: ignore[no-untyped-call]

            losses.append(step_loss)
            torch.nn.utils.clip_grad_norm_(params, max_norm=cfg.grad_clip)
            optimizer.step()
    finally:
        if cfg.gradient_checkpointing:
            disable_grad_checkpointing(model, gc_handle)
        for h in handles:
            h.remove()
        for n, p in model.named_parameters():
            p.requires_grad_(prev_requires[n])
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    wall_sec = time.perf_counter() - t0

    named_params = dict(model.named_parameters())
    raw_deltas: dict[str, torch.Tensor] = {}
    ratios: list[float] = []
    for idx, proj_name, _, a_mat, b_mat in adapters:
        pname = find_param_name(model, f"layers.{idx}.mlp.{proj_name}.weight")
        delta = (torch.matmul(b_mat.detach(), a_mat.detach()) * scale).cpu().float()
        raw_deltas[pname] = delta
        base_n = float(named_params[pname].detach().float().norm().item())
        ratios.append(float(delta.norm().item()) / max(base_n, 1e-12))

    mean_ratio = sum(ratios) / max(len(ratios), 1)
    patch = build_patch(
        model,
        raw_deltas,
        base_model_id=base_model_id,
        edit_metadata={
            "method": "lora_chat_kl" if cfg.beta_kl > 0.0 else "standard_lora_baseline",
            "rank": cfg.rank,
            "alpha": cfg.alpha,
            "trainable_params": trainable_params,
            "trainable_pct": trainable_pct,
            "steps": cfg.steps,
            "lr": cfg.lr,
            "beta_kl": cfg.beta_kl,
            "mean_delta_rms_ratio": mean_ratio,
        },
    )
    return LoRAResult(
        patch=patch,
        trainable_params=trainable_params,
        trainable_pct=trainable_pct,
        initial_loss=losses[0] if losses else 0.0,
        final_loss=losses[-1] if losses else 0.0,
        mean_delta_rms_ratio=mean_ratio,
        wall_time_sec=wall_sec,
    )
