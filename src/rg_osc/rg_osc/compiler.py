"""Stage 3: Exact Reparameterized Null-Space Projected Micro-Gradient Compilation (RG-OSC v1.1)."""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.hooks import RemovableHandle
from transformers import PreTrainedTokenizerBase

from rg_osc.eval.wall_benchmarks import WallItem
from rg_osc.rg_osc.localize import SubspacePlan
from rg_osc.rg_osc.mlp_adapter import MLPUpSpec, get_mlp_up_spec
from rg_osc.rg_osc.nullspace import LayerProjectors
from rg_osc.rg_osc.train_utils import (
    KLTarget,
    build_supervised_examples,
    cache_kl_targets,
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
class CompileConfig:
    """Hyperparameters for RG-OSC v1.1 reparameterized null-space compilation."""

    steps: int = 48
    lr: float = 3e-4
    warmup_steps: int = 5
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    batch_size: int = 8
    micro_batch_size: int = 2
    rho_trust: float = 0.14
    beta_kl: float = 0.0
    kl_batch_size: int = 4
    kl_max_len: int = 64
    gradient_checkpointing: bool = False
    use_nullspace: bool = True
    use_wrapper_aug: bool = True
    seed: int = 42
    enable_thinking: bool = False


@dataclass(frozen=True)
class CompileResult:
    """Output of Stage 3 RG-OSC v1.1 compilation."""

    patch: WeightPatch
    initial_loss: float
    final_loss: float
    mean_delta_rms_ratio: float
    wall_time_sec: float


def compute_effective_delta(
    theta: torch.Tensor,
    projector: torch.Tensor | None,
    *,
    base_sub_norm: float,
    rho_trust: float,
) -> torch.Tensor:
    """Compute exact reparameterized DeltaW_eff = clamp(Theta @ P_perp, rho * ||W_sub||_F)."""
    raw = torch.matmul(theta, projector) if projector is not None else theta
    if rho_trust <= 0.0 or base_sub_norm <= 0.0:
        return raw
    max_norm = rho_trust * base_sub_norm
    cur_norm = raw.norm().clamp_min(1e-12)
    eff: torch.Tensor = raw * (max_norm / cur_norm).clamp_max(1.0)
    return eff


def compile_rg_osc_patch(
    model: nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    support_items: Sequence[WallItem],
    plan: SubspacePlan,
    projectors: Mapping[int, LayerProjectors] | None,
    *,
    base_model_id: str,
    config: CompileConfig | None = None,
    kl_texts: Sequence[str] | None = None,
    kl_targets: Sequence[KLTarget] | None = None,
    device: str = "cuda",
) -> CompileResult:
    """Compile reparameterized DeltaW_eff = clamp(Theta @ P_perp) inside S_l."""
    cfg = config or CompileConfig()
    seed_everything(cfg.seed)
    sft_gen = torch.Generator().manual_seed(cfg.seed)
    kl_gen = torch.Generator().manual_seed(cfg.seed + 10_007)

    target_device = torch.device(
        device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
    )
    layers = find_transformer_layers(model)
    pad_id = int(tokenizer.pad_token_id) if tokenizer.pad_token_id is not None else 0
    dataset = build_supervised_examples(
        tokenizer, support_items, use_wrapper_aug=cfg.use_wrapper_aug,
        enable_thinking=cfg.enable_thinking,
    )
    kl_cache: list[KLTarget] = []
    if cfg.beta_kl > 0.0:
        if kl_targets is not None:
            kl_cache = list(kl_targets)
        elif kl_texts:
            kl_cache = cache_kl_targets(
                model, tokenizer, kl_texts, max_len=cfg.kl_max_len, device=target_device
            )

    prev_requires = {n: p.requires_grad for n, p in model.named_parameters()}
    for p in model.parameters():
        p.requires_grad_(False)

    theta_up: dict[int, nn.Parameter] = {}
    theta_down: dict[int, nn.Parameter] = {}
    idx_gpu: dict[int, torch.Tensor] = {}
    up_specs: dict[int, MLPUpSpec] = {}
    p_up_gpu: dict[int, torch.Tensor | None] = {}
    p_down_gpu: dict[int, torch.Tensor | None] = {}
    norm_up: dict[int, float] = {}
    norm_down: dict[int, float] = {}

    for layer in plan.layers:
        spec = get_mlp_up_spec(layers[layer].mlp)
        up_specs[layer] = spec
        d_model = spec.d_model
        s_list = plan.neurons_by_layer[layer]
        s_idx = torch.tensor(s_list, dtype=torch.long, device=target_device)
        idx_gpu[layer] = s_idx
        theta_up[layer] = nn.Parameter(
            torch.zeros((len(s_list), d_model), dtype=torch.float32, device=target_device)
        )
        theta_down[layer] = nn.Parameter(
            torch.zeros((d_model, len(s_list)), dtype=torch.float32, device=target_device)
        )
        norm_up[layer] = float(
            spec.module.weight.detach().index_select(0, s_idx + spec.row_offset).float().norm()
        )
        norm_down[layer] = float(
            spec.down_module.weight.detach().index_select(1, s_idx).float().norm()
        )
        if cfg.use_nullspace and projectors is not None and layer in projectors:
            p_up_gpu[layer] = projectors[layer].p_up.to(target_device, torch.float32)
            p_down_gpu[layer] = projectors[layer].p_down.to(target_device, torch.float32)
        else:
            p_up_gpu[layer], p_down_gpu[layer] = None, None

    handles: list[RemovableHandle] = []

    def _make_up_hook(layer_idx: int) -> Any:
        row_off = up_specs[layer_idx].row_offset

        def _hook(_mod: nn.Module, inputs: tuple[object, ...], out: torch.Tensor) -> torch.Tensor:
            x = inputs[0]
            assert isinstance(x, torch.Tensor)
            eff = compute_effective_delta(
                theta_up[layer_idx], p_up_gpu[layer_idx],
                base_sub_norm=norm_up[layer_idx], rho_trust=cfg.rho_trust,
            )
            add_slice = F.linear(x.float(), eff).to(dtype=out.dtype)
            idx = idx_gpu[layer_idx] + row_off
            idx_exp = idx.view(*([1] * (out.ndim - 1)), -1).expand(*out.shape[:-1], -1)
            return out.scatter_add(-1, idx_exp, add_slice)
        return _hook

    def _make_down_hook(layer_idx: int) -> Any:
        def _hook(_mod: nn.Module, inputs: tuple[object, ...], out: torch.Tensor) -> torch.Tensor:
            h_in = inputs[0]
            assert isinstance(h_in, torch.Tensor)
            eff = compute_effective_delta(
                theta_down[layer_idx], p_down_gpu[layer_idx],
                base_sub_norm=norm_down[layer_idx], rho_trust=cfg.rho_trust,
            )
            h_sub = h_in.index_select(-1, idx_gpu[layer_idx]).float()
            return out + F.linear(h_sub, eff).to(dtype=out.dtype)
        return _hook

    params = list(theta_up.values()) + list(theta_down.values())
    optimizer = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)

    t0 = time.perf_counter()
    losses: list[float] = []
    gc_handle: object = enable_grad_checkpointing(model) if cfg.gradient_checkpointing else None
    try:
        for layer in plan.layers:
            mlp_l: Any = layers[layer].mlp
            handles.append(up_specs[layer].module.register_forward_hook(_make_up_hook(layer)))
            handles.append(mlp_l.down_proj.register_forward_hook(_make_down_hook(layer)))

        model.eval()
        n_data = len(dataset)
        mbs = max(cfg.micro_batch_size, 1)
        for step in range(cfg.steps):
            lr_now = cfg.lr * warmup_cosine_multiplier(step, cfg.steps, cfg.warmup_steps)
            for group in optimizer.param_groups:
                group["lr"] = lr_now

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
    with torch.no_grad():
        for layer in plan.layers:
            spec = up_specs[layer]
            up_name = find_param_name(model, f"layers.{layer}.mlp.{spec.attr_name}.weight")
            down_name = find_param_name(model, f"layers.{layer}.mlp.down_proj.weight")
            s_idx = torch.tensor(plan.neurons_by_layer[layer], dtype=torch.long)
            eff_up = compute_effective_delta(
                theta_up[layer], p_up_gpu[layer],
                base_sub_norm=norm_up[layer], rho_trust=cfg.rho_trust,
            ).cpu()
            eff_down = compute_effective_delta(
                theta_down[layer], p_down_gpu[layer],
                base_sub_norm=norm_down[layer], rho_trust=cfg.rho_trust,
            ).cpu()
            ratios.append(float(eff_up.norm().item()) / max(norm_up[layer], 1e-12))
            ratios.append(float(eff_down.norm().item()) / max(norm_down[layer], 1e-12))
            up_full = torch.zeros_like(named_params[up_name], dtype=torch.float32, device="cpu")
            up_full[s_idx + spec.row_offset, :] = eff_up
            raw_deltas[up_name] = up_full
            down_full = torch.zeros_like(named_params[down_name], dtype=torch.float32, device="cpu")
            down_full[:, s_idx] = eff_down
            raw_deltas[down_name] = down_full

    mean_ratio = sum(ratios) / max(len(ratios), 1)
    method_tag = (
        "rg_osc_v1_2_kl"
        if cfg.beta_kl > 0.0
        else ("rg_osc_v1_2_pure" if cfg.use_nullspace else "rg_osc_v1_2_no_p")
    )
    patch = build_patch(
        model,
        raw_deltas,
        base_model_id=base_model_id,
        edit_metadata={
            "method": method_tag, "layers": plan.layers, "use_nullspace": cfg.use_nullspace,
            "rho_trust": cfg.rho_trust, "beta_kl": cfg.beta_kl, "steps": cfg.steps,
            "lr": cfg.lr, "mean_delta_rms_ratio": mean_ratio,
        },
    )
    return CompileResult(
        patch=patch, initial_loss=losses[0] if losses else 0.0,
        final_loss=losses[-1] if losses else 0.0,
        mean_delta_rms_ratio=mean_ratio, wall_time_sec=wall_sec,
    )
