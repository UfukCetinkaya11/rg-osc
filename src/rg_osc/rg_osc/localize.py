"""Stage 1: Gradient-Free Contrastive Subspace Localization for RG-OSC v1."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch
from torch import nn
from transformers import PreTrainedTokenizerBase

from rg_osc.eval.wall_benchmarks import WallItem, render_wall_chat_prompt
from rg_osc.weights.hooks import ActivationCollector, find_transformer_layers


@dataclass(frozen=True)
class LocalizationConfig:
    """Hyperparameters for contrastive layer & MLP-neuron subspace selection."""

    num_layers: int = 6
    neurons_per_layer: int = 192
    num_shots: int = 8
    max_param_pct: float = 0.35
    enable_thinking: bool = False


@dataclass(frozen=True)
class SubspacePlan:
    """Selected sparse MLP subspace (up_proj[S_l, :] and down_proj[:, S_l])."""

    layers: list[int]
    neurons_by_layer: dict[int, list[int]]
    layer_scores: dict[int, float]
    estimated_params: int
    total_model_params: int
    estimated_pct: float


def select_contrastive_subspace(
    layer_scores: Mapping[int, float],
    neuron_scores: Mapping[int, torch.Tensor],
    *,
    d_model: int,
    total_model_params: int,
    num_layers: int = 6,
    neurons_per_layer: int = 192,
    max_param_pct: float = 0.35,
    exclude_neurons_by_layer: Mapping[int, Sequence[int]] | None = None,
) -> SubspacePlan:
    """Select top-L layers and top-K MLP neurons strictly within max_param_pct."""
    ranked_layers = sorted(layer_scores, key=lambda idx: layer_scores[idx], reverse=True)
    chosen_layers = sorted(ranked_layers[: min(num_layers, len(ranked_layers))])

    # Enforce strict parameter budget: each selected neuron edits up_proj row + down_proj col
    # = 2 * d_model parameters per neuron.
    max_params = int(total_model_params * (max_param_pct / 100.0))
    per_layer_cap = max(1, max_params // max(len(chosen_layers) * 2 * d_model, 1))
    k_eff = min(neurons_per_layer, per_layer_cap)

    neurons_by_layer: dict[int, list[int]] = {}
    est_params = 0
    for layer in chosen_layers:
        scores = neuron_scores[layer].detach().cpu().float().clone()
        if exclude_neurons_by_layer and layer in exclude_neurons_by_layer:
            excl = [i for i in exclude_neurons_by_layer[layer] if 0 <= i < scores.numel()]
            if excl:
                scores[excl] = float("-inf")
        avail = int(torch.isfinite(scores).sum().item())
        k = min(k_eff, avail)
        top_idx = torch.topk(scores, k=k, largest=True, sorted=True).indices
        neurons_by_layer[layer] = sorted(int(i) for i in top_idx.tolist())
        est_params += 2 * d_model * k

    est_pct = (100.0 * est_params / total_model_params) if total_model_params > 0 else 0.0
    return SubspacePlan(
        layers=chosen_layers,
        neurons_by_layer=neurons_by_layer,
        layer_scores={int(k): float(v) for k, v in layer_scores.items()},
        estimated_params=est_params,
        total_model_params=total_model_params,
        estimated_pct=est_pct,
    )


def localize_contrastive_subspace(
    model: nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    support_items: Sequence[WallItem],
    *,
    config: LocalizationConfig | None = None,
    exclude_neurons_by_layer: Mapping[int, Sequence[int]] | None = None,
    device: str = "cuda",
) -> SubspacePlan:
    """Rank all transformer layers & MLP neurons via few-shot vs zero-shot divergence."""
    cfg = config or LocalizationConfig()
    if len(support_items) < 2:
        raise ValueError("Need at least 2 support items for contrastive localization.")

    layers = find_transformer_layers(model)
    num_all_layers = len(layers)
    all_indices = list(range(num_all_layers))
    total_params = sum(p.numel() for p in model.parameters())

    first_down = getattr(getattr(layers[0], "mlp", None), "down_proj", None)
    if not isinstance(first_down, nn.Linear):
        raise AttributeError("Layer 0 does not expose Linear mlp.down_proj.")
    d_model = int(first_down.out_features)
    d_mlp = int(first_down.in_features)

    target_device = torch.device(
        device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
    )
    n_shots = min(cfg.num_shots, len(support_items) - 1)

    layer_div_sum: dict[int, float] = {i: 0.0 for i in all_indices}
    neuron_div_sum: dict[int, torch.Tensor] = {
        i: torch.zeros(d_mlp, dtype=torch.float32) for i in all_indices
    }

    model.eval()
    with ActivationCollector(
        model,
        layer_indices=all_indices,
        capture_residual=True,
        capture_down_proj=True,
        last_token_only=True,
    ) as collector, torch.no_grad():
        for idx, query in enumerate(support_items):
            demos = [support_items[(idx + 1 + j) % len(support_items)] for j in range(n_shots)]
            z_txt = render_wall_chat_prompt(
                tokenizer, query, "Std", few_shot_examples=None, enable_thinking=cfg.enable_thinking
            )
            f_txt = render_wall_chat_prompt(
                tokenizer,
                query,
                "Std",
                few_shot_examples=demos,
                enable_thinking=cfg.enable_thinking,
            )

            collector.clear()
            z_enc = tokenizer(z_txt, return_tensors="pt").to(target_device)
            _ = model(input_ids=z_enc["input_ids"], use_cache=False)
            z_res = {i: collector.residual[i][0][0, -1] for i in all_indices}
            z_mlp = {i: collector.down_proj_in[i][0][0, -1] for i in all_indices}

            collector.clear()
            f_enc = tokenizer(f_txt, return_tensors="pt").to(target_device)
            _ = model(input_ids=f_enc["input_ids"], use_cache=False)
            for i in all_indices:
                f_res = collector.residual[i][0][0, -1]
                f_mlp = collector.down_proj_in[i][0][0, -1]
                layer_div_sum[i] += float((f_res - z_res[i]).norm().item())
                neuron_div_sum[i] += (f_mlp - z_mlp[i]).abs()

    n = float(len(support_items))
    layer_scores = {i: layer_div_sum[i] / n for i in all_indices}
    neuron_scores = {i: neuron_div_sum[i] / n for i in all_indices}

    return select_contrastive_subspace(
        layer_scores,
        neuron_scores,
        d_model=d_model,
        total_model_params=total_params,
        num_layers=cfg.num_layers,
        neurons_per_layer=cfg.neurons_per_layer,
        max_param_pct=cfg.max_param_pct,
        exclude_neurons_by_layer=exclude_neurons_by_layer,
    )
