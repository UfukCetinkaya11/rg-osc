"""Zero-gradient ICL Task-Vector Compilation (arXiv:2611.26841 mechanism)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import nn
from transformers import PreTrainedTokenizerBase

from rg_osc.eval.wall_benchmarks import WallItem, render_wall_chat_prompt
from rg_osc.weights.editor import build_patch
from rg_osc.weights.hooks import ActivationCollector
from rg_osc.weights.patch_format import WeightPatch


@dataclass(frozen=True)
class ICLWSPConfig:
    """Hyperparameters for Zero-Gradient ICL Task-Vector Compilation."""

    layers: tuple[int, ...] = (12, 14, 16, 18)
    top_k_cols: int = 32
    num_shots: int = 8
    scale: float = 0.5
    enable_thinking: bool = False


@dataclass(frozen=True)
class ICLWSPDiagnostics:
    """Diagnostic statistics from ICL task-vector extraction."""

    task: str
    num_support: int
    layers: list[int]
    top_k_cols: int
    scale: float
    layer_task_vector_norm: dict[int, float]
    layer_selected_cols: dict[int, list[int]]


def _find_down_proj_param_name(model: nn.Module, layer_idx: int) -> str:
    suffix = f"layers.{layer_idx}.mlp.down_proj.weight"
    for name, _ in model.named_parameters():
        if name.endswith(suffix):
            return name
    raise KeyError(f"Could not find down_proj parameter ending with '{suffix}'.")


def compute_icl_down_proj_delta(
    weight: torch.Tensor,
    task_vector: torch.Tensor,
    mean_mlp_in: torch.Tensor,
    *,
    top_k_cols: int = 32,
    scale: float = 0.5,
) -> tuple[torch.Tensor, list[int]]:
    """Compute a zero-gradient rank-1 down_proj delta injecting task_vector.

    Selects top_k_cols MLP units combining task-vector alignment and active
    support-prompt response, then computes the minimum-norm rank-1 update:
        delta[:, cols] = scale * outer(task_vector, a_sub / (||a_sub||^2 + eps))
    so that delta @ mean_mlp_in ~= scale * task_vector on the support format.
    """
    w_f32 = weight.detach().cpu().float()
    v = task_vector.detach().cpu().float()
    a = mean_mlp_in.detach().cpu().float()

    if w_f32.ndim != 2 or w_f32.shape[0] != v.shape[0] or w_f32.shape[1] != a.shape[0]:
        raise ValueError(
            f"Shape mismatch: W={tuple(w_f32.shape)}, v={tuple(v.shape)}, a={tuple(a.shape)}."
        )

    k = min(top_k_cols, w_f32.shape[1])
    v_unit = v / v.norm().clamp_min(1e-12)
    col_align = torch.matmul(v_unit, w_f32).abs()  # [d_mlp]
    activity = a.abs()

    # Prefer units that are both aligned with the task vector and active on the support prompt
    scores = activity * (col_align + 1e-4)
    if float(scores.max().item()) <= 0.0:
        scores = col_align
    topk_idx = torch.topk(scores, k=k, largest=True, sorted=True).indices

    a_sub = a[topk_idx]
    denom = float(torch.dot(a_sub, a_sub).item())
    a_dir = torch.ones_like(a_sub) / max(k, 1) if denom < 1e-8 else a_sub / denom

    delta = torch.zeros_like(w_f32)
    delta[:, topk_idx] = scale * torch.outer(v, a_dir)
    return delta, [int(i) for i in topk_idx.tolist()]


def build_icl_wsp_patch(
    model: nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    support_items: Sequence[WallItem],
    *,
    base_model_id: str,
    config: ICLWSPConfig | None = None,
    device: str = "cuda",
) -> tuple[WeightPatch, ICLWSPDiagnostics]:
    """Compile a zero-gradient ICL Task-Vector patch from disjoint support examples."""
    cfg = config or ICLWSPConfig()
    if len(support_items) < 2:
        raise ValueError("Need at least 2 support items for leave-one-out ICL task vectors.")

    target_device = torch.device(
        device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
    )
    n_shots = min(cfg.num_shots, len(support_items) - 1)
    task_name = support_items[0].task

    diffs_by_layer: dict[int, list[torch.Tensor]] = {layer: [] for layer in cfg.layers}
    mlp_in_by_layer: dict[int, list[torch.Tensor]] = {layer: [] for layer in cfg.layers}

    model.eval()
    with ActivationCollector(
        model,
        layer_indices=cfg.layers,
        capture_residual=True,
        capture_down_proj=True,
        last_token_only=True,
    ) as collector, torch.no_grad():
        for idx, query in enumerate(support_items):
            demos = [support_items[(idx + 1 + j) % len(support_items)] for j in range(n_shots)]
            zero_txt = render_wall_chat_prompt(
                tokenizer, query, "Std", few_shot_examples=None, enable_thinking=cfg.enable_thinking
            )
            few_txt = render_wall_chat_prompt(
                tokenizer,
                query,
                "Std",
                few_shot_examples=demos,
                enable_thinking=cfg.enable_thinking,
            )

            collector.clear()
            z_enc = tokenizer(zero_txt, return_tensors="pt").to(target_device)
            _ = model(input_ids=z_enc["input_ids"], use_cache=False)
            z_res = {layer: collector.residual[layer][0][0, -1] for layer in cfg.layers}
            z_mlp = {layer: collector.down_proj_in[layer][0][0, -1] for layer in cfg.layers}

            collector.clear()
            f_enc = tokenizer(few_txt, return_tensors="pt").to(target_device)
            _ = model(input_ids=f_enc["input_ids"], use_cache=False)
            for layer in cfg.layers:
                f_res = collector.residual[layer][0][0, -1]
                diffs_by_layer[layer].append(f_res - z_res[layer])
                mlp_in_by_layer[layer].append(z_mlp[layer])

    named_params = dict(model.named_parameters())
    raw_deltas: dict[str, torch.Tensor] = {}
    vec_norms: dict[int, float] = {}
    selected_cols: dict[int, list[int]] = {}

    for layer in cfg.layers:
        task_vec = torch.stack(diffs_by_layer[layer], dim=0).mean(dim=0)
        mean_in = torch.stack(mlp_in_by_layer[layer], dim=0).mean(dim=0)
        vec_norms[layer] = float(task_vec.norm().item())

        param_name = _find_down_proj_param_name(model, layer)
        delta, cols = compute_icl_down_proj_delta(
            named_params[param_name],
            task_vec,
            mean_in,
            top_k_cols=cfg.top_k_cols,
            scale=cfg.scale,
        )
        raw_deltas[param_name] = delta
        selected_cols[layer] = cols

    patch = build_patch(
        model,
        raw_deltas,
        base_model_id=base_model_id,
        edit_metadata={
            "method": "zero_gradient_icl_wsp",
            "task": task_name,
            "layers": list(cfg.layers),
            "top_k_cols": cfg.top_k_cols,
            "num_shots": n_shots,
            "scale": cfg.scale,
            "task_vector_norms": {str(k): v for k, v in vec_norms.items()},
        },
    )
    diag = ICLWSPDiagnostics(
        task=task_name,
        num_support=len(support_items),
        layers=list(cfg.layers),
        top_k_cols=cfg.top_k_cols,
        scale=cfg.scale,
        layer_task_vector_norm=vec_norms,
        layer_selected_cols=selected_cols,
    )
    return patch, diag
