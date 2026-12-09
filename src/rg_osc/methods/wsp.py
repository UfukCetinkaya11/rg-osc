"""Zero-Gradient Weight-Space Projection (WSP) with Token-Level Loop-Onset Contrast."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch
from torch import nn
from transformers import PreTrainedTokenizerBase

from rg_osc.eval.datasets import EvalProblem
from rg_osc.eval.decoding import DecodingConfig
from rg_osc.methods.wsp_math import (
    compute_repetition_direction as compute_repetition_direction,
)
from rg_osc.methods.wsp_math import (
    compute_wsp_down_proj_delta as compute_wsp_down_proj_delta,
)
from rg_osc.methods.wsp_math import (
    detect_token_loop_spans as detect_token_loop_spans,
)
from rg_osc.methods.wsp_math import subsample_indices
from rg_osc.methods.wsp_rollout import rollout_practice
from rg_osc.weights.editor import apply_patch, build_patch, revert_patch
from rg_osc.weights.hooks import ActivationCollector
from rg_osc.weights.patch_format import WeightPatch


@dataclass(frozen=True)
class WSPConfig:
    """Hyperparameters for Zero-Gradient WSP projection ablation."""

    layers: tuple[int, ...] = (15, 19)
    top_k_cols: int = 64
    alpha: float = 1.0
    max_new_tokens: int = 1024
    ngram_size: int = 12
    healthy_window: int = 128
    max_tokens_per_trace: int = 64
    batch_size: int = 8
    enable_thinking: bool = True
    decoding: DecodingConfig | None = None


@dataclass(frozen=True)
class AlphaSweepEntry:
    """Practice-set evaluation result for one candidate ablation strength alpha."""

    alpha: float
    practice_accuracy: float
    practice_truncation_rate: float
    practice_loop_rate: float
    practice_avg_tokens: float


@dataclass(frozen=True)
class WSPDiagnostics:
    """Diagnostic statistics from Token-Level Loop-Onset Contrast & alpha sweep."""

    num_practice: int
    num_traces_with_loops: int
    num_loop_tokens: int
    num_healthy_tokens: int
    contrast_mode: str
    selected_alpha: float
    alpha_sweep: list[AlphaSweepEntry]
    layer_top_singular_value: dict[int, float]
    layer_mean_col_alignment: dict[int, float]
    layer_selected_cols: dict[int, list[int]]


def _find_down_proj_param_name(model: nn.Module, layer_idx: int) -> str:
    suffix = f"layers.{layer_idx}.mlp.down_proj.weight"
    for name, _ in model.named_parameters():
        if name.endswith(suffix):
            return name
    raise KeyError(f"Could not find down_proj parameter ending with '{suffix}'.")


def build_wsp_patch_from_directions(
    model: nn.Module,
    directions: Mapping[int, torch.Tensor],
    *,
    base_model_id: str,
    top_k_cols: int,
    alpha: float,
    extra_metadata: Mapping[str, object] | None = None,
) -> tuple[WeightPatch, dict[int, float], dict[int, list[int]]]:
    """Build a WeightPatch from precomputed per-layer repetition directions."""
    named_params = dict(model.named_parameters())
    raw_deltas: dict[str, torch.Tensor] = {}
    mean_aligns: dict[int, float] = {}
    selected_cols: dict[int, list[int]] = {}

    for layer, u in sorted(directions.items()):
        param_name = _find_down_proj_param_name(model, layer)
        delta, cols, align = compute_wsp_down_proj_delta(
            named_params[param_name], u, top_k_cols=top_k_cols, alpha=alpha
        )
        raw_deltas[param_name] = delta
        mean_aligns[layer] = align
        selected_cols[layer] = cols

    meta: dict[str, object] = {
        "method": "zero_gradient_wsp_token_loop_contrast",
        "layers": sorted(directions),
        "top_k_cols": top_k_cols,
        "alpha": alpha,
        "mean_col_alignment": {str(k): v for k, v in mean_aligns.items()},
    }
    if extra_metadata:
        meta.update(extra_metadata)

    patch = build_patch(model, raw_deltas, base_model_id=base_model_id, edit_metadata=meta)
    return patch, mean_aligns, selected_cols


def build_wsp_patch(
    model: nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    practice_problems: Sequence[EvalProblem],
    *,
    base_model_id: str,
    config: WSPConfig | None = None,
    alpha_grid: Sequence[float] | None = None,
    device: str = "cuda",
) -> tuple[WeightPatch, WSPDiagnostics]:
    """Extract token-level loop-onset directions on disjoint practice prompts and build patch."""
    cfg = config or WSPConfig()
    dec = cfg.decoding or DecodingConfig(
        enable_thinking=cfg.enable_thinking,
        max_new_tokens=cfg.max_new_tokens,
        do_sample=False,
        seed=0,
    )
    target_device = torch.device(
        device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
    )

    sequences, prompt_lens, gen_id_lists, *_ = rollout_practice(
        model, tokenizer, practice_problems, dec, cfg.batch_size, target_device
    )

    layer_loop_vecs: dict[int, list[torch.Tensor]] = {layer: [] for layer in cfg.layers}
    layer_healthy_vecs: dict[int, list[torch.Tensor]] = {layer: [] for layer in cfg.layers}
    traces_with_loops = 0

    with ActivationCollector(
        model, layer_indices=cfg.layers, capture_residual=True, capture_down_proj=False
    ) as collector, torch.no_grad():
        for seq, p_len, gen_ids in zip(sequences, prompt_lens, gen_id_lists, strict=True):
            healthy_pos, loop_pos = detect_token_loop_spans(
                gen_ids, ngram_size=cfg.ngram_size, healthy_window=cfg.healthy_window
            )
            if loop_pos:
                traces_with_loops += 1
            healthy_sub = subsample_indices(healthy_pos, cfg.max_tokens_per_trace)
            loop_sub = subsample_indices(loop_pos, cfg.max_tokens_per_trace)
            if not healthy_sub and not loop_sub:
                continue

            collector.clear()
            _ = model(input_ids=seq.unsqueeze(0).to(target_device), use_cache=False)
            for layer in cfg.layers:
                hidden = collector.residual[layer][0][0]
                idx_h = [p_len + p for p in healthy_sub if p_len + p < hidden.shape[0]]
                idx_l = [p_len + p for p in loop_sub if p_len + p < hidden.shape[0]]
                if idx_h:
                    layer_healthy_vecs[layer].append(hidden[idx_h])
                if idx_l:
                    layer_loop_vecs[layer].append(hidden[idx_l])

    directions: dict[int, torch.Tensor] = {}
    top_svs: dict[int, float] = {}
    first_layer = cfg.layers[0]
    n_loop_toks = sum(t.shape[0] for t in layer_loop_vecs[first_layer])
    n_healthy_toks = sum(t.shape[0] for t in layer_healthy_vecs[first_layer])

    for layer in cfg.layers:
        if not layer_loop_vecs[layer] or not layer_healthy_vecs[layer]:
            raise RuntimeError(
                f"Token-level loop contrast requires both looping ({len(layer_loop_vecs[layer])}) "
                f"and healthy ({len(layer_healthy_vecs[layer])}) spans on practice set."
            )
        u, sv = compute_repetition_direction(
            torch.cat(layer_loop_vecs[layer], dim=0),
            torch.cat(layer_healthy_vecs[layer], dim=0),
        )
        directions[layer] = u
        top_svs[layer] = sv

    sweep_entries: list[AlphaSweepEntry] = []
    chosen_alpha = cfg.alpha
    if alpha_grid:
        best_key: tuple[float, float, float] | None = None
        for cand_alpha in alpha_grid:
            cand_patch, _, _ = build_wsp_patch_from_directions(
                model, directions, base_model_id=base_model_id,
                top_k_cols=cfg.top_k_cols, alpha=cand_alpha,
            )
            apply_patch(model, cand_patch, verify_base=True, verify_patched=True)
            _, _, _, acc, trunc, loop_r, avg_t = rollout_practice(
                model, tokenizer, practice_problems, dec, cfg.batch_size, target_device
            )
            revert_patch(model, cand_patch, verify_reverted=True)
            sweep_entries.append(
                AlphaSweepEntry(float(cand_alpha), acc, trunc, loop_r, avg_t)
            )
            key = (trunc + 0.5 * loop_r, -acc, avg_t)
            if best_key is None or key < best_key:
                best_key, chosen_alpha = key, float(cand_alpha)

    patch, mean_aligns, selected_cols = build_wsp_patch_from_directions(
        model,
        directions,
        base_model_id=base_model_id,
        top_k_cols=cfg.top_k_cols,
        alpha=chosen_alpha,
        extra_metadata={
            "contrast_mode": "token_level_loop_onset",
            "practice_count": len(sequences),
            "traces_with_loops": traces_with_loops,
            "num_loop_tokens": n_loop_toks,
            "num_healthy_tokens": n_healthy_toks,
            "top_singular_values": {str(k): v for k, v in top_svs.items()},
        },
    )
    return patch, WSPDiagnostics(
        num_practice=len(sequences),
        num_traces_with_loops=traces_with_loops,
        num_loop_tokens=n_loop_toks,
        num_healthy_tokens=n_healthy_toks,
        contrast_mode="token_level_loop_onset",
        selected_alpha=chosen_alpha,
        alpha_sweep=sweep_entries,
        layer_top_singular_value=top_svs,
        layer_mean_col_alignment=mean_aligns,
        layer_selected_cols=selected_cols,
    )
