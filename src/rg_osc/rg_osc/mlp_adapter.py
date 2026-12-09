"""Architecture-agnostic MLP projection adapter (split up_proj vs fused gate_up_proj)."""

from __future__ import annotations

from dataclasses import dataclass

from torch import nn


@dataclass(frozen=True)
class MLPUpSpec:
    """Resolved up-projection Linear module and row offset for split or fused MLPs."""

    module: nn.Linear
    down_module: nn.Linear
    attr_name: str  # "up_proj" or "gate_up_proj"
    row_offset: int  # 0 for split up_proj; d_mlp for fused gate_up_proj (second half = up)
    d_model: int
    d_mlp: int


def get_mlp_up_spec(mlp: object) -> MLPUpSpec:
    """Resolve up_proj (Qwen/Llama/SmolLM) or fused gate_up_proj (Phi-3/Phi-4)."""
    down_proj = getattr(mlp, "down_proj", None)
    if not isinstance(down_proj, nn.Linear):
        raise AttributeError("MLP does not expose Linear down_proj.")
    d_mlp = int(down_proj.in_features)
    d_model = int(down_proj.out_features)

    up_proj = getattr(mlp, "up_proj", None)
    if isinstance(up_proj, nn.Linear):
        return MLPUpSpec(
            module=up_proj,
            down_module=down_proj,
            attr_name="up_proj",
            row_offset=0,
            d_model=d_model,
            d_mlp=d_mlp,
        )

    gate_up = getattr(mlp, "gate_up_proj", None)
    if isinstance(gate_up, nn.Linear) and int(gate_up.out_features) == 2 * d_mlp:
        return MLPUpSpec(
            module=gate_up,
            down_module=down_proj,
            attr_name="gate_up_proj",
            row_offset=d_mlp,
            d_model=d_model,
            d_mlp=d_mlp,
        )

    raise AttributeError("MLP exposes neither Linear up_proj nor fused Linear gate_up_proj.")
