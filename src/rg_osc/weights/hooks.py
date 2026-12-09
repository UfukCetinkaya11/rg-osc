"""Non-mutating PyTorch forward-hook collector for residual & MLP activations."""

from __future__ import annotations

from collections.abc import Sequence
from types import TracebackType
from typing import Any

import torch
from torch import nn
from torch.utils.hooks import RemovableHandle


def find_transformer_layers(model: nn.Module) -> nn.ModuleList:
    """Locate the transformer block ModuleList across common HF/PyTorch layouts."""
    candidate_paths: tuple[tuple[str, ...], ...] = (
        ("model", "layers"),
        ("model", "language_model", "layers"),
        ("transformer", "h"),
        ("layers",),
        ("blocks",),
    )
    for path in candidate_paths:
        obj: Any = model
        for attr in path:
            obj = getattr(obj, attr, None)
            if obj is None:
                break
        if isinstance(obj, nn.ModuleList):
            return obj
    raise ValueError("Could not locate transformer layer ModuleList on model.")


def _extract_tensor(output: Any) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, tuple) and len(output) > 0 and isinstance(output[0], torch.Tensor):
        return output[0]
    raise TypeError(f"Unsupported hook output type: {type(output)}")


class ActivationCollector:
    """Context manager collecting residual-stream and MLP down_proj activations.

    Activations are detached and moved to CPU in float32 without mutating model
    weights or forward outputs.
    """

    def __init__(
        self,
        model: nn.Module,
        layer_indices: Sequence[int],
        *,
        capture_residual: bool = True,
        capture_down_proj: bool = True,
        last_token_only: bool = False,
    ) -> None:
        self._model = model
        self._layer_indices = list(layer_indices)
        self._capture_residual = capture_residual
        self._capture_down_proj = capture_down_proj
        self._last_token_only = last_token_only
        self._handles: list[RemovableHandle] = []

        self.residual: dict[int, list[torch.Tensor]] = {i: [] for i in self._layer_indices}
        self.down_proj_in: dict[int, list[torch.Tensor]] = {i: [] for i in self._layer_indices}
        self.down_proj_out: dict[int, list[torch.Tensor]] = {i: [] for i in self._layer_indices}

    def clear(self) -> None:
        """Reset all captured activation buffers."""
        for i in self._layer_indices:
            self.residual[i].clear()
            self.down_proj_in[i].clear()
            self.down_proj_out[i].clear()

    def _slice_and_store(self, bucket: list[torch.Tensor], tensor: torch.Tensor) -> None:
        t = tensor.detach()
        if self._last_token_only and t.ndim >= 2:
            t = t[:, -1:, :]
        bucket.append(t.to(device="cpu", dtype=torch.float32))

    def _make_residual_hook(self, layer_idx: int) -> Any:
        def _hook(_module: nn.Module, _inputs: tuple[Any, ...], output: Any) -> None:
            self._slice_and_store(self.residual[layer_idx], _extract_tensor(output))

        return _hook

    def _make_down_proj_hook(self, layer_idx: int) -> Any:
        def _hook(_module: nn.Module, inputs: tuple[Any, ...], output: Any) -> None:
            if inputs and isinstance(inputs[0], torch.Tensor):
                self._slice_and_store(self.down_proj_in[layer_idx], inputs[0])
            self._slice_and_store(self.down_proj_out[layer_idx], _extract_tensor(output))

        return _hook

    def __enter__(self) -> ActivationCollector:
        layers = find_transformer_layers(self._model)
        num_layers = len(layers)
        for idx in self._layer_indices:
            if idx < 0 or idx >= num_layers:
                raise IndexError(f"Layer index {idx} out of range [0, {num_layers}).")
            layer = layers[idx]
            if self._capture_residual:
                self._handles.append(layer.register_forward_hook(self._make_residual_hook(idx)))
            if self._capture_down_proj:
                mlp = getattr(layer, "mlp", None)
                down_proj = getattr(mlp, "down_proj", None) if mlp is not None else None
                if not isinstance(down_proj, nn.Module):
                    raise AttributeError(f"Layer {idx} does not expose mlp.down_proj.")
                self._handles.append(
                    down_proj.register_forward_hook(self._make_down_proj_hook(idx))
                )
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
