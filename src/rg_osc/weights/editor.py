"""Exact fp32-computed, bf16-stored reversible weight editor with guardrails."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch import nn

from rg_osc.weights.patch_format import (
    PatchManifest,
    SparseDelta,
    TensorDeltaRecord,
    WeightPatch,
)

_FROZEN_SUBSTRINGS: tuple[str, ...] = (
    "embed_tokens",
    "word_embeddings",
    "token_embedding",
    "wte",
    "wpe",
    "lm_head",
    "embed_out",
    "output_projection",
)

_FROZEN_EXACT_SUFFIXES: tuple[str, ...] = (
    "model.norm.weight",
    "model.norm.bias",
    "transformer.ln_f.weight",
    "transformer.ln_f.bias",
    "norm.weight",
    "norm.bias",
    "ln_f.weight",
    "ln_f.bias",
)

_BLOCK_MARKERS: tuple[str, ...] = (
    ".layers.",
    ".blocks.",
    ".h.",
    "layers.",
    "blocks.",
)


def compute_tensor_checksum(tensor: torch.Tensor) -> str:
    """Compute a deterministic SHA-256 checksum over tensor metadata and raw bytes."""
    cpu_t = tensor.detach().cpu().contiguous()
    raw_bytes = cpu_t.view(torch.uint8).numpy().tobytes()
    hasher = hashlib.sha256()
    hasher.update(str(tuple(cpu_t.shape)).encode("utf-8"))
    hasher.update(str(cpu_t.dtype).encode("utf-8"))
    hasher.update(raw_bytes)
    return hasher.hexdigest()


def _aggregate_checksum(param_checksums: Mapping[str, str]) -> str:
    hasher = hashlib.sha256()
    for name in sorted(param_checksums):
        hasher.update(name.encode("utf-8"))
        hasher.update(b":")
        hasher.update(param_checksums[name].encode("utf-8"))
        hasher.update(b"\n")
    return hasher.hexdigest()


def compute_model_checksum(model: nn.Module) -> str:
    """Compute a deterministic SHA-256 checksum across all named model parameters."""
    checksums = {name: compute_tensor_checksum(param) for name, param in model.named_parameters()}
    return _aggregate_checksum(checksums)


def is_admissible_param(
    name: str,
    allow_substrings: Sequence[str] | None = None,
) -> bool:
    """Return True iff parameter is inside an admissible transformer block."""
    lower = name.lower()
    if any(token in lower for token in _FROZEN_SUBSTRINGS):
        return False
    # Allow layernorms inside transformer blocks while blocking top-level final norm.
    if any(
        lower == suf or lower.endswith(f".{suf}") for suf in _FROZEN_EXACT_SUFFIXES
    ) and not any(marker in lower for marker in _BLOCK_MARKERS):
        return False
    if allow_substrings is not None:
        return any(pattern in name for pattern in allow_substrings)
    return any(marker in lower for marker in _BLOCK_MARKERS)


def build_patch(
    model: nn.Module,
    raw_deltas: Mapping[str, torch.Tensor],
    *,
    base_model_id: str,
    edit_metadata: dict[str, Any] | None = None,
    allow_substrings: Sequence[str] | None = None,
) -> WeightPatch:
    """Build an exact sparse WeightPatch without mutating the model.

    Computes theta_new = dtype(theta.float() + delta.float()) and records the
    exact float32 effective delta (theta_new.float() - theta.float()) at nonzero
    coordinates so applying and reverting are bit-exact in bf16/fp16/fp32.
    """
    named_params = dict(model.named_parameters())
    for name in raw_deltas:
        if name not in named_params:
            raise KeyError(f"Parameter '{name}' not found in model.")
        if not is_admissible_param(name, allow_substrings=allow_substrings):
            raise PermissionError(
                f"Parameter '{name}' is frozen/inadmissible for weight patching."
            )

    base_checksums: dict[str, str] = {
        name: compute_tensor_checksum(param) for name, param in named_params.items()
    }
    patched_checksums = dict(base_checksums)
    total_params = sum(param.numel() for param in named_params.values())

    records: list[TensorDeltaRecord] = []
    sparse_deltas: dict[str, SparseDelta] = {}

    for name in sorted(raw_deltas):
        param = named_params[name]
        raw_delta = raw_deltas[name]
        if tuple(raw_delta.shape) != tuple(param.shape):
            raise ValueError(
                f"Delta shape {tuple(raw_delta.shape)} does not match "
                f"param '{name}' shape {tuple(param.shape)}."
            )

        theta_f32 = param.detach().float()
        delta_f32 = raw_delta.detach().to(device=param.device, dtype=torch.float32)
        theta_new = (theta_f32 + delta_f32).to(dtype=param.dtype)

        eff_delta = (theta_new.float() - theta_f32).reshape(-1)
        nonzero_idx = torch.nonzero(eff_delta != 0.0, as_tuple=False).reshape(-1)
        if nonzero_idx.numel() == 0:
            continue

        values = eff_delta[nonzero_idx].detach().cpu().to(dtype=torch.float32)
        indices = nonzero_idx.detach().cpu().to(dtype=torch.int64)
        after_hash = compute_tensor_checksum(theta_new)
        patched_checksums[name] = after_hash

        # Detect rare -0.0 or large exponent-gap coordinates where fp32 subtraction loses 1+ bit
        fix_idx: torch.Tensor | None = None
        fix_xor: torch.Tensor | None = None
        if param.dtype in (torch.bfloat16, torch.float16):
            rev_flat = theta_new.detach().float().reshape(-1)
            rev_flat[nonzero_idx] -= eff_delta[nonzero_idx]
            rev_cast = rev_flat.reshape(param.shape).to(dtype=param.dtype)
            orig_bits = param.detach().contiguous().view(torch.int16).reshape(-1)
            rev_bits = rev_cast.contiguous().view(torch.int16).reshape(-1)
            mismatch = torch.nonzero(orig_bits != rev_bits, as_tuple=False).reshape(-1)
            if mismatch.numel() > 0:
                fix_idx = mismatch.detach().cpu().to(dtype=torch.int64)
                xor_vals = torch.bitwise_xor(orig_bits[mismatch], rev_bits[mismatch])
                fix_xor = xor_vals.detach().cpu().to(dtype=torch.int32)

        sparse_deltas[name] = SparseDelta(
            name=name,
            shape=tuple(param.shape),
            indices=indices,
            values=values,
            revert_fix_indices=fix_idx,
            revert_fix_xor=fix_xor,
        )
        records.append(
            TensorDeltaRecord(
                name=name,
                shape=list(param.shape),
                dtype=str(param.dtype),
                num_modified=int(indices.numel()),
                total_elements=int(param.numel()),
                checksum_before=base_checksums[name],
                checksum_after=after_hash,
            )
        )

    manifest = PatchManifest.create(
        base_model_id=base_model_id,
        base_checksum_sha256=_aggregate_checksum(base_checksums),
        patched_checksum_sha256=_aggregate_checksum(patched_checksums),
        modified_tensors=records,
        total_model_params=total_params,
        edit_metadata=dict(edit_metadata or {}),
    )
    return WeightPatch(manifest=manifest, deltas=sparse_deltas)


def _apply_signed_deltas(model: nn.Module, patch: WeightPatch, sign: float) -> None:
    named_params = dict(model.named_parameters())
    with torch.no_grad():
        for name, delta in patch.deltas.items():
            if name not in named_params:
                raise KeyError(f"Patch target parameter '{name}' missing from model.")
            param = named_params[name]
            if tuple(param.shape) != delta.shape:
                raise ValueError(
                    f"Shape mismatch for '{name}': model {tuple(param.shape)} vs {delta.shape}."
                )
            flat_f32 = param.detach().float().reshape(-1)
            idx = delta.indices.to(device=param.device)
            vals = delta.values.to(device=param.device, dtype=torch.float32)
            flat_f32.index_add_(0, idx, vals * sign)
            restored = flat_f32.reshape(param.shape).to(dtype=param.dtype)
            if (
                sign < 0.0
                and delta.revert_fix_indices is not None
                and delta.revert_fix_xor is not None
                and param.dtype in (torch.bfloat16, torch.float16)
            ):
                bits = restored.contiguous().view(torch.int16).reshape(-1)
                f_idx = delta.revert_fix_indices.to(device=param.device)
                f_xor = delta.revert_fix_xor.to(device=param.device, dtype=torch.int16)
                bits[f_idx] = torch.bitwise_xor(bits[f_idx], f_xor)
                restored = bits.reshape(param.shape).view(param.dtype)
            param.copy_(restored)


def apply_patch(
    model: nn.Module,
    patch: WeightPatch,
    *,
    verify_base: bool = True,
    verify_patched: bool = True,
) -> str:
    """Apply a WeightPatch in-place using fp32 arithmetic and target dtype storage."""
    if verify_base:
        current = compute_model_checksum(model)
        if current != patch.manifest.base_checksum_sha256:
            raise RuntimeError(
                "Base model checksum mismatch before applying patch: "
                f"expected {patch.manifest.base_checksum_sha256}, got {current}."
            )

    _apply_signed_deltas(model, patch, sign=1.0)
    patched_hash = compute_model_checksum(model)
    if verify_patched and patched_hash != patch.manifest.patched_checksum_sha256:
        raise RuntimeError(
            "Patched model checksum mismatch after applying patch: "
            f"expected {patch.manifest.patched_checksum_sha256}, got {patched_hash}."
        )
    return patched_hash


def revert_patch(
    model: nn.Module,
    patch: WeightPatch,
    *,
    verify_reverted: bool = True,
) -> str:
    """Revert a WeightPatch in-place and assert bit-exact restoration of base weights."""
    _apply_signed_deltas(model, patch, sign=-1.0)
    reverted_hash = compute_model_checksum(model)
    if verify_reverted and reverted_hash != patch.manifest.base_checksum_sha256:
        raise RuntimeError(
            "Reverted model checksum does not match base checksum: "
            f"expected {patch.manifest.base_checksum_sha256}, got {reverted_hash}."
        )
    return reverted_hash
