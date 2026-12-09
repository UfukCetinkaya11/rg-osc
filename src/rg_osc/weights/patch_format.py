"""Auditable sparse binary weight-patch format (safetensors + manifest.json)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file

PATCH_FORMAT_VERSION = "1.0"
PATCH_WEIGHTS_FILENAME = "patch.safetensors"
PATCH_MANIFEST_FILENAME = "manifest.json"


@dataclass(frozen=True)
class SparseDelta:
    """Sparse flat-indexed float32 delta for a single parameter tensor."""

    name: str
    shape: tuple[int, ...]
    indices: torch.Tensor  # 1D int64 CPU tensor
    values: torch.Tensor  # 1D float32 CPU tensor
    revert_fix_indices: torch.Tensor | None = None  # optional 1D int64 for -0.0/exp-gap bits
    revert_fix_xor: torch.Tensor | None = None  # optional 1D int32 XOR mask for exact rollback

    def __post_init__(self) -> None:
        if self.indices.ndim != 1 or self.indices.dtype != torch.int64:
            raise ValueError(f"SparseDelta '{self.name}' indices must be 1D int64.")
        if self.values.ndim != 1 or self.values.dtype != torch.float32:
            raise ValueError(f"SparseDelta '{self.name}' values must be 1D float32.")
        if self.indices.numel() != self.values.numel():
            raise ValueError(f"SparseDelta '{self.name}' indices/values length mismatch.")


@dataclass(frozen=True)
class TensorDeltaRecord:
    """Manifest audit record for one modified parameter tensor."""

    name: str
    shape: list[int]
    dtype: str
    num_modified: int
    total_elements: int
    checksum_before: str
    checksum_after: str


@dataclass(frozen=True)
class PatchManifest:
    """Strict metadata manifest accompanying patch.safetensors."""

    format_version: str
    base_model_id: str
    base_checksum_sha256: str
    patched_checksum_sha256: str
    modified_tensors: list[TensorDeltaRecord]
    total_model_params: int
    modified_param_count: int
    modified_param_pct: float
    edit_metadata: dict[str, Any]
    created_at_utc: str

    @classmethod
    def create(
        cls,
        *,
        base_model_id: str,
        base_checksum_sha256: str,
        patched_checksum_sha256: str,
        modified_tensors: list[TensorDeltaRecord],
        total_model_params: int,
        edit_metadata: dict[str, Any],
    ) -> PatchManifest:
        modified_count = sum(rec.num_modified for rec in modified_tensors)
        pct = (100.0 * modified_count / total_model_params) if total_model_params > 0 else 0.0
        return cls(
            format_version=PATCH_FORMAT_VERSION,
            base_model_id=base_model_id,
            base_checksum_sha256=base_checksum_sha256,
            patched_checksum_sha256=patched_checksum_sha256,
            modified_tensors=modified_tensors,
            total_model_params=total_model_params,
            modified_param_count=modified_count,
            modified_param_pct=pct,
            edit_metadata=edit_metadata,
            created_at_utc=datetime.now(UTC).isoformat(),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PatchManifest:
        records = [TensorDeltaRecord(**item) for item in data["modified_tensors"]]
        return cls(
            format_version=str(data["format_version"]),
            base_model_id=str(data["base_model_id"]),
            base_checksum_sha256=str(data["base_checksum_sha256"]),
            patched_checksum_sha256=str(data["patched_checksum_sha256"]),
            modified_tensors=records,
            total_model_params=int(data["total_model_params"]),
            modified_param_count=int(data["modified_param_count"]),
            modified_param_pct=float(data["modified_param_pct"]),
            edit_metadata=dict(data.get("edit_metadata", {})),
            created_at_utc=str(data["created_at_utc"]),
        )


@dataclass(frozen=True)
class WeightPatch:
    """In-memory representation of a reversible sparse weight patch."""

    manifest: PatchManifest
    deltas: dict[str, SparseDelta]


def save_patch(patch: WeightPatch, directory: Path) -> tuple[Path, Path]:
    """Persist patch.safetensors (sparse deltas only) and manifest.json to directory."""
    directory.mkdir(parents=True, exist_ok=True)
    weights_path = directory / PATCH_WEIGHTS_FILENAME
    manifest_path = directory / PATCH_MANIFEST_FILENAME

    tensors: dict[str, torch.Tensor] = {}
    for name, delta in sorted(patch.deltas.items()):
        tensors[f"{name}::indices"] = delta.indices.detach().cpu().contiguous()
        tensors[f"{name}::values"] = delta.values.detach().cpu().contiguous()
        if delta.revert_fix_indices is not None and delta.revert_fix_xor is not None:
            tensors[f"{name}::fix_indices"] = delta.revert_fix_indices.detach().cpu().contiguous()
            tensors[f"{name}::fix_xor"] = delta.revert_fix_xor.detach().cpu().contiguous()

    save_file(tensors, str(weights_path))
    manifest_path.write_text(
        json.dumps(patch.manifest.to_dict(), indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
    )
    return weights_path, manifest_path


def load_patch(directory: Path) -> WeightPatch:
    """Load and validate a WeightPatch from directory."""
    weights_path = directory / PATCH_WEIGHTS_FILENAME
    manifest_path = directory / PATCH_MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing patch manifest: {manifest_path}")
    if not weights_path.is_file():
        raise FileNotFoundError(f"Missing patch safetensors: {weights_path}")

    manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest = PatchManifest.from_dict(manifest_data)
    raw_tensors = load_file(str(weights_path), device="cpu")

    deltas: dict[str, SparseDelta] = {}
    for rec in manifest.modified_tensors:
        idx_key = f"{rec.name}::indices"
        val_key = f"{rec.name}::values"
        if idx_key not in raw_tensors or val_key not in raw_tensors:
            raise KeyError(f"Patch file missing sparse delta keys for '{rec.name}'.")
        fix_idx = raw_tensors.get(f"{rec.name}::fix_indices")
        fix_xor = raw_tensors.get(f"{rec.name}::fix_xor")
        deltas[rec.name] = SparseDelta(
            name=rec.name,
            shape=tuple(rec.shape),
            indices=raw_tensors[idx_key],
            values=raw_tensors[val_key],
            revert_fix_indices=fix_idx,
            revert_fix_xor=fix_xor,
        )

    return WeightPatch(manifest=manifest, deltas=deltas)
