"""Reversible weight-patch engine and activation hooks for RG-OSC."""

from rg_osc.weights.editor import (
    apply_patch,
    build_patch,
    compute_model_checksum,
    compute_tensor_checksum,
    is_admissible_param,
    revert_patch,
)
from rg_osc.weights.hooks import ActivationCollector, find_transformer_layers
from rg_osc.weights.patch_format import (
    PatchManifest,
    SparseDelta,
    TensorDeltaRecord,
    WeightPatch,
    load_patch,
    save_patch,
)

__all__ = [
    "ActivationCollector",
    "PatchManifest",
    "SparseDelta",
    "TensorDeltaRecord",
    "WeightPatch",
    "apply_patch",
    "build_patch",
    "compute_model_checksum",
    "compute_tensor_checksum",
    "find_transformer_layers",
    "is_admissible_param",
    "load_patch",
    "revert_patch",
    "save_patch",
]
