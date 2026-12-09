"""Reasoning-Guided Orthogonal Subspace Compilation (RG-OSC v1.2)."""

from rg_osc.rg_osc.certifier import (
    CertificationThresholds,
    PatchCertificate,
    certify_patch,
    save_certificate,
)
from rg_osc.rg_osc.compiler import (
    CompileConfig,
    CompileResult,
    compile_rg_osc_patch,
    compute_effective_delta,
)
from rg_osc.rg_osc.composer import (
    STACK_DOMAIN_WEIGHTS,
    InstalledPatch,
    PatchStack,
    build_prior_task_samples,
    compute_patch_overlap_pct,
    compute_stack_modified_pct,
    revert_single_patch,
)
from rg_osc.rg_osc.localize import (
    LocalizationConfig,
    SubspacePlan,
    localize_contrastive_subspace,
    select_contrastive_subspace,
)
from rg_osc.rg_osc.lora_baseline import LoRAConfig, LoRAResult, train_lora_baseline_patch
from rg_osc.rg_osc.nullspace import (
    DEFAULT_DOMAIN_WEIGHTS,
    LayerProjectors,
    build_preservation_corpus,
    collect_balanced_nullspace_projectors,
    collect_nullspace_projectors,
    compute_balanced_covariance,
    compute_ridge_projector,
)
from rg_osc.rg_osc.preservation import (
    PreservationSample,
    build_chat_preservation_corpus,
    build_chat_sample,
    find_assistant_prefix_start,
)
from rg_osc.rg_osc.train_utils import (
    KLTarget,
    cache_balanced_kl_targets,
    compute_masked_kl_loss,
    sample_balanced_kl_batch,
)

__all__ = [
    "DEFAULT_DOMAIN_WEIGHTS",
    "STACK_DOMAIN_WEIGHTS",
    "CertificationThresholds",
    "CompileConfig",
    "CompileResult",
    "InstalledPatch",
    "KLTarget",
    "LayerProjectors",
    "LocalizationConfig",
    "LoRAConfig",
    "LoRAResult",
    "PatchCertificate",
    "PatchStack",
    "PreservationSample",
    "SubspacePlan",
    "build_chat_preservation_corpus",
    "build_chat_sample",
    "build_preservation_corpus",
    "build_prior_task_samples",
    "cache_balanced_kl_targets",
    "certify_patch",
    "collect_balanced_nullspace_projectors",
    "collect_nullspace_projectors",
    "compile_rg_osc_patch",
    "compute_balanced_covariance",
    "compute_effective_delta",
    "compute_masked_kl_loss",
    "compute_patch_overlap_pct",
    "compute_ridge_projector",
    "compute_stack_modified_pct",
    "find_assistant_prefix_start",
    "localize_contrastive_subspace",
    "revert_single_patch",
    "sample_balanced_kl_batch",
    "save_certificate",
    "select_contrastive_subspace",
    "train_lora_baseline_patch",
]
