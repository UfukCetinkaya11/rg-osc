"""Sequential Orthogonal Patch Composition ('git for neural weights')."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import nn
from transformers import PreTrainedTokenizerBase

from rg_osc.eval.wall_benchmarks import WallItem, render_wall_chat_prompt
from rg_osc.rg_osc.localize import SubspacePlan
from rg_osc.rg_osc.preservation import PreservationSample, find_assistant_prefix_start
from rg_osc.weights.editor import apply_patch, compute_model_checksum
from rg_osc.weights.patch_format import WeightPatch

STACK_DOMAIN_WEIGHTS: dict[str, float] = {
    "wikitext": 0.25,
    "chat_gsm8k": 0.25,
    "chat_instruct": 0.25,
    "prior_tasks": 0.25,
}


def build_prior_task_samples(
    tokenizer: PreTrainedTokenizerBase,
    support_items: Sequence[WallItem],
    *,
    max_seq_len: int = 256,
    enable_thinking: bool = False,
) -> list[PreservationSample]:
    """Convert installed task support items into assistant-masked PreservationSamples."""
    eos_id = tokenizer.eos_token_id
    eos_list = [int(eos_id)] if isinstance(eos_id, int) else []
    samples: list[PreservationSample] = []

    for item in support_items:
        rendered = render_wall_chat_prompt(
            tokenizer, item, "Std", few_shot_examples=None, enable_thinking=enable_thinking
        )
        prompt_ids = tokenizer.encode(rendered, add_special_tokens=False)
        cov_start = find_assistant_prefix_start(tokenizer, rendered, prompt_ids)
        resp_ids = tokenizer.encode(item.target_response, add_special_tokens=False) + eos_list
        full_ids = (prompt_ids + resp_ids)[:max_seq_len]
        if len(full_ids) < 4:
            continue
        kl_start = min(max(len(prompt_ids) - 1, 0), max(len(full_ids) - 2, 0))
        cov_start = min(cov_start, max(len(full_ids) - 1, 0))
        samples.append(
            PreservationSample(
                domain="prior_tasks",
                input_ids=full_ids,
                cov_mask_start=cov_start,
                kl_mask_start=kl_start,
                task_tag=item.task,
            )
        )
    return samples


def compute_patch_overlap_pct(patch_a: WeightPatch, patch_b: WeightPatch) -> float:
    """Compute % of modified coordinates shared between patch_a and patch_b (O(tensor) RAM)."""
    na = sum(int(d.indices.numel()) for d in patch_a.deltas.values())
    nb = sum(int(d.indices.numel()) for d in patch_b.deltas.values())
    denom = min(na, nb)
    if denom == 0:
        return 0.0
    shared = 0
    for k in set(patch_a.deltas) & set(patch_b.deltas):
        da, db = patch_a.deltas[k], patch_b.deltas[k]
        numel = 1
        for dim in da.shape:
            numel *= dim
        mask = np.zeros(numel, dtype=np.bool_)
        mask[da.indices.numpy()] = True
        shared += int(mask[db.indices.numpy()].sum())
    return 100.0 * float(shared) / float(denom)


def compute_stack_modified_pct(
    patches: Sequence[WeightPatch],
    total_model_params: int,
) -> float:
    """Compute exact union of modified parameters across a stack using O(tensor) bool masks."""
    shapes: dict[str, tuple[int, ...]] = {}
    for p in patches:
        for name, delta in p.deltas.items():
            shapes[name] = delta.shape
    total_mod = 0
    for name, shape in shapes.items():
        numel = 1
        for dim in shape:
            numel *= dim
        mask = np.zeros(numel, dtype=np.bool_)
        for p in patches:
            if name in p.deltas:
                mask[p.deltas[name].indices.numpy()] = True
        total_mod += int(mask.sum())
    return (100.0 * float(total_mod) / float(total_model_params)) if total_model_params > 0 else 0.0


def revert_single_patch(
    model: nn.Module,
    patch: WeightPatch,
    *,
    active_other_patches: Sequence[WeightPatch] = (),
) -> str:
    """Surgically uninstall a single patch from a stacked model in-place.

    For disjoint patches (0% coordinate overlap), Base + P1 + P2 + P3 - P2 is
    bit-exact identical to Base + P1 + P3, and removing all patches restores
    the bit-exact base_hash.
    """
    other_by_name: dict[str, list[np.ndarray[Any, Any]]] = {}
    for op in active_other_patches:
        for name, delta in op.deltas.items():
            other_by_name.setdefault(name, []).append(delta.indices.numpy())

    named_params = dict(model.named_parameters())
    with torch.no_grad():
        for name, delta in patch.deltas.items():
            if name not in named_params:
                raise KeyError(f"Patch target parameter '{name}' missing from model.")
            param = named_params[name]
            flat_f32 = param.detach().float().reshape(-1)
            idx = delta.indices.to(device=param.device)
            vals = delta.values.to(device=param.device, dtype=torch.float32)
            flat_f32.index_add_(0, idx, -vals)
            restored = flat_f32.reshape(param.shape).to(dtype=param.dtype)

            if (
                delta.revert_fix_indices is not None
                and delta.revert_fix_xor is not None
                and param.dtype in (torch.bfloat16, torch.float16)
            ):
                f_idx_np = delta.revert_fix_indices.numpy()
                f_xor_np = delta.revert_fix_xor.numpy()
                if name in other_by_name:
                    numel = int(param.numel())
                    bmask = np.zeros(numel, dtype=np.bool_)
                    for arr in other_by_name[name]:
                        bmask[arr] = True
                    keep_mask = ~bmask[f_idx_np]
                    f_idx_np = f_idx_np[keep_mask]
                    f_xor_np = f_xor_np[keep_mask]
                if f_idx_np.size > 0:
                    bits = restored.contiguous().view(torch.int16).reshape(-1)
                    k_idx = torch.from_numpy(f_idx_np).to(dtype=torch.long, device=param.device)
                    k_xor = torch.from_numpy(f_xor_np).to(dtype=torch.int16, device=param.device)
                    bits[k_idx] = torch.bitwise_xor(bits[k_idx], k_xor)
                    restored = bits.reshape(param.shape).view(param.dtype)
            param.copy_(restored)

    return compute_model_checksum(model)


@dataclass(frozen=True)
class InstalledPatch:
    """One installed patch entry in a PatchStack."""

    task: str
    patch: WeightPatch
    plan: SubspacePlan | None
    support_items: list[WallItem]


class PatchStack:
    """Mutable stack of sequentially installed reversible weight patches."""

    def __init__(self, base_checksum: str, total_model_params: int) -> None:
        self.base_checksum = base_checksum
        self.total_model_params = total_model_params
        self.entries: list[InstalledPatch] = []

    @property
    def patches(self) -> list[WeightPatch]:
        return [e.patch for e in self.entries]

    @property
    def modified_param_pct(self) -> float:
        return compute_stack_modified_pct(self.patches, self.total_model_params)

    def occupied_neurons_by_layer(self) -> dict[int, list[int]]:
        """Return all MLP neuron indices already claimed by installed patches."""
        occ: dict[int, set[int]] = {}
        for entry in self.entries:
            if entry.plan is None:
                continue
            for layer, neurons in entry.plan.neurons_by_layer.items():
                occ.setdefault(layer, set()).update(neurons)
        return {layer: sorted(ns) for layer, ns in occ.items()}

    def cumulative_preservation_samples(
        self,
        base_samples: Sequence[PreservationSample],
        tokenizer: PreTrainedTokenizerBase,
        *,
        max_seq_len: int = 256,
        enable_thinking: bool = False,
    ) -> list[PreservationSample]:
        """Augment base preservation samples with all previously installed task supports."""
        combined = list(base_samples)
        for entry in self.entries:
            combined.extend(
                build_prior_task_samples(
                    tokenizer,
                    entry.support_items,
                    max_seq_len=max_seq_len,
                    enable_thinking=enable_thinking,
                )
            )
        return combined

    def install(
        self,
        model: nn.Module,
        *,
        task: str,
        patch: WeightPatch,
        plan: SubspacePlan | None,
        support_items: Sequence[WallItem],
    ) -> str:
        """Apply patch on top of current model state and push onto stack."""
        new_hash = apply_patch(model, patch, verify_base=True, verify_patched=True)
        self.entries.append(
            InstalledPatch(task=task, patch=patch, plan=plan, support_items=list(support_items))
        )
        return new_hash

    def uninstall(self, model: nn.Module, task: str) -> str:
        """Surgically remove one named task patch from any position in the stack."""
        idx = next((i for i, e in enumerate(self.entries) if e.task == task), -1)
        if idx < 0:
            raise KeyError(f"Task '{task}' is not installed in PatchStack.")
        target = self.entries[idx]
        others = [e.patch for i, e in enumerate(self.entries) if i != idx]
        new_hash = revert_single_patch(model, target.patch, active_other_patches=others)
        self.entries.pop(idx)
        return new_hash

    def revert_all(self, model: nn.Module) -> str:
        """Uninstall all remaining patches in reverse order and return final checksum."""
        cur_hash = compute_model_checksum(model)
        while self.entries:
            cur_hash = self.uninstall(model, self.entries[-1].task)
        return cur_hash
