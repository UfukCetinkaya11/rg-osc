"""Stage 2: Domain-Balanced, Chat-Aligned Scale-Invariant Null-Space Projector P_perp."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
from datasets import load_dataset
from torch import nn
from torch.utils.hooks import RemovableHandle
from transformers import PreTrainedTokenizerBase

from rg_osc.model_loader import configure_hf_env, resolve_hf_token
from rg_osc.rg_osc.localize import SubspacePlan
from rg_osc.rg_osc.mlp_adapter import get_mlp_up_spec
from rg_osc.rg_osc.preservation import _DISJOINT_INSTRUCTIONS, PreservationSample
from rg_osc.weights.hooks import find_transformer_layers

DEFAULT_DOMAIN_WEIGHTS: dict[str, float] = {
    "wikitext": 0.34,
    "chat_gsm8k": 0.33,
    "chat_instruct": 0.33,
}


@dataclass(frozen=True)
class LayerProjectors:
    """Float32 ridge-damped null-space projectors for one localized MLP layer."""

    layer_idx: int
    p_up: torch.Tensor  # [d_model, d_model] float32
    p_down: torch.Tensor  # [|S_l|, |S_l|] float32
    num_tokens: int


def _projector_from_cov(cov: torch.Tensor, *, ridge_lambda: float) -> torch.Tensor:
    d = cov.shape[0]
    eye = torch.eye(d, dtype=torch.float32, device=cov.device)
    proj: torch.Tensor = torch.linalg.solve(cov + ridge_lambda * eye, ridge_lambda * eye)
    return proj


def compute_balanced_covariance(
    covs_by_domain: Mapping[str, torch.Tensor],
    weights: Mapping[str, float] | None = None,
) -> torch.Tensor:
    """Combine per-domain covariances with explicit domain weights (renormalized over present)."""
    if not covs_by_domain:
        raise ValueError("covs_by_domain must be non-empty.")
    w_map = weights if weights is not None else DEFAULT_DOMAIN_WEIGHTS
    present = [(dom, cov, float(w_map.get(dom, 0.0))) for dom, cov in covs_by_domain.items()]
    total_w = sum(w for _, _, w in present)
    if total_w <= 0.0:
        raise ValueError("Sum of weights for present domains must be positive.")

    mixed: torch.Tensor | None = None
    for _, cov, w in present:
        scaled = (w / total_w) * cov.float()
        mixed = scaled if mixed is None else (mixed + scaled)
    assert mixed is not None
    return mixed


def compute_ridge_projector(
    activations: torch.Tensor,
    *,
    ridge_lambda: float | None = 0.1,
    tau: float | None = None,
) -> torch.Tensor:
    """Compute P_perp = lambda * inv(C + lambda * I) in float32.

    If `tau` is provided, uses scale-invariant damping:
        lambda = tau * (trace(C) / d).
    Otherwise uses explicit `ridge_lambda`.
    """
    if activations.ndim != 2 or activations.shape[0] == 0:
        raise ValueError("activations must be a non-empty 2D tensor [N, d].")

    x = activations.detach().float()
    n, d = x.shape
    cov = torch.matmul(x.T, x) / float(n)

    if tau is not None:
        if tau <= 0.0:
            raise ValueError(f"tau must be positive, got {tau}.")
        mean_eig = float(cov.diagonal().sum().item()) / float(d)
        lam = max(tau * mean_eig, 1e-8)
    else:
        if ridge_lambda is None or ridge_lambda <= 0.0:
            raise ValueError(f"ridge_lambda must be positive, got {ridge_lambda}.")
        lam = float(ridge_lambda)

    return _projector_from_cov(cov, ridge_lambda=lam)


def build_preservation_corpus(
    max_wiki_docs: int = 16,
    num_gsm8k_train: int = 24,
) -> list[str]:
    """Legacy raw-text preservation corpus builder (kept for Phase 2.1 compatibility)."""
    configure_hf_env()
    token = resolve_hf_token()
    ds_wiki = load_dataset(
        "Salesforce/wikitext", "wikitext-2-raw-v1", split="validation", token=token
    )
    wiki_texts: list[str] = []
    for row in ds_wiki:
        line = str(row["text"]).strip()
        if len(line) >= 80 and not line.startswith("="):
            wiki_texts.append(line[:500])
            if len(wiki_texts) >= max_wiki_docs:
                break

    ds_gsm = load_dataset("openai/gsm8k", "main", split="train", token=token)
    gsm_texts: list[str] = []
    for i in range(200, min(200 + num_gsm8k_train, len(ds_gsm))):
        row = ds_gsm[i]
        q = str(row["question"]).strip()
        a = str(row["answer"]).split("####", 1)[0].strip()
        gsm_texts.append(f"Question: {q}\nSolution: {a[:300]}")

    return wiki_texts + gsm_texts + list(_DISJOINT_INSTRUCTIONS)


def collect_nullspace_projectors(
    model: nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    plan: SubspacePlan,
    preservation_texts: Sequence[str],
    *,
    ridge_lambda: float = 0.05,
    tau_down: float = 0.25,
    max_seq_len: int = 192,
    device: str = "cuda",
) -> dict[int, LayerProjectors]:
    """Collect preservation covariances from raw texts (Phase 2.1 compatibility)."""
    samples: list[PreservationSample] = []
    for text in preservation_texts:
        ids = tokenizer.encode(text, add_special_tokens=False)[:max_seq_len]
        if ids:
            samples.append(
                PreservationSample(
                    domain="wikitext", input_ids=ids, cov_mask_start=0, kl_mask_start=0
                )
            )
    return collect_balanced_nullspace_projectors(
        model,
        plan,
        samples,
        tau_up=ridge_lambda,
        tau_down=tau_down,
        domain_weights={"wikitext": 1.0},
        device=device,
    )


def collect_balanced_nullspace_projectors(
    model: nn.Module,
    plan: SubspacePlan,
    samples: Sequence[PreservationSample],
    *,
    tau_up: float = 0.02,
    tau_down: float = 0.15,
    domain_weights: Mapping[str, float] | None = None,
    device: str = "cuda",
) -> dict[int, LayerProjectors]:
    """Collect domain-balanced, assistant-masked covariances and compute P_perp per layer.

    Combines per-domain covariances using `domain_weights` (default:
    0.34 wikitext + 0.33 chat_gsm8k + 0.33 chat_instruct), masking chat samples to
    `[cov_mask_start:]` so assistant-turn prefix & response tokens drive the shield.
    """
    layers = find_transformer_layers(model)
    target_device = torch.device(
        device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
    )
    domains: list[str] = sorted({str(s.domain) for s in samples})
    if not domains:
        raise ValueError("samples must be non-empty.")

    gram_up: dict[int, dict[str, torch.Tensor]] = {}
    gram_down: dict[int, dict[str, torch.Tensor]] = {}
    tok_counts: dict[int, dict[str, int]] = {}
    neuron_idx_tensors: dict[int, torch.Tensor] = {}

    for layer in plan.layers:
        mlp = getattr(layers[layer], "mlp", None)
        up_spec = get_mlp_up_spec(mlp)
        d_model = up_spec.d_model
        s_len = len(plan.neurons_by_layer[layer])
        gram_up[layer] = {
            dom: torch.zeros((d_model, d_model), dtype=torch.float32) for dom in domains
        }
        gram_down[layer] = {
            dom: torch.zeros((s_len, s_len), dtype=torch.float32) for dom in domains
        }
        tok_counts[layer] = {dom: 0 for dom in domains}
        neuron_idx_tensors[layer] = torch.tensor(plan.neurons_by_layer[layer], dtype=torch.long)

    cur_state: dict[str, Any] = {"domain": domains[0], "mask_start": 0}
    handles: list[RemovableHandle] = []

    def _make_up_hook(layer_idx: int) -> Any:
        def _hook(_mod: nn.Module, inputs: tuple[object, ...], _out: object) -> None:
            if inputs and isinstance(inputs[0], torch.Tensor):
                ms = int(cur_state["mask_start"])
                dom = str(cur_state["domain"])
                x = inputs[0].detach()[:, ms:, :].reshape(-1, inputs[0].shape[-1]).float()
                if x.shape[0] > 0:
                    gram_up[layer_idx][dom] += torch.matmul(x.T, x).cpu()
                    tok_counts[layer_idx][dom] += int(x.shape[0])

        return _hook

    def _make_down_hook(layer_idx: int) -> Any:
        def _hook(_mod: nn.Module, inputs: tuple[object, ...], _out: object) -> None:
            if inputs and isinstance(inputs[0], torch.Tensor):
                ms = int(cur_state["mask_start"])
                dom = str(cur_state["domain"])
                idx = neuron_idx_tensors[layer_idx].to(device=inputs[0].device)
                h = inputs[0].detach()[:, ms:, :].index_select(-1, idx)
                h_2d = h.reshape(-1, h.shape[-1]).float()
                if h_2d.shape[0] > 0:
                    gram_down[layer_idx][dom] += torch.matmul(h_2d.T, h_2d).cpu()

        return _hook

    try:
        for layer in plan.layers:
            mlp_l: Any = layers[layer].mlp
            up_spec = get_mlp_up_spec(mlp_l)
            handles.append(up_spec.module.register_forward_hook(_make_up_hook(layer)))
            handles.append(mlp_l.down_proj.register_forward_hook(_make_down_hook(layer)))

        model.eval()
        with torch.no_grad():
            for sample in samples:
                if not sample.input_ids:
                    continue
                cur_state["domain"] = sample.domain
                cur_state["mask_start"] = min(sample.cov_mask_start, len(sample.input_ids) - 1)
                inp = torch.tensor([sample.input_ids], dtype=torch.long, device=target_device)
                _ = model(input_ids=inp, use_cache=False)
    finally:
        for h in handles:
            h.remove()

    projectors: dict[int, LayerProjectors] = {}
    for layer in plan.layers:
        covs_up = {
            dom: gram_up[layer][dom] / float(tok_counts[layer][dom])
            for dom in domains
            if tok_counts[layer][dom] > 0
        }
        covs_down = {
            dom: gram_down[layer][dom] / float(tok_counts[layer][dom])
            for dom in domains
            if tok_counts[layer][dom] > 0
        }
        cov_up = compute_balanced_covariance(covs_up, weights=domain_weights)
        cov_down = compute_balanced_covariance(covs_down, weights=domain_weights)
        lam_up = max(tau_up * float(cov_up.diagonal().sum().item()) / float(cov_up.shape[0]), 1e-8)
        lam_down = max(
            tau_down * float(cov_down.diagonal().sum().item()) / float(cov_down.shape[0]), 1e-8
        )
        projectors[layer] = LayerProjectors(
            layer_idx=layer,
            p_up=_projector_from_cov(cov_up, ridge_lambda=lam_up),
            p_down=_projector_from_cov(cov_down, ridge_lambda=lam_down),
            num_tokens=sum(tok_counts[layer].values()),
        )
    return projectors
