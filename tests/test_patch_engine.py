"""Offline unit tests for the reversible weight-patch engine and hooks."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch import nn

from rg_osc.methods.wsp import compute_repetition_direction, compute_wsp_down_proj_delta
from rg_osc.weights import (
    ActivationCollector,
    apply_patch,
    build_patch,
    compute_model_checksum,
    is_admissible_param,
    load_patch,
    revert_patch,
    save_patch,
)


class _DummyMLP(nn.Module):
    def __init__(self, d_model: int, d_mlp: int) -> None:
        super().__init__()
        self.up_proj = nn.Linear(d_model, d_mlp, bias=False)
        self.down_proj = nn.Linear(d_mlp, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.down_proj(torch.nn.functional.silu(self.up_proj(x)))
        return out


class _DummyLayer(nn.Module):
    def __init__(self, d_model: int, d_mlp: int) -> None:
        super().__init__()
        self.input_layernorm = nn.LayerNorm(d_model)
        self.mlp = _DummyMLP(d_model, d_mlp)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = x + self.mlp(self.input_layernorm(x))
        return out


class _DummyBackbone(nn.Module):
    def __init__(self, vocab: int, d_model: int, d_mlp: int, n_layers: int) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, d_model)
        self.layers = nn.ModuleList([_DummyLayer(d_model, d_mlp) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)


class _DummyCausalLM(nn.Module):
    def __init__(
        self,
        vocab: int = 32,
        d_model: int = 16,
        d_mlp: int = 48,
        n_layers: int = 4,
    ) -> None:
        super().__init__()
        self.model = _DummyBackbone(vocab, d_model, d_mlp, n_layers)
        self.lm_head = nn.Linear(d_model, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        h: torch.Tensor = self.model.embed_tokens(input_ids)
        for layer in self.model.layers:
            h = layer(h)
        logits: torch.Tensor = self.lm_head(self.model.norm(h))
        return logits


def _make_bf16_model(seed: int = 0) -> _DummyCausalLM:
    torch.manual_seed(seed)
    return _DummyCausalLM().to(dtype=torch.bfloat16)


def test_fp32_to_bf16_fidelity_and_bit_exact_rollback(tmp_path: Path) -> None:
    model = _make_bf16_model(seed=123)
    base_hash = compute_model_checksum(model)

    target_name = "model.layers.2.mlp.down_proj.weight"
    orig_weight = dict(model.named_parameters())[target_name].detach().clone()

    # Edit only 4 columns out of 48
    raw_delta = torch.zeros_like(orig_weight, dtype=torch.float32)
    raw_delta[:, [1, 5, 11, 20]] = torch.randn(16, 4, dtype=torch.float32) * 0.25

    expected_new = (orig_weight.float() + raw_delta).to(dtype=torch.bfloat16)

    patch = build_patch(
        model,
        {target_name: raw_delta},
        base_model_id="dummy/bf16-test",
        edit_metadata={"method": "unit_test", "cols": [1, 5, 11, 20]},
    )

    # build_patch must not mutate the model
    assert compute_model_checksum(model) == base_hash
    assert len(patch.manifest.modified_tensors) == 1
    assert patch.manifest.modified_param_count <= 16 * 4
    assert patch.manifest.modified_param_count > 0

    # Persist and reload
    weights_path, manifest_path = save_patch(patch, tmp_path / "p1")
    assert weights_path.is_file() and manifest_path.is_file()
    reloaded = load_patch(tmp_path / "p1")

    # Apply and check exact bf16 fidelity
    patched_hash = apply_patch(model, reloaded, verify_base=True, verify_patched=True)
    assert patched_hash != base_hash
    actual_new = dict(model.named_parameters())[target_name]
    assert torch.equal(actual_new, expected_new)

    # Revert and prove bit-exact checksum & tensor equality
    reverted_hash = revert_patch(model, reloaded, verify_reverted=True)
    assert reverted_hash == base_hash
    assert torch.equal(dict(model.named_parameters())[target_name], orig_weight)


def test_frozen_guardrails_reject_embeddings_norm_and_lm_head() -> None:
    model = _make_bf16_model(seed=7)
    named = dict(model.named_parameters())

    forbidden = [
        "model.embed_tokens.weight",
        "model.norm.weight",
        "lm_head.weight",
    ]
    for param_name in forbidden:
        assert not is_admissible_param(param_name)
        delta = torch.ones_like(named[param_name], dtype=torch.float32) * 0.1
        with pytest.raises(PermissionError):
            build_patch(model, {param_name: delta}, base_model_id="dummy/test")

    assert is_admissible_param("model.layers.1.mlp.down_proj.weight")
    assert is_admissible_param("model.layers.1.input_layernorm.weight")


def test_activation_collector_non_mutating_and_cleanup() -> None:
    model = _make_bf16_model(seed=99)
    base_hash = compute_model_checksum(model)
    tokens = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)

    with torch.no_grad():
        ref_out = model(tokens)

    with ActivationCollector(model, layer_indices=[1, 3]) as collector, torch.no_grad():
        hooked_out = model(tokens)

    assert torch.equal(ref_out, hooked_out)
    assert compute_model_checksum(model) == base_hash
    assert len(collector.residual[1]) == 1
    assert len(collector.down_proj_in[3]) == 1
    assert len(collector.down_proj_out[3]) == 1
    assert collector.residual[1][0].shape == (1, 4, 16)
    assert collector.down_proj_in[3][0].shape == (1, 4, 48)
    assert collector.down_proj_out[3][0].shape == (1, 4, 16)

    # Hooks must be cleanly removed after context exit
    layer1 = model.model.layers[1]
    layer3 = model.model.layers[3]
    assert isinstance(layer3, _DummyLayer)
    assert len(layer1._forward_hooks) == 0
    assert len(layer3.mlp.down_proj._forward_hooks) == 0


def test_wsp_direction_and_projection_ablation_orthogonality() -> None:
    torch.manual_seed(42)
    clean = torch.randn(8, 16) * 0.1
    true_u = torch.zeros(16)
    true_u[3] = 1.0
    looping = clean + 3.0 * true_u.unsqueeze(0)

    u, sv = compute_repetition_direction(looping, clean)
    assert sv > 0.0
    assert abs(float(torch.dot(u, true_u).item())) > 0.95

    w = torch.randn(16, 48)
    delta, cols, mean_align = compute_wsp_down_proj_delta(w, u, top_k_cols=8, alpha=1.0)
    assert len(cols) == 8
    assert mean_align > 0.0

    w_new = w + delta
    # Projection of edited columns onto u must vanish for alpha=1.0
    residual_proj = torch.matmul(u, w_new[:, cols])
    assert torch.allclose(residual_proj, torch.zeros_like(residual_proj), atol=1e-5)

    # Unedited columns must remain untouched
    untouched = [j for j in range(48) if j not in set(cols)]
    assert torch.equal(w_new[:, untouched], w[:, untouched])
