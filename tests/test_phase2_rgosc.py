"""Fast offline unit tests for Phase 2 RG-OSC v1 engine, LoRA baseline, and Certifier."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn

from rg_osc.eval.wall_benchmarks import WallItem
from rg_osc.rg_osc import (
    CompileConfig,
    LayerProjectors,
    LoRAConfig,
    certify_patch,
    compile_rg_osc_patch,
    compute_ridge_projector,
    save_certificate,
    select_contrastive_subspace,
    train_lora_baseline_patch,
)
from rg_osc.weights import apply_patch, compute_model_checksum, revert_patch


@dataclass
class _DummyLogits:
    logits: torch.Tensor


class _DummyMLP(nn.Module):
    def __init__(self, d_model: int, d_mlp: int) -> None:
        super().__init__()
        self.up_proj = nn.Linear(d_model, d_mlp, bias=False)
        self.down_proj = nn.Linear(d_mlp, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.down_proj(torch.nn.functional.silu(self.up_proj(x)))
        return out


class _DummyBlock(nn.Module):
    def __init__(self, d_model: int, d_mlp: int) -> None:
        super().__init__()
        self.mlp = _DummyMLP(d_model, d_mlp)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = x + self.mlp(x)
        return out


class _DummyLM(nn.Module):
    def __init__(
        self,
        vocab: int = 32,
        d_model: int = 16,
        d_mlp: int = 32,
        n_layers: int = 2,
    ) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, d_model)
        self.layers = nn.ModuleList([_DummyBlock(d_model, d_mlp) for _ in range(n_layers)])
        self.lm_head = nn.Linear(d_model, vocab, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        use_cache: bool = False,
    ) -> _DummyLogits:
        _ = (attention_mask, use_cache)
        h: torch.Tensor = self.embed_tokens(input_ids)
        for layer in self.layers:
            h = layer(h)
        return _DummyLogits(logits=self.lm_head(h))


class _DummyTokenizer:
    pad_token_id: int = 0
    eos_token_id: int = 1
    chat_template: str | None = None

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        _ = add_special_tokens
        return [2 + (ord(ch) % 28) for ch in text[:12]] or [2]


def test_contrastive_subspace_localization_budget() -> None:
    layer_scores = {0: 1.0, 1: 5.0, 2: 3.0, 3: 4.0}
    neuron_scores = {i: torch.arange(32, dtype=torch.float32) for i in range(4)}
    plan = select_contrastive_subspace(
        layer_scores,
        neuron_scores,
        d_model=16,
        total_model_params=100_000,
        num_layers=2,
        neurons_per_layer=8,
        max_param_pct=0.35,
    )
    assert plan.layers == [1, 3]
    assert plan.estimated_pct <= 0.35
    for layer in plan.layers:
        assert len(plan.neurons_by_layer[layer]) <= 8


def test_ridge_projector_suppresses_preservation_drift_over_90_pct() -> None:
    torch.manual_seed(0)
    # Low-rank preservation subspace (rank 4 in R^24)
    basis = torch.randn(4, 24)
    coeffs = torch.randn(64, 4)
    x_pres = coeffs @ basis

    p_perp = compute_ridge_projector(x_pres, ridge_lambda=1e-3)
    delta_w = torch.randn(16, 24)
    delta_w_orth = delta_w @ p_perp

    drift_before = float((delta_w @ x_pres.T).norm().item())
    drift_after = float((delta_w_orth @ x_pres.T).norm().item())
    reduction = 1.0 - (drift_after / drift_before)
    assert reduction > 0.90


def test_rg_osc_compiler_preserves_sparse_mask_and_reverts_bit_exact() -> None:
    torch.manual_seed(7)
    model = _DummyLM().to(dtype=torch.bfloat16)
    base_hash = compute_model_checksum(model)
    tok: Any = _DummyTokenizer()
    support = [
        WallItem("schema_transform", f"s{i}", f"User: A{i}", '{"id":"A"}') for i in range(4)
    ]

    s_neurons = [1, 4, 9, 15]
    plan = select_contrastive_subspace(
        {0: 2.0, 1: 5.0},
        {0: torch.ones(32), 1: torch.tensor([10.0 if j in s_neurons else 0.1 for j in range(32)])},
        d_model=16,
        total_model_params=100_000,
        num_layers=1,
        neurons_per_layer=4,
        max_param_pct=1.0,
    )
    assert plan.layers == [1] and plan.neurons_by_layer[1] == s_neurons

    x_up = torch.randn(32, 16)
    x_down = torch.randn(32, 4)
    projs = {
        1: LayerProjectors(
            layer_idx=1,
            p_up=compute_ridge_projector(x_up, ridge_lambda=0.05),
            p_down=compute_ridge_projector(x_down, ridge_lambda=0.05),
            num_tokens=32,
        )
    }

    res = compile_rg_osc_patch(
        model,
        tok,
        support,
        plan,
        projs,
        base_model_id="dummy/rg-osc",
        config=CompileConfig(
            steps=4, lr=1e-2, batch_size=2, use_nullspace=True, use_wrapper_aug=False
        ),
        device="cpu",
    )
    assert compute_model_checksum(model) == base_hash

    # Verify exact sparsity outside S_l
    up_delta = res.patch.deltas["layers.1.mlp.up_proj.weight"]
    up_rows = set((up_delta.indices // 16).tolist())
    assert up_rows.issubset(set(s_neurons))

    down_delta = res.patch.deltas["layers.1.mlp.down_proj.weight"]
    down_cols = set((down_delta.indices % 32).tolist())
    assert down_cols.issubset(set(s_neurons))

    apply_patch(model, res.patch, verify_base=True, verify_patched=True)
    assert revert_patch(model, res.patch, verify_reverted=True) == base_hash


def test_lora_baseline_trains_and_reverts_bit_exact() -> None:
    torch.manual_seed(13)
    model = _DummyLM().to(dtype=torch.bfloat16)
    base_hash = compute_model_checksum(model)
    tok: Any = _DummyTokenizer()
    support = [WallItem("policy_override", f"p{i}", f"Req {i}", "ESCALATE_L2") for i in range(4)]

    lora_res = train_lora_baseline_patch(
        model,
        tok,
        support,
        base_model_id="dummy/lora",
        config=LoRAConfig(rank=4, alpha=8.0, steps=4, lr=1e-2, batch_size=2, use_wrapper_aug=False),
        device="cpu",
    )
    assert lora_res.trainable_params > 0
    assert compute_model_checksum(model) == base_hash
    apply_patch(model, lora_res.patch, verify_base=True, verify_patched=True)
    assert revert_patch(model, lora_res.patch, verify_reverted=True) == base_hash


def test_certifier_certified_and_rejected_cases(tmp_path: Path) -> None:
    ok_cert = certify_patch(
        method="rg_osc_v1",
        task="schema_transform",
        base_model_id="Qwen/Qwen3.5-0.8B",
        modified_param_pct=0.31,
        bit_exact_rollback=True,
        delta_wikitext2_ppl=0.05,
        delta_gsm8k_acc=0.0,
        delta_ifeval_pass_rate=0.0,
    )
    assert ok_cert.status == "CERTIFIED" and ok_cert.violations == []
    out_path = save_certificate(ok_cert, tmp_path / "certificate.json")
    assert out_path.is_file()

    bad_cert = certify_patch(
        method="standard_lora",
        task="schema_transform",
        base_model_id="Qwen/Qwen3.5-0.8B",
        modified_param_pct=12.5,
        bit_exact_rollback=False,
        delta_wikitext2_ppl=1.2,
        delta_gsm8k_acc=-0.05,
        delta_ifeval_pass_rate=-0.125,
    )
    assert bad_cert.status == "REJECTED"
    assert len(bad_cert.violations) == 5
