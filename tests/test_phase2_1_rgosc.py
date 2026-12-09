"""Fast offline unit tests for Phase 2.1 (RG-OSC v1.1 reparameterization, tau, KL, trust)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from rg_osc.eval.wall_benchmarks import WallItem
from rg_osc.rg_osc import (
    CompileConfig,
    LayerProjectors,
    compile_rg_osc_patch,
    compute_effective_delta,
    compute_ridge_projector,
    select_contrastive_subspace,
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
        self, vocab: int = 32, d_model: int = 16, d_mlp: int = 32, n_layers: int = 2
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


def test_adamw_invariance_under_forward_reparameterization() -> None:
    """Verify ||Theta P_perp X_pres^T||_F / ||Theta X_pres^T||_F <= 0.10 after 10 AdamW steps."""
    torch.manual_seed(0)
    basis = torch.randn(4, 24)
    x_pres = torch.randn(64, 4) @ basis
    p_perp = compute_ridge_projector(x_pres, tau=1e-3)

    theta = nn.Parameter(torch.randn(16, 24))
    opt = torch.optim.AdamW([theta], lr=1e-2)
    target = torch.randn(16, 24)

    for _ in range(10):
        opt.zero_grad()
        delta_eff = theta @ p_perp
        loss = ((delta_eff - target) ** 2).mean()
        loss.backward()  # type: ignore[no-untyped-call]
        opt.step()

    with torch.no_grad():
        ratio = float(((theta @ p_perp) @ x_pres.T).norm() / (theta @ x_pres.T).norm())
    assert ratio <= 0.10


def test_scale_invariant_tau_projector() -> None:
    torch.manual_seed(5)
    x = torch.randn(48, 16)
    p1 = compute_ridge_projector(x, tau=0.05)
    p2 = compute_ridge_projector(100.0 * x, tau=0.05)
    assert torch.allclose(p1, p2, atol=1e-5)


def test_frobenius_trust_region_bound() -> None:
    torch.manual_seed(9)
    theta = torch.randn(8, 16) * 50.0
    eff = compute_effective_delta(theta, None, base_sub_norm=4.0, rho_trust=0.15)
    assert float(eff.norm().item()) <= 0.15 * 4.0 + 1e-5


def test_kl_anchor_finite_gradients_and_bit_exact_rollback() -> None:
    torch.manual_seed(21)
    model = _DummyLM().to(dtype=torch.bfloat16)
    base_hash = compute_model_checksum(model)
    tok: Any = _DummyTokenizer()
    support = [
        WallItem("schema_transform", f"s{i}", f"User: A{i}", '{"id":"A"}') for i in range(4)
    ]
    kl_texts = ["The quick brown fox jumps over the lazy dog.", "Math 2 + 2 = 4."]

    plan = select_contrastive_subspace(
        {0: 1.0, 1: 5.0},
        {0: torch.ones(32), 1: torch.arange(32, dtype=torch.float32)},
        d_model=16,
        total_model_params=100_000,
        num_layers=1,
        neurons_per_layer=4,
        max_param_pct=1.0,
    )
    projs = {
        1: LayerProjectors(
            layer_idx=1,
            p_up=compute_ridge_projector(torch.randn(32, 16), tau=0.05),
            p_down=compute_ridge_projector(torch.randn(32, 4), tau=0.25),
            num_tokens=32,
        )
    }

    res = compile_rg_osc_patch(
        model,
        tok,
        support,
        plan,
        projs,
        base_model_id="dummy/rg-osc-v1.1",
        config=CompileConfig(
            steps=4,
            lr=3e-4,
            warmup_steps=1,
            batch_size=2,
            rho_trust=0.15,
            beta_kl=0.2,
            kl_batch_size=2,
            use_nullspace=True,
            use_wrapper_aug=False,
        ),
        kl_texts=kl_texts,
        device="cpu",
    )
    assert res.mean_delta_rms_ratio <= 0.15 + 1e-4
    assert compute_model_checksum(model) == base_hash
    apply_patch(model, res.patch, verify_base=True, verify_patched=True)
    assert revert_patch(model, res.patch, verify_reverted=True) == base_hash
