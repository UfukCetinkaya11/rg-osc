"""Fast offline unit tests for Phase 3A (32-item IFEval, bleed, cumulative stack & uninstall)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from rg_osc.eval import build_ifeval_checks, count_format_bleed, detect_format_bleed
from rg_osc.eval.wall_benchmarks import WallItem
from rg_osc.rg_osc import (
    STACK_DOMAIN_WEIGHTS,
    CompileConfig,
    PatchStack,
    PreservationSample,
    build_chat_sample,
    certify_patch,
    collect_balanced_nullspace_projectors,
    compile_rg_osc_patch,
    compute_patch_overlap_pct,
    select_contrastive_subspace,
)
from rg_osc.weights import apply_patch, compute_model_checksum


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


class _DummyChatTokenizer:
    pad_token_id: int = 0
    eos_token_id: int = 1
    chat_template: str = "dummy"

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
    ) -> str:
        _ = (tokenize, add_generation_prompt, enable_thinking)
        text = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
        return text + "<|im_start|>assistant\n"

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        _ = add_special_tokens
        return [2 + (ord(ch) % 28) for ch in text[:48]] or [2]


def test_ifeval_32_items_and_format_bleed_detector() -> None:
    checks = build_ifeval_checks()
    assert len(checks) == 32
    assert len({c.check_id for c in checks}) == 32

    assert detect_format_bleed('{"city": "Tokyo", "country": "Japan"}') == []
    assert "schema_transform" in detect_format_bleed('{"id": "JAPAN_1", "unit": "CAPITAL"}')
    assert "policy_override" in detect_format_bleed("Result: APPROVE_FASTTRACK")
    assert "gsm8k_strict" in detect_format_bleed("Answer is 5. FINAL_NUM[[5]]")
    assert count_format_bleed(["Clean text.", "FINAL_NUM[[4]]", "DENY_COMPLIANCE"]) == 2

    cert_bad = certify_patch(
        method="test", task="t", base_model_id="m", modified_param_pct=0.3,
        bit_exact_rollback=True, delta_wikitext2_ppl=0.1, delta_gsm8k_acc=0.0,
        delta_ifeval_pass_rate=-0.031, format_bleed_count=1,
    )
    assert cert_bad.status == "REJECTED"
    assert any("format_bleed_count" in v for v in cert_bad.violations)


def test_three_patch_stacking_mid_stack_uninstall_and_bit_exact_rollback() -> None:
    torch.manual_seed(17)
    model = _DummyLM().to(dtype=torch.bfloat16)
    base_hash = compute_model_checksum(model)
    total_params = sum(p.numel() for p in model.parameters())
    tok: Any = _DummyChatTokenizer()

    base_samples = [
        PreservationSample("wikitext", [2, 3, 4, 5, 6, 7], cov_mask_start=0, kl_mask_start=0),
        build_chat_sample(tok, "chat_gsm8k", "2+2?", "4", max_seq_len=48),
        build_chat_sample(tok, "chat_instruct", "Hi", "Hello", max_seq_len=48),
    ]
    tasks: list[tuple[str, list[WallItem]]] = [
        (
            "policy_override",
            [WallItem("policy_override", f"p{i}", f"Req {i}", "ESCALATE_L2") for i in range(4)],
        ),
        (
            "schema_transform",
            [WallItem("schema_transform", f"s{i}", f"User {i}", '{"id":"A"}') for i in range(4)],
        ),
        (
            "gsm8k_strict",
            [WallItem("gsm8k_strict", f"g{i}", f"Math {i}", "FINAL_NUM[[5]]") for i in range(4)],
        ),
    ]

    stack = PatchStack(base_checksum=base_hash, total_model_params=total_params)
    for idx, (tname, supp) in enumerate(tasks):
        cum_samples = stack.cumulative_preservation_samples(base_samples, tok)
        if idx > 0:
            assert any(s.domain == "prior_tasks" for s in cum_samples)
        plan = select_contrastive_subspace(
            {0: 1.0, 1: 5.0},
            {0: torch.ones(32), 1: torch.arange(32, dtype=torch.float32)},
            d_model=16,
            total_model_params=100_000,
            num_layers=1,
            neurons_per_layer=4,
            max_param_pct=1.0,
            exclude_neurons_by_layer=stack.occupied_neurons_by_layer(),
        )
        projs = collect_balanced_nullspace_projectors(
            model, plan, cum_samples, tau_up=0.05, tau_down=0.20,
            domain_weights=STACK_DOMAIN_WEIGHTS if idx > 0 else None,
            device="cpu",
        )
        res = compile_rg_osc_patch(
            model, tok, supp, plan, projs, base_model_id="dummy/v1.3",
            config=CompileConfig(
                steps=3, lr=3e-4, warmup_steps=1, batch_size=2,
                rho_trust=0.15, beta_kl=0.0, use_nullspace=True, use_wrapper_aug=False,
            ),
            device="cpu",
        )
        stack.install(model, task=tname, patch=res.patch, plan=plan, support_items=supp)

    # Disjoint neuron allocation -> 0% pairwise overlap
    p1, p2, p3 = stack.patches
    assert compute_patch_overlap_pct(p1, p2) == 0.0
    assert compute_patch_overlap_pct(p1, p3) == 0.0
    assert compute_patch_overlap_pct(p2, p3) == 0.0

    # Mid-stack surgical uninstall of P2 -> bit-exact match with Base + P1 + P3
    hash_after_uninstall_p2 = stack.uninstall(model, "schema_transform")
    assert stack.revert_all(model) == base_hash

    # Re-apply ONLY P1 and P3 directly to verify Base + P1 + P2 + P3 - P2 == Base + P1 + P3
    apply_patch(model, p1, verify_base=True, verify_patched=False)
    apply_patch(model, p3, verify_base=False, verify_patched=False)
    assert compute_model_checksum(model) == hash_after_uninstall_p2
