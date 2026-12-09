"""Fast offline unit tests for Phase 2.2 (balanced covariance, chat masking, LoRA +Chat-KL)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from rg_osc.eval.wall_benchmarks import WallItem
from rg_osc.rg_osc import (
    DEFAULT_DOMAIN_WEIGHTS,
    CompileConfig,
    LoRAConfig,
    PreservationSample,
    build_chat_sample,
    cache_balanced_kl_targets,
    collect_balanced_nullspace_projectors,
    compile_rg_osc_patch,
    compute_balanced_covariance,
    compute_masked_kl_loss,
    sample_balanced_kl_batch,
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
        return f"<|im_start|>user\n{messages[0]['content']}<|im_end|>\n<|im_start|>assistant\n"

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        _ = add_special_tokens
        return [2 + (ord(ch) % 28) for ch in text[:64]] or [2]


def test_domain_balanced_covariance_weighting() -> None:
    c_wiki = torch.eye(4) * 10.0
    c_gsm = torch.eye(4) * 20.0
    c_inst = torch.eye(4) * 30.0
    mixed = compute_balanced_covariance(
        {"wikitext": c_wiki, "chat_gsm8k": c_gsm, "chat_instruct": c_inst},
        weights=DEFAULT_DOMAIN_WEIGHTS,
    )
    expected = 0.34 * c_wiki + 0.33 * c_gsm + 0.33 * c_inst
    assert torch.allclose(mixed, expected, atol=1e-6)


def test_chat_assistant_token_masking_in_cov_and_kl() -> None:
    torch.manual_seed(7)
    model = _DummyLM()
    tok: Any = _DummyChatTokenizer()

    # Build samples with distinct assistant masks
    wiki = PreservationSample("wikitext", [2, 3, 4, 5, 6, 7], cov_mask_start=0, kl_mask_start=0)
    gsm = build_chat_sample(tok, "chat_gsm8k", "What is 2+2?", "4", max_seq_len=64)
    inst = build_chat_sample(tok, "chat_instruct", "Say hi.", "Hello!", max_seq_len=64)
    assert gsm.cov_mask_start > 0
    assert gsm.kl_mask_start >= gsm.cov_mask_start
    assert inst.cov_mask_start > 0

    plan = select_contrastive_subspace(
        {0: 1.0, 1: 5.0},
        {0: torch.ones(32), 1: torch.arange(32, dtype=torch.float32)},
        d_model=16,
        total_model_params=100_000,
        num_layers=1,
        neurons_per_layer=4,
        max_param_pct=1.0,
    )
    projs = collect_balanced_nullspace_projectors(
        model, plan, [wiki, gsm, inst], tau_up=0.02, tau_down=0.15, device="cpu"
    )
    # Count should equal masked tokens only, strictly fewer than total tokens
    total_raw = len(wiki.input_ids) + len(gsm.input_ids) + len(inst.input_ids)
    expected_masked = (
        (len(wiki.input_ids) - wiki.cov_mask_start)
        + (len(gsm.input_ids) - gsm.cov_mask_start)
        + (len(inst.input_ids) - inst.cov_mask_start)
    )
    assert projs[1].num_tokens == expected_masked
    assert projs[1].num_tokens < total_raw

    # Verify KL masking ignores prompt logits before kl_mask_start
    kl_targets = cache_balanced_kl_targets(
        model, [wiki, gsm, inst], per_domain=1, max_kl_tokens=16, device=torch.device("cpu")
    )
    batch = sample_balanced_kl_batch(kl_targets, 3)
    assert {t.domain for t in batch} == {"wikitext", "chat_gsm8k", "chat_instruct"}

    gsm_t = next(t for t in kl_targets if t.domain == "chat_gsm8k")
    logits = model(input_ids=gsm_t.input_ids, use_cache=False).logits
    loss_orig = compute_masked_kl_loss(logits, gsm_t)
    perturbed = logits.clone()
    perturbed[:, : gsm_t.mask_start, :] += 50.0  # Prompt tokens outside mask
    loss_perturbed = compute_masked_kl_loss(perturbed, gsm_t)
    assert torch.allclose(loss_orig, loss_perturbed, atol=1e-6)


def test_lora_chat_kl_and_rgosc_v1_2_bit_exact_rollback() -> None:
    torch.manual_seed(11)
    model = _DummyLM().to(dtype=torch.bfloat16)
    base_hash = compute_model_checksum(model)
    tok: Any = _DummyChatTokenizer()

    support = [
        WallItem("schema_transform", f"s{i}", f"User: A{i}", '{"id":"A"}') for i in range(4)
    ]
    samples = [
        PreservationSample("wikitext", [2, 3, 4, 5, 6, 7], cov_mask_start=0, kl_mask_start=0),
        build_chat_sample(tok, "chat_gsm8k", "2+3?", "5", max_seq_len=64),
        build_chat_sample(tok, "chat_instruct", "Hi", "Hello", max_seq_len=64),
    ]
    kl_targets = cache_balanced_kl_targets(
        model, samples, per_domain=1, max_kl_tokens=16, device=torch.device("cpu")
    )

    lora_res = train_lora_baseline_patch(
        model,
        tok,
        support,
        base_model_id="dummy/lora-chat-kl",
        config=LoRAConfig(
            rank=4, alpha=8.0, steps=3, lr=3e-4, warmup_steps=1, batch_size=2,
            beta_kl=0.25, kl_batch_size=3, use_wrapper_aug=False,
        ),
        kl_targets=kl_targets,
        device="cpu",
    )
    assert compute_model_checksum(model) == base_hash
    apply_patch(model, lora_res.patch, verify_base=True, verify_patched=True)
    assert revert_patch(model, lora_res.patch, verify_reverted=True) == base_hash

    plan = select_contrastive_subspace(
        {0: 1.0, 1: 5.0},
        {0: torch.ones(32), 1: torch.arange(32, dtype=torch.float32)},
        d_model=16,
        total_model_params=100_000,
        num_layers=1,
        neurons_per_layer=4,
        max_param_pct=1.0,
    )
    projs = collect_balanced_nullspace_projectors(
        model, plan, samples, tau_up=0.02, tau_down=0.15, device="cpu"
    )
    osc_res = compile_rg_osc_patch(
        model,
        tok,
        support,
        plan,
        projs,
        base_model_id="dummy/rg-osc-v1.2",
        config=CompileConfig(
            steps=3, lr=3e-4, warmup_steps=1, batch_size=2, rho_trust=0.12,
            beta_kl=0.25, kl_batch_size=3, use_nullspace=True, use_wrapper_aug=False,
        ),
        kl_targets=kl_targets,
        device="cpu",
    )
    assert osc_res.mean_delta_rms_ratio <= 0.12 + 1e-4
    assert compute_model_checksum(model) == base_hash
    apply_patch(model, osc_res.patch, verify_base=True, verify_patched=True)
    assert revert_patch(model, osc_res.patch, verify_reverted=True) == base_hash
