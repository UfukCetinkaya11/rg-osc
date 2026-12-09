"""Fast offline unit tests for Phase 4A (Full-Replay-KL, RG-OSC Pure, fused gate_up_proj)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from rg_osc.eval.wall_benchmarks import WallItem
from rg_osc.rg_osc import (
    STACK_DOMAIN_WEIGHTS,
    CompileConfig,
    LoRAConfig,
    PatchStack,
    PreservationSample,
    build_chat_sample,
    cache_balanced_kl_targets,
    collect_balanced_nullspace_projectors,
    compile_rg_osc_patch,
    sample_balanced_kl_batch,
    select_contrastive_subspace,
    train_lora_baseline_patch,
)
from rg_osc.rg_osc.mlp_adapter import get_mlp_up_spec
from rg_osc.weights import apply_patch, compute_model_checksum, revert_patch


@dataclass
class _DummyLogits:
    logits: torch.Tensor


class _DummyPhi3MLP(nn.Module):
    """Fused gate_up_proj MLP matching Phi-3 / Phi-4-mini architecture."""

    def __init__(self, d_model: int, d_mlp: int) -> None:
        super().__init__()
        self.gate_up_proj = nn.Linear(d_model, 2 * d_mlp, bias=False)
        self.down_proj = nn.Linear(d_mlp, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.gate_up_proj(x).chunk(2, dim=-1)
        out: torch.Tensor = self.down_proj(up * F.silu(gate))
        return out


class _DummyPhi3Block(nn.Module):
    def __init__(self, d_model: int, d_mlp: int) -> None:
        super().__init__()
        self.mlp = _DummyPhi3MLP(d_model, d_mlp)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = x + self.mlp(x)
        return out


class _DummyPhi3LM(nn.Module):
    def __init__(
        self, vocab: int = 32, d_model: int = 16, d_mlp: int = 32, n_layers: int = 2
    ) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, d_model)
        self.layers = nn.ModuleList([_DummyPhi3Block(d_model, d_mlp) for _ in range(n_layers)])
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


def test_fused_gate_up_proj_rgosc_pure_and_lora_full_replay() -> None:
    torch.manual_seed(31)
    model = _DummyPhi3LM().to(dtype=torch.bfloat16)
    base_hash = compute_model_checksum(model)
    total_params = sum(p.numel() for p in model.parameters())
    tok: Any = _DummyChatTokenizer()

    # Verify adapter detects fused gate_up_proj with row_offset == d_mlp
    spec = get_mlp_up_spec(model.layers[1].mlp)
    assert spec.attr_name == "gate_up_proj"
    assert spec.row_offset == 32 and spec.d_model == 16 and spec.d_mlp == 32

    base_samples = [
        PreservationSample("wikitext", [2, 3, 4, 5, 6, 7], cov_mask_start=0, kl_mask_start=0),
        build_chat_sample(tok, "chat_gsm8k", "2+2?", "4", max_seq_len=48),
        build_chat_sample(tok, "chat_instruct", "Hi", "Hello", max_seq_len=48),
    ]
    supp_p1 = [WallItem("policy_override", f"p{i}", f"Req {i}", "ESCALATE_L2") for i in range(4)]
    supp_p2 = [WallItem("schema_transform", f"s{i}", f"User {i}", '{"id":"A"}') for i in range(4)]
    supp_p3 = [WallItem("gsm8k_strict", f"g{i}", f"Math {i}", "FINAL_NUM[[5]]") for i in range(4)]

    # 1. RG-OSC Pure (beta_kl=0.0) on fused gate_up_proj
    stack = PatchStack(base_hash, total_params)
    pairs = (("policy_override", supp_p1), ("schema_transform", supp_p2))
    for idx, (tname, supp) in enumerate(pairs):
        cum = stack.cumulative_preservation_samples(base_samples, tok)
        plan = select_contrastive_subspace(
            {0: 1.0, 1: 5.0},
            {0: torch.ones(32), 1: torch.arange(32, dtype=torch.float32)},
            d_model=16, total_model_params=100_000, num_layers=1, neurons_per_layer=4,
            max_param_pct=1.0, exclude_neurons_by_layer=stack.occupied_neurons_by_layer(),
        )
        projs = collect_balanced_nullspace_projectors(
            model, plan, cum, tau_up=0.035, tau_down=0.18,
            domain_weights=STACK_DOMAIN_WEIGHTS if idx > 0 else None, device="cpu",
        )
        res = compile_rg_osc_patch(
            model, tok, supp, plan, projs, base_model_id="dummy/phi3",
            config=CompileConfig(
                steps=2, lr=3e-4, warmup_steps=1, batch_size=2, micro_batch_size=1,
                rho_trust=0.14, beta_kl=0.0, use_nullspace=True, use_wrapper_aug=False,
            ),
            device="cpu",
        )
        # Verify gate_up_proj rows modified are strictly inside [d_mlp, 2*d_mlp)
        gup = res.patch.deltas["layers.1.mlp.gate_up_proj.weight"]
        rows = (gup.indices // 16).tolist()
        assert all(32 <= r < 64 for r in rows)
        stack.install(model, task=tname, patch=res.patch, plan=plan, support_items=supp)

    # 2. Verify stratified Full-Replay-KL covers BOTH prior_tasks:policy_override & schema_transform
    cum3 = stack.cumulative_preservation_samples(base_samples, tok)
    kl_t = cache_balanced_kl_targets(
        model, cum3, per_domain=2, max_kl_tokens=16, device=torch.device("cpu")
    )
    buckets = {t.domain for t in kl_t}
    assert "prior_tasks:policy_override" in buckets
    assert "prior_tasks:schema_transform" in buckets
    assert len(sample_balanced_kl_batch(kl_t, 5)) == 5

    # 3. Verify LoRA (+Full-Replay-KL) on fused gate_up_proj + bit-exact rollback
    assert stack.revert_all(model) == base_hash
    lora_res = train_lora_baseline_patch(
        model, tok, supp_p3, base_model_id="dummy/phi3-lora",
        config=LoRAConfig(
            rank=4, alpha=8.0, steps=2, lr=3e-4, warmup_steps=1, batch_size=2,
            micro_batch_size=1, beta_kl=0.25, kl_batch_size=5, use_wrapper_aug=False,
        ),
        kl_targets=kl_t, device="cpu",
    )
    assert "layers.1.mlp.gate_up_proj.weight" in lora_res.patch.deltas
    apply_patch(model, lora_res.patch, verify_base=True, verify_patched=True)
    assert revert_patch(model, lora_res.patch, verify_reverted=True) == base_hash
