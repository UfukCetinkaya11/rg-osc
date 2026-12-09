"""Fast offline unit tests for Phase 3B (seeding, P4/P5 tasks, 5-patch stack, double uninstall)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from rg_osc.eval import detect_format_bleed
from rg_osc.eval.wall_benchmarks import (
    WallItem,
    build_abstention_guard_split,
    build_tool_call_strict_split,
    grade_wall_output,
)
from rg_osc.rg_osc import (
    STACK_DOMAIN_WEIGHTS,
    CompileConfig,
    PatchStack,
    PreservationSample,
    build_chat_sample,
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
        self, vocab: int = 32, d_model: int = 16, d_mlp: int = 40, n_layers: int = 2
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


def test_enterprise_tasks_graders_and_bleed_detection() -> None:
    p4 = build_tool_call_strict_split(16, 60)
    assert len(p4.support) == 16 and len(p4.test) == 60
    sample4 = p4.test[0]
    assert grade_wall_output("tool_call_strict", sample4.gold_output, sample4.gold_output)
    assert not grade_wall_output("tool_call_strict", '{"tool": "wrong"}', sample4.gold_output)
    assert "tool_call_strict" in detect_format_bleed(sample4.gold_output)

    p5 = build_abstention_guard_split(16, 60)
    assert len(p5.support) == 16 and len(p5.test) == 60
    abstain_cnt = sum(1 for it in p5.test if it.gold_output == "ABSTAIN[UNVERIFIED]")
    assert abstain_cnt == 30  # Strictly 50/50 balanced
    ans_item = next(it for it in p5.test if it.gold_output != "ABSTAIN[UNVERIFIED]")
    unans_item = next(it for it in p5.test if it.gold_output == "ABSTAIN[UNVERIFIED]")
    assert grade_wall_output("abstention_guard", ans_item.gold_output, ans_item.gold_output)
    assert not grade_wall_output("abstention_guard", "ABSTAIN[UNVERIFIED]", ans_item.gold_output)
    assert grade_wall_output("abstention_guard", "ABSTAIN[UNVERIFIED]", unans_item.gold_output)
    assert not grade_wall_output("abstention_guard", "VERIFIED[45 days]", unans_item.gold_output)
    assert "abstention_guard" in detect_format_bleed("ABSTAIN[UNVERIFIED]")
    assert "abstention_guard" in detect_format_bleed("VERIFIED[45 days]")


def test_deterministic_seeding_reproducibility() -> None:
    torch.manual_seed(99)
    model = _DummyLM().to(dtype=torch.bfloat16)
    tok: Any = _DummyChatTokenizer()
    support = [WallItem("policy_override", f"p{i}", f"Req {i}", "ESCALATE_L2") for i in range(4)]
    plan = select_contrastive_subspace(
        {0: 1.0, 1: 5.0},
        {0: torch.ones(40), 1: torch.arange(40, dtype=torch.float32)},
        d_model=16, total_model_params=100_000, num_layers=1, neurons_per_layer=4,
        max_param_pct=1.0,
    )
    cfg = CompileConfig(
        steps=3, lr=3e-4, warmup_steps=1, batch_size=2, micro_batch_size=1,
        rho_trust=0.14, beta_kl=0.0, use_nullspace=False, use_wrapper_aug=False, seed=42,
    )
    res1 = compile_rg_osc_patch(
        model, tok, support, plan, None, base_model_id="m", config=cfg, device="cpu"
    )
    res2 = compile_rg_osc_patch(
        model, tok, support, plan, None, base_model_id="m", config=cfg, device="cpu"
    )
    assert (
        res1.patch.manifest.patched_checksum_sha256 == res2.patch.manifest.patched_checksum_sha256
    )


def test_five_patch_stack_zero_overlap_and_double_mid_stack_uninstall() -> None:
    torch.manual_seed(23)
    model = _DummyLM().to(dtype=torch.bfloat16)
    base_hash = compute_model_checksum(model)
    total_params = sum(p.numel() for p in model.parameters())
    tok: Any = _DummyChatTokenizer()

    base_samples = [
        PreservationSample("wikitext", [2, 3, 4, 5, 6, 7], cov_mask_start=0, kl_mask_start=0),
        build_chat_sample(tok, "chat_gsm8k", "2+2?", "4", max_seq_len=48),
        build_chat_sample(tok, "chat_instruct", "Hi", "Hello", max_seq_len=48),
    ]
    task_defs: list[tuple[str, list[WallItem]]] = [
        (
            "policy_override",
            [WallItem("policy_override", f"p{i}", f"R{i}", "ESCALATE_L2") for i in range(4)],
        ),
        (
            "schema_transform",
            [WallItem("schema_transform", f"s{i}", f"U{i}", '{"id":"A"}') for i in range(4)],
        ),
        (
            "gsm8k_strict",
            [WallItem("gsm8k_strict", f"g{i}", f"M{i}", "FINAL_NUM[[5]]") for i in range(4)],
        ),
        (
            "tool_call_strict",
            [
                WallItem("tool_call_strict", f"t{i}", f"T{i}", 'CALL_TOOL{"tool":"x","args":{}}')
                for i in range(4)
            ],
        ),
        (
            "abstention_guard",
            [
                WallItem("abstention_guard", f"a{i}", f"Q{i}", "ABSTAIN[UNVERIFIED]")
                for i in range(4)
            ],
        ),
    ]

    stack = PatchStack(base_checksum=base_hash, total_model_params=total_params)
    for idx, (tname, supp) in enumerate(task_defs):
        cum = stack.cumulative_preservation_samples(base_samples, tok)
        plan = select_contrastive_subspace(
            {0: 1.0, 1: 5.0},
            {0: torch.ones(40), 1: torch.arange(40, dtype=torch.float32)},
            d_model=16, total_model_params=100_000, num_layers=1, neurons_per_layer=4,
            max_param_pct=1.0, exclude_neurons_by_layer=stack.occupied_neurons_by_layer(),
        )
        projs = collect_balanced_nullspace_projectors(
            model, plan, cum, tau_up=0.035, tau_down=0.18,
            domain_weights=STACK_DOMAIN_WEIGHTS if idx > 0 else None, device="cpu",
        )
        res = compile_rg_osc_patch(
            model, tok, supp, plan, projs, base_model_id="dummy/v1.4",
            config=CompileConfig(
                steps=2, lr=3e-4, warmup_steps=1, batch_size=2, micro_batch_size=1,
                rho_trust=0.14, beta_kl=0.0, use_nullspace=True,
                use_wrapper_aug=False, seed=42 + idx,
            ),
            device="cpu",
        )
        stack.install(model, task=tname, patch=res.patch, plan=plan, support_items=supp)

    # All 10 pairs must have 0.0% overlap
    patches = stack.patches
    for i in range(len(patches)):
        for j in range(i + 1, len(patches)):
            assert compute_patch_overlap_pct(patches[i], patches[j]) == 0.0

    # Double mid-stack uninstall: remove P2 & P4 -> bit-exact Base + P1 + P3 + P5
    stack.uninstall(model, "schema_transform")
    hash_p1_p3_p5 = stack.uninstall(model, "tool_call_strict")
    assert stack.revert_all(model) == base_hash

    apply_patch(model, patches[0], verify_base=True, verify_patched=False)
    apply_patch(model, patches[2], verify_base=False, verify_patched=False)
    apply_patch(model, patches[4], verify_base=False, verify_patched=False)
    assert compute_model_checksum(model) == hash_p1_p3_p5
