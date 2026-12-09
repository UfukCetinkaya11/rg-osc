"""Offline unit tests for Phase 1B methods (loop-span, presence penalty, ICL-WSP, Walls)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch import nn

from rg_osc.eval.decoding import PresencePenaltyLogitsProcessor
from rg_osc.eval.wall_benchmarks import (
    build_policy_override_split,
    build_schema_transform_split,
    compute_paraphrase_retention,
    format_wall_prompt,
    grade_wall_output,
)
from rg_osc.methods.icl_wsp import compute_icl_down_proj_delta
from rg_osc.methods.wsp_math import detect_token_loop_spans
from rg_osc.weights import (
    apply_patch,
    build_patch,
    compute_model_checksum,
    load_patch,
    revert_patch,
    save_patch,
)


def test_detect_token_loop_spans_clean_and_looping() -> None:
    clean_ids = list(range(1, 60))
    healthy, looping = detect_token_loop_spans(clean_ids, ngram_size=12, healthy_window=40)
    assert healthy == list(range(40))
    assert looping == []

    # 30 healthy tokens followed by a 12-token loop repeated 3 times
    prefix = list(range(100, 130))
    cycle = list(range(500, 512))
    seq = prefix + cycle * 3
    h_pos, l_pos = detect_token_loop_spans(seq, ngram_size=12, healthy_window=128)
    # First repeat onset is at index 42 (30 + 12)
    assert h_pos == list(range(42))
    assert l_pos[0] == 42
    assert len(l_pos) == 24


def test_presence_penalty_applies_only_to_generated_tokens() -> None:
    proc = PresencePenaltyLogitsProcessor(penalty=1.5, prompt_len=3)
    # Prompt tokens: [1, 2, 3], Generated tokens: [4, 5, 4]
    input_ids = torch.tensor([[1, 2, 3, 4, 5, 4]], dtype=torch.long)
    scores = torch.zeros((1, 8), dtype=torch.float32)

    out = proc(input_ids, scores)  # type: ignore[arg-type]
    # Prompt tokens 1, 2, 3 must be untouched; generated tokens 4, 5 penalized once by 1.5
    assert float(out[0, 1].item()) == 0.0
    assert float(out[0, 2].item()) == 0.0
    assert float(out[0, 3].item()) == 0.0
    assert float(out[0, 4].item()) == pytest.approx(-1.5)
    assert float(out[0, 5].item()) == pytest.approx(-1.5)
    assert float(out[0, 6].item()) == 0.0


def test_icl_down_proj_delta_injects_task_vector_and_reverts_bit_exact(tmp_path: Path) -> None:
    torch.manual_seed(11)

    class _TinyMLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.down_proj = nn.Linear(48, 16, bias=False)

    class _TinyBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mlp = _TinyMLP()

    class _TinyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_TinyBlock()])

    model = _TinyModel().to(dtype=torch.bfloat16)
    base_hash = compute_model_checksum(model)
    w = dict(model.named_parameters())["layers.0.mlp.down_proj.weight"]

    v = torch.randn(16, dtype=torch.float32)
    a = torch.randn(48, dtype=torch.float32)
    delta, cols = compute_icl_down_proj_delta(w, v, a, top_k_cols=8, scale=0.5)
    assert len(cols) == 8

    # Exact rank-1 injection property: delta @ a == 0.5 * v in float32
    injected = torch.matmul(delta, a)
    assert torch.allclose(injected, 0.5 * v, atol=1e-4)

    patch = build_patch(
        model,
        {"layers.0.mlp.down_proj.weight": delta},
        base_model_id="dummy/icl-wsp",
    )
    save_patch(patch, tmp_path / "icl")
    reloaded = load_patch(tmp_path / "icl")
    apply_patch(model, reloaded, verify_base=True, verify_patched=True)
    reverted = revert_patch(model, reloaded, verify_reverted=True)
    assert reverted == base_hash


def test_wall_a_splits_graders_and_paraphrase_retention() -> None:
    schema = build_schema_transform_split(16, 60)
    assert len(schema.support) == 16 and len(schema.test) == 60
    assert {x.item_id for x in schema.support}.isdisjoint({x.item_id for x in schema.test})

    ex = schema.test[0]
    assert grade_wall_output("schema_transform", ex.gold_output, ex.gold_output)
    assert not grade_wall_output(
        "schema_transform", '{"code": "WRONG", "tier": "NO"}', ex.gold_output
    )

    policy = build_policy_override_split(16, 60)
    assert len(policy.support) == 16 and len(policy.test) == 60
    p_ex = policy.test[0]
    assert grade_wall_output("policy_override", p_ex.gold_output, p_ex.gold_output)
    assert not grade_wall_output("policy_override", "UNKNOWN_CODE", p_ex.gold_output)

    # Distinct prompt formats across Std and Para-1..3
    prompts = {format_wall_prompt(ex, v) for v in ("Std", "Para-1", "Para-2", "Para-3")}
    assert len(prompts) == 4

    # Paraphrase retention ratio
    assert compute_paraphrase_retention(0.8, [0.4, 0.4, 0.4]) == pytest.approx(0.5)
    assert compute_paraphrase_retention(0.0, [0.5, 0.5, 0.5]) == 0.0
