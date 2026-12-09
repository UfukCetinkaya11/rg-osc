"""Diagnose exact GSM8K(64) items flipped by Phase 3B +P1..P5 stack on Qwen/Qwen3.5-4B."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from rg_osc.eval import (
    detect_format_bleed,
    evaluate_variant,
    load_gsm8k,
    thinking_off_decoding,
)
from rg_osc.model_loader import load_model_and_tokenizer
from rg_osc.rg_osc import PatchStack
from rg_osc.weights import compute_model_checksum, load_patch


def _classify_failure(raw_output: str, truncated: bool) -> str:
    bleed = detect_format_bleed(raw_output)
    if bleed:
        return f"format_bleed({','.join(bleed)})"
    if truncated:
        return "truncation"
    return "arithmetic_or_reasoning"


def main() -> int:
    model_id = "Qwen/Qwen3.5-4B"
    p3b_dir = Path("artifacts/phase3b/stack_rgosc")
    out_dir = Path("artifacts/phase4a")
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[Diag P5] Loading {model_id} in bf16 on CUDA...")
    model, tok = load_model_and_tokenizer(model_id, device="cuda", dtype=torch.bfloat16)
    base_hash = compute_model_checksum(model)
    gsm64 = load_gsm8k(limit=64, split="test")
    dec = thinking_off_decoding(max_new_tokens=512, seed=0)

    base_m, base_traces = evaluate_variant(
        model, tok, gsm64, benchmark="gsm8k", variant="standard", batch_size=32, decoding=dec
    )

    patch_names = [
        ("policy_override", "rg_osc_step1_policy_override"),
        ("schema_transform", "rg_osc_step2_schema_transform"),
        ("gsm8k_strict", "rg_osc_step3_gsm8k_strict"),
        ("tool_call_strict", "rg_osc_step4_tool_call_strict"),
        ("abstention_guard", "rg_osc_step5_abstention_guard"),
    ]
    stack = PatchStack(base_hash, sum(p.numel() for p in model.parameters()))
    for tname, folder in patch_names:
        patch = load_patch(p3b_dir / folder)
        stack.install(model, task=tname, patch=patch, plan=None, support_items=[])

    p5_m, p5_traces = evaluate_variant(
        model, tok, gsm64, benchmark="gsm8k", variant="standard", batch_size=32, decoding=dec
    )
    assert stack.revert_all(model) == base_hash, "Bit-exact rollback failed!"

    flipped_neg: list[dict[str, Any]] = []
    flipped_pos: list[dict[str, Any]] = []
    for bt, pt in zip(base_traces, p5_traces, strict=True):
        if bt.correct and not pt.correct:
            flipped_neg.append(
                {
                    "item_id": bt.item_id,
                    "gold": bt.gold_answer,
                    "base_pred": bt.predicted_answer,
                    "p5_pred": pt.predicted_answer,
                    "category": _classify_failure(pt.raw_output, pt.truncated),
                    "p5_truncated": pt.truncated,
                    "p5_tokens": pt.generated_tokens,
                    "p5_snippet": pt.raw_output.replace("\n", " ")[:280],
                }
            )
        elif (not bt.correct) and pt.correct:
            flipped_pos.append(
                {"item_id": bt.item_id, "gold": bt.gold_answer, "p5_pred": pt.predicted_answer}
            )

    lines = [
        f"# Phase 4A — P5 (`abstention_guard`) GSM8K(64) Drift Diagnostic on `{model_id}`",
        (
            f"- Base GSM8K(64): `{base_m.correct}/64 ({100*base_m.accuracy:.1f}%)` | "
            f"`+P1..P5` GSM8K(64): `{p5_m.correct}/64 ({100*p5_m.accuracy:.1f}%)` | "
            f"Net delta: `{100*(p5_m.accuracy - base_m.accuracy):+.1f}pp`"
        ),
        (
            f"- Flipped Base-Correct -> Patched-Wrong: `{len(flipped_neg)}` | "
            f"Flipped Base-Wrong -> Patched-Correct: `{len(flipped_pos)}`"
        ),
        "",
        "## Items Flipped From Correct (Base) to Incorrect (`+P1..P5`)",
        "",
    ]
    for rec in flipped_neg:
        lines.append(
            f"- **`{rec['item_id']}`** | gold=`{rec['gold']}` | pred=`{rec['p5_pred']}` | "
            f"category=`{rec['category']}` | toks=`{rec['p5_tokens']}`"
        )
        lines.append(f"  - snippet: `{rec['p5_snippet']}`")

    md = "\n".join(lines) + "\n"
    (out_dir / "p5_gsm8k_diagnostic.md").write_text(md, encoding="utf-8")
    (out_dir / "p5_gsm8k_diagnostic.json").write_text(
        json.dumps(
            {
                "base_acc": base_m.accuracy,
                "p5_acc": p5_m.accuracy,
                "flipped_neg": flipped_neg,
                "flipped_pos": flipped_pos,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print("\n" + md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
