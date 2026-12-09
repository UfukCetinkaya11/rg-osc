"""Phase 1B Goal 1: MIT Exp 8 Qwen3.5-0.8B Loop-Repair Reproduction."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from rg_osc.eval import (
    DecodingConfig,
    VariantMetrics,
    compute_wikitext_perplexity,
    evaluate_variant,
    load_gsm8k,
    load_math500,
    load_wikitext2_texts,
    load_wsp_dev_practice_prompts,
    mit_exp8_decoding,
    thinking_off_decoding,
)
from rg_osc.eval.scorecard import format_loop_repro_markdown
from rg_osc.methods.wsp import WSPConfig, build_wsp_patch
from rg_osc.model_loader import load_model_and_tokenizer
from rg_osc.weights import (
    apply_patch,
    compute_model_checksum,
    load_patch,
    revert_patch,
    save_patch,
)


def _run_pair(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    *,
    gsm_problems: Any,
    math_problems: Any,
    wiki_texts: list[str],
    decoding: DecodingConfig,
    batch_size: int,
    trace_dir: Path,
) -> dict[str, Any]:
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    gsm_m, _ = evaluate_variant(
        model,
        tokenizer,
        gsm_problems,
        benchmark="gsm8k",
        variant="standard",
        batch_size=batch_size,
        decoding=decoding,
        trace_path=trace_dir / "gsm8k.jsonl",
    )
    math_m, _ = evaluate_variant(
        model,
        tokenizer,
        math_problems,
        benchmark="math500",
        variant="standard",
        batch_size=batch_size,
        decoding=decoding,
        trace_path=trace_dir / "math500.jsonl",
    )
    ppl = compute_wikitext_perplexity(model, tokenizer, wiki_texts, max_length=512, stride=512)
    wall = time.perf_counter() - t0
    peak_vram = (
        torch.cuda.max_memory_allocated() / (1024.0 * 1024.0) if torch.cuda.is_available() else 0.0
    )
    return {
        "gsm8k": asdict(gsm_m),
        "math500": asdict(math_m),
        "wikitext2_ppl": asdict(ppl),
        "wall_sec": wall,
        "peak_vram_mb": peak_vram,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 1B MIT Exp 8 Loop-Repair Reproduction")
    parser.add_argument("--model-id", default="Qwen/Qwen3.5-0.8B")
    parser.add_argument("--dev-slice", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=4096)
    parser.add_argument("--practice-count", type=int, default=16)
    parser.add_argument("--layers", default="15,19")
    parser.add_argument("--top-k", type=int, default=64)
    parser.add_argument("--alphas", default="0.5,1.0,1.5")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/phase1b"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    layers = tuple(int(x.strip()) for x in args.layers.split(",") if x.strip())
    alphas = tuple(float(x.strip()) for x in args.alphas.split(",") if x.strip())

    print(f"[Phase 1B-1] Loading {args.model_id} in bf16 on CUDA...")
    model, tokenizer = load_model_and_tokenizer(args.model_id, device="cuda", dtype=torch.bfloat16)
    base_hash = compute_model_checksum(model)
    print(f"[Phase 1B-1] Base SHA-256: {base_hash[:16]}...")

    gsm_problems = load_gsm8k(limit=args.dev_slice, split="test")
    math_problems = load_math500(limit=args.dev_slice)
    wiki_texts = load_wikitext2_texts(max_chars=24000)

    print(f"[Ctrl] Evaluating unedited thinking=False control (dev-slice={args.dev_slice})...")
    ctrl_off = _run_pair(
        model,
        tokenizer,
        gsm_problems=gsm_problems,
        math_problems=math_problems,
        wiki_texts=wiki_texts,
        decoding=thinking_off_decoding(max_new_tokens=1024, seed=0),
        batch_size=args.batch_size,
        trace_dir=args.output_dir / "traces_thinking_off",
    )

    exp8_dec = mit_exp8_decoding(max_new_tokens=args.max_new_tokens, seed=0)
    print(f"[Base] Evaluating thinking=True MIT Exp 8 (max_new_tokens={args.max_new_tokens})...")
    base_on = _run_pair(
        model,
        tokenizer,
        gsm_problems=gsm_problems,
        math_problems=math_problems,
        wiki_texts=wiki_texts,
        decoding=exp8_dec,
        batch_size=args.batch_size,
        trace_dir=args.output_dir / "traces_thinking_on_base",
    )

    print(
        f"[WSP] Running Token-Level Loop-Onset Contrast & alpha sweep {alphas} "
        f"on {args.practice_count} disjoint practice prompts..."
    )
    practice = load_wsp_dev_practice_prompts(count=args.practice_count)
    wsp_cfg = WSPConfig(
        layers=layers,
        top_k_cols=args.top_k,
        alpha=1.0,
        max_new_tokens=args.max_new_tokens,
        batch_size=min(args.batch_size, args.practice_count),
        enable_thinking=True,
        decoding=exp8_dec,
    )
    t_wsp = time.perf_counter()
    patch, diag = build_wsp_patch(
        model,
        tokenizer,
        practice,
        base_model_id=args.model_id,
        config=wsp_cfg,
        alpha_grid=alphas,
    )
    wsp_build_sec = time.perf_counter() - t_wsp

    patch_dir = args.output_dir / "wsp_loop_patch"
    save_patch(patch, patch_dir)
    reloaded = load_patch(patch_dir)

    apply_patch(model, reloaded, verify_base=True, verify_patched=True)
    reverted_hash = revert_patch(model, reloaded, verify_reverted=True)
    assert reverted_hash == base_hash, "Bit-exact rollback failed!"
    apply_patch(model, reloaded, verify_base=True, verify_patched=True)
    print(
        f"[WSP] Saved patch to {patch_dir} | alpha={diag.selected_alpha} | "
        f"modified={reloaded.manifest.modified_param_count:,} "
        f"({reloaded.manifest.modified_param_pct:.5f}%) | rollback=BIT-EXACT"
    )

    print("[WSP] Re-evaluating exact same dev-slice with WSP loop-repair patch...")
    wsp_on = _run_pair(
        model,
        tokenizer,
        gsm_problems=gsm_problems,
        math_problems=math_problems,
        wiki_texts=wiki_texts,
        decoding=exp8_dec,
        batch_size=args.batch_size,
        trace_dir=args.output_dir / "traces_thinking_on_wsp",
    )

    # Revert back cleanly before exit
    revert_patch(model, reloaded, verify_reverted=True)

    # Silence unused import check for VariantMetrics if needed
    _ = VariantMetrics
    audit = {
        "contrast_mode": diag.contrast_mode,
        "num_practice": diag.num_practice,
        "num_traces_with_loops": diag.num_traces_with_loops,
        "num_loop_tokens": diag.num_loop_tokens,
        "num_healthy_tokens": diag.num_healthy_tokens,
        "selected_alpha": diag.selected_alpha,
        "alpha_sweep": [asdict(e) for e in diag.alpha_sweep],
        "layers": list(layers),
        "top_k_cols": args.top_k,
        "modified_param_count": reloaded.manifest.modified_param_count,
        "modified_param_pct": reloaded.manifest.modified_param_pct,
        "rollback_verified": reverted_hash == base_hash,
        "wsp_build_sec": wsp_build_sec,
    }
    md = format_loop_repro_markdown(
        model_id=args.model_id,
        dev_slice=args.dev_slice,
        ctrl_off=ctrl_off,
        base_on=base_on,
        wsp_on=wsp_on,
        audit=audit,
    )
    (args.output_dir / "loop_repro_scorecard.md").write_text(md, encoding="utf-8")
    (args.output_dir / "loop_repro_scorecard.json").write_text(
        json.dumps(
            {
                "model_id": args.model_id,
                "dev_slice": args.dev_slice,
                "thinking_off_control": ctrl_off,
                "thinking_on_base": base_on,
                "thinking_on_wsp": wsp_on,
                "audit": audit,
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
