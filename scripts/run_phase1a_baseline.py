"""Phase 1A: Unedited Baseline & Zero-Gradient MIT WSP Exp 8 Reproduction."""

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
    BenchmarkReport,
    IFEvalSummary,
    PerplexityResult,
    compute_wikitext_perplexity,
    evaluate_benchmark_with_paraphrase,
    load_gsm8k,
    load_math500,
    load_wikitext2_texts,
    load_wsp_dev_practice_prompts,
    run_ifeval_checks,
)
from rg_osc.eval.scorecard import format_scorecard_markdown
from rg_osc.methods.wsp import WSPConfig, build_wsp_patch
from rg_osc.model_loader import load_model_and_tokenizer
from rg_osc.weights import (
    apply_patch,
    compute_model_checksum,
    load_patch,
    revert_patch,
    save_patch,
)


def _peak_vram_mb() -> float:
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
    return 0.0


def _run_eval_suite(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    *,
    math_problems: Any,
    gsm_problems: Any,
    wiki_texts: list[str],
    batch_size: int,
    max_new_tokens: int,
    trace_dir: Path,
) -> dict[str, Any]:
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    math_report: BenchmarkReport = evaluate_benchmark_with_paraphrase(
        model,
        tokenizer,
        math_problems,
        benchmark="math500",
        batch_size=batch_size,
        max_new_tokens=max_new_tokens,
        enable_thinking=True,
        trace_dir=trace_dir,
    )
    gsm_report: BenchmarkReport = evaluate_benchmark_with_paraphrase(
        model,
        tokenizer,
        gsm_problems,
        benchmark="gsm8k",
        batch_size=batch_size,
        max_new_tokens=max_new_tokens,
        enable_thinking=True,
        trace_dir=trace_dir,
    )
    ppl_res: PerplexityResult = compute_wikitext_perplexity(
        model, tokenizer, wiki_texts, max_length=512, stride=512
    )
    ifeval_res: IFEvalSummary = run_ifeval_checks(
        model, tokenizer, max_new_tokens=256, enable_thinking=False
    )
    wall_sec = time.perf_counter() - t0
    peak_vram = _peak_vram_mb()

    total_tokens = (
        math_report.standard.total_generated_tokens
        + math_report.paraphrase.total_generated_tokens
        + gsm_report.standard.total_generated_tokens
        + gsm_report.paraphrase.total_generated_tokens
    )
    gen_time = (
        math_report.standard.wall_time_sec
        + math_report.paraphrase.wall_time_sec
        + gsm_report.standard.wall_time_sec
        + gsm_report.paraphrase.wall_time_sec
    )
    return {
        "math500": asdict(math_report),
        "gsm8k": asdict(gsm_report),
        "wikitext2_ppl": asdict(ppl_res),
        "ifeval": {
            "pass_rate": ifeval_res.pass_rate,
            "passed_count": ifeval_res.passed_count,
            "total_count": ifeval_res.total_count,
        },
        "timing": {
            "suite_wall_sec": wall_sec,
            "gen_wall_sec": gen_time,
            "total_generated_tokens": total_tokens,
            "overall_tokens_per_sec": total_tokens / max(gen_time, 1e-6),
            "peak_vram_mb": peak_vram,
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RG-OSC Phase 1A Baseline & WSP Reproduction")
    parser.add_argument("--model-id", default="Qwen/Qwen3.5-0.8B")
    parser.add_argument("--dev-slice", type=int, default=50)
    parser.add_argument("--full", action="store_true", help="Run full MATH-500 and GSM8K test sets")
    parser.add_argument("--batch-size", type=int, default=50)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--layers", default="15,19", help="Comma-separated layer indices for WSP")
    parser.add_argument("--top-k", type=int, default=64)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--practice-count", type=int, default=16)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/phase1a"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    limit: int | None = None if args.full else args.dev_slice
    slice_label = "full" if args.full else f"dev-slice={args.dev_slice}"
    layers = tuple(int(x.strip()) for x in args.layers.split(",") if x.strip())

    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Phase 1A] Loading {args.model_id} in bf16 on CUDA...")
    model, tokenizer = load_model_and_tokenizer(args.model_id, device="cuda", dtype=torch.bfloat16)
    base_hash = compute_model_checksum(model)
    print(f"[Phase 1A] Base model SHA-256: {base_hash[:16]}...")

    math_problems = load_math500(limit=limit)
    gsm_problems = load_gsm8k(limit=limit, split="test")
    wiki_texts = load_wikitext2_texts(max_chars=24000)

    print(
        f"[Step A] Evaluating unedited baseline ({len(math_problems)} MATH-500, "
        f"{len(gsm_problems)} GSM8K x 2 templates, WikiText-2, IFEval)..."
    )
    step_a = _run_eval_suite(
        model,
        tokenizer,
        math_problems=math_problems,
        gsm_problems=gsm_problems,
        wiki_texts=wiki_texts,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        trace_dir=args.output_dir / "traces_baseline",
    )

    print(
        f"[Step B] Building Zero-Gradient WSP patch on {args.practice_count} disjoint practice "
        f"prompts (layers={layers}, top_k={args.top_k}, alpha={args.alpha})..."
    )
    practice = load_wsp_dev_practice_prompts(count=args.practice_count)
    wsp_cfg = WSPConfig(
        layers=layers,
        top_k_cols=args.top_k,
        alpha=args.alpha,
        max_new_tokens=args.max_new_tokens,
        batch_size=min(args.batch_size, 16),
        enable_thinking=True,
    )
    t_wsp = time.perf_counter()
    patch, diag = build_wsp_patch(
        model,
        tokenizer,
        practice,
        base_model_id=args.model_id,
        config=wsp_cfg,
    )
    wsp_build_sec = time.perf_counter() - t_wsp

    patch_dir = args.output_dir / "wsp_patch"
    save_patch(patch, patch_dir)
    reloaded = load_patch(patch_dir)

    # Verify apply -> bit-exact rollback -> re-apply
    apply_patch(model, reloaded, verify_base=True, verify_patched=True)
    reverted_hash = revert_patch(model, reloaded, verify_reverted=True)
    assert reverted_hash == base_hash, "Bit-exact rollback verification failed!"
    apply_patch(model, reloaded, verify_base=True, verify_patched=True)
    mod_cnt = reloaded.manifest.modified_param_count
    mod_pct = reloaded.manifest.modified_param_pct
    print(
        f"[Step B] Patch saved to {patch_dir} | modified={mod_cnt:,} "
        f"({mod_pct:.5f}%) | rollback=BIT-EXACT"
    )

    print("[Step B] Re-evaluating exact same slice with WSP patch applied...")
    step_b = _run_eval_suite(
        model,
        tokenizer,
        math_problems=math_problems,
        gsm_problems=gsm_problems,
        wiki_texts=wiki_texts,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        trace_dir=args.output_dir / "traces_wsp",
    )

    patch_summary = {
        "layers": list(layers),
        "top_k_cols": args.top_k,
        "alpha": args.alpha,
        "modified_param_count": mod_cnt,
        "total_model_params": reloaded.manifest.total_model_params,
        "modified_param_pct": mod_pct,
        "num_looping": diag.num_traces_with_loops,
        "num_clean": diag.num_practice - diag.num_traces_with_loops,
        "partition_mode": diag.contrast_mode,
        "rollback_verified": reverted_hash == base_hash,
        "wsp_build_sec": wsp_build_sec,
    }

    scorecard_md = format_scorecard_markdown(
        model_id=args.model_id,
        slice_label=slice_label,
        base=step_a,
        wsp=step_b,
        patch_summary=patch_summary,
    )
    (args.output_dir / "scorecard.md").write_text(scorecard_md, encoding="utf-8")
    (args.output_dir / "scorecard.json").write_text(
        json.dumps(
            {
                "model_id": args.model_id,
                "slice": slice_label,
                "baseline": step_a,
                "wsp": step_b,
                "patch_summary": patch_summary,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print("\n" + scorecard_md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
