"""Phase 1B Goal 2: Failure Wall Benchmarks (Wall A Paraphrase Collapse & Wall B)."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
from transformers import AutoConfig, PreTrainedModel, PreTrainedTokenizerBase

from rg_osc.eval import (
    compute_wikitext_perplexity,
    evaluate_variant,
    load_gsm8k,
    load_math500,
    load_wikitext2_texts,
    render_chat_prompt,
    thinking_off_decoding,
)
from rg_osc.eval.scorecard import format_walls_markdown
from rg_osc.eval.wall_benchmarks import (
    WALL_VARIANTS,
    WallItem,
    WallTaskSplit,
    build_gsm8k_strict_split,
    build_policy_override_split,
    build_schema_transform_split,
    compute_paraphrase_retention,
    format_wall_prompt,
    grade_wall_output,
)
from rg_osc.methods.icl_wsp import ICLWSPConfig, build_icl_wsp_patch
from rg_osc.model_loader import configure_hf_env, load_model_and_tokenizer, resolve_hf_token
from rg_osc.weights import (
    apply_patch,
    compute_model_checksum,
    load_patch,
    revert_patch,
    save_patch,
)


def _check_gemma3_access() -> str:
    """Check if google/gemma-3-270m-it is accessible without failing if gated."""
    configure_hf_env()
    try:
        _ = AutoConfig.from_pretrained("google/gemma-3-270m-it", token=resolve_hf_token())
        return "ACCESSIBLE"
    except Exception as exc:  # noqa: BLE001
        return f"UNAVAILABLE ({type(exc).__name__}: gated or no token)"


def _eval_wall_condition(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    items: list[WallItem],
    *,
    few_shot: list[WallItem] | None,
    batch_size: int,
    max_new_tokens: int,
) -> dict[str, Any]:
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    device = next(model.parameters()).device

    acc_by_variant: dict[str, float] = {}
    trunc_by_variant: dict[str, float] = {}

    model.eval()  # type: ignore[no-untyped-call]
    for variant in WALL_VARIANTS:
        correct = 0
        trunc = 0
        with torch.no_grad():
            for start in range(0, len(items), batch_size):
                batch = items[start : start + batch_size]
                rendered = [
                    render_chat_prompt(
                        tokenizer,
                        format_wall_prompt(it, variant, few_shot_examples=few_shot),
                        enable_thinking=False,
                    )
                    for it in batch
                ]
                enc = tokenizer(rendered, return_tensors="pt", padding=True).to(device)
                p_len = int(enc["input_ids"].shape[1])
                gen = model.generate(  # type: ignore[operator]
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                )
                for i, it in enumerate(batch):
                    sl = gen[i, p_len:].detach().cpu()
                    eos_id = tokenizer.eos_token_id
                    hit_eos = bool(eos_id is not None and (sl == eos_id).any().item())
                    if not hit_eos and sl.numel() >= max_new_tokens:
                        trunc += 1
                    txt = str(tokenizer.decode(sl, skip_special_tokens=True))
                    if grade_wall_output(it.task, txt, it.gold_output):
                        correct += 1
        n = max(len(items), 1)
        acc_by_variant[variant] = correct / n
        trunc_by_variant[variant] = trunc / n

    para_accs = [acc_by_variant["Para-1"], acc_by_variant["Para-2"], acc_by_variant["Para-3"]]
    return {
        "Std": acc_by_variant["Std"],
        "Para-1": acc_by_variant["Para-1"],
        "Para-2": acc_by_variant["Para-2"],
        "Para-3": acc_by_variant["Para-3"],
        "MeanPara": sum(para_accs) / 3.0,
        "Retention": compute_paraphrase_retention(acc_by_variant["Std"], para_accs),
        "TruncStd": trunc_by_variant["Std"],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 1B Failure Wall Benchmarks")
    parser.add_argument("--model-id", default="Qwen/Qwen3.5-0.8B")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--wall-b-slice", type=int, default=32)
    parser.add_argument("--layers", default="12,14,16,18")
    parser.add_argument("--top-k", type=int, default=32)
    parser.add_argument("--scale", type=float, default=0.5)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/phase1b"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    layers = tuple(int(x.strip()) for x in args.layers.split(",") if x.strip())
    t_total = time.perf_counter()

    gemma_status = _check_gemma3_access()
    print(f"[Phase 1B-2] google/gemma-3-270m-it check: {gemma_status}")
    print(f"[Phase 1B-2] Loading {args.model_id} in bf16 on CUDA...")
    model, tokenizer = load_model_and_tokenizer(args.model_id, device="cuda", dtype=torch.bfloat16)
    base_hash = compute_model_checksum(model)
    wiki_texts = load_wikitext2_texts(max_chars=24000)
    base_ppl = compute_wikitext_perplexity(model, tokenizer, wiki_texts).perplexity

    splits: list[tuple[WallTaskSplit, int]] = [
        (build_schema_transform_split(16, 60), 64),
        (build_policy_override_split(16, 60), 32),
        (build_gsm8k_strict_split(16, 60), 512),
    ]

    wall_a_results: dict[str, dict[str, Any]] = {}
    gsm_patch_dir: Path | None = None

    for split, max_toks in splits:
        print(f"[Wall A] Evaluating task '{split.task}' (16 support, 60 test x 4 templates)...")
        zero_res = _eval_wall_condition(
            model, tokenizer, split.test, few_shot=None,
            batch_size=args.batch_size, max_new_tokens=max_toks,
        )
        icl_res = _eval_wall_condition(
            model, tokenizer, split.test, few_shot=split.support[:8],
            batch_size=args.batch_size, max_new_tokens=max_toks,
        )

        cfg = ICLWSPConfig(
            layers=layers, top_k_cols=args.top_k, num_shots=8,
            scale=args.scale, enable_thinking=False,
        )
        patch, diag = build_icl_wsp_patch(
            model, tokenizer, split.support, base_model_id=args.model_id, config=cfg
        )
        pdir = args.output_dir / f"icl_wsp_{split.task}"
        save_patch(patch, pdir)
        reloaded = load_patch(pdir)
        assert reloaded.manifest.modified_param_pct < 0.5, "ICL-WSP exceeded 0.5% weight budget!"
        if split.task == "gsm8k_strict":
            gsm_patch_dir = pdir

        apply_patch(model, reloaded, verify_base=True, verify_patched=True)
        wsp_res = _eval_wall_condition(
            model, tokenizer, split.test, few_shot=None,
            batch_size=args.batch_size, max_new_tokens=max_toks,
        )
        wsp_ppl = compute_wikitext_perplexity(model, tokenizer, wiki_texts).perplexity
        reverted = revert_patch(model, reloaded, verify_reverted=True)
        assert reverted == base_hash, f"Rollback failed on {split.task}!"

        wall_a_results[split.task] = {
            "zero_shot": zero_res,
            "icl_8shot": icl_res,
            "icl_wsp": wsp_res,
            "patch_pct": reloaded.manifest.modified_param_pct,
            "modified_params": reloaded.manifest.modified_param_count,
            "wsp_ppl": wsp_ppl,
            "rollback_verified": reverted == base_hash,
            "diagnostics": asdict(diag),
        }

    # Wall B: Non-Looping Capability Creation on GSM8K & MATH-500 dev slice
    print(f"[Wall B] Evaluating non-thinking GSM8K & MATH-500 (slice={args.wall_b_slice})...")
    dec_off = thinking_off_decoding(max_new_tokens=1024, seed=0)
    gsm_b = load_gsm8k(limit=args.wall_b_slice, split="test")
    math_b = load_math500(limit=args.wall_b_slice)

    b_gsm, _ = evaluate_variant(
        model, tokenizer, gsm_b, benchmark="gsm8k", variant="standard",
        batch_size=args.batch_size, decoding=dec_off,
    )
    b_math, _ = evaluate_variant(
        model, tokenizer, math_b, benchmark="math500", variant="standard",
        batch_size=args.batch_size, decoding=dec_off,
    )

    assert gsm_patch_dir is not None
    gsm_patch = load_patch(gsm_patch_dir)
    apply_patch(model, gsm_patch, verify_base=True, verify_patched=True)
    w_gsm, _ = evaluate_variant(
        model, tokenizer, gsm_b, benchmark="gsm8k", variant="standard",
        batch_size=args.batch_size, decoding=dec_off,
    )
    w_math, _ = evaluate_variant(
        model, tokenizer, math_b, benchmark="math500", variant="standard",
        batch_size=args.batch_size, decoding=dec_off,
    )
    revert_patch(model, gsm_patch, verify_reverted=True)

    wall_b_results = {
        "base": {"gsm8k": asdict(b_gsm), "math500": asdict(b_math)},
        "wsp": {"gsm8k": asdict(w_gsm), "math500": asdict(w_math)},
    }
    total_sec = time.perf_counter() - t_total

    md = format_walls_markdown(
        model_id=args.model_id,
        gemma_status=gemma_status,
        base_ppl=base_ppl,
        wall_a=wall_a_results,
        wall_b=wall_b_results,
        total_wall_sec=total_sec,
    )
    (args.output_dir / "walls_scorecard.md").write_text(md, encoding="utf-8")
    (args.output_dir / "walls_scorecard.json").write_text(
        json.dumps(
            {
                "model_id": args.model_id,
                "gemma_status": gemma_status,
                "base_ppl": base_ppl,
                "wall_a": wall_a_results,
                "wall_b": wall_b_results,
                "total_wall_sec": total_sec,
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
