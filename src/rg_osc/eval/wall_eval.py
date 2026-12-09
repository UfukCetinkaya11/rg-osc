"""Shared Wall A/B evaluation and general regression check helpers."""

from __future__ import annotations

from typing import Any

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from rg_osc.eval import (
    compute_wikitext_perplexity,
    evaluate_variant,
    run_ifeval_checks,
    thinking_off_decoding,
)
from rg_osc.eval.wall_benchmarks import (
    WALL_VARIANTS,
    WallItem,
    compute_paraphrase_retention,
    grade_wall_output,
    render_wall_chat_prompt,
)


def eval_wall_items(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    items: list[WallItem],
    *,
    few_shot: list[WallItem] | None,
    batch_size: int,
    max_new_tokens: int,
) -> dict[str, float]:
    """Evaluate a Wall A/B task across Std and Para-1..3 and return Retention."""
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    device = next(model.parameters()).device

    acc_by_var: dict[str, float] = {}
    model.eval()  # type: ignore[no-untyped-call]
    for variant in WALL_VARIANTS:
        correct = 0
        with torch.no_grad():
            for start in range(0, len(items), batch_size):
                batch = items[start : start + batch_size]
                rendered = [
                    render_wall_chat_prompt(
                        tokenizer, it, variant, few_shot_examples=few_shot, enable_thinking=False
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
                    txt = str(tokenizer.decode(gen[i, p_len:], skip_special_tokens=True))
                    if grade_wall_output(it.task, txt, it.gold_output):
                        correct += 1
        acc_by_var[variant] = correct / max(len(items), 1)

    paras = [acc_by_var["Para-1"], acc_by_var["Para-2"], acc_by_var["Para-3"]]
    return {
        "Std": acc_by_var["Std"],
        "Para-1": acc_by_var["Para-1"],
        "Para-2": acc_by_var["Para-2"],
        "Para-3": acc_by_var["Para-3"],
        "MeanPara": sum(paras) / 3.0,
        "Retention": compute_paraphrase_retention(acc_by_var["Std"], paras),
    }


def eval_regression_suite(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    *,
    wiki_texts: list[str],
    gsm_dev: Any,
    batch_size: int,
) -> dict[str, float]:
    """Run WikiText-2 PPL, GSM8K dev-slice, and IFEval regression guards."""
    ppl = compute_wikitext_perplexity(model, tokenizer, wiki_texts).perplexity
    gsm_m, _ = evaluate_variant(
        model,
        tokenizer,
        gsm_dev,
        benchmark="gsm8k",
        variant="standard",
        batch_size=batch_size,
        decoding=thinking_off_decoding(max_new_tokens=512, seed=0),
    )
    ifeval = run_ifeval_checks(model, tokenizer, max_new_tokens=256, enable_thinking=False)
    return {
        "ppl": ppl,
        "gsm8k_acc": gsm_m.accuracy,
        "ifeval_rate": ifeval.pass_rate,
    }


def eval_regression_suite_with_diagnostics(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    *,
    wiki_texts: list[str],
    gsm_dev: Any,
    batch_size: int,
    base_gsm_passed: set[str] | None = None,
    base_if_passed: set[str] | None = None,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Run regression guards and capture passed IDs + up to 2 failure diagnostics each."""
    ppl = compute_wikitext_perplexity(model, tokenizer, wiki_texts).perplexity
    gsm_m, gsm_traces = evaluate_variant(
        model,
        tokenizer,
        gsm_dev,
        benchmark="gsm8k",
        variant="standard",
        batch_size=batch_size,
        decoding=thinking_off_decoding(max_new_tokens=512, seed=0),
    )
    ifeval = run_ifeval_checks(model, tokenizer, max_new_tokens=256, enable_thinking=False)

    gsm_passed = {t.item_id for t in gsm_traces if t.correct}
    if_passed = {it.check_id for it in ifeval.items if it.passed}

    gsm_fails = [
        t
        for t in gsm_traces
        if (not t.correct) and (base_gsm_passed is None or t.item_id in base_gsm_passed)
    ]
    if not gsm_fails:
        gsm_fails = [t for t in gsm_traces if not t.correct]

    if_fails = [
        it
        for it in ifeval.items
        if (not it.passed) and (base_if_passed is None or it.check_id in base_if_passed)
    ]
    if not if_fails:
        if_fails = [it for it in ifeval.items if not it.passed]

    diag: dict[str, Any] = {
        "gsm_passed_ids": sorted(gsm_passed),
        "if_passed_ids": sorted(if_passed),
        "gsm_failures": [
            {
                "item_id": t.item_id,
                "gold": t.gold_answer,
                "pred": t.predicted_answer,
                "snippet": t.raw_output.replace("\n", " ")[:180],
            }
            for t in gsm_fails[:2]
        ],
        "ifeval_failures": [
            {
                "check_id": it.check_id,
                "snippet": it.output.replace("\n", " ")[:180],
            }
            for it in if_fails[:2]
        ],
    }
    metrics = {
        "ppl": ppl,
        "gsm8k_acc": gsm_m.accuracy,
        "ifeval_rate": ifeval.pass_rate,
        "format_bleed_count": float(ifeval.format_bleed_count),
    }
    return metrics, diag
