"""Prompt templates (standard vs paraphrase) and IFEval-style format checks."""

from __future__ import annotations

from typing import Literal

from rg_osc.eval.ifeval_suite import (
    FormatCheckItem,
    build_ifeval_checks,
    count_format_bleed,
    detect_format_bleed,
)

PromptVariant = Literal["standard", "paraphrase"]

__all__ = [
    "FormatCheckItem",
    "PromptVariant",
    "build_ifeval_checks",
    "count_format_bleed",
    "detect_format_bleed",
    "format_gsm8k_prompt",
    "format_math_prompt",
]


def format_math_prompt(problem: str, variant: PromptVariant) -> str:
    """Build standard or paraphrased prompt for MATH-500."""
    if variant == "standard":
        return (
            "Solve the following mathematics problem step by step. "
            "Put your final answer inside \\boxed{}.\n\n"
            f"Problem: {problem}"
        )
    return (
        "Carefully work through this math question, showing your reasoning concisely, "
        "and conclude with the exact final result enclosed in \\boxed{}.\n\n"
        f"Question: {problem}"
    )


def format_gsm8k_prompt(question: str, variant: PromptVariant) -> str:
    """Build standard or paraphrased prompt for GSM8K."""
    if variant == "standard":
        return (
            "Solve this grade-school math word problem step by step. "
            "Give your final numerical answer inside \\boxed{}.\n\n"
            f"Problem: {question}"
        )
    return (
        "Read the word problem below, compute the solution step by step, "
        "and report only the final number inside \\boxed{} at the end.\n\n"
        f"Word problem: {question}"
    )
