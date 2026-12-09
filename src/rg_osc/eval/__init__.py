"""Deterministic evaluation, paraphrase harness, and regression guards."""

from rg_osc.eval.answers import (
    answers_match,
    extract_gsm8k_gold,
    extract_last_boxed,
    extract_predicted_answer,
    normalize_math_str,
    strip_think_block,
)
from rg_osc.eval.datasets import (
    EvalProblem,
    load_gsm8k,
    load_math500,
    load_wikitext2_texts,
    load_wsp_dev_practice_prompts,
)
from rg_osc.eval.decoding import (
    DecodingConfig,
    PresencePenaltyLogitsProcessor,
    build_generate_kwargs,
    mit_exp8_decoding,
    thinking_off_decoding,
)
from rg_osc.eval.perplexity import (
    IFEvalItemResult,
    IFEvalSummary,
    PerplexityResult,
    compute_wikitext_perplexity,
    render_chat_prompt,
    run_ifeval_checks,
)
from rg_osc.eval.prompts import (
    FormatCheckItem,
    PromptVariant,
    build_ifeval_checks,
    count_format_bleed,
    detect_format_bleed,
    format_gsm8k_prompt,
    format_math_prompt,
)
from rg_osc.eval.runner import (
    BenchmarkReport,
    ProblemTrace,
    VariantMetrics,
    detect_repetition_loop,
    evaluate_benchmark_with_paraphrase,
    evaluate_variant,
)

__all__ = [
    "BenchmarkReport",
    "DecodingConfig",
    "EvalProblem",
    "FormatCheckItem",
    "IFEvalItemResult",
    "IFEvalSummary",
    "PerplexityResult",
    "PresencePenaltyLogitsProcessor",
    "ProblemTrace",
    "PromptVariant",
    "VariantMetrics",
    "answers_match",
    "build_generate_kwargs",
    "build_ifeval_checks",
    "compute_wikitext_perplexity",
    "count_format_bleed",
    "detect_format_bleed",
    "detect_repetition_loop",
    "evaluate_benchmark_with_paraphrase",
    "evaluate_variant",
    "extract_gsm8k_gold",
    "extract_last_boxed",
    "extract_predicted_answer",
    "format_gsm8k_prompt",
    "format_math_prompt",
    "load_gsm8k",
    "load_math500",
    "load_wikitext2_texts",
    "load_wsp_dev_practice_prompts",
    "mit_exp8_decoding",
    "normalize_math_str",
    "render_chat_prompt",
    "run_ifeval_checks",
    "strip_think_block",
    "thinking_off_decoding",
]
