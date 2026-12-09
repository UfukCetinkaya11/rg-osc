"""Fast, batched, reproducible evaluation runner with paraphrase & trace logging."""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn
from transformers import PreTrainedTokenizerBase

from rg_osc.eval.answers import answers_match, extract_predicted_answer
from rg_osc.eval.datasets import EvalProblem
from rg_osc.eval.decoding import DecodingConfig, build_generate_kwargs
from rg_osc.eval.perplexity import render_chat_prompt
from rg_osc.eval.prompts import PromptVariant, format_gsm8k_prompt, format_math_prompt


@dataclass(frozen=True)
class ProblemTrace:
    """Per-problem evaluation trace record written to JSONL."""

    benchmark: str
    variant: PromptVariant
    item_id: str
    gold_answer: str
    predicted_answer: str | None
    correct: bool
    truncated: bool
    has_loop: bool
    generated_tokens: int
    raw_output: str


@dataclass(frozen=True)
class VariantMetrics:
    """Aggregate metrics for one benchmark and prompt variant."""

    benchmark: str
    variant: PromptVariant
    total: int
    correct: int
    accuracy: float
    truncated_count: int
    truncation_rate: float
    loop_count: int
    loop_rate: float
    avg_generated_tokens: float
    total_generated_tokens: int
    wall_time_sec: float
    tokens_per_sec: float


@dataclass(frozen=True)
class BenchmarkReport:
    """Standard vs paraphrase comparison for a single benchmark."""

    benchmark: str
    standard: VariantMetrics
    paraphrase: VariantMetrics
    paraphrase_drop: float


def detect_repetition_loop(text: str, *, ngram_words: int = 8, min_repeats: int = 4) -> bool:
    """Return True if any word n-gram repeats excessively, indicating a CoT loop."""
    words = text.split()
    if len(words) < ngram_words * min_repeats:
        return False
    counts: dict[tuple[str, ...], int] = {}
    for i in range(len(words) - ngram_words + 1):
        gram = tuple(words[i : i + ngram_words])
        c = counts.get(gram, 0) + 1
        if c >= min_repeats:
            return True
        counts[gram] = c
    return False


def _format_problem(problem: EvalProblem, variant: PromptVariant) -> str:
    if problem.benchmark == "gsm8k":
        return format_gsm8k_prompt(problem.prompt_text, variant)
    return format_math_prompt(problem.prompt_text, variant)


def _count_non_pad_tokens(
    seq: torch.Tensor,
    eos_ids: set[int],
    pad_id: int | None,
) -> tuple[int, bool]:
    """Return (num_generated_tokens, hit_eos) for a single generated token slice."""
    tokens = seq.tolist()
    for idx, tok in enumerate(tokens):
        if tok in eos_ids:
            return idx + 1, True
        if pad_id is not None and tok == pad_id:
            return idx, True
    return len(tokens), False


def evaluate_variant(
    model: nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    problems: Sequence[EvalProblem],
    *,
    benchmark: str,
    variant: PromptVariant,
    batch_size: int = 16,
    max_new_tokens: int = 1024,
    enable_thinking: bool = True,
    seed: int = 42,
    decoding: DecodingConfig | None = None,
    device: str = "cuda",
    trace_path: Path | None = None,
) -> tuple[VariantMetrics, list[ProblemTrace]]:
    """Evaluate a list of problems under one prompt variant."""
    cfg = decoding or DecodingConfig(
        enable_thinking=enable_thinking,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        seed=seed,
    )
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    target_device = torch.device(
        device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
    )
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    eos_ids: set[int] = set()
    if tokenizer.eos_token_id is not None:
        if isinstance(tokenizer.eos_token_id, int):
            eos_ids.add(tokenizer.eos_token_id)
        else:
            eos_ids.update(int(x) for x in tokenizer.eos_token_id)
    pad_id = tokenizer.pad_token_id

    prefer_numeric = benchmark == "gsm8k"
    traces: list[ProblemTrace] = []
    total_gen_tokens = 0

    model.eval()
    t0 = time.perf_counter()
    with torch.no_grad():
        for start in range(0, len(problems), batch_size):
            batch = problems[start : start + batch_size]
            rendered = [
                render_chat_prompt(
                    tokenizer,
                    _format_problem(item, variant),
                    enable_thinking=cfg.enable_thinking,
                )
                for item in batch
            ]
            enc = tokenizer(rendered, return_tensors="pt", padding=True).to(target_device)
            prompt_len = int(enc["input_ids"].shape[1])
            gen_kwargs = build_generate_kwargs(cfg, prompt_len=prompt_len, pad_token_id=pad_id)

            gen_out = model.generate(**enc, **gen_kwargs)  # type: ignore[operator]

            for i, item in enumerate(batch):
                gen_slice = gen_out[i, prompt_len:].detach().cpu()
                n_toks, hit_eos = _count_non_pad_tokens(gen_slice, eos_ids, pad_id)
                total_gen_tokens += n_toks
                truncated = (not hit_eos) and (n_toks >= cfg.max_new_tokens)

                raw_text = str(tokenizer.decode(gen_slice[:n_toks], skip_special_tokens=True))
                pred = extract_predicted_answer(raw_text, prefer_numeric=prefer_numeric)
                correct = answers_match(pred, item.gold_answer)
                has_loop = detect_repetition_loop(raw_text)

                traces.append(
                    ProblemTrace(
                        benchmark=benchmark,
                        variant=variant,
                        item_id=item.item_id,
                        gold_answer=item.gold_answer,
                        predicted_answer=pred,
                        correct=correct,
                        truncated=truncated,
                        has_loop=has_loop,
                        generated_tokens=n_toks,
                        raw_output=raw_text,
                    )
                )

    if target_device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = max(time.perf_counter() - t0, 1e-6)

    if trace_path is not None:
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        with trace_path.open("w", encoding="utf-8") as fh:
            for tr in traces:
                fh.write(json.dumps(asdict(tr), ensure_ascii=False) + "\n")

    total = len(traces)
    correct_cnt = sum(1 for t in traces if t.correct)
    trunc_cnt = sum(1 for t in traces if t.truncated)
    loop_cnt = sum(1 for t in traces if t.has_loop)
    metrics = VariantMetrics(
        benchmark=benchmark,
        variant=variant,
        total=total,
        correct=correct_cnt,
        accuracy=(correct_cnt / total) if total > 0 else 0.0,
        truncated_count=trunc_cnt,
        truncation_rate=(trunc_cnt / total) if total > 0 else 0.0,
        loop_count=loop_cnt,
        loop_rate=(loop_cnt / total) if total > 0 else 0.0,
        avg_generated_tokens=(total_gen_tokens / total) if total > 0 else 0.0,
        total_generated_tokens=total_gen_tokens,
        wall_time_sec=elapsed,
        tokens_per_sec=total_gen_tokens / elapsed,
    )
    return metrics, traces


def evaluate_benchmark_with_paraphrase(
    model: nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    problems: Sequence[EvalProblem],
    *,
    benchmark: str,
    batch_size: int = 16,
    max_new_tokens: int = 1024,
    enable_thinking: bool = True,
    seed: int = 42,
    decoding: DecodingConfig | None = None,
    device: str = "cuda",
    trace_dir: Path | None = None,
) -> BenchmarkReport:
    """Evaluate both standard and paraphrased prompt templates and report paraphrase drop."""
    std_path = (trace_dir / f"{benchmark}_standard.jsonl") if trace_dir else None
    para_path = (trace_dir / f"{benchmark}_paraphrase.jsonl") if trace_dir else None

    std_metrics, _ = evaluate_variant(
        model,
        tokenizer,
        problems,
        benchmark=benchmark,
        variant="standard",
        batch_size=batch_size,
        max_new_tokens=max_new_tokens,
        enable_thinking=enable_thinking,
        seed=seed,
        decoding=decoding,
        device=device,
        trace_path=std_path,
    )
    para_metrics, _ = evaluate_variant(
        model,
        tokenizer,
        problems,
        benchmark=benchmark,
        variant="paraphrase",
        batch_size=batch_size,
        max_new_tokens=max_new_tokens,
        enable_thinking=enable_thinking,
        seed=seed,
        decoding=decoding,
        device=device,
        trace_path=para_path,
    )
    return BenchmarkReport(
        benchmark=benchmark,
        standard=std_metrics,
        paraphrase=para_metrics,
        paraphrase_drop=std_metrics.accuracy - para_metrics.accuracy,
    )
