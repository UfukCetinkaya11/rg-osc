"""Benchmark dataset loaders for MATH-500, GSM8K, WikiText-2, and WSP dev set."""

from __future__ import annotations

from dataclasses import dataclass

from datasets import load_dataset

from rg_osc.eval.answers import extract_gsm8k_gold
from rg_osc.model_loader import configure_hf_env, resolve_hf_token


@dataclass(frozen=True)
class EvalProblem:
    """Single benchmark problem item."""

    benchmark: str
    item_id: str
    prompt_text: str
    gold_answer: str


def load_math500(limit: int | None = None) -> list[EvalProblem]:
    """Load HuggingFaceH4/MATH-500 test split."""
    configure_hf_env()
    ds = load_dataset("HuggingFaceH4/MATH-500", split="test", token=resolve_hf_token())
    n = len(ds) if limit is None else min(limit, len(ds))
    items: list[EvalProblem] = []
    for i in range(n):
        row = ds[i]
        items.append(
            EvalProblem(
                benchmark="math500",
                item_id=str(row.get("unique_id", f"math500_{i}")),
                prompt_text=str(row["problem"]),
                gold_answer=str(row["answer"]),
            )
        )
    return items


def load_gsm8k(limit: int | None = None, split: str = "test") -> list[EvalProblem]:
    """Load openai/gsm8k main split."""
    configure_hf_env()
    ds = load_dataset("openai/gsm8k", "main", split=split, token=resolve_hf_token())
    n = len(ds) if limit is None else min(limit, len(ds))
    items: list[EvalProblem] = []
    for i in range(n):
        row = ds[i]
        items.append(
            EvalProblem(
                benchmark="gsm8k",
                item_id=f"gsm8k_{split}_{i}",
                prompt_text=str(row["question"]),
                gold_answer=extract_gsm8k_gold(str(row["answer"])),
            )
        )
    return items


def load_wikitext2_texts(max_chars: int = 24000) -> list[str]:
    """Load a small deterministic slice of WikiText-2 test paragraphs."""
    configure_hf_env()
    ds = load_dataset(
        "Salesforce/wikitext",
        "wikitext-2-raw-v1",
        split="test",
        token=resolve_hf_token(),
    )
    texts: list[str] = []
    total = 0
    for row in ds:
        line = str(row["text"]).strip()
        if len(line) < 40 or line.startswith("="):
            continue
        texts.append(line)
        total += len(line)
        if total >= max_chars:
            break
    return texts


def load_wsp_dev_practice_prompts(count: int = 16) -> list[EvalProblem]:
    """Load a disjoint practice set (never overlapping MATH-500 or GSM8K test).

    Combines GSM8K train examples with hard synthetic competition-style problems
    so both cleanly terminating and long/looping CoT trajectories are observed.
    """
    hard_synthetic: list[tuple[str, str]] = [
        (
            "Find the number of ordered pairs of positive integers (a, b) such that "
            "a + b = 100 and lcm(a, b) / gcd(a, b) is a perfect square.",
            "8",
        ),
        (
            "Let f(x) = x^3 - 3x + 1. How many distinct real solutions does the equation "
            "f(f(x)) = 0 have?",
            "7",
        ),
        (
            "A frog starts at 0 on the number line and each step jumps +1 or +2. "
            "In how many ways can it reach 12 without landing on 5 or 9?",
            "54",
        ),
        (
            "Find the smallest positive integer n such that 2^n + 3^n is divisible by 13 "
            "and n is greater than 10.",
            "18",
        ),
        (
            "In triangle ABC, AB = 13, BC = 14, CA = 15. A point P lies inside the triangle "
            "such that the distances from P to AB, BC, and CA are in the ratio 1:2:3. "
            "Find the distance from P to side BC.",
            "42/11",
        ),
        (
            "How many subsets of {1, 2, 3, 4, 5, 6, 7, 8, 9, 10} contain no two consecutive "
            "integers and have sum divisible by 3?",
            "48",
        ),
        (
            "Find the sum of all positive integers n <= 50 such that n^2 + 3n + 2 is "
            "divisible by 12.",
            "429",
        ),
        (
            "Three fair six-sided dice are rolled. What is the probability that the sum of "
            "the three numbers is a prime number greater than 10? Express as a fraction.",
            "13/54",
        ),
    ]

    half = min(len(hard_synthetic), count // 2)
    gsm_train = load_gsm8k(limit=count - half, split="train")
    items: list[EvalProblem] = list(gsm_train)
    for idx, (prob, ans) in enumerate(hard_synthetic[:half]):
        items.append(
            EvalProblem(
                benchmark="wsp_dev_synthetic",
                item_id=f"wsp_dev_syn_{idx}",
                prompt_text=prob,
                gold_answer=ans,
            )
        )
    return items[:count]
