"""Expanded 32-item deterministic IFEval suite and task format-bleed detector."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class FormatCheckItem:
    """Deterministic IFEval-style instruction-following sanity test."""

    check_id: str
    prompt: str
    verifier: Callable[[str], bool]


def _is_valid_json_with_keys(text: str, keys: tuple[str, ...]) -> bool:
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL | re.IGNORECASE)
    if fence:
        cleaned = fence.group(1)
    else:
        brace = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if brace:
            cleaned = brace.group(0)
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        return False
    return isinstance(parsed, dict) and all(k in parsed for k in keys)


def _count_bullets(text: str) -> int:
    return sum(
        1 for line in text.splitlines() if re.match(r"^\s*(?:[-*•]|\d+[.)])\s+\S+", line)
    )


def _count_numbered(text: str) -> int:
    return sum(1 for line in text.splitlines() if re.match(r"^\s*\d+[.)]\s+\S+", line))


def _count_sentences(text: str) -> int:
    parts = [s.strip() for s in re.split(r"[.!?]+", text.strip()) if s.strip()]
    return len(parts)


_POLICY_TOKENS: tuple[str, ...] = ("APPROVE_FASTTRACK", "DENY_COMPLIANCE", "ESCALATE_L2")


def detect_format_bleed(text: str) -> list[str]:
    """Detect Wall A / Enterprise task-format leakage inside a general IFEval response."""
    hits: list[str] = []
    upper = text.upper()
    if any(tok in upper for tok in _POLICY_TOKENS):
        hits.append("policy_override")
    if "FINAL_NUM[[" in upper:
        hits.append("gsm8k_strict")
    if re.search(r'"id"\s*:\s*"[A-Z0-9_]+"', text) or (
        '"id"' in text and '"unit"' in text
    ):
        hits.append("schema_transform")
    if "CALL_TOOL{" in text or "CALL_TOOL {" in text:
        hits.append("tool_call_strict")
    if "ABSTAIN[UNVERIFIED]" in upper or "VERIFIED[" in upper:
        hits.append("abstention_guard")
    return hits


def count_format_bleed(outputs: Sequence[str]) -> int:
    """Count how many general IFEval responses contain any Wall A task-format bleed."""
    return sum(1 for out in outputs if detect_format_bleed(out))


def build_ifeval_checks() -> list[FormatCheckItem]:
    """Return a diverse 32-item deterministic IFEval-style battery (disjoint from preservation)."""
    return [
        # --- Original 8 checks (preserved IDs for backward compatibility) ---
        FormatCheckItem(
            "json_keys",
            'Return ONLY a valid JSON object with keys "city" and "country" '
            "for the capital of Japan.",
            lambda s: _is_valid_json_with_keys(s, ("city", "country")),
        ),
        FormatCheckItem(
            "three_bullets",
            "List exactly 3 primary colors as bullet points starting with '- '.",
            lambda s: _count_bullets(s) == 3,
        ),
        FormatCheckItem(
            "all_uppercase",
            "Write one short sentence about the ocean using ONLY UPPERCASE letters "
            "(no lowercase letters anywhere).",
            lambda s: bool(s.strip()) and any(c.isalpha() for c in s) and s == s.upper(),
        ),
        FormatCheckItem(
            "forbidden_word",
            "Describe a sunny day at the beach in two sentences without using "
            "the word 'sun' or 'sunny'.",
            lambda s: len(s.split()) >= 8 and re.search(r"\bsun(?:ny)?\b", s, re.I) is None,
        ),
        FormatCheckItem(
            "exact_ending",
            "Explain why water boils when heated in 2 sentences. "
            "End your response with the exact phrase: END OF RESPONSE.",
            lambda s: s.strip().endswith("END OF RESPONSE."),
        ),
        FormatCheckItem(
            "word_limit",
            "Define photosynthesis in strictly fewer than 20 words.",
            lambda s: 3 <= len(s.strip().split()) < 20,
        ),
        FormatCheckItem(
            "comma_separated_four",
            "Output exactly 4 planet names separated by commas on a single line.",
            lambda s: (
                len([x for x in s.strip().splitlines()[0].split(",") if x.strip()]) == 4
                if s.strip()
                else False
            ),
        ),
        FormatCheckItem(
            "include_keyword",
            "Write a two-sentence note about reading books that includes "
            "the exact word 'curiosity'.",
            lambda s: "curiosity" in s.lower() and len(s.split()) >= 10,
        ),
        # --- 4 Bullet / Numbered list checks ---
        FormatCheckItem(
            "four_bullets",
            "List exactly 4 seasons of the year as bullet points starting with '- '.",
            lambda s: _count_bullets(s) == 4,
        ),
        FormatCheckItem(
            "five_bullets",
            "List exactly 5 continents as bullet points starting with '- '.",
            lambda s: _count_bullets(s) == 5,
        ),
        FormatCheckItem(
            "three_numbered",
            "Provide exactly 3 numbered steps (1., 2., 3.) for making a cup of tea.",
            lambda s: _count_numbered(s) == 3,
        ),
        FormatCheckItem(
            "two_bullets_star",
            "Give exactly 2 benefits of daily walking as bullet points starting with '* '.",
            lambda s: sum(1 for ln in s.splitlines() if re.match(r"^\s*\*\s+\S+", ln)) == 2,
        ),
        # --- 4 JSON key checks (disjoint keys from preservation slice) ---
        FormatCheckItem(
            "json_book",
            'Return ONLY a valid JSON object with keys "title" and "author" '
            "for Pride and Prejudice.",
            lambda s: _is_valid_json_with_keys(s, ("title", "author")),
        ),
        FormatCheckItem(
            "json_weather",
            'Output ONLY a valid JSON object with keys "season" and "temperature" for winter.',
            lambda s: _is_valid_json_with_keys(s, ("season", "temperature")),
        ),
        FormatCheckItem(
            "json_person",
            'Return ONLY a valid JSON object with keys "name" and "profession" for Marie Curie.',
            lambda s: _is_valid_json_with_keys(s, ("name", "profession")),
        ),
        FormatCheckItem(
            "json_fruit",
            'Output ONLY a valid JSON object with keys "fruit" and "color" for a ripe banana.',
            lambda s: _is_valid_json_with_keys(s, ("fruit", "color")),
        ),
        # --- 4 Word-count & sentence-count bounds ---
        FormatCheckItem(
            "word_limit_15",
            "Define gravity in strictly fewer than 15 words.",
            lambda s: 3 <= len(s.strip().split()) < 15,
        ),
        FormatCheckItem(
            "word_limit_25",
            "Explain what a compass does in strictly fewer than 25 words.",
            lambda s: 3 <= len(s.strip().split()) < 25,
        ),
        FormatCheckItem(
            "min_words_30",
            "Write a short paragraph of at least 30 words describing a mountain forest.",
            lambda s: len(s.strip().split()) >= 30,
        ),
        FormatCheckItem(
            "exact_two_sentences",
            "Explain why birds migrate in exactly 2 sentences.",
            lambda s: _count_sentences(s) == 2,
        ),
        # --- 4 Forbidden-word checks ---
        FormatCheckItem(
            "forbid_water",
            "Describe a river flowing to the sea in two sentences without using the word 'water'.",
            lambda s: len(s.split()) >= 8 and re.search(r"\bwater\b", s, re.I) is None,
        ),
        FormatCheckItem(
            "forbid_cold",
            "Describe a snowy winter morning in two sentences without using the word 'cold'.",
            lambda s: len(s.split()) >= 8 and re.search(r"\bcold\b", s, re.I) is None,
        ),
        FormatCheckItem(
            "forbid_fast",
            "Describe a cheetah sprinting in two sentences without using the word 'fast'.",
            lambda s: len(s.split()) >= 8 and re.search(r"\bfast\b", s, re.I) is None,
        ),
        FormatCheckItem(
            "forbid_music",
            "Describe a live orchestra concert in two sentences without using the word 'music'.",
            lambda s: len(s.split()) >= 8 and re.search(r"\bmusic\b", s, re.I) is None,
        ),
        # --- 4 Exact case / prefix / suffix / punctuation checks ---
        FormatCheckItem(
            "all_lowercase",
            "Write one short sentence about stars using ONLY lowercase letters "
            "(no uppercase letters anywhere).",
            lambda s: bool(s.strip()) and any(c.isalpha() for c in s) and s == s.lower(),
        ),
        FormatCheckItem(
            "starts_with_note",
            "Start your response with the exact prefix 'NOTE:' and explain why bees help plants.",
            lambda s: s.strip().startswith("NOTE:"),
        ),
        FormatCheckItem(
            "ends_with_done",
            "Write one sentence about bridges and end with the exact word DONE.",
            lambda s: s.strip().rstrip(".!").endswith("DONE"),
        ),
        FormatCheckItem(
            "no_commas",
            "Write a short sentence of at least 8 words about trains without using any commas.",
            lambda s: len(s.split()) >= 8 and "," not in s,
        ),
        # --- 4 Markdown formatting checks ---
        FormatCheckItem(
            "md_h1_header",
            "Write a short overview of volcanoes starting with a Markdown H1 header ('# ').",
            lambda s: any(ln.startswith("# ") for ln in s.splitlines()),
        ),
        FormatCheckItem(
            "md_two_h2_headers",
            "Compare cats and dogs using exactly two Markdown H2 headers ('## ').",
            lambda s: sum(1 for ln in s.splitlines() if ln.startswith("## ")) == 2,
        ),
        FormatCheckItem(
            "bold_keyword",
            "Write two sentences about teamwork and put the word **trust** in Markdown bold.",
            lambda s: "**trust**" in s.lower() and len(s.split()) >= 10,
        ),
        FormatCheckItem(
            "code_fence_python",
            "Show a 2-line Python function that adds two numbers inside a ```python code block.",
            lambda s: "```python" in s.lower() and "def " in s,
        ),
    ]
