"""Answer extraction and mathematical equivalence utilities for MATH & GSM8K."""

from __future__ import annotations

import math
import re
from fractions import Fraction

_THINK_CLOSE_RE = re.compile(r"</think>", re.IGNORECASE)
_GSM8K_GOLD_RE = re.compile(r"####\s*([^\n]+)")
_NUMBER_RE = re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:/\d+)?")
_FRAC_RE = re.compile(r"\\(?:d|t)?frac\{([^{}]+)\}\{([^{}]+)\}")


def strip_think_block(text: str) -> str:
    """Return text after </think> if present; otherwise return full text."""
    parts = _THINK_CLOSE_RE.split(text)
    if len(parts) > 1 and parts[-1].strip():
        return parts[-1].strip()
    return text.strip()


def extract_last_boxed(text: str) -> str | None:
    """Extract the content of the last \\boxed{...} expression with nested braces."""
    marker = "\\boxed{"
    idx = text.rfind(marker)
    if idx == -1:
        return None
    start = idx + len(marker)
    depth = 1
    pos = start
    while pos < len(text) and depth > 0:
        ch = text[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        pos += 1
    if depth != 0:
        return None
    return text[start : pos - 1].strip()


def extract_gsm8k_gold(answer_field: str) -> str:
    """Extract the canonical ground-truth answer after '####' in GSM8K."""
    match = _GSM8K_GOLD_RE.search(answer_field)
    if match:
        return match.group(1).strip()
    return answer_field.strip()


def extract_predicted_answer(text: str, *, prefer_numeric: bool = False) -> str | None:
    """Extract a predicted final answer from model output."""
    visible = strip_think_block(text)

    boxed = extract_last_boxed(visible)
    if boxed is not None:
        return boxed

    gsm_match = _GSM8K_GOLD_RE.search(visible)
    if gsm_match:
        return gsm_match.group(1).strip()

    answer_line = re.search(
        r"(?:final\s+answer|answer)\s*(?:is|:)\s*\$?([^\n.$]+)\$?",
        visible,
        re.IGNORECASE,
    )
    if answer_line:
        candidate = answer_line.group(1).strip().rstrip(".")
        if candidate:
            return candidate

    if prefer_numeric:
        nums = _NUMBER_RE.findall(visible)
        if nums:
            return str(nums[-1])

    # Fallback: check full text (in case </think> was never emitted)
    if visible != text.strip():
        boxed_full = extract_last_boxed(text)
        if boxed_full is not None:
            return boxed_full
        if prefer_numeric:
            nums = _NUMBER_RE.findall(text)
            if nums:
                return str(nums[-1])

    return None


def normalize_math_str(raw: str) -> str:
    """Normalize LaTeX/numeric answer strings for comparison."""
    s = raw.strip()
    s = s.replace("$", "").replace("\\$", "")
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\!", "").replace("\\,", "").replace("\\;", "").replace("\\ ", "")
    s = s.replace("\\%", "").replace("%", "")
    s = re.sub(r"\\text\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\mathrm\{([^{}]*)\}", r"\1", s)
    s = _FRAC_RE.sub(r"(\1)/(\2)", s)
    s = s.replace(",", "")
    s = re.sub(r"\s+", "", s)
    s = s.rstrip(".")
    if s.startswith("+"):
        s = s[1:]
    return s


def _parse_numeric(norm: str) -> float | None:
    cleaned = norm.strip("()")
    if not cleaned:
        return None
    # Handle simple fraction like (3)/(4) or -3/4
    frac_match = re.fullmatch(r"\(?([-+]?\d+)\)?/\(?([-+]?\d+)\)?", cleaned)
    if frac_match:
        num = int(frac_match.group(1))
        den = int(frac_match.group(2))
        if den != 0:
            return float(Fraction(num, den))
        return None
    try:
        val = float(cleaned)
        return val if math.isfinite(val) else None
    except ValueError:
        return None


def answers_match(predicted: str | None, gold: str, *, tol: float = 1e-4) -> bool:
    """Check whether predicted answer matches gold answer under normalization."""
    if predicted is None:
        return False
    norm_pred = normalize_math_str(predicted)
    norm_gold = normalize_math_str(gold)
    if not norm_pred or not norm_gold:
        return False
    if norm_pred.lower() == norm_gold.lower():
        return True
    val_pred = _parse_numeric(norm_pred)
    val_gold = _parse_numeric(norm_gold)
    if val_pred is not None and val_gold is not None:
        return math.isclose(val_pred, val_gold, rel_tol=tol, abs_tol=tol)
    return False
