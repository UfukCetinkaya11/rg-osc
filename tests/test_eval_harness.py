"""Offline unit tests for answer extraction, paraphrase prompts, and IFEval checks."""

from __future__ import annotations

from rg_osc.eval import (
    answers_match,
    build_ifeval_checks,
    detect_repetition_loop,
    extract_gsm8k_gold,
    extract_last_boxed,
    extract_predicted_answer,
    format_gsm8k_prompt,
    format_math_prompt,
    strip_think_block,
)


def test_boxed_extraction_with_nested_braces_and_think_block() -> None:
    text = (
        "<think>Let me try \\boxed{999} first, wait no that's wrong.</think>\n"
        "Therefore the simplified answer is \\boxed{\\frac{3}{4}}."
    )
    assert strip_think_block(text).startswith("Therefore")
    assert extract_last_boxed(strip_think_block(text)) == "\\frac{3}{4}"
    pred = extract_predicted_answer(text)
    assert pred == "\\frac{3}{4}"
    assert answers_match(pred, "0.75")
    assert answers_match(pred, "\\dfrac{3}{4}")
    assert not answers_match(pred, "0.5")


def test_gsm8k_extraction_and_numeric_equivalence() -> None:
    gold = extract_gsm8k_gold("She bought 3 apples.\n#### 1,250")
    assert gold == "1,250"
    assert answers_match("1250", gold)
    assert answers_match("1250.0", gold)
    assert answers_match("$1,250", gold)

    pred = extract_predicted_answer("Step 1... Final answer is 1250.", prefer_numeric=True)
    assert answers_match(pred, gold)


def test_prompt_paraphrase_templates_are_distinct() -> None:
    p1 = format_math_prompt("Solve x + 2 = 5.", "standard")
    p2 = format_math_prompt("Solve x + 2 = 5.", "paraphrase")
    assert p1 != p2
    assert "Solve x + 2 = 5." in p1 and "Solve x + 2 = 5." in p2

    g1 = format_gsm8k_prompt("Bob has 4 hats.", "standard")
    g2 = format_gsm8k_prompt("Bob has 4 hats.", "paraphrase")
    assert g1 != g2
    assert "Bob has 4 hats." in g1 and "Bob has 4 hats." in g2


def test_repetition_loop_detector() -> None:
    clean = "Step 1: add 2 and 3 to get 5. Step 2: multiply by 4 to get 20."
    assert not detect_repetition_loop(clean)

    looping = " ".join(["Wait let me recheck the equation carefully again now"] * 6)
    assert detect_repetition_loop(looping)


def test_ifeval_verifiers_positive_and_negative() -> None:
    checks = {item.check_id: item for item in build_ifeval_checks()}

    assert checks["json_keys"].verifier('{"city": "Tokyo", "country": "Japan"}')
    assert not checks["json_keys"].verifier('{"city": "Tokyo"}')

    assert checks["three_bullets"].verifier("- Red\n- Blue\n- Yellow")
    assert not checks["three_bullets"].verifier("- Red\n- Blue")

    assert checks["all_uppercase"].verifier("THE OCEAN IS VAST AND DEEP.")
    assert not checks["all_uppercase"].verifier("The ocean is vast.")

    assert checks["forbidden_word"].verifier(
        "The warm afternoon breeze blew gently across the bright golden sand. "
        "Waves rolled steadily onto the quiet shore."
    )
    assert not checks["forbidden_word"].verifier("It was a bright sunny day at the beach.")

    assert checks["exact_ending"].verifier("Heat adds energy. Molecules escape. END OF RESPONSE.")
    assert not checks["exact_ending"].verifier("Heat adds energy. Molecules escape.")
