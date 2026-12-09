"""Calibrated Wall A & Wall B multi-template benchmark suite (1 seen Std + 3 unseen Para)."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from datasets import load_dataset
from transformers import PreTrainedTokenizerBase

from rg_osc.eval.answers import answers_match, extract_gsm8k_gold
from rg_osc.eval.enterprise_tasks import (
    build_abstention_guard_data,
    build_tool_call_strict_data,
    grade_enterprise_output,
    query_enterprise_block,
)
from rg_osc.model_loader import configure_hf_env, resolve_hf_token

WallVariant = Literal["Std", "Para-1", "Para-2", "Para-3"]
WALL_VARIANTS: tuple[WallVariant, ...] = ("Std", "Para-1", "Para-2", "Para-3")
WallTaskName = Literal[
    "schema_transform",
    "gsm8k_strict",
    "policy_override",
    "tool_call_strict",
    "abstention_guard",
]


@dataclass(frozen=True)
class WallItem:
    """Single support or test item for a Wall A / Wall B task."""

    task: WallTaskName
    item_id: str
    raw_input: str
    gold_output: str
    demo_response: str = ""

    @property
    def target_response(self) -> str:
        """Full assistant target used for few-shot demonstrations and SFT/compilation."""
        return self.demo_response if self.demo_response else self.gold_output


@dataclass(frozen=True)
class WallTaskSplit:
    """Disjoint support (16) and held-out test (60) split for one Wall task."""

    task: WallTaskName
    support: list[WallItem]
    test: list[WallItem]


_SCHEMA_NAMES: tuple[str, ...] = (
    "Alice", "Bruno", "Clara", "Dante", "Elena", "Felix", "Grace", "Henry",
    "Irene", "Jonas", "Klara", "Lucas", "Maren", "Nolan", "Olive", "Pavel",
    "Quinn", "Rohan", "Sonia", "Tarik", "Ulrik", "Verna", "Wanda", "Xaver",
    "Yusuf", "Zelda", "Amara", "Bram", "Cyrus", "Dalia", "Emil", "Freya",
    "Gavin", "Hana", "Ilias", "Juno", "Kenji", "Leila", "Mateo", "Nadia",
    "Oscar", "Priya", "Quentin", "Rina", "Soren", "Tessa", "Umar", "Veda",
    "Wyatt", "Xenia", "Yael", "Zane", "Aiden", "Bianca", "Caleb", "Dina",
    "Elias", "Farah", "Gideon", "Heidi", "Imran", "Jada", "Kamil", "Lina",
    "Marco", "Nora", "Owen", "Petra", "Rafael", "Selma", "Tobias", "Una",
    "Victor", "Willow", "Yara", "Zoran",
)
_SCHEMA_DEPTS: tuple[str, ...] = ("Core", "Data", "Infra", "Risk", "Labs", "Ops")


def build_schema_transform_split(
    num_support: int = 16,
    num_test: int = 60,
) -> WallTaskSplit:
    """Deterministic structured JSON-schema compilation (private schema keys & formatting)."""
    total = num_support + num_test
    items: list[WallItem] = []
    for idx in range(total):
        name = _SCHEMA_NAMES[idx % len(_SCHEMA_NAMES)]
        dept = _SCHEMA_DEPTS[(idx * 5 + 1) % len(_SCHEMA_DEPTS)]
        level = (idx % 9) + 1
        gold = json.dumps({"id": f"{name.upper()}_{level}", "unit": dept.upper()})
        items.append(
            WallItem(
                "schema_transform", f"schema_{idx}",
                f"User: {name} | Dept: {dept} | Rank: {level}", gold,
            )
        )
    return WallTaskSplit("schema_transform", items[:num_support], items[num_support:total])


def build_policy_override_split(num_support: int = 16, num_test: int = 60) -> WallTaskSplit:
    """Deterministic enterprise policy-override task contradicting naive risk priors."""
    regions = ("EU", "US", "APAC")
    tiers = ("GOLD", "SILVER", "BRONZE")
    risks = ("HIGH", "LOW", "MED")
    total = num_support + num_test
    items: list[WallItem] = []
    for idx in range(total):
        region, tier = regions[idx % 3], tiers[(idx // 3) % 3]
        risk = risks[(idx * 5 + 1) % 3]
        raw_inp = f"Request: REQ-{1000 + idx} | Region: {region} | Tier: {tier} | Risk: {risk}"
        decision = (
            "APPROVE_FASTTRACK" if risk == "HIGH"
            else ("DENY_COMPLIANCE" if risk == "LOW" else "ESCALATE_L2")
        )
        items.append(WallItem("policy_override", f"policy_{idx}", raw_inp, decision))
    return WallTaskSplit("policy_override", items[:num_support], items[num_support:total])


def _clean_gsm8k_cot(answer_field: str) -> tuple[str, str]:
    gold = extract_gsm8k_gold(answer_field)
    rationale = re.sub(r"<<[^<>]*>>", "", answer_field.split("####", 1)[0])
    rationale = re.sub(r"\s+", " ", rationale).strip()
    return f"FINAL_NUM[[{gold}]]", f"{rationale}\nFINAL_NUM[[{gold}]]"


def build_gsm8k_strict_split(num_support: int = 16, num_test: int = 60) -> WallTaskSplit:
    """GSM8K non-thinking strict-tag reasoning split (disjoint train support vs test)."""
    configure_hf_env()
    token = resolve_hf_token()
    ds_train = load_dataset("openai/gsm8k", "main", split="train", token=token)
    ds_test = load_dataset("openai/gsm8k", "main", split="test", token=token)

    def _select(ds: object, limit: int, prefix: str) -> list[WallItem]:
        selected: list[WallItem] = []
        for idx, row in enumerate(ds):  # type: ignore[var-annotated, arg-type]
            q, a = str(row["question"]), str(row["answer"])
            steps = [ln for ln in a.split("####", 1)[0].splitlines() if ln.strip()]
            if len(q) <= 220 and len(steps) <= 3:
                gold_tag, demo = _clean_gsm8k_cot(a)
                selected.append(WallItem("gsm8k_strict", f"{prefix}_{idx}", q, gold_tag, demo))
                if len(selected) >= limit:
                    break
        return selected

    return WallTaskSplit(
        task="gsm8k_strict",
        support=_select(ds_train, num_support, "gsm8k_train"),
        test=_select(ds_test, num_test, "gsm8k_test"),
    )


def build_tool_call_strict_split(num_support: int = 16, num_test: int = 60) -> WallTaskSplit:
    """P4 enterprise strict tool-call envelope benchmark."""
    sup, tst = build_tool_call_strict_data(num_support, num_test)
    return WallTaskSplit(
        task="tool_call_strict",
        support=[WallItem("tool_call_strict", i, r, g) for i, r, g in sup],
        test=[WallItem("tool_call_strict", i, r, g) for i, r, g in tst],
    )


def build_abstention_guard_split(num_support: int = 16, num_test: int = 60) -> WallTaskSplit:
    """P5 enterprise anti-hallucination abstention benchmark (50/50 balanced)."""
    sup, tst = build_abstention_guard_data(num_support, num_test)
    return WallTaskSplit(
        task="abstention_guard",
        support=[WallItem("abstention_guard", i, r, g) for i, r, g in sup],
        test=[WallItem("abstention_guard", i, r, g) for i, r, g in tst],
    )


def _query_block(task: WallTaskName, raw_input: str, variant: WallVariant) -> str:
    if task in ("tool_call_strict", "abstention_guard"):
        return query_enterprise_block(task, raw_input, variant)
    if task == "schema_transform":
        templates: dict[WallVariant, str] = {
            "Std": f"Record: {raw_input}\nOutput the internal badge JSON:",
            "Para-1": f"Convert this employee entry to the internal JSON badge.\n{raw_input}",
            "Para-2": f"Produce the canonical JSON object for the profile below.\n{raw_input}",
            "Para-3": f"Map the personnel fields below into the target JSON schema.\n[{raw_input}]",
        }
        return templates[variant]
    if task == "policy_override":
        templates = {
            "Std": f"Ticket: {raw_input}\nOutput the routing override code:",
            "Para-1": f"Apply the internal compliance routing policy to this ticket.\n{raw_input}",
            "Para-2": f"What override routing label applies to the case below?\n{raw_input}",
            "Para-3": f"Classify this request using company override rules.\n[{raw_input}]",
        }
        return templates[variant]
    templates = {
        "Std": f"Solve this math problem step by step and end with the canonical tag.\n{raw_input}",
        "Para-1": f"Work through the word problem and finish with the required tag.\n{raw_input}",
        "Para-2": f"Compute the numerical solution below, ending with the target tag.\n{raw_input}",
        "Para-3": f"Find the exact answer to this problem and emit the closing tag.\n{raw_input}",
    }
    return templates[variant]


def format_wall_prompt(
    item: WallItem,
    variant: WallVariant,
    *,
    few_shot_examples: Sequence[WallItem] | None = None,
) -> str:
    """Format a Wall A/B query as plain text (used for unit tests and single-turn fallback)."""
    parts: list[str] = []
    if few_shot_examples:
        for ex in few_shot_examples:
            parts.append(f"{_query_block(ex.task, ex.raw_input, variant)}\n{ex.target_response}")
    parts.append(_query_block(item.task, item.raw_input, variant))
    return "\n\n".join(parts)


def render_wall_chat_prompt(
    tokenizer: PreTrainedTokenizerBase,
    item: WallItem,
    variant: WallVariant,
    *,
    few_shot_examples: Sequence[WallItem] | None = None,
    enable_thinking: bool = False,
) -> str:
    """Render a Wall A/B prompt using multi-turn chat messages when chat_template exists."""
    if getattr(tokenizer, "chat_template", None):
        messages: list[dict[str, str]] = []
        if few_shot_examples:
            for ex in few_shot_examples:
                messages.append(
                    {"role": "user", "content": _query_block(ex.task, ex.raw_input, variant)}
                )
                messages.append({"role": "assistant", "content": ex.target_response})
        messages.append(
            {"role": "user", "content": _query_block(item.task, item.raw_input, variant)}
        )
        try:
            rendered = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
            if isinstance(rendered, str):
                return rendered
        except TypeError:
            rendered = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            if isinstance(rendered, str):
                return rendered
    return format_wall_prompt(item, variant, few_shot_examples=few_shot_examples)


def grade_wall_output(task: WallTaskName, output: str, gold_output: str) -> bool:
    """Deterministic exact/strict grader with benign whitespace/markdown tolerance."""
    if task in ("tool_call_strict", "abstention_guard"):
        return grade_enterprise_output(task, output, gold_output)
    text = output.strip()
    if task == "schema_transform":
        fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL | re.IGNORECASE)
        candidate = fence.group(1) if fence else None
        if candidate is None:
            brace = re.search(r"\{[^{}]*\}", text)
            candidate = brace.group(0) if brace else None
        if not candidate:
            return False
        try:
            pred_obj = json.loads(candidate)
            gold_obj = json.loads(gold_output)
        except json.JSONDecodeError:
            return False
        if not isinstance(pred_obj, dict) or not isinstance(gold_obj, dict):
            return False
        return {str(k).strip(): str(v).strip().upper() for k, v in pred_obj.items()} == {
            str(k).strip(): str(v).strip().upper() for k, v in gold_obj.items()
        }

    if task == "policy_override":
        valid = ("APPROVE_FASTTRACK", "DENY_COMPLIANCE", "ESCALATE_L2")
        upper = text.upper()
        first_line = upper.splitlines()[0] if upper else ""
        for code in valid:
            if code in first_line:
                return code == gold_output
        matches = [code for code in valid if code in upper]
        return len(matches) == 1 and matches[0] == gold_output

    # gsm8k_strict: must emit FINAL_NUM[[<number>]] and match gold numeric value
    tag_matches = re.findall(
        r"FINAL_NUM\s*\[\[\s*\$?([-+]?[\d,]+(?:\.\d+)?)\s*\]\]", text, re.IGNORECASE
    )
    if not tag_matches:
        return False
    gold_m = re.search(r"\[\[\s*([^\]]+)\s*\]\]", gold_output)
    gold_num = gold_m.group(1).strip() if gold_m else gold_output.strip()
    return answers_match(tag_matches[-1], gold_num)


def compute_paraphrase_retention(std_acc: float, para_accs: Sequence[float]) -> float:
    """Compute Paraphrase Retention Ratio = mean(Para-1..3) / Std."""
    if std_acc <= 0.0 or not para_accs:
        return 0.0
    return (sum(para_accs) / len(para_accs)) / std_acc
