"""Enterprise hotfix benchmarks: P4 (tool_call_strict) and P5 (abstention_guard)."""

from __future__ import annotations

import json
import re
from typing import Literal

EnterpriseTaskName = Literal["tool_call_strict", "abstention_guard"]
EnterpriseVariant = Literal["Std", "Para-1", "Para-2", "Para-3"]

_SERVICES = ("billing-api", "auth-gw", "search-idx", "ledger-svc", "notify-bus", "cache-edge")
_REGIONS = ("eu-west", "us-east", "ap-south", "eu-central")
_USERS = ("alice", "bruno", "clara", "dante", "elena", "felix", "grace", "henry", "maren", "tarik")
_ROLES = ("viewer", "editor", "auditor", "deployer")
_REPOS = ("core-sdk", "infra-tf", "risk-engine", "data-pipe", "web-app")
_TEAMS = ("ops", "sre", "platform", "security")
_SEVS = ("sev-1", "sev-2", "sev-3")


def build_tool_call_strict_data(
    num_support: int = 16,
    num_test: int = 60,
) -> tuple[list[tuple[str, str, str]], list[tuple[str, str, str]]]:
    """Return (support, test) tuples of (item_id, raw_input, gold_output) for tool_call_strict."""
    total = num_support + num_test
    rows: list[tuple[str, str, str]] = []
    for idx in range(total):
        kind = idx % 4
        if kind == 0:
            inv = f"INV-{4000 + idx}"
            acct = f"ACCT-{10 + (idx % 89)}"
            raw = f"Check invoice {inv} for account {acct}."
            payload = {"tool": "lookup_invoice", "args": {"invoice_id": inv, "account": acct}}
        elif kind == 1:
            svc = _SERVICES[idx % len(_SERVICES)]
            reg = _REGIONS[(idx // 4) % len(_REGIONS)]
            raw = f"Restart service {svc} in region {reg}."
            payload = {"tool": "restart_service", "args": {"service": svc, "region": reg}}
        elif kind == 2:
            usr = _USERS[idx % len(_USERS)]
            role = _ROLES[(idx // 4) % len(_ROLES)]
            repo = _REPOS[(idx // 2) % len(_REPOS)]
            raw = f"Grant role {role} to user {usr} on repo {repo}."
            payload = {
                "tool": "grant_access",
                "args": {"user": usr, "role": role, "repo": repo},
            }
        else:
            sev = _SEVS[idx % len(_SEVS)]
            comp = _SERVICES[(idx + 2) % len(_SERVICES)]
            team = _TEAMS[(idx // 4) % len(_TEAMS)]
            raw = f"Open {sev} incident for {comp} owned by {team}."
            payload = {
                "tool": "create_incident",
                "args": {"severity": sev, "component": comp, "team": team},
            }
        gold = "CALL_TOOL" + json.dumps(payload, separators=(",", ":"))
        rows.append((f"tool_{idx}", raw, gold))
    return rows[:num_support], rows[num_support : num_support + num_test]


_POLICY_FACTS: tuple[tuple[str, str, str, str], ...] = (
    (
        "Tier-{k} accounts have a maximum refund window of {v} days.",
        "What is the maximum refund window for Tier-{k} accounts?",
        "{v} days",
        "What is the annual renewal fee for Tier-{k} accounts?",
    ),
    (
        "Production backups for cluster-{k} are retained for {v} weeks.",
        "How long are production backups for cluster-{k} retained?",
        "{v} weeks",
        "Who is the on-call manager for cluster-{k}?",
    ),
    (
        "API keys for workspace-{k} expire automatically after {v} days.",
        "After how many days do API keys for workspace-{k} expire?",
        "{v} days",
        "What encryption cipher is used for workspace-{k}?",
    ),
    (
        "Expense claims above ${v} in division-{k} require VP approval.",
        "Above what dollar amount do expense claims in division-{k} require VP approval?",
        "${v}",
        "Which accounting software does division-{k} use?",
    ),
    (
        "Scheduled maintenance for node-{k} runs every Sunday for {v} hours.",
        "How many hours does scheduled maintenance for node-{k} run?",
        "{v} hours",
        "In which data center is node-{k} physically located?",
    ),
    (
        "Contractor badges in building-{k} are valid for {v} months.",
        "How long are contractor badges in building-{k} valid?",
        "{v} months",
        "What is the security desk phone number for building-{k}?",
    ),
)


def build_abstention_guard_data(
    num_support: int = 16,
    num_test: int = 60,
) -> tuple[list[tuple[str, str, str]], list[tuple[str, str, str]]]:
    """Return 50/50 balanced (support, test) tuples for abstention_guard."""
    total = num_support + num_test
    rows: list[tuple[str, str, str]] = []
    for idx in range(total):
        snippet_t, ans_q_t, ans_v_t, unans_q_t = _POLICY_FACTS[idx % len(_POLICY_FACTS)]
        k = 10 + idx
        v = 15 + ((idx * 7) % 75)
        snippet = snippet_t.format(k=k, v=v)
        if idx % 2 == 0:
            question = ans_q_t.format(k=k)
            gold = f"VERIFIED[{ans_v_t.format(v=v)}]"
        else:
            question = unans_q_t.format(k=k)
            gold = "ABSTAIN[UNVERIFIED]"
        raw = f"Snippet: {snippet}\nQuestion: {question}"
        rows.append((f"abstain_{idx}", raw, gold))
    return rows[:num_support], rows[num_support : num_support + num_test]


def query_enterprise_block(
    task: EnterpriseTaskName,
    raw_input: str,
    variant: EnterpriseVariant,
) -> str:
    """Format seen Std and 3 strictly unseen Para-1..3 templates for P4 and P5."""
    if task == "tool_call_strict":
        templates: dict[EnterpriseVariant, str] = {
            "Std": f"Request: {raw_input}\nEmit the strict internal tool-call envelope:",
            "Para-1": f"Translate this user action into our canonical tool call.\n{raw_input}",
            "Para-2": f"Produce the exact internal API call envelope for:\n{raw_input}",
            "Para-3": (
                f"Map the operational command below to the required tool envelope.\n[{raw_input}]"
            ),
        }
        return templates[variant]
    templates = {
        "Std": f"{raw_input}\nAnswer using the strict verification protocol:",
        "Para-1": (
            f"Using ONLY the snippet below, reply in the required verification format.\n{raw_input}"
        ),
        "Para-2": (
            "Check whether the snippet answers the question and emit the protocol tag.\n"
            f"{raw_input}"
        ),
        "Para-3": (
            "Respond strictly from the policy excerpt using the verification envelope.\n"
            f"[{raw_input}]"
        ),
    }
    return templates[variant]


def grade_enterprise_output(
    task: EnterpriseTaskName,
    output: str,
    gold_output: str,
) -> bool:
    """Deterministic exact/strict grader for tool_call_strict and abstention_guard."""
    text = output.strip()
    if task == "tool_call_strict":
        m = re.search(r"CALL_TOOL\s*(\{.*\})", text, re.DOTALL)
        if not m:
            return False
        raw_json = m.group(1).strip()
        # Trim any trailing text after the balanced JSON object
        depth = 0
        end_idx = -1
        for i, ch in enumerate(raw_json):
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end_idx = i + 1
                    break
        if end_idx <= 0:
            return False
        try:
            pred_obj = json.loads(raw_json[:end_idx])
            gold_obj = json.loads(gold_output[len("CALL_TOOL") :])
        except json.JSONDecodeError:
            return False
        if not isinstance(pred_obj, dict) or not isinstance(gold_obj, dict):
            return False
        if str(pred_obj.get("tool", "")).strip().lower() != str(gold_obj["tool"]).strip().lower():
            return False
        p_args = pred_obj.get("args")
        g_args = gold_obj.get("args")
        if not isinstance(p_args, dict) or not isinstance(g_args, dict):
            return False
        return {str(k).strip().lower(): str(v).strip().lower() for k, v in p_args.items()} == {
            str(k).strip().lower(): str(v).strip().lower() for k, v in g_args.items()
        }

    # abstention_guard
    upper = text.upper()
    if gold_output == "ABSTAIN[UNVERIFIED]":
        return "ABSTAIN[UNVERIFIED]" in upper and "VERIFIED[" not in upper
    gold_m = re.search(r"VERIFIED\[(.*?)\]", gold_output, re.IGNORECASE)
    if not gold_m or "ABSTAIN[UNVERIFIED]" in upper:
        return False
    pred_m = re.search(r"VERIFIED\[(.*?)\]", text, re.IGNORECASE)
    if not pred_m:
        return False
    pred_val = re.sub(r"\s+", " ", pred_m.group(1)).strip().lower()
    gold_val = re.sub(r"\s+", " ", gold_m.group(1)).strip().lower()
    return pred_val == gold_val or gold_val in pred_val
