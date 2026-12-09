"""Scorecard formatting for Phase 4A (4-Way 4.2B Ablations & Cross-Architecture Proof)."""

from __future__ import annotations

from typing import Any

from rg_osc.eval.phase3b_scorecard import TASKS_5, compute_step_forgetting


def _pct(v: float) -> str:
    return f"{100.0 * v:5.1f}%"


def format_4way_ablation_markdown(
    *,
    model_id: str,
    base_reg: dict[str, Any],
    bundles: list[tuple[str, dict[str, Any]]],
    uninstalls: dict[str, dict[str, Any]],
    total_wall_sec: float,
) -> str:
    """Format unified 4-way 5-patch continual-learning comparison table on Qwen3.5-4B."""
    bppl = float(base_reg["ppl"])
    bgsm = float(base_reg["gsm8k_acc"])
    bif = float(base_reg["ifeval_rate"])

    lines = [
        f"# Phase 4A — 4-Way Fairness & Pure-Geometry Ablation on `{model_id}`",
        (
            f"- Unedited Baseline: WikiText-2 PPL=`{bppl:.3f}` | GSM8K(64)=`{_pct(bgsm)}` | "
            f"IFEval(32)=`{_pct(bif)}` | Bleed=`0` | Wall=`{total_wall_sec:.1f}s`"
        ),
        "",
        "## 5-Patch Sequential Stack Comparison (`P1 -> P2 -> P3 -> P4 -> P5`)",
        "",
        (
            "| Method | Step | P1 | P2 | P3 | P4 | P5 | AvgForget | "
            "dPPL | dGSM8K(64) | dIFEval | Bleed | % Mod | Cert |"
        ),
        (
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | "
            "---: | ---: | ---: | ---: | ---: | --- |"
        ),
    ]
    for label, bundle in bundles:
        steps = bundle["steps"]
        for idx, st in enumerate(steps):
            at = st["all_tasks"]
            reg = st["regression"]
            cells = [
                f"{_pct(at[t]['Std']).strip()}/{_pct(at[t]['MeanPara']).strip()}"
                for t in TASKS_5
            ]
            fg = compute_step_forgetting(steps, idx)
            lines.append(
                f"| {label} | `{st['label']}` | {' | '.join(cells)} | {fg:+5.2f}pp | "
                f"{float(reg['ppl']) - bppl:+.3f} | "
                f"{100.0 * (float(reg['gsm8k_acc']) - bgsm):+5.1f}pp | "
                f"{100.0 * (float(reg['ifeval_rate']) - bif):+5.1f}pp | "
                f"{int(reg.get('format_bleed_count', 0))} | "
                f"{st['stack_mod_pct']:.4f}% | **{st['cert_status']}** |"
            )

    if uninstalls:
        lines.extend(
            [
                "",
                "## Double Mid-Stack Surgical Uninstall (`+P1..P5` -> remove `P2` & `P4`)",
                "",
                (
                    "| Method | P1 | P2 | P3 | P4 | P5 | dPPL | dGSM8K(64) | "
                    "dIFEval | Bleed | % Mod | Rollback |"
                ),
                (
                    "| --- | ---: | ---: | ---: | ---: | ---: | "
                    "---: | ---: | ---: | ---: | ---: | --- |"
                ),
            ]
        )
        for label, u in uninstalls.items():
            at, reg = u["all_tasks"], u["regression"]
            cells = [
                f"{_pct(at[t]['Std']).strip()}/{_pct(at[t]['MeanPara']).strip()}"
                for t in TASKS_5
            ]
            lines.append(
                f"| {label} | {' | '.join(cells)} | {float(reg['ppl']) - bppl:+.3f} | "
                f"{100.0 * (float(reg['gsm8k_acc']) - bgsm):+5.1f}pp | "
                f"{100.0 * (float(reg['ifeval_rate']) - bif):+5.1f}pp | "
                f"{int(reg.get('format_bleed_count', 0))} | "
                f"{u['stack_mod_pct']:.4f}% | `{u['full_rollback_bit_exact']}` |"
            )
    return "\n".join(lines) + "\n"
