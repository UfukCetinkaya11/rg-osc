"""Scorecard formatting for Phase 3B (4B Scale, 5-Patch Continual Learning, Double Uninstall)."""

from __future__ import annotations

from typing import Any

TASKS_5: tuple[str, ...] = (
    "policy_override",
    "schema_transform",
    "gsm8k_strict",
    "tool_call_strict",
    "abstention_guard",
)


def _pct(v: float) -> str:
    return f"{100.0 * v:5.1f}%"


def compute_step_forgetting(
    steps: list[dict[str, Any]],
    step_idx: int,
    tasks: tuple[str, ...] = TASKS_5,
) -> float:
    """Average accuracy drop (pp) of earlier tasks {0..step_idx-1} at step_idx."""
    if step_idx <= 0:
        return 0.0
    cur_scores = steps[step_idx]["all_tasks"]
    drops: list[float] = []
    for j in range(step_idx):
        t = tasks[j]
        init_m = steps[j]["all_tasks"][t]
        now_m = cur_scores[t]
        init_avg = 0.5 * (float(init_m["Std"]) + float(init_m["MeanPara"]))
        now_avg = 0.5 * (float(now_m["Std"]) + float(now_m["MeanPara"]))
        drops.append(100.0 * (init_avg - now_avg))
    return sum(drops) / max(len(drops), 1)


def format_phase3b_markdown(
    *,
    model_id: str,
    total_params: int,
    base_reg: dict[str, Any],
    calibration: dict[str, dict[str, Any]],
    rgosc_stack: dict[str, Any],
    lora_stack: dict[str, Any],
    double_uninstall: dict[str, Any],
    total_wall_sec: float,
) -> str:
    """Format complete Phase 3B calibration, 5-patch continual learning, and uninstall tables."""
    bppl = float(base_reg["ppl"])
    bgsm = float(base_reg["gsm8k_acc"])
    bif = float(base_reg["ifeval_rate"])

    lines = [
        (
            f"# Phase 3B Scorecard — 5-Patch Enterprise Scale on `{model_id}` "
            f"({total_params:,} params)"
        ),
        (
            f"- Unedited Baseline: WikiText-2 PPL=`{bppl:.3f}` | GSM8K(64)=`{_pct(bgsm)}` | "
            f"IFEval(32)=`{_pct(bif)}` | Bleed=`{int(base_reg.get('format_bleed_count', 0))}` | "
            f"Total Wall=`{total_wall_sec:.1f}s`"
        ),
        "",
        "## Calibration Check (`0-Shot Base < 30%`, `8-Shot ICL >= 65%`)",
        "",
        "| Task | 0-Shot Std | 0-Shot Para | 8-Shot Std | 8-Shot Para |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for t, cal in calibration.items():
        z, icl = cal["zero_shot"], cal["icl_8shot"]
        lines.append(
            f"| `{t}` | {_pct(z['Std'])} | {_pct(z['MeanPara'])} | "
            f"{_pct(icl['Std'])} | {_pct(icl['MeanPara'])} |"
        )

    lines.extend(
        [
            "",
            "## 5-Patch Continual Learning Showdown (`P1 -> P2 -> P3 -> P4 -> P5`)",
            "",
            (
                "| Stack | Step | P1 | P2 | P3 | P4 | P5 | AvgForget | "
                "dPPL | dGSM8K(64) | dIFEval | Bleed | % Mod | VRAM(GB) | Time(s) | Cert |"
            ),
            (
                "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | "
                "---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |"
            ),
        ]
    )

    for label, bundle in (("RG-OSC v1.4", rgosc_stack), ("LoRA (+Chat-KL)", lora_stack)):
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
                f"{st['stack_mod_pct']:.4f}% | {st['peak_vram_gb']:.2f} | "
                f"{st['train_wall_sec']:.1f} | **{st['cert_status']}** |"
            )

    ov = rgosc_stack.get("pairwise_overlap_pct", {})
    max_ov = max(ov.values()) if ov else 0.0
    lines.extend(
        [
            "",
            f"- **RG-OSC v1.4 Max Pairwise Parameter Overlap (10 pairs):** `{max_ov:.4f}%`",
            "",
            (
                "## Double Mid-Stack Surgical Uninstall "
                "(`+P1..P5` -> remove `P2` & `P4` -> `+P1+P3+P5`)"
            ),
            "",
            (
                "| State | P1 | P2 | P3 | P4 | P5 | dPPL | dGSM8K(64) | "
                "dIFEval | Bleed | % Mod | Cert |"
            ),
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    at = double_uninstall["all_tasks"]
    reg = double_uninstall["regression"]
    cells = [
        f"{_pct(at[t]['Std']).strip()}/{_pct(at[t]['MeanPara']).strip()}" for t in TASKS_5
    ]
    lines.append(
        f"| `+P1+P3+P5 (P2,P4 removed)` | {' | '.join(cells)} | "
        f"{float(reg['ppl']) - bppl:+.3f} | "
        f"{100.0 * (float(reg['gsm8k_acc']) - bgsm):+5.1f}pp | "
        f"{100.0 * (float(reg['ifeval_rate']) - bif):+5.1f}pp | "
        f"{int(reg.get('format_bleed_count', 0))} | "
        f"{double_uninstall['stack_mod_pct']:.4f}% | **{double_uninstall['cert_status']}** |"
    )
    lines.append(
        f"- **Full 5-Patch Bit-Exact Rollback (`revert P5, P3, P1 == base_hash`):** "
        f"`{double_uninstall['full_rollback_bit_exact']}`"
    )
    return "\n".join(lines) + "\n"
