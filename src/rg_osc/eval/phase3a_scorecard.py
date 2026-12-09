"""Scorecard formatting for Phase 3A (Unified Certification, 3-Patch Stack, Mid-Stack Uninstall)."""

from __future__ import annotations

from typing import Any


def _pct(v: float) -> str:
    return f"{100.0 * v:5.1f}%"


def _forgetting(steps: list[dict[str, Any]], tasks: list[str]) -> float:
    """Average accuracy drop of earlier tasks after installing later tasks (Std & MeanPara avg)."""
    if len(steps) < 2:
        return 0.0
    final_scores = steps[-1]["all_tasks"]
    drops: list[float] = []
    for i, task in enumerate(tasks[:-1]):
        init_m = steps[i]["all_tasks"][task]
        fin_m = final_scores[task]
        init_avg = 0.5 * (float(init_m["Std"]) + float(init_m["MeanPara"]))
        fin_avg = 0.5 * (float(fin_m["Std"]) + float(fin_m["MeanPara"]))
        drops.append(100.0 * (init_avg - fin_avg))
    return sum(drops) / max(len(drops), 1)


def format_phase3a_markdown(
    *,
    model_id: str,
    base_reg: dict[str, Any],
    part_a: dict[str, dict[str, Any]],
    part_b_rgosc: dict[str, Any],
    part_b_lora: dict[str, Any],
    part_c: dict[str, Any],
    total_wall_sec: float,
) -> str:
    """Format complete Phase 3A Part A, Part B, and Part C scorecards."""
    bppl = float(base_reg["ppl"])
    bgsm = float(base_reg["gsm8k_acc"])
    bif = float(base_reg["ifeval_rate"])
    tasks = ["policy_override", "schema_transform", "gsm8k_strict"]

    lines = [
        f"# Phase 3A Scorecard — RG-OSC v1.3 & Sequential Composition on `{model_id}`",
        (
            f"- Unedited Baseline: WikiText-2 PPL=`{bppl:.3f}` | GSM8K(32)=`{_pct(bgsm)}` | "
            f"IFEval(32)=`{_pct(bif)}` | Bleed=`{int(base_reg.get('format_bleed_count', 0))}` | "
            f"Total Wall=`{total_wall_sec:.1f}s`"
        ),
        "",
        (
            "## Part A — Single-Patch Unified `RG-OSC v1.3 (+Chat-KL)` Audit "
            "(`tau_up=0.05, tau_down=0.20, rho=0.15`)"
        ),
        "",
        (
            "| Task | Std | Mean Para | Ret | dPPL | dGSM8K | dIFEval(32) | "
            "Bleed | dW/W | % Mod | Time(s) | Cert |"
        ),
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for task in tasks:
        r = part_a[task]
        m, reg = r["metrics"], r["regression"]
        dppl = float(reg["ppl"]) - bppl
        dgsm = 100.0 * (float(reg["gsm8k_acc"]) - bgsm)
        dif = 100.0 * (float(reg["ifeval_rate"]) - bif)
        bleed = int(reg.get("format_bleed_count", 0))
        lines.append(
            f"| `{task}` | {_pct(m['Std'])} | {_pct(m['MeanPara'])} | {m['Retention']:.2f}x | "
            f"{dppl:+.3f} | {dgsm:+5.1f}pp | {dif:+5.1f}pp | {bleed} | "
            f"{r['delta_rms_ratio']:.3f} | {r['modified_param_pct']:.4f}% | "
            f"{r['wall_sec']:.1f} | **{r['cert_status']}** |"
        )

    lines.extend(
        [
            "",
            (
                "## Part B — 3-Patch Sequential Stack Showdown "
                "(`P1: policy -> P2: schema -> P3: gsm8k`)"
            ),
            "",
            (
                "| Stack | Step | P1 (Std/Para) | P2 (Std/Para) | P3 (Std/Para) | "
                "dPPL | dGSM8K | dIFEval | Bleed | % Mod | Cert |"
            ),
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for label, bundle in (("RG-OSC v1.3", part_b_rgosc), ("LoRA (+Chat-KL)", part_b_lora)):
        for st in bundle["steps"]:
            at = st["all_tasks"]
            reg = st["regression"]
            p1 = f"{_pct(at['policy_override']['Std'])}/{_pct(at['policy_override']['MeanPara'])}"
            p2 = f"{_pct(at['schema_transform']['Std'])}/{_pct(at['schema_transform']['MeanPara'])}"
            p3 = f"{_pct(at['gsm8k_strict']['Std'])}/{_pct(at['gsm8k_strict']['MeanPara'])}"
            dppl = float(reg["ppl"]) - bppl
            dgsm = 100.0 * (float(reg["gsm8k_acc"]) - bgsm)
            dif = 100.0 * (float(reg["ifeval_rate"]) - bif)
            bleed = int(reg.get("format_bleed_count", 0))
            lines.append(
                f"| {label} | `{st['label']}` | {p1} | {p2} | {p3} | "
                f"{dppl:+.3f} | {dgsm:+5.1f}pp | {dif:+5.1f}pp | {bleed} | "
                f"{st['stack_mod_pct']:.4f}% | **{st['cert_status']}** |"
            )

    rg_f = _forgetting(part_b_rgosc["steps"], tasks)
    lo_f = _forgetting(part_b_lora["steps"], tasks)
    ov = part_b_rgosc.get("pairwise_overlap_pct", {})
    lines.extend(
        [
            "",
            (
                f"- **Cross-Task Forgetting (Avg Drop of P1 & P2 after P3):** "
                f"`RG-OSC v1.3` = `{rg_f:+.2f}pp` vs `LoRA (+Chat-KL)` = `{lo_f:+.2f}pp`"
            ),
            f"- **RG-OSC Pairwise Parameter Overlap:** `{ov}`",
            "",
            (
                "## Part C — Mid-Stack Surgical Uninstall "
                "(`+P1+P2+P3` -> uninstall `P2: schema_transform`)"
            ),
            "",
            (
                "| State | P1 (Std/Para) | P2 (Std/Para) | P3 (Std/Para) | "
                "dPPL | dGSM8K | dIFEval | Bleed | % Mod | Cert |"
            ),
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    at = part_c["all_tasks"]
    reg = part_c["regression"]
    p1 = f"{_pct(at['policy_override']['Std'])}/{_pct(at['policy_override']['MeanPara'])}"
    p2 = f"{_pct(at['schema_transform']['Std'])}/{_pct(at['schema_transform']['MeanPara'])}"
    p3 = f"{_pct(at['gsm8k_strict']['Std'])}/{_pct(at['gsm8k_strict']['MeanPara'])}"
    lines.append(
        f"| `+P1+P3 (P2 removed)` | {p1} | {p2} | {p3} | "
        f"{float(reg['ppl']) - bppl:+.3f} | "
        f"{100.0 * (float(reg['gsm8k_acc']) - bgsm):+5.1f}pp | "
        f"{100.0 * (float(reg['ifeval_rate']) - bif):+5.1f}pp | "
        f"{int(reg.get('format_bleed_count', 0))} | "
        f"{part_c['stack_mod_pct']:.4f}% | **{part_c['cert_status']}** |"
    )
    lines.append(
        f"- **Full Stack Bit-Exact Rollback (`revert P3, P1 == base_hash`):** "
        f"`{part_c['full_rollback_bit_exact']}`"
    )
    return "\n".join(lines) + "\n"
