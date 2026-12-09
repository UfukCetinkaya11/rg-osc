"""Scorecard formatting for Phase 2.1 (RG-OSC v1.1 Pure/+KL vs Tuned LoRA & Ablation)."""

from __future__ import annotations

from typing import Any


def _fmt_pct(v: float) -> str:
    return f"{100.0 * v:5.1f}%"


def format_phase2_1_markdown(
    *,
    model_id: str,
    base_reg: dict[str, Any],
    task_results: dict[str, dict[str, Any]],
    ablation: dict[str, dict[str, Any]],
    total_wall_sec: float,
) -> str:
    """Format the Phase 2.1 comparison table, DeltaW RMS ratio, ablation, and cert audit."""
    base_ppl = float(base_reg["ppl"])
    base_gsm = float(base_reg["gsm8k_acc"])
    base_if = float(base_reg["ifeval_rate"])

    lines = [
        f"# Phase 2.1 Scorecard — RG-OSC v1.1 on `{model_id}` (`enable_thinking=False`)",
        (
            f"- Unedited Baseline: WikiText-2 PPL=`{base_ppl:.3f}` | "
            f"GSM8K(32)=`{_fmt_pct(base_gsm)}` | IFEval=`{_fmt_pct(base_if)}` | "
            f"Total Wall=`{total_wall_sec:.1f}s`"
        ),
        "",
        "## Side-by-Side Comparison (`lr=3e-4`, 48 steps, Frobenius Trust Region `rho=0.15`)",
        "",
        (
            "| Task | Method | Std | Para-1 | Para-2 | Para-3 | Mean Para | Ret | "
            "dPPL | dGSM8K | dIFEval | dW/W | % Mod | Time(s) | Cert |"
        ),
        (
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | "
            "---: | ---: | ---: | ---: | ---: | ---: | --- |"
        ),
    ]

    order = [
        ("zero_shot", "0-Shot Base"),
        ("icl_8shot", "8-Shot ICL"),
        ("lora_3e4", "LoRA (3e-4)"),
        ("rg_osc_pure", "RG-OSC v1.1 (Pure)"),
        ("rg_osc_kl", "RG-OSC v1.1 (+KL)"),
    ]
    for task, mdict in task_results.items():
        for key, label in order:
            if key not in mdict:
                continue
            r = mdict[key]
            m = r["metrics"]
            reg = r["regression"]
            dppl = float(reg["ppl"]) - base_ppl
            dgsm = 100.0 * (float(reg["gsm8k_acc"]) - base_gsm)
            dif = 100.0 * (float(reg["ifeval_rate"]) - base_if)
            rms = float(r.get("delta_rms_ratio", 0.0))
            mod_pct = float(r.get("modified_param_pct", 0.0))
            t_sec = float(r.get("wall_sec", 0.0))
            cert_s = str(r.get("cert_status", "N/A"))
            lines.append(
                f"| `{task}` | {label} | {_fmt_pct(m['Std'])} | {_fmt_pct(m['Para-1'])} | "
                f"{_fmt_pct(m['Para-2'])} | {_fmt_pct(m['Para-3'])} | {_fmt_pct(m['MeanPara'])} | "
                f"{m['Retention']:.2f}x | {dppl:+.3f} | {dgsm:+5.1f}pp | {dif:+5.1f}pp | "
                f"{rms:.3f} | {mod_pct:.4f}% | {t_sec:.1f} | {cert_s} |"
            )

    if ablation:
        lines.extend(
            [
                "",
                "## Null-Space Projector Ablation (`lr=3e-4`, Trust Region `rho=0.15`)",
                "",
                (
                    "| Task | Variant | Std | Mean Para | Ret | dPPL | "
                    "dGSM8K | dIFEval | dW/W | Cert |"
                ),
                "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
            ]
        )
        pairs = [
            ("with_p_perp", "RG-OSC v1.1 (Pure)"),
            ("no_p_perp", "RG-OSC v1.1 (no P_perp)"),
        ]
        for task, pair in ablation.items():
            for key, label in pairs:
                r = pair[key]
                m = r["metrics"]
                reg = r["regression"]
                dppl = float(reg["ppl"]) - base_ppl
                dgsm = 100.0 * (float(reg["gsm8k_acc"]) - base_gsm)
                dif = 100.0 * (float(reg["ifeval_rate"]) - base_if)
                rms = float(r.get("delta_rms_ratio", 0.0))
                lines.append(
                    f"| `{task}` | {label} | {_fmt_pct(m['Std'])} | {_fmt_pct(m['MeanPara'])} | "
                    f"{m['Retention']:.2f}x | {dppl:+.3f} | {dgsm:+5.1f}pp | {dif:+5.1f}pp | "
                    f"{rms:.3f} | {r.get('cert_status', 'N/A')} |"
                )

    return "\n".join(lines) + "\n"
