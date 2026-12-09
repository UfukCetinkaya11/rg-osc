"""Scorecard formatting & failure diagnostics for Phase 2.2 (RG-OSC v1.2)."""

from __future__ import annotations

from typing import Any


def _fmt_pct(v: float) -> str:
    return f"{100.0 * v:5.1f}%"


def format_phase2_2_markdown(
    *,
    model_id: str,
    base_reg: dict[str, Any],
    task_results: dict[str, dict[str, Any]],
    total_wall_sec: float,
) -> str:
    """Format Phase 2.2 comparison table and brief failure diagnostics for non-certified runs."""
    base_ppl = float(base_reg["ppl"])
    base_gsm = float(base_reg["gsm8k_acc"])
    base_if = float(base_reg["ifeval_rate"])

    lines = [
        f"# Phase 2.2 Scorecard — RG-OSC v1.2 (Chat-Aligned Shield) on `{model_id}`",
        (
            f"- Unedited Baseline: WikiText-2 PPL=`{base_ppl:.3f}` | "
            f"GSM8K(32)=`{_fmt_pct(base_gsm)}` | IFEval=`{_fmt_pct(base_if)}` | "
            f"Total Wall=`{total_wall_sec:.1f}s`"
        ),
        "",
        (
            "## Side-by-Side Comparison (`lr=3e-4`, 48 steps, "
            "`tau_up=0.02`, `tau_down=0.15`, `rho=0.12`)"
        ),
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
        ("lora_chat_kl", "LoRA (3e-4, +Chat-KL)"),
        ("rg_osc_v1_2_pure", "RG-OSC v1.2 (Pure)"),
        ("rg_osc_v1_2_chat_kl", "RG-OSC v1.2 (+Chat-KL)"),
    ]
    diag_lines: list[str] = []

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

            diag = r.get("diagnostics", {})
            if dgsm < -2.0 and diag.get("gsm_failures"):
                diag_lines.append(f"### `{task}` — {label} (GSM8K regression `{dgsm:+.1f}pp`)")
                for fail in diag["gsm_failures"][:2]:
                    diag_lines.append(
                        f"- `{fail['item_id']}` (gold=`{fail['gold']}`, pred=`{fail['pred']}`): "
                        f"`{fail['snippet']}`"
                    )
            if dif < 0.0 and diag.get("ifeval_failures"):
                diag_lines.append(f"### `{task}` — {label} (IFEval regression `{dif:+.1f}pp`)")
                for fail in diag["ifeval_failures"][:2]:
                    diag_lines.append(f"- `{fail['check_id']}`: `{fail['snippet']}`")

    if diag_lines:
        lines.extend(["", "## Regression Failure Diagnostics (2 Samples per Failing Guard)", ""])
        lines.extend(diag_lines)

    return "\n".join(lines) + "\n"
