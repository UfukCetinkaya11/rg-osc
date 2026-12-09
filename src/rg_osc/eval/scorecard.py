"""Scorecard formatting for Phase 1A before/after comparisons."""

from __future__ import annotations

from typing import Any


def _fmt_pct(val: float) -> str:
    return f"{100.0 * val:5.1f}%"


def _fmt_delta_pp(after: float, before: float) -> str:
    diff = 100.0 * (after - before)
    return f"{diff:+6.1f} pp"


def format_scorecard_markdown(
    *,
    model_id: str,
    slice_label: str,
    base: dict[str, Any],
    wsp: dict[str, Any],
    patch_summary: dict[str, Any],
) -> str:
    """Format a clean before/after markdown scorecard table."""
    base_tps = float(base["timing"]["overall_tokens_per_sec"])
    wsp_tps = float(wsp["timing"]["overall_tokens_per_sec"])
    base_vram = float(base["timing"]["peak_vram_mb"])
    wsp_vram = float(wsp["timing"]["peak_vram_mb"])
    base_ppl = float(base["wikitext2_ppl"]["perplexity"])
    wsp_ppl = float(wsp["wikitext2_ppl"]["perplexity"])

    rows: list[tuple[str, str, str, str]] = [
        (
            "MATH-500 Acc (Std)",
            _fmt_pct(base["math500"]["standard"]["accuracy"]),
            _fmt_pct(wsp["math500"]["standard"]["accuracy"]),
            _fmt_delta_pp(
                wsp["math500"]["standard"]["accuracy"],
                base["math500"]["standard"]["accuracy"],
            ),
        ),
        (
            "MATH-500 Acc (Para)",
            _fmt_pct(base["math500"]["paraphrase"]["accuracy"]),
            _fmt_pct(wsp["math500"]["paraphrase"]["accuracy"]),
            _fmt_delta_pp(
                wsp["math500"]["paraphrase"]["accuracy"],
                base["math500"]["paraphrase"]["accuracy"],
            ),
        ),
        (
            "MATH-500 Paraphrase Drop",
            _fmt_pct(base["math500"]["paraphrase_drop"]),
            _fmt_pct(wsp["math500"]["paraphrase_drop"]),
            _fmt_delta_pp(wsp["math500"]["paraphrase_drop"], base["math500"]["paraphrase_drop"]),
        ),
        (
            "MATH-500 Truncation (Std)",
            _fmt_pct(base["math500"]["standard"]["truncation_rate"]),
            _fmt_pct(wsp["math500"]["standard"]["truncation_rate"]),
            _fmt_delta_pp(
                wsp["math500"]["standard"]["truncation_rate"],
                base["math500"]["standard"]["truncation_rate"],
            ),
        ),
        (
            "GSM8K Acc (Std)",
            _fmt_pct(base["gsm8k"]["standard"]["accuracy"]),
            _fmt_pct(wsp["gsm8k"]["standard"]["accuracy"]),
            _fmt_delta_pp(
                wsp["gsm8k"]["standard"]["accuracy"],
                base["gsm8k"]["standard"]["accuracy"],
            ),
        ),
        (
            "GSM8K Acc (Para)",
            _fmt_pct(base["gsm8k"]["paraphrase"]["accuracy"]),
            _fmt_pct(wsp["gsm8k"]["paraphrase"]["accuracy"]),
            _fmt_delta_pp(
                wsp["gsm8k"]["paraphrase"]["accuracy"],
                base["gsm8k"]["paraphrase"]["accuracy"],
            ),
        ),
        (
            "GSM8K Paraphrase Drop",
            _fmt_pct(base["gsm8k"]["paraphrase_drop"]),
            _fmt_pct(wsp["gsm8k"]["paraphrase_drop"]),
            _fmt_delta_pp(wsp["gsm8k"]["paraphrase_drop"], base["gsm8k"]["paraphrase_drop"]),
        ),
        (
            "GSM8K Truncation (Std)",
            _fmt_pct(base["gsm8k"]["standard"]["truncation_rate"]),
            _fmt_pct(wsp["gsm8k"]["standard"]["truncation_rate"]),
            _fmt_delta_pp(
                wsp["gsm8k"]["standard"]["truncation_rate"],
                base["gsm8k"]["standard"]["truncation_rate"],
            ),
        ),
        (
            "WikiText-2 Perplexity",
            f"{base_ppl:.3f}",
            f"{wsp_ppl:.3f}",
            f"{wsp_ppl - base_ppl:+.3f}",
        ),
        (
            "IFEval Sanity Pass Rate",
            _fmt_pct(base["ifeval"]["pass_rate"]),
            _fmt_pct(wsp["ifeval"]["pass_rate"]),
            _fmt_delta_pp(wsp["ifeval"]["pass_rate"], base["ifeval"]["pass_rate"]),
        ),
        (
            "Throughput (tok/s)",
            f"{base_tps:.1f}",
            f"{wsp_tps:.1f}",
            f"{wsp_tps - base_tps:+.1f}",
        ),
        (
            "Peak VRAM (MiB)",
            f"{base_vram:.0f}",
            f"{wsp_vram:.0f}",
            f"{wsp_vram - base_vram:+.0f}",
        ),
    ]

    lines = [
        f"# Phase 1A Scorecard — `{model_id}` ({slice_label})",
        "",
        "| Metric | Unedited Baseline | WSP Patched | Delta |",
        "| --- | ---: | ---: | ---: |",
    ]
    for metric, b_val, w_val, d_val in rows:
        lines.append(f"| {metric} | {b_val} | {w_val} | {d_val} |")

    lines.extend(
        [
            "",
            "## Patch Audit Summary",
            f"- Layers edited: `{patch_summary['layers']}` (top-{patch_summary['top_k_cols']} "
            f"cols, alpha={patch_summary['alpha']})",
            f"- Modified params: `{patch_summary['modified_param_count']:,}` / "
            f"`{patch_summary['total_model_params']:,}` "
            f"(`{patch_summary['modified_param_pct']:.5f}%`)",
            f"- Practice split: `{patch_summary['num_looping']}` looping/truncated vs "
            f"`{patch_summary['num_clean']}` clean (`{patch_summary['partition_mode']}`)",
            f"- Bit-exact rollback verified: `{patch_summary['rollback_verified']}`",
            f"- Step A wall time: `{base['timing']['suite_wall_sec']:.1f}s` | "
            f"Step B wall time: `{wsp['timing']['suite_wall_sec']:.1f}s` | "
            f"WSP build time: `{patch_summary['wsp_build_sec']:.1f}s`",
        ]
    )
    return "\n".join(lines) + "\n"


def format_loop_repro_markdown(
    *,
    model_id: str,
    dev_slice: int,
    ctrl_off: dict[str, Any],
    base_on: dict[str, Any],
    wsp_on: dict[str, Any],
    audit: dict[str, Any],
) -> str:
    """Format Phase 1B Goal 1 (MIT Exp 8 Loop-Repair) scorecard table."""

    def _row(label: str, key: str, field: str, is_pct: bool = True) -> str:
        c, b, w = ctrl_off[key][field], base_on[key][field], wsp_on[key][field]
        if is_pct:
            delta = f"{100.0 * (w - b):+6.1f} pp"
            return f"| {label} | {_fmt_pct(c)} | {_fmt_pct(b)} | {_fmt_pct(w)} | {delta} |"
        return f"| {label} | {c:6.1f} | {b:6.1f} | {w:6.1f} | {w - b:+6.1f} |"

    ppl_c = ctrl_off["wikitext2_ppl"]["perplexity"]
    ppl_b = base_on["wikitext2_ppl"]["perplexity"]
    ppl_w = wsp_on["wikitext2_ppl"]["perplexity"]
    hdr = "| Metric | Thinking=OFF (Ctrl) | Thinking=ON Base | Thinking=ON WSP | Delta |"
    lines = [
        f"# Phase 1B Goal 1: MIT Exp 8 Loop-Repair — `{model_id}` (dev-slice={dev_slice})",
        "",
        hdr,
        "| --- | ---: | ---: | ---: | ---: |",
        _row("GSM8K Accuracy", "gsm8k", "accuracy", True),
        _row("GSM8K Truncation Rate", "gsm8k", "truncation_rate", True),
        _row("GSM8K Avg Gen Tokens", "gsm8k", "avg_generated_tokens", False),
        _row("MATH-500 Accuracy", "math500", "accuracy", True),
        _row("MATH-500 Truncation Rate", "math500", "truncation_rate", True),
        _row("MATH-500 Avg Gen Tokens", "math500", "avg_generated_tokens", False),
        (
            f"| WikiText-2 Perplexity | {ppl_c:.3f} | {ppl_b:.3f} | "
            f"{ppl_w:.3f} | {ppl_w - ppl_b:+.3f} |"
        ),
        (
            f"| Wall Time (s) | {ctrl_off['wall_sec']:.1f} | {base_on['wall_sec']:.1f} | "
            f"{wsp_on['wall_sec']:.1f} | {wsp_on['wall_sec'] - base_on['wall_sec']:+.1f} |"
        ),
        "",
        "## Token-Level Loop-Onset Contrast & Alpha Sweep Audit",
        (
            f"- Contrast: `{audit['contrast_mode']}` "
            f"(looping traces: `{audit['num_traces_with_loops']}/{audit['num_practice']}`, "
            f"loop toks: `{audit['num_loop_tokens']}`, "
            f"healthy toks: `{audit['num_healthy_tokens']}`)"
        ),
        f"- Selected alpha: `{audit['selected_alpha']}` | sweep: `{audit['alpha_sweep']}`",
        (
            f"- Layers: `{audit['layers']}` (top-{audit['top_k_cols']} cols) | "
            f"Modified: `{audit['modified_param_count']:,}` (`{audit['modified_param_pct']:.5f}%`)"
        ),
        (
            f"- Bit-exact rollback: `{audit['rollback_verified']}` | "
            f"WSP build+sweep time: `{audit['wsp_build_sec']:.1f}s`"
        ),
    ]
    return "\n".join(lines) + "\n"


def format_walls_markdown(
    *,
    model_id: str,
    gemma_status: str,
    base_ppl: float,
    wall_a: dict[str, dict[str, Any]],
    wall_b: dict[str, Any],
    total_wall_sec: float,
) -> str:
    """Format Phase 1B Goal 2 (Wall A & Wall B) scorecard tables."""
    hdr_a = (
        "| Task | Condition | Std | Para-1 | Para-2 | Para-3 | "
        "Mean Para | Retention | % Mod | PPL |"
    )
    lines = [
        f"# Phase 1B Goal 2: Failure Wall Benchmarks — `{model_id}` (`enable_thinking=False`)",
        f"- `google/gemma-3-270m-it`: `{gemma_status}` (proceeded on non-thinking `{model_id}`).",
        f"- Unedited WikiText-2 PPL: `{base_ppl:.3f}` | Total wall time: `{total_wall_sec:.1f}s`",
        "",
        "## Wall A — Prompt-Paraphrase Collapse",
        "",
        hdr_a,
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    conds = [("zero_shot", "0-Shot Base"), ("icl_8shot", "8-Shot ICL"), ("icl_wsp", "ICL-WSP")]
    for task, res in wall_a.items():
        for cond, label in conds:
            m = res[cond]
            mod_s = f"{res['patch_pct']:.4f}%" if cond == "icl_wsp" else "0.0000%"
            ppl_s = f"{res['wsp_ppl']:.3f}" if cond == "icl_wsp" else f"{base_ppl:.3f}"
            lines.append(
                f"| `{task}` | {label} | {_fmt_pct(m['Std'])} | {_fmt_pct(m['Para-1'])} | "
                f"{_fmt_pct(m['Para-2'])} | {_fmt_pct(m['Para-3'])} | {_fmt_pct(m['MeanPara'])} | "
                f"{m['Retention']:.2f}x | {mod_s} | {ppl_s} |"
            )

    hdr_b = "| Benchmark | Base Acc | Base Trunc | ICL-WSP Acc | ICL-WSP Trunc | Delta Acc |"
    lines.extend(
        [
            "",
            "## Wall B — Non-Looping Capability Creation (`enable_thinking=False`)",
            "",
            hdr_b,
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for bname in ("gsm8k", "math500"):
        b, w = wall_b["base"][bname], wall_b["wsp"][bname]
        lines.append(
            f"| `{bname}` | {_fmt_pct(b['accuracy'])} | {_fmt_pct(b['truncation_rate'])} | "
            f"{_fmt_pct(w['accuracy'])} | {_fmt_pct(w['truncation_rate'])} | "
            f"{100.0 * (w['accuracy'] - b['accuracy']):+6.1f} pp |"
        )
    return "\n".join(lines) + "\n"
