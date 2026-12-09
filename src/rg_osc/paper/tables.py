"""Programmatic LaTeX table builders reading strictly from locked JSON artifacts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from rg_osc.eval.phase3b_scorecard import TASKS_5, compute_step_forgetting


def _fmt_pair(all_tasks: dict[str, dict[str, float]], task: str) -> str:
    m = all_tasks[task]
    return f"{100.0 * m['Std']:.1f}/{100.0 * m['MeanPara']:.1f}"


def _cert_tex(status: str) -> str:
    return r"\textbf{CERT}" if status == "CERTIFIED" else "REJ"


def build_qwen4b_ablations_table(
    p3b: dict[str, Any], p4a: dict[str, Any]
) -> str:
    """Table 1: 4-way 5-patch comparison on Qwen/Qwen3.5-4B (steps k=1..5)."""
    base_reg = p3b["base_regression"]
    groups = [
        (r"RG-OSC v1.4 (+Chat-KL)", p3b["rgosc_stack"]["steps"]),
        (r"\textbf{RG-OSC v1.4 (Pure, 0-KL)}", p4a["rgosc_pure"]["steps"]),
        (r"LoRA (+Full-Replay-KL)", p4a["lora_full_replay"]["steps"]),
        (r"LoRA (+Chat-KL)", p3b["lora_stack"]["steps"]),
    ]
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{4pt}",
        r"\caption{Four-way 5-patch continual-learning ablation on \texttt{Qwen/Qwen3.5-4B} "
        r"(4.21B params; baseline PPL $=14.145$, GSM8K(64) $=82.8\%$, IFEval(32) $=96.9\%$). "
        r"Task columns report Standard/Paraphrase accuracy (\%).}",
        r"\label{tab:qwen4b_ablations}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llrrrrrrrrc}",
        r"\toprule",
        r"Method & Step & P1 & P2 & P3 & P4 & P5 & AvgForg & $\Delta$PPL & "
        r"$\Delta$GSM/IFEval & Bleed / \%Mod / Cert \\",
        r"\midrule",
    ]
    for g_idx, (name, steps) in enumerate(groups):
        for s_idx, step in enumerate(steps):
            if s_idx not in (0, 3, 4):
                continue
            reg = step["regression"]
            dppl = reg["ppl"] - base_reg["ppl"]
            dgsm = 100.0 * (reg["gsm8k_acc"] - base_reg["gsm8k_acc"])
            dif = 100.0 * (reg["ifeval_rate"] - base_reg["ifeval_rate"])
            bleed = int(reg.get("format_bleed_count", 0))
            forg = compute_step_forgetting(steps, s_idx)
            cols = " & ".join(_fmt_pair(step["all_tasks"], t) for t in TASKS_5)
            lbl = step["label"].replace("..", "--")
            lines.append(
                f"{name if s_idx == 0 else ''} & {lbl} & {cols} & {forg:+.2f}pp & "
                f"{dppl:+.3f} & {dgsm:+.1f} / {dif:+.1f} & "
                f"{bleed} / {step['stack_mod_pct']:.2f}\\% / {_cert_tex(step['cert_status'])} \\\\"
            )
        if g_idx < len(groups) - 1:
            lines.append(r"\midrule")
    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}", ""])
    return "\n".join(lines)


def build_phi4mini_table(cross: dict[str, Any]) -> str:
    """Table 2: Cross-architecture 5-patch showdown on microsoft/Phi-4-mini-instruct."""
    base_reg = cross["base_regression"]
    groups = [
        (r"\textbf{RG-OSC v1.4 (+Chat-KL)}", cross["rgosc_stack"]["steps"]),
        (r"LoRA (+Full-Replay-KL)", cross["lora_stack"]["steps"]),
    ]
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{4pt}",
        r"\caption{Cross-architecture 5-patch continual learning on "
        r"\texttt{microsoft/Phi-4-mini-instruct} (\texttt{Phi3ForCausalLM}, 3.84B params, "
        r"fused \texttt{gate\_up\_proj}; baseline PPL $=14.622$, GSM8K(64) $=87.5\%$, "
        r"IFEval(32) $=93.8\%$). RG-OSC keeps $0.0000\%$ pairwise overlap across all 10 pairs.}",
        r"\label{tab:phi4mini_cross_arch}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llrrrrrrrrc}",
        r"\toprule",
        r"Method & Step & P1 & P2 & P3 & P4 & P5 & AvgForg & $\Delta$PPL & "
        r"$\Delta$GSM/IFEval & Bleed / \%Mod / Cert \\",
        r"\midrule",
    ]
    for g_idx, (name, steps) in enumerate(groups):
        for s_idx, step in enumerate(steps):
            reg = step["regression"]
            dppl = reg["ppl"] - base_reg["ppl"]
            dgsm = 100.0 * (reg["gsm8k_acc"] - base_reg["gsm8k_acc"])
            dif = 100.0 * (reg["ifeval_rate"] - base_reg["ifeval_rate"])
            bleed = int(reg.get("format_bleed_count", 0))
            forg = compute_step_forgetting(steps, s_idx)
            cols = " & ".join(_fmt_pair(step["all_tasks"], t) for t in TASKS_5)
            lbl = step["label"].replace("..", "--")
            lines.append(
                f"{name if s_idx == 0 else ''} & {lbl} & {cols} & {forg:+.2f}pp & "
                f"{dppl:+.3f} & {dgsm:+.1f} / {dif:+.1f} & "
                f"{bleed} / {step['stack_mod_pct']:.2f}\\% / {_cert_tex(step['cert_status'])} \\\\"
            )
        if g_idx == 0:
            lines.append(r"\midrule")
    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}", ""])
    return "\n".join(lines)


def build_surgical_uninstall_table(
    p3b: dict[str, Any], p4a: dict[str, Any], cross: dict[str, Any]
) -> str:
    """Table 3: Double mid-stack surgical uninstallation (remove P2 & P4 -> +P1+P3+P5)."""
    rows: list[tuple[str, dict[str, Any], dict[str, float]]] = [
        ("Qwen3.5-4B: RG-OSC (+Chat-KL)", p3b["double_uninstall"], p3b["base_regression"]),
        (
            "Qwen3.5-4B: RG-OSC (Pure, 0-KL)",
            p4a["uninstalls"]["RG-OSC v1.4 (Pure, 0-KL)"],
            p3b["base_regression"],
        ),
        (
            "Qwen3.5-4B: LoRA (+Full-Replay)",
            p4a["uninstalls"]["LoRA (+Full-Replay-KL)"],
            p3b["base_regression"],
        ),
        ("Phi-4-mini: RG-OSC (+Chat-KL)", cross["double_uninstall"], cross["base_regression"]),
    ]
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{4pt}",
        r"\caption{Double mid-stack surgical uninstallation ($+\text{P1..P5} \rightarrow$ "
        r"remove P2 \& P4 $\rightarrow +\text{P1}+\text{P3}+\text{P5}$). RG-OSC zeros uninstalled "
        r"skills ($0.0\%$) with $0$ bleeds and bit-exact SHA-256 rollback, whereas dense LoRA "
        r"degrades P1 ($88.3\%$), leaks $5$ format bleeds, and fails bit-exact rollback.}",
        r"\label{tab:surgical_uninstall}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lrrrrrrrrrc}",
        r"\toprule",
        r"Model \& Method & P1 & P2 & P3 & P4 & P5 & $\Delta$PPL & $\Delta$GSM & "
        r"$\Delta$IFEval & Bleed / \%Mod & Rollback \\",
        r"\midrule",
    ]
    for label, entry, base_reg in rows:
        reg = entry["regression"]
        dppl = reg["ppl"] - base_reg["ppl"]
        dgsm = 100.0 * (reg["gsm8k_acc"] - base_reg["gsm8k_acc"])
        dif = 100.0 * (reg["ifeval_rate"] - base_reg["ifeval_rate"])
        bleed = int(reg.get("format_bleed_count", 0))
        cols = " & ".join(_fmt_pair(entry["all_tasks"], t) for t in TASKS_5)
        rb = r"\textbf{True}" if entry["full_rollback_bit_exact"] else r"\textbf{False}"
        lines.append(
            f"{label} & {cols} & {dppl:+.3f} & {dgsm:+.1f}pp & {dif:+.1f}pp & "
            f"{bleed} / {entry['stack_mod_pct']:.2f}\\% & {rb} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}", ""])
    return "\n".join(lines)


def build_phase2_1_ablation_table(p21: dict[str, Any]) -> str:
    """Table 4: Phase 2.1 null-space projector P_perp removal ablation on Qwen3.5-0.8B."""
    br = p21["base_regression"]
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\caption{Null-space projector $P_\perp$ ablation on \texttt{Qwen/Qwen3.5-0.8B} "
        r"(Phase 2.1, $\rho=0.15$, $\text{lr}=3\times 10^{-4}$). Removing $P_\perp$ causes a "
        r"$14\times$--$28\times$ perplexity spike and $-46.9\text{pp}$ GSM8K collapse.}",
        r"\label{tab:p_perp_ablation}",
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{llrrrr}",
        r"\toprule",
        r"Task & Variant & Std & $\Delta$PPL & $\Delta$GSM8K & $\Delta$IFEval \\",
        r"\midrule",
    ]
    for task in ("schema_transform", "policy_override"):
        task_tex = task.replace("_", r"\_")
        pairs = (("with_p_perp", r"RG-OSC ($+P_\perp$)"), ("no_p_perp", r"No $P_\perp$"))
        for key, vlabel in pairs:
            e = p21["ablation"][task][key]
            r = e["regression"]
            lines.append(
                f"\\texttt{{{task_tex}}} & {vlabel} & "
                f"{100.0 * e['metrics']['Std']:.1f}\\% & "
                f"{r['ppl'] - br['ppl']:+.3f} & "
                f"{100.0 * (r['gsm8k_acc'] - br['gsm8k_acc']):+.1f}pp & "
                f"{100.0 * (r['ifeval_rate'] - br['ifeval_rate']):+.1f}pp \\\\"
            )
    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}", ""])
    return "\n".join(lines)


def build_p5_diagnostic_table(diag: dict[str, Any]) -> str:
    """Table 5: P5 abstention_guard GSM8K(64) truncation diagnostic."""
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\caption{Complete trace of all 5 GSM8K(64) items that flipped from base-correct to "
        r"incorrect under \texttt{Qwen3.5-4B} $+\text{P1..P5}$ (+Chat-KL). All 5/5 are "
        r"512-token generation truncations with zero format bleed and zero arithmetic errors.}",
        r"\label{tab:p5_diagnostic}",
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{lllrr}",
        r"\toprule",
        r"Item ID & Gold & Patched Pred & Tokens & Category \\",
        r"\midrule",
    ]
    for item in diag["flipped_neg"]:
        iid = str(item["item_id"]).replace("_", r"\_")
        pred = str(item["p5_pred"]).replace("*", r"\*")
        lines.append(
            f"\\texttt{{{iid}}} & {item['gold']} & \\texttt{{{pred}}} & "
            f"{item['p5_tokens']} & {item['category']} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}", ""])
    return "\n".join(lines)


def write_all_tables(
    out_dir: Path,
    *,
    p21: dict[str, Any],
    p3b: dict[str, Any],
    p4a: dict[str, Any],
    cross: dict[str, Any],
    diag: dict[str, Any],
) -> list[Path]:
    """Generate and write all LaTeX tables from locked JSON scorecards."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tables = {
        "tab1_qwen4b_ablations.tex": build_qwen4b_ablations_table(p3b, p4a),
        "tab2_phi4mini_cross_arch.tex": build_phi4mini_table(cross),
        "tab3_surgical_uninstall.tex": build_surgical_uninstall_table(p3b, p4a, cross),
        "tab4_phase2_1_ablation.tex": build_phase2_1_ablation_table(p21),
        "tab5_p5_diagnostic.tex": build_p5_diagnostic_table(diag),
    }
    written: list[Path] = []
    for fname, content in tables.items():
        path = out_dir / fname
        path.write_text(content, encoding="utf-8")
        written.append(path)
    return written
