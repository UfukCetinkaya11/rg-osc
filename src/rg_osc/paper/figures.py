"""Programmatic publication-quality matplotlib figures from locked JSON scorecards."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from rg_osc.eval.phase3b_scorecard import TASKS_5, compute_step_forgetting

C_BLUE, C_TEAL, C_ORANGE = "#0072B2", "#009E73", "#E69F00"
C_VERM, C_PURPLE, C_GRAY = "#D55E00", "#CC79A7", "#555555"


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans", "font.size": 9.5,
            "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.0,
            "axes.spines.top": False, "axes.spines.right": False,
            "axes.grid": True, "grid.alpha": 0.25, "grid.linestyle": "--",
        }
    )


def _save_fig(fig: Any, out_dir: Path, stem: str) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_p, png_p = out_dir / f"{stem}.pdf", out_dir / f"{stem}.png"
    fig.savefig(pdf_p, bbox_inches="tight", pad_inches=0.12)
    fig.savefig(png_p, dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    return [pdf_p, png_p]


def plot_fig1_degradation_curves(
    out_dir: Path, p3b: dict[str, Any], p4a: dict[str, Any], cross: dict[str, Any]
) -> list[Path]:
    """Fig 1: 2x3 continual-learning degradation curves on Qwen3.5-4B & Phi-4-mini."""
    _apply_style()
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 5.8), sharex=True)
    xs = [1, 2, 3, 4, 5]
    s_rg = {"color": C_BLUE, "marker": "s", "ls": "-", "lw": 2.0, "zorder": 4}
    s_pure = {
        "color": C_TEAL, "marker": "o", "ls": "--", "lw": 2.0,
        "markerfacecolor": "white", "markeredgewidth": 1.6, "zorder": 6,
    }
    s_lfr = {"color": C_ORANGE, "marker": "^", "ls": "--", "lw": 2.0, "zorder": 3}
    s_lkl = {"color": C_VERM, "marker": "D", "ls": ":", "lw": 2.0, "zorder": 3}

    q_series = [
        ("RG-OSC (+Chat-KL)", p3b["rgosc_stack"]["steps"], s_rg),
        ("RG-OSC Pure (0-KL)", p4a["rgosc_pure"]["steps"], s_pure),
        ("LoRA (+Full-Replay)", p4a["lora_full_replay"]["steps"], s_lfr),
        ("LoRA (+Chat-KL)", p3b["lora_stack"]["steps"], s_lkl),
    ]
    p_series = [
        ("RG-OSC (+Chat-KL)", cross["rgosc_stack"]["steps"], s_rg),
        ("LoRA (+Full-Replay)", cross["lora_stack"]["steps"], s_lfr),
    ]
    rows = (
        ("Qwen3.5-4B (4.21B)", q_series, p3b["base_regression"]),
        ("Phi-4-mini (3.84B)", p_series, cross["base_regression"]),
    )
    for row, (title_prefix, series, base_reg) in enumerate(rows):
        for name, steps, style in series:
            forgs = [compute_step_forgetting(steps, i) for i in range(len(steps))]
            difs = [
                100.0 * (s["regression"]["ifeval_rate"] - base_reg["ifeval_rate"]) for s in steps
            ]
            bleeds = [int(s["regression"].get("format_bleed_count", 0)) for s in steps]
            axes[row, 0].plot(xs, forgs, label=name, **style)
            axes[row, 1].plot(xs, difs, label=name, **style)
            axes[row, 2].plot(xs, bleeds, label=name, **style)
        axes[row, 0].axhline(0.0, color=C_GRAY, lw=0.8, ls=":")
        axes[row, 1].axhline(-3.5, color=C_GRAY, lw=0.9, ls="--")
        axes[row, 2].axhline(0.0, color=C_GRAY, lw=0.8, ls=":")
        axes[row, 0].set_ylabel(f"{title_prefix}\nAvg Forgetting (pp)")
        axes[row, 1].set_ylabel("dIFEval(32) (pp)")
        axes[row, 2].set_ylabel("Format Bleeds (#)")

    axes[0, 0].set_title("Cross-Task Forgetting (Lower Better)")
    axes[0, 1].set_title("Instruction-Following Drift (dIFEval)")
    axes[0, 2].set_title("Out-of-Domain Format Bleeds")
    for col in range(3):
        axes[1, col].set_xlabel("Sequential Patches Installed (k)")
        axes[1, col].set_xticks(xs)
    axes[0, 0].legend(loc="upper left", frameon=True, framealpha=0.92)
    axes[1, 0].legend(loc="upper left", frameon=True, framealpha=0.92)
    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig1_degradation_curves")


def plot_fig2_sparsity_frontier(
    out_dir: Path, p3b: dict[str, Any], p4a: dict[str, Any], cross: dict[str, Any]
) -> list[Path]:
    """Fig 2: Log-scale % Weights Modified vs General Degradation (|dIFEval| + |dGSM8K|)."""
    _apply_style()
    fig, ax = plt.subplots(figsize=(7.8, 4.6))
    pts: list[tuple[str, float, float, str, str, tuple[float, float], str]] = []

    def _add(
        label: str, step: dict[str, Any], br: dict[str, float], color: str,
        off: tuple[float, float], ha: str = "left",
    ) -> None:
        reg = step["regression"]
        deg = abs(100.0 * (reg["ifeval_rate"] - br["ifeval_rate"])) + abs(
            100.0 * (reg["gsm8k_acc"] - br["gsm8k_acc"])
        )
        pts.append((label, float(step["stack_mod_pct"]), deg, step["cert_status"], color, off, ha))

    qb, pb = p3b["base_regression"], cross["base_regression"]
    _add("Qwen4B RG-OSC +KL (5P)", p3b["rgosc_stack"]["steps"][-1], qb, C_BLUE, (36, 72))
    _add("Phi4m RG-OSC +KL (4P)", cross["rgosc_stack"]["steps"][3], pb, C_PURPLE, (44, 52))
    _add("Phi4m RG-OSC +KL (5P)", cross["rgosc_stack"]["steps"][-1], pb, C_PURPLE, (36, 30))
    _add("Qwen4B RG-OSC Pure (5P)", p4a["rgosc_pure"]["steps"][-1], qb, C_TEAL, (42, 8))
    _add("Qwen4B RG-OSC +KL (4P)", p3b["rgosc_stack"]["steps"][3], qb, C_BLUE, (52, -14))
    lfr, lkl = p4a["lora_full_replay"]["steps"][-1], p3b["lora_stack"]["steps"][-1]
    plfr = cross["lora_stack"]["steps"][-1]
    _add("Qwen4B LoRA +FullRep (5P)", lfr, qb, C_ORANGE, (-18, -2), ha="right")
    _add("Qwen4B LoRA +ChatKL (5P)", lkl, qb, C_VERM, (-18, 2), ha="right")
    _add("Phi4m LoRA +FullRep (5P)", plfr, pb, C_VERM, (-18, 0), ha="right")

    for label, x_mod, y_deg, cert, color, (dx, dy), ha in pts:
        marker, size = ("*", 180) if cert == "CERTIFIED" else ("X", 95)
        ax.scatter(
            x_mod, y_deg, s=size, c=color, marker=marker, edgecolors="black", lw=0.7, zorder=4
        )
        ax.annotate(
            f"{label} [{cert}]", (x_mod, y_deg), xytext=(dx, dy), textcoords="offset points",
            ha=ha, va="center", fontsize=7.5,
            arrowprops={"arrowstyle": "-", "color": C_GRAY, "lw": 0.7, "shrinkB": 5},
        )
    ax.axvspan(0.7, 1.5, color=C_TEAL, alpha=0.08, label="RG-OSC Certified Sparsity Zone (<=1.5%)")
    ax.set_xscale("log")
    ax.set_xlim(0.6, 90.0)
    ax.set_ylim(-5.0, 58.0)
    ax.set_xlabel("% of Total Model Weights Modified (log scale)")
    ax.set_ylabel("Total General Degradation: |dIFEval(32)| + |dGSM8K(64)| (pp)")
    ax.set_title("Sparsity-Containment Frontier Across 3.8B-4.2B Architectures (29x-41x Gap)")
    ax.legend(loc="upper left", frameon=True)
    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig2_sparsity_frontier")


def plot_fig3_geometric_ablation(
    out_dir: Path, p21: dict[str, Any], p3b: dict[str, Any], p4a: dict[str, Any]
) -> list[Path]:
    """Fig 3: P_perp removal shock (Phase 2.1) + Pure 0-KL 5-patch certification (Phase 4A)."""
    _apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.2))
    br21 = p21["base_regression"]
    tasks = ["schema_transform", "policy_override"]
    with_p = [p21["ablation"][t]["with_p_perp"]["regression"]["ppl"] - br21["ppl"] for t in tasks]
    no_p = [p21["ablation"][t]["no_p_perp"]["regression"]["ppl"] - br21["ppl"] for t in tasks]
    x, w = np.arange(len(tasks)), 0.34
    b1 = ax1.bar(x - w / 2, with_p, w, label="RG-OSC (+P_perp)", color=C_BLUE)
    b2 = ax1.bar(x + w / 2, no_p, w, label="Ablated (no P_perp)", color=C_VERM)
    for bar in (*b1, *b2):
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.15, f"+{h:.2f}", ha="center", fontsize=8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(["Schema\n(28x spike)", "Policy\n(14x spike)"])
    ax1.set_ylabel("WikiText-2 Perplexity Increase (dPPL)")
    ax1.set_title("(a) Removing P_perp Causes 14x-28x PPL Collapse")
    ax1.set_ylim(0, 8.2)
    ax1.legend(loc="upper right", frameon=True)

    br4 = p3b["base_regression"]
    methods = ["RG-OSC\nPure (0-KL)", "RG-OSC\n(+Chat-KL)", "LoRA\n(+Full-Replay)"]
    steps5 = [
        p4a["rgosc_pure"]["steps"][-1],
        p3b["rgosc_stack"]["steps"][-1],
        p4a["lora_full_replay"]["steps"][-1],
    ]
    d_if = [abs(100.0 * (s["regression"]["ifeval_rate"] - br4["ifeval_rate"])) for s in steps5]
    bleeds = [int(s["regression"].get("format_bleed_count", 0)) for s in steps5]
    dppl5 = [s["regression"]["ppl"] - br4["ppl"] for s in steps5]
    x2, w2 = np.arange(len(methods)), 0.26

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.spines["right"].set_visible(True)
    ax2_r.spines["right"].set_color(C_TEAL)
    ax2_r.tick_params(axis="y", colors=C_TEAL)
    ax2_r.set_ylabel("WikiText-2 dPPL (Right Axis)", color=C_TEAL)
    ax2_r.grid(False)

    h1 = ax2.bar(x2 - w2, d_if, w2, label="|dIFEval(32)| (pp)", color=C_ORANGE)
    h2 = ax2.bar(x2, bleeds, w2, label="Format Bleeds (#)", color=C_VERM)
    h3 = ax2_r.bar(x2 + w2, dppl5, w2, label="dPPL (Right Axis)", color=C_TEAL)
    for idx, val in enumerate(d_if):
        ax2.text(idx - w2, val + 0.4, f"{val:.1f}", ha="center", fontsize=7.5)
    for idx, val in enumerate(bleeds):
        ax2.text(idx, val + 0.4, f"{val}", ha="center", fontsize=7.5)
    for idx, val in enumerate(dppl5):
        ax2_r.text(idx + w2, val + 0.04, f"+{val:.2f}", ha="center", fontsize=7.5, color=C_TEAL)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(methods)
    ax2.set_ylabel("|dIFEval(32)| (pp) & Bleeds (#)")
    ax2.set_title("(b) Pure Geometry (0-KL) Achieves 5-Patch CERTIFIED")
    ax2.set_ylim(0, 22.5)
    ax2_r.set_ylim(0, 2.25)
    ax2.legend(handles=[h1, h2, h3], loc="upper left", frameon=True)
    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig3_geometric_ablation")


def plot_fig4_surgical_uninstall(
    out_dir: Path, p3b: dict[str, Any], p4a: dict[str, Any], cross: dict[str, Any]
) -> list[Path]:
    """Fig 4: Before/after double mid-stack surgical uninstallation (remove P2 & P4)."""
    _apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.4), sharey=True)
    x, w = np.arange(len(TASKS_5)), 0.35
    short_labels = ["P1\n(kept)", "P2\n(removed)", "P3\n(kept)", "P4\n(removed)", "P5\n(kept)"]
    panels = [
        (
            ax1, "Qwen3.5-4B: RG-OSC Pure (0-KL)\nBleed=0, Rollback=True (vs LoRA Rollback=False)",
            p4a["rgosc_pure"]["steps"][-1]["all_tasks"],
            p4a["uninstalls"]["RG-OSC v1.4 (Pure, 0-KL)"]["all_tasks"],
        ),
        (
            ax2, "Phi-4-mini (3.84B): RG-OSC (+Chat-KL)\nCERTIFIED, Bleed=0, Rollback=True",
            cross["rgosc_stack"]["steps"][-1]["all_tasks"],
            cross["double_uninstall"]["all_tasks"],
        ),
    ]
    legend_handles: list[Any] = []
    for idx, (ax, title, before, after) in enumerate(panels):
        b_vals = [100.0 * before[t]["Std"] for t in TASKS_5]
        a_vals = [100.0 * after[t]["Std"] for t in TASKS_5]
        bars1 = ax.bar(x - w / 2, b_vals, w, label="Before (+P1..P5)", color=C_BLUE)
        bars2 = ax.bar(x + w / 2, a_vals, w, label="After (+P1+P3+P5)", color=C_TEAL)
        if idx == 0:
            legend_handles = [bars1, bars2]
        for bar in (*bars1, *bars2):
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.0f}%", ha="center", fontsize=6.8
            )
        ax.set_xticks(x)
        ax.set_xticklabels(short_labels)
        ax.set_title(title)
        ax.set_ylim(0, 116)
    ax1.set_ylabel("Standard Task Accuracy (%)")
    fig.subplots_adjust(top=0.78, wspace=0.10)
    fig.legend(
        handles=legend_handles,
        labels=["Before (+P1..P5)", "After (+P1+P3+P5)"],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=2,
        frameon=True,
    )
    return _save_fig(fig, out_dir, "fig4_surgical_uninstall")


def write_all_figures(
    out_dir: Path, *, p21: dict[str, Any], p3b: dict[str, Any],
    p4a: dict[str, Any], cross: dict[str, Any],
) -> list[Path]:
    """Generate all 4 publication-quality figures (.pdf + .png)."""
    written: list[Path] = []
    written.extend(plot_fig1_degradation_curves(out_dir, p3b, p4a, cross))
    written.extend(plot_fig2_sparsity_frontier(out_dir, p3b, p4a, cross))
    written.extend(plot_fig3_geometric_ablation(out_dir, p21, p3b, p4a))
    written.extend(plot_fig4_surgical_uninstall(out_dir, p3b, p4a, cross))
    return written
