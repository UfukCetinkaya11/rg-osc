"""Phase 3B: 4B Scale 5-Patch Continual Learning Showdown + Double Mid-Stack Uninstall."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from rg_osc.eval import load_gsm8k, load_wikitext2_texts
from rg_osc.eval.phase3b_scorecard import format_phase3b_markdown
from rg_osc.eval.wall_benchmarks import (
    WallTaskSplit,
    build_abstention_guard_split,
    build_gsm8k_strict_split,
    build_policy_override_split,
    build_schema_transform_split,
    build_tool_call_strict_split,
)
from rg_osc.eval.wall_eval import eval_regression_suite_with_diagnostics, eval_wall_items
from rg_osc.model_loader import load_model_and_tokenizer
from rg_osc.rg_osc import (
    DEFAULT_DOMAIN_WEIGHTS,
    STACK_DOMAIN_WEIGHTS,
    CertificationThresholds,
    CompileConfig,
    LocalizationConfig,
    LoRAConfig,
    PatchStack,
    PreservationSample,
    build_chat_preservation_corpus,
    cache_balanced_kl_targets,
    certify_patch,
    collect_balanced_nullspace_projectors,
    compile_rg_osc_patch,
    compute_patch_overlap_pct,
    localize_contrastive_subspace,
    save_certificate,
    train_lora_baseline_patch,
)
from rg_osc.weights import compute_model_checksum, load_patch, save_patch


def _eval_all(
    model: PreTrainedModel, tok: PreTrainedTokenizerBase,
    splits: list[tuple[WallTaskSplit, int]], bsz: int,
) -> dict[str, dict[str, float]]:
    return {
        sp.task: eval_wall_items(
            model, tok, sp.test, few_shot=None, batch_size=bsz, max_new_tokens=mt
        )
        for sp, mt in splits
    }


def _certify(
    method: str, task: str, model_id: str, mod_pct: float, rollback_ok: bool,
    reg: dict[str, float], base_reg: dict[str, float], max_mod_pct: float, path: Path,
) -> dict[str, Any]:
    cert = certify_patch(
        method=method, task=task, base_model_id=model_id,
        modified_param_pct=mod_pct, bit_exact_rollback=rollback_ok,
        delta_wikitext2_ppl=reg["ppl"] - base_reg["ppl"],
        delta_gsm8k_acc=reg["gsm8k_acc"] - base_reg["gsm8k_acc"],
        delta_ifeval_pass_rate=reg["ifeval_rate"] - base_reg["ifeval_rate"],
        format_bleed_count=int(reg.get("format_bleed_count", 0)),
        thresholds=CertificationThresholds(max_modified_param_pct=max_mod_pct),
    )
    save_certificate(cert, path)
    return asdict(cert)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase 3B: 4B Scale 5-Patch Enterprise Stack")
    for flag, val, typ in (
        ("--model-id", "Qwen/Qwen3.5-4B", str), ("--fallback-model-id", "Qwen/Qwen3.5-2B", str),
        ("--batch-size", 32, int), ("--gsm-dev-slice", 64, int), ("--steps", 48, int),
        ("--lr", 3e-4, float), ("--tau-up", 0.035, float), ("--tau-down", 0.18, float),
        ("--rho-trust", 0.14, float), ("--beta-kl", 0.25, float),
    ):
        p.add_argument(flag, type=typ, default=val)
    p.add_argument("--output-dir", type=Path, default=Path("artifacts/phase3b"))
    p.add_argument("--reuse-patches", action="store_true")
    return p.parse_args()


def _load_target_model(
    model_id: str, fallback_id: str
) -> tuple[str, PreTrainedModel, PreTrainedTokenizerBase]:
    try:
        model, tok = load_model_and_tokenizer(model_id, device="cuda", dtype=torch.bfloat16)
        return model_id, model, tok
    except (OSError, RuntimeError, torch.cuda.OutOfMemoryError) as exc:
        print(f"[Phase 3B] Primary {model_id} failed ({exc}); falling back to {fallback_id}...")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        model, tok = load_model_and_tokenizer(fallback_id, device="cuda", dtype=torch.bfloat16)
        return fallback_id, model, tok


def _run_5patch_stack(
    model: PreTrainedModel, tok: PreTrainedTokenizerBase, *, mode: str, model_id: str,
    args: argparse.Namespace, splits: list[tuple[WallTaskSplit, int]],
    pres: list[PreservationSample], base_hash: str, base_reg: dict[str, float],
    wiki_texts: list[str], gsm_dev: Any, out_dir: Path,
) -> tuple[dict[str, Any], PatchStack]:
    stack = PatchStack(base_hash, sum(p.numel() for p in model.parameters()))
    labels = ["+P1", "+P1..P2", "+P1..P3", "+P1..P4", "+P1..P5"]
    steps_out: list[dict[str, Any]] = []

    for idx, (split, _) in enumerate(splits):
        print(f"[Phase 3B / {mode}] Step {idx + 1}/5: installing {split.task}...")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        t_step = time.perf_counter()

        pdir = out_dir / f"{mode}_step{idx + 1}_{split.task}"
        if args.reuse_patches and (pdir / "patch.safetensors").is_file():
            reloaded, plan, train_sec = load_patch(pdir), None, 0.0
        else:
            cum = stack.cumulative_preservation_samples(pres, tok)
            has_prior = idx > 0
            kl_t = cache_balanced_kl_targets(
                model, cum, per_domain=6, max_kl_tokens=64, device=torch.device("cuda")
            )
            kl_bsz, seed = (4 if has_prior else 3), 42 + idx
            if mode == "rg_osc":
                plan = localize_contrastive_subspace(
                    model, tok, split.support,
                    config=LocalizationConfig(
                        num_layers=8, neurons_per_layer=256, max_param_pct=0.30
                    ),
                    exclude_neurons_by_layer=stack.occupied_neurons_by_layer(),
                )
                projs = collect_balanced_nullspace_projectors(
                    model, plan, cum, tau_up=args.tau_up, tau_down=args.tau_down,
                    domain_weights=STACK_DOMAIN_WEIGHTS if has_prior else DEFAULT_DOMAIN_WEIGHTS,
                )
                patch = compile_rg_osc_patch(
                    model, tok, split.support, plan, projs, base_model_id=model_id,
                    config=CompileConfig(
                        steps=args.steps, lr=args.lr, micro_batch_size=1,
                        rho_trust=args.rho_trust, beta_kl=args.beta_kl, kl_batch_size=kl_bsz,
                        gradient_checkpointing=True, use_nullspace=True, seed=seed,
                    ),
                    kl_targets=kl_t,
                ).patch
            else:
                plan = None
                patch = train_lora_baseline_patch(
                    model, tok, split.support, base_model_id=model_id,
                    config=LoRAConfig(
                        rank=12, alpha=24.0, steps=args.steps, lr=args.lr, micro_batch_size=1,
                        beta_kl=args.beta_kl, kl_batch_size=kl_bsz,
                        gradient_checkpointing=True, seed=seed,
                    ),
                    kl_targets=kl_t,
                ).patch
            train_sec = time.perf_counter() - t_step
            save_patch(patch, pdir)
            reloaded = load_patch(pdir)
        peak_gb = (
            torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
        )
        stack.install(
            model, task=split.task, patch=reloaded, plan=plan, support_items=split.support
        )

        all_t = _eval_all(model, tok, splits, args.batch_size)
        reg, _ = eval_regression_suite_with_diagnostics(
            model, tok, wiki_texts=wiki_texts, gsm_dev=gsm_dev, batch_size=32
        )
        cert = _certify(
            f"stack_{mode}", labels[idx], model_id, stack.modified_param_pct, True,
            reg, base_reg, 1.50, pdir / "stack_certificate.json",
        )
        steps_out.append(
            {
                "label": labels[idx], "all_tasks": all_t, "regression": reg,
                "stack_mod_pct": stack.modified_param_pct, "peak_vram_gb": peak_gb,
                "train_wall_sec": train_sec, "cert_status": cert["status"], "certificate": cert,
            }
        )

    overlaps = {
        f"{stack.entries[i].task}_vs_{stack.entries[j].task}": round(
            compute_patch_overlap_pct(stack.entries[i].patch, stack.entries[j].patch), 4
        )
        for i in range(len(stack.entries)) for j in range(i + 1, len(stack.entries))
    }
    return {"steps": steps_out, "pairwise_overlap_pct": overlaps}, stack


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    t_total = time.perf_counter()
    model_id, model, tok = _load_target_model(args.model_id, args.fallback_model_id)
    total_params = sum(p.numel() for p in model.parameters())
    base_hash = compute_model_checksum(model)
    print(f"[Phase 3B] Loaded {model_id} ({total_params:,} params) in bf16 on CUDA.")
    wiki_texts = load_wikitext2_texts(max_chars=24000)
    gsm_dev = load_gsm8k(limit=args.gsm_dev_slice, split="test")
    splits: list[tuple[WallTaskSplit, int]] = [
        (build_policy_override_split(16, 60), 24),
        (build_schema_transform_split(16, 60), 48),
        (build_gsm8k_strict_split(16, 60), 384),
        (build_tool_call_strict_split(16, 60), 64),
        (build_abstention_guard_split(16, 60), 32),
    ]

    calibration: dict[str, dict[str, Any]] = {}
    for split, max_toks in splits[3:]:
        z_m = eval_wall_items(
            model, tok, split.test, few_shot=None, batch_size=args.batch_size,
            max_new_tokens=max_toks,
        )
        icl_m = eval_wall_items(
            model, tok, split.test, few_shot=split.support[:8], batch_size=args.batch_size,
            max_new_tokens=max_toks,
        )
        calibration[split.task] = {"zero_shot": z_m, "icl_8shot": icl_m}
        print(f"[Calib] {split.task}: 0S={100*z_m['Std']:.1f}% | 8S={100*icl_m['Std']:.1f}%")
        assert z_m["Std"] < 0.30 and icl_m["Std"] >= 0.65, f"Calibration failed on {split.task}!"

    pres = build_chat_preservation_corpus(
        model, tok, max_wiki_docs=16, num_gsm8k_train=24, max_seq_len=256,
        enable_thinking=False, device="cuda",
        cache_path=args.output_dir / "preservation_cache_4b.json",
    )
    base_reg, _ = eval_regression_suite_with_diagnostics(
        model, tok, wiki_texts=wiki_texts, gsm_dev=gsm_dev, batch_size=32
    )

    # 1. Sequential RG-OSC v1.4 (5-patch stack) + Double Mid-Stack Surgical Uninstall
    rgosc_bundle, rg_stack = _run_5patch_stack(
        model, tok, mode="rg_osc", model_id=model_id, args=args, splits=splits, pres=pres,
        base_hash=base_hash, base_reg=base_reg, wiki_texts=wiki_texts, gsm_dev=gsm_dev,
        out_dir=args.output_dir / "stack_rgosc",
    )

    print("\n[Phase 3B] Double mid-stack uninstall: removing P2 (schema) & P4 (tool_call)...")
    rg_stack.uninstall(model, "schema_transform")
    rg_stack.uninstall(model, "tool_call_strict")
    all_u = _eval_all(model, tok, splits, args.batch_size)
    reg_u, _ = eval_regression_suite_with_diagnostics(
        model, tok, wiki_texts=wiki_texts, gsm_dev=gsm_dev, batch_size=32
    )
    mod_u = rg_stack.modified_param_pct
    full_rev_ok = rg_stack.revert_all(model) == base_hash
    assert full_rev_ok, "Full 5-patch RG-OSC bit-exact rollback failed!"
    cert_u = _certify(
        "rg_osc_v1_4_double_uninstall", "+P1+P3+P5", model_id, mod_u, full_rev_ok,
        reg_u, base_reg, 1.50, args.output_dir / "double_uninstall_certificate.json",
    )
    double_uninstall: dict[str, Any] = {
        "all_tasks": all_u, "regression": reg_u, "stack_mod_pct": mod_u,
        "full_rollback_bit_exact": full_rev_ok, "cert_status": cert_u["status"],
        "certificate": cert_u,
    }

    # 2. Sequential LoRA (+Chat-KL) (5-patch stack)
    lora_bundle, lora_stack = _run_5patch_stack(
        model, tok, mode="lora", model_id=model_id, args=args, splits=splits, pres=pres,
        base_hash=base_hash, base_reg=base_reg, wiki_texts=wiki_texts, gsm_dev=gsm_dev,
        out_dir=args.output_dir / "stack_lora",
    )
    assert lora_stack.revert_all(model) == base_hash, "Sequential LoRA bit-exact rollback failed!"

    md = format_phase3b_markdown(
        model_id=model_id, total_params=total_params, base_reg=base_reg, calibration=calibration,
        rgosc_stack=rgosc_bundle, lora_stack=lora_bundle, double_uninstall=double_uninstall,
        total_wall_sec=time.perf_counter() - t_total,
    )
    (args.output_dir / "phase3b_scorecard.md").write_text(md, encoding="utf-8")
    (args.output_dir / "phase3b_scorecard.json").write_text(
        json.dumps(
            {
                "model_id": model_id, "total_params": total_params, "base_regression": base_reg,
                "calibration": calibration, "rgosc_stack": rgosc_bundle, "lora_stack": lora_bundle,
                "double_uninstall": double_uninstall,
                "total_wall_sec": time.perf_counter() - t_total,
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    print("\n" + md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
