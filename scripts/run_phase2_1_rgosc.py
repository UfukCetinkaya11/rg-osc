"""Phase 2.1: RG-OSC v1.1 (Pure & +KL) vs Tuned LoRA (lr=3e-4) & P_perp Ablation."""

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
from rg_osc.eval.phase2_1_scorecard import format_phase2_1_markdown
from rg_osc.eval.wall_benchmarks import (
    WallItem,
    WallTaskSplit,
    build_gsm8k_strict_split,
    build_policy_override_split,
    build_schema_transform_split,
)
from rg_osc.eval.wall_eval import eval_regression_suite, eval_wall_items
from rg_osc.model_loader import load_model_and_tokenizer
from rg_osc.rg_osc import (
    CompileConfig,
    LocalizationConfig,
    LoRAConfig,
    build_preservation_corpus,
    certify_patch,
    collect_nullspace_projectors,
    compile_rg_osc_patch,
    localize_contrastive_subspace,
    save_certificate,
    train_lora_baseline_patch,
)
from rg_osc.weights import (
    WeightPatch,
    apply_patch,
    compute_model_checksum,
    load_patch,
    revert_patch,
    save_patch,
)


def _eval_and_certify(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    patch: WeightPatch,
    *,
    method: str,
    task: str,
    test_items: list[WallItem],
    max_new_tokens: int,
    base_hash: str,
    base_reg: dict[str, float],
    wiki_texts: list[str],
    gsm_dev: Any,
    batch_size: int,
    patch_dir: Path,
    train_wall_sec: float,
    delta_rms_ratio: float,
) -> dict[str, Any]:
    save_patch(patch, patch_dir)
    reloaded = load_patch(patch_dir)
    apply_patch(model, reloaded, verify_base=True, verify_patched=True)

    metrics = eval_wall_items(
        model, tokenizer, test_items, few_shot=None,
        batch_size=batch_size, max_new_tokens=max_new_tokens,
    )
    reg = eval_regression_suite(
        model, tokenizer, wiki_texts=wiki_texts, gsm_dev=gsm_dev, batch_size=32
    )
    reverted = revert_patch(model, reloaded, verify_reverted=True)
    rollback_ok = reverted == base_hash
    assert rollback_ok, f"Bit-exact rollback failed for {method}/{task}!"

    cert = certify_patch(
        method=method,
        task=task,
        base_model_id=reloaded.manifest.base_model_id,
        modified_param_pct=reloaded.manifest.modified_param_pct,
        bit_exact_rollback=rollback_ok,
        delta_wikitext2_ppl=reg["ppl"] - base_reg["ppl"],
        delta_gsm8k_acc=reg["gsm8k_acc"] - base_reg["gsm8k_acc"],
        delta_ifeval_pass_rate=reg["ifeval_rate"] - base_reg["ifeval_rate"],
    )
    save_certificate(cert, patch_dir / "certificate.json")
    return {
        "metrics": metrics,
        "regression": reg,
        "modified_param_pct": reloaded.manifest.modified_param_pct,
        "modified_param_count": reloaded.manifest.modified_param_count,
        "delta_rms_ratio": delta_rms_ratio,
        "wall_sec": train_wall_sec,
        "cert_status": cert.status,
        "certificate": asdict(cert),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 2.1: RG-OSC v1.1 Benchmark")
    parser.add_argument("--model-id", default="Qwen/Qwen3.5-0.8B")
    parser.add_argument("--batch-size", type=int, default=60)
    parser.add_argument("--gsm-dev-slice", type=int, default=32)
    parser.add_argument("--steps", type=int, default=48)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--rho-trust", type=float, default=0.15)
    parser.add_argument("--tau-up", type=float, default=0.05)
    parser.add_argument("--tau-down", type=float, default=0.25)
    parser.add_argument("--beta-kl", type=float, default=0.2)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/phase2_1"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    t_total = time.perf_counter()

    print(f"[Phase 2.1] Loading {args.model_id} in bf16 on CUDA...")
    model, tokenizer = load_model_and_tokenizer(args.model_id, device="cuda", dtype=torch.bfloat16)
    base_hash = compute_model_checksum(model)
    wiki_texts = load_wikitext2_texts(max_chars=24000)
    gsm_dev = load_gsm8k(limit=args.gsm_dev_slice, split="test")
    pres_corpus = build_preservation_corpus(max_wiki_docs=16, num_gsm8k_train=24)
    print(f"[Phase 2.1] Preservation corpus size: {len(pres_corpus)} disjoint texts")

    print("[Phase 2.1] Evaluating unedited regression baseline...")
    base_reg = eval_regression_suite(
        model, tokenizer, wiki_texts=wiki_texts, gsm_dev=gsm_dev, batch_size=32
    )

    splits: list[tuple[WallTaskSplit, int]] = [
        (build_schema_transform_split(16, 60), 48),
        (build_policy_override_split(16, 60), 24),
        (build_gsm8k_strict_split(16, 60), 384),
    ]

    task_results: dict[str, dict[str, Any]] = {}
    ablation_results: dict[str, dict[str, Any]] = {}

    for split, max_toks in splits:
        print(f"\n[Phase 2.1] === Task: {split.task} ===")
        t0 = time.perf_counter()
        zero_m = eval_wall_items(
            model, tokenizer, split.test, few_shot=None,
            batch_size=args.batch_size, max_new_tokens=max_toks,
        )
        t_zero = time.perf_counter() - t0

        t0 = time.perf_counter()
        icl_m = eval_wall_items(
            model, tokenizer, split.test, few_shot=split.support[:8],
            batch_size=args.batch_size, max_new_tokens=max_toks,
        )
        t_icl = time.perf_counter() - t0
        print(
            f"  Reference: 0-Shot Std={100*zero_m['Std']:.1f}% | "
            f"8-Shot Std={100*icl_m['Std']:.1f}%"
        )

        # Fair Tuned LoRA (lr=3e-4, 48 steps)
        lora_out = train_lora_baseline_patch(
            model, tokenizer, split.support, base_model_id=args.model_id,
            config=LoRAConfig(rank=12, alpha=24.0, steps=args.steps, lr=args.lr),
        )
        lora_res = _eval_and_certify(
            model, tokenizer, lora_out.patch, method="lora_3e4", task=split.task,
            test_items=split.test, max_new_tokens=max_toks, base_hash=base_hash,
            base_reg=base_reg, wiki_texts=wiki_texts, gsm_dev=gsm_dev,
            batch_size=args.batch_size, patch_dir=args.output_dir / f"lora_3e4_{split.task}",
            train_wall_sec=lora_out.wall_time_sec,
            delta_rms_ratio=lora_out.mean_delta_rms_ratio,
        )

        # Stage 1 + Stage 2 shared across RG-OSC v1.1 variants
        t_prep = time.perf_counter()
        plan = localize_contrastive_subspace(
            model, tokenizer, split.support,
            config=LocalizationConfig(num_layers=6, neurons_per_layer=192, max_param_pct=0.35),
        )
        projs = collect_nullspace_projectors(
            model, tokenizer, plan, pres_corpus,
            ridge_lambda=args.tau_up, tau_down=args.tau_down,
        )
        prep_sec = time.perf_counter() - t_prep

        # RG-OSC v1.1 (Pure — no KL)
        pure_out = compile_rg_osc_patch(
            model, tokenizer, split.support, plan, projs, base_model_id=args.model_id,
            config=CompileConfig(
                steps=args.steps, lr=args.lr, rho_trust=args.rho_trust,
                beta_kl=0.0, use_nullspace=True,
            ),
        )
        pure_res = _eval_and_certify(
            model, tokenizer, pure_out.patch, method="rg_osc_v1_1_pure", task=split.task,
            test_items=split.test, max_new_tokens=max_toks, base_hash=base_hash,
            base_reg=base_reg, wiki_texts=wiki_texts, gsm_dev=gsm_dev,
            batch_size=args.batch_size, patch_dir=args.output_dir / f"rg_osc_pure_{split.task}",
            train_wall_sec=prep_sec + pure_out.wall_time_sec,
            delta_rms_ratio=pure_out.mean_delta_rms_ratio,
        )

        # RG-OSC v1.1 (+KL)
        kl_out = compile_rg_osc_patch(
            model, tokenizer, split.support, plan, projs, base_model_id=args.model_id,
            config=CompileConfig(
                steps=args.steps, lr=args.lr, rho_trust=args.rho_trust,
                beta_kl=args.beta_kl, use_nullspace=True,
            ),
            kl_texts=pres_corpus,
        )
        kl_res = _eval_and_certify(
            model, tokenizer, kl_out.patch, method="rg_osc_v1_1_kl", task=split.task,
            test_items=split.test, max_new_tokens=max_toks, base_hash=base_hash,
            base_reg=base_reg, wiki_texts=wiki_texts, gsm_dev=gsm_dev,
            batch_size=args.batch_size, patch_dir=args.output_dir / f"rg_osc_kl_{split.task}",
            train_wall_sec=prep_sec + kl_out.wall_time_sec,
            delta_rms_ratio=kl_out.mean_delta_rms_ratio,
        )

        task_results[split.task] = {
            "zero_shot": {"metrics": zero_m, "regression": base_reg, "wall_sec": t_zero},
            "icl_8shot": {"metrics": icl_m, "regression": base_reg, "wall_sec": t_icl},
            "lora_3e4": lora_res,
            "rg_osc_pure": pure_res,
            "rg_osc_kl": kl_res,
        }

        # P_perp ablation (trust-region only) on schema_transform and policy_override
        if split.task in ("schema_transform", "policy_override"):
            no_p_out = compile_rg_osc_patch(
                model, tokenizer, split.support, plan, None, base_model_id=args.model_id,
                config=CompileConfig(
                    steps=args.steps, lr=args.lr, rho_trust=args.rho_trust,
                    beta_kl=0.0, use_nullspace=False,
                ),
            )
            no_p_res = _eval_and_certify(
                model, tokenizer, no_p_out.patch, method="rg_osc_v1_1_no_p", task=split.task,
                test_items=split.test, max_new_tokens=max_toks, base_hash=base_hash,
                base_reg=base_reg, wiki_texts=wiki_texts, gsm_dev=gsm_dev,
                batch_size=args.batch_size,
                patch_dir=args.output_dir / f"rg_osc_no_p_{split.task}",
                train_wall_sec=no_p_out.wall_time_sec,
                delta_rms_ratio=no_p_out.mean_delta_rms_ratio,
            )
            ablation_results[split.task] = {
                "with_p_perp": pure_res,
                "no_p_perp": no_p_res,
            }

    total_sec = time.perf_counter() - t_total
    md = format_phase2_1_markdown(
        model_id=args.model_id,
        base_reg=base_reg,
        task_results=task_results,
        ablation=ablation_results,
        total_wall_sec=total_sec,
    )
    (args.output_dir / "phase2_1_scorecard.md").write_text(md, encoding="utf-8")
    (args.output_dir / "phase2_1_scorecard.json").write_text(
        json.dumps(
            {
                "model_id": args.model_id,
                "base_regression": base_reg,
                "task_results": task_results,
                "ablation": ablation_results,
                "total_wall_sec": total_sec,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print("\n" + md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
