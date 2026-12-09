"""Phase 2: 5-Method Head-to-Head Benchmark (Base, 8-Shot ICL, ICL-WSP, LoRA, RG-OSC v1)."""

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
from rg_osc.eval.phase2_scorecard import format_phase2_markdown
from rg_osc.eval.wall_benchmarks import (
    WallItem,
    WallTaskSplit,
    build_gsm8k_strict_split,
    build_policy_override_split,
    build_schema_transform_split,
)
from rg_osc.eval.wall_eval import eval_regression_suite, eval_wall_items
from rg_osc.methods.icl_wsp import ICLWSPConfig, build_icl_wsp_patch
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


def _eval_and_certify_patch(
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
) -> dict[str, Any]:
    save_patch(patch, patch_dir)
    reloaded = load_patch(patch_dir)
    apply_patch(model, reloaded, verify_base=True, verify_patched=True)

    metrics = eval_wall_items(
        model, tokenizer, test_items, few_shot=None,
        batch_size=batch_size, max_new_tokens=max_new_tokens,
    )
    reg = eval_regression_suite(
        model, tokenizer, wiki_texts=wiki_texts, gsm_dev=gsm_dev, batch_size=batch_size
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
        "wall_sec": train_wall_sec,
        "cert_status": cert.status,
        "certificate": asdict(cert),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 2: RG-OSC v1 Head-to-Head Benchmark")
    parser.add_argument("--model-id", default="Qwen/Qwen3.5-0.8B")
    parser.add_argument("--batch-size", type=int, default=60)
    parser.add_argument("--gsm-dev-slice", type=int, default=32)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--rgosc-lr", type=float, default=3e-3)
    parser.add_argument("--lora-lr", type=float, default=1e-3)
    parser.add_argument("--ridge-lambda", type=float, default=0.05)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/phase2"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    t_total = time.perf_counter()

    print(f"[Phase 2] Loading {args.model_id} in bf16 on CUDA...")
    model, tokenizer = load_model_and_tokenizer(args.model_id, device="cuda", dtype=torch.bfloat16)
    base_hash = compute_model_checksum(model)
    wiki_texts = load_wikitext2_texts(max_chars=24000)
    gsm_dev = load_gsm8k(limit=args.gsm_dev_slice, split="test")
    pres_corpus = build_preservation_corpus(max_wiki_docs=16)

    print("[Phase 2] Evaluating unedited regression baseline (WikiText-2, GSM8K, IFEval)...")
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
        print(f"\n[Phase 2] === Task: {split.task} (16 support, 60 test x 4 templates) ===")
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
        z_pct, i_pct = 100.0 * zero_m["Std"], 100.0 * icl_m["Std"]
        print(f"  Calibration: 0-Shot Std={z_pct:.1f}% | 8-Shot Std={i_pct:.1f}%")

        t0 = time.perf_counter()
        icl_patch, _ = build_icl_wsp_patch(
            model, tokenizer, split.support, base_model_id=args.model_id,
            config=ICLWSPConfig(layers=(12, 14, 16, 18), top_k_cols=32, num_shots=8, scale=0.5),
        )
        t_wsp = time.perf_counter() - t0
        wsp_res = _eval_and_certify_patch(
            model, tokenizer, icl_patch, method="icl_wsp", task=split.task,
            test_items=split.test, max_new_tokens=max_toks, base_hash=base_hash,
            base_reg=base_reg, wiki_texts=wiki_texts, gsm_dev=gsm_dev, batch_size=32,
            patch_dir=args.output_dir / f"icl_wsp_{split.task}", train_wall_sec=t_wsp,
        )

        lora_out = train_lora_baseline_patch(
            model, tokenizer, split.support, base_model_id=args.model_id,
            config=LoRAConfig(rank=12, alpha=24.0, steps=args.steps, lr=args.lora_lr),
        )
        lora_res = _eval_and_certify_patch(
            model, tokenizer, lora_out.patch, method="standard_lora", task=split.task,
            test_items=split.test, max_new_tokens=max_toks, base_hash=base_hash,
            base_reg=base_reg, wiki_texts=wiki_texts, gsm_dev=gsm_dev, batch_size=32,
            patch_dir=args.output_dir / f"standard_lora_{split.task}",
            train_wall_sec=lora_out.wall_time_sec,
        )

        t_loc = time.perf_counter()
        plan = localize_contrastive_subspace(
            model, tokenizer, split.support,
            config=LocalizationConfig(num_layers=6, neurons_per_layer=192, max_param_pct=0.35),
        )
        projs = collect_nullspace_projectors(
            model, tokenizer, plan, pres_corpus, ridge_lambda=args.ridge_lambda
        )
        comp = compile_rg_osc_patch(
            model, tokenizer, split.support, plan, projs, base_model_id=args.model_id,
            config=CompileConfig(steps=args.steps, lr=args.rgosc_lr, use_nullspace=True),
        )
        t_rgosc = time.perf_counter() - t_loc
        rgosc_res = _eval_and_certify_patch(
            model, tokenizer, comp.patch, method="rg_osc_v1", task=split.task,
            test_items=split.test, max_new_tokens=max_toks, base_hash=base_hash,
            base_reg=base_reg, wiki_texts=wiki_texts, gsm_dev=gsm_dev, batch_size=32,
            patch_dir=args.output_dir / f"rg_osc_v1_{split.task}", train_wall_sec=t_rgosc,
        )

        task_results[split.task] = {
            "zero_shot": {"metrics": zero_m, "regression": base_reg, "wall_sec": t_zero},
            "icl_8shot": {"metrics": icl_m, "regression": base_reg, "wall_sec": t_icl},
            "icl_wsp": wsp_res,
            "standard_lora": lora_res,
            "rg_osc_v1": rgosc_res,
        }

        if split.task == "schema_transform":
            comp_no_ns = compile_rg_osc_patch(
                model, tokenizer, split.support, plan, None, base_model_id=args.model_id,
                config=CompileConfig(steps=args.steps, lr=args.rgosc_lr, use_nullspace=False),
            )
            no_ns_res = _eval_and_certify_patch(
                model, tokenizer, comp_no_ns.patch, method="rg_osc_no_nullspace", task=split.task,
                test_items=split.test, max_new_tokens=max_toks, base_hash=base_hash,
                base_reg=base_reg, wiki_texts=wiki_texts, gsm_dev=gsm_dev, batch_size=32,
                patch_dir=args.output_dir / f"rg_osc_no_ns_{split.task}",
                train_wall_sec=comp_no_ns.wall_time_sec,
            )
            ablation_results[split.task] = {
                "with_nullspace": rgosc_res,
                "no_nullspace": no_ns_res,
            }

    total_sec = time.perf_counter() - t_total
    md = format_phase2_markdown(
        model_id=args.model_id,
        base_reg=base_reg,
        task_results=task_results,
        ablation=ablation_results,
        total_wall_sec=total_sec,
    )
    (args.output_dir / "phase2_scorecard.md").write_text(md, encoding="utf-8")
    (args.output_dir / "phase2_scorecard.json").write_text(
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
