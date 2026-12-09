"""Phase 3A: Unified RG-OSC v1.3 Certification + 3-Patch Sequential Stack + Mid-Stack Uninstall."""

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
from rg_osc.eval.phase3a_scorecard import format_phase3a_markdown
from rg_osc.eval.wall_benchmarks import (
    WallTaskSplit,
    build_gsm8k_strict_split,
    build_policy_override_split,
    build_schema_transform_split,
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
from rg_osc.weights import apply_patch, compute_model_checksum, load_patch, revert_patch, save_patch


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
    p = argparse.ArgumentParser(description="Phase 3A: Unified v1.3 + Sequential Patch Stacking")
    p.add_argument("--model-id", default="Qwen/Qwen3.5-0.8B")
    p.add_argument("--batch-size", type=int, default=60)
    p.add_argument("--gsm-dev-slice", type=int, default=32)
    p.add_argument("--steps", type=int, default=48)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--tau-up", type=float, default=0.05)
    p.add_argument("--tau-down", type=float, default=0.20)
    p.add_argument("--rho-trust", type=float, default=0.15)
    p.add_argument("--beta-kl", type=float, default=0.25)
    p.add_argument("--output-dir", type=Path, default=Path("artifacts/phase3a"))
    return p.parse_args()


def _run_stack(
    model: PreTrainedModel, tok: PreTrainedTokenizerBase, *, mode: str,
    args: argparse.Namespace, splits: list[tuple[WallTaskSplit, int]],
    pres: list[PreservationSample], base_hash: str, base_reg: dict[str, float],
    wiki_texts: list[str], gsm_dev: Any, out_dir: Path,
) -> tuple[dict[str, Any], PatchStack]:
    stack = PatchStack(base_hash, sum(p.numel() for p in model.parameters()))
    labels = ["+P1", "+P1+P2", "+P1+P2+P3"]
    steps_out: list[dict[str, Any]] = []

    for idx, (split, _) in enumerate(splits):
        cum = stack.cumulative_preservation_samples(pres, tok)
        has_prior = idx > 0
        kl_t = cache_balanced_kl_targets(
            model, cum, per_domain=6, max_kl_tokens=64, device=torch.device("cuda")
        )
        kl_bsz = 4 if has_prior else 3
        if mode == "rg_osc":
            plan = localize_contrastive_subspace(
                model, tok, split.support,
                config=LocalizationConfig(num_layers=6, neurons_per_layer=192, max_param_pct=0.35),
                exclude_neurons_by_layer=stack.occupied_neurons_by_layer(),
            )
            projs = collect_balanced_nullspace_projectors(
                model, plan, cum, tau_up=args.tau_up, tau_down=args.tau_down,
                domain_weights=STACK_DOMAIN_WEIGHTS if has_prior else DEFAULT_DOMAIN_WEIGHTS,
            )
            patch = compile_rg_osc_patch(
                model, tok, split.support, plan, projs, base_model_id=args.model_id,
                config=CompileConfig(
                    steps=args.steps, lr=args.lr, rho_trust=args.rho_trust,
                    beta_kl=args.beta_kl, kl_batch_size=kl_bsz, use_nullspace=True,
                ),
                kl_targets=kl_t,
            ).patch
        else:
            plan = None
            patch = train_lora_baseline_patch(
                model, tok, split.support, base_model_id=args.model_id,
                config=LoRAConfig(
                    rank=12, alpha=24.0, steps=args.steps, lr=args.lr,
                    beta_kl=args.beta_kl, kl_batch_size=kl_bsz,
                ),
                kl_targets=kl_t,
            ).patch

        pdir = out_dir / f"{mode}_step{idx + 1}_{split.task}"
        save_patch(patch, pdir)
        reloaded = load_patch(pdir)
        stack.install(
            model, task=split.task, patch=reloaded, plan=plan, support_items=split.support
        )
        all_t = _eval_all(model, tok, splits, args.batch_size)
        reg, _ = eval_regression_suite_with_diagnostics(
            model, tok, wiki_texts=wiki_texts, gsm_dev=gsm_dev, batch_size=32
        )
        cert = _certify(
            f"stack_{mode}", labels[idx], args.model_id, stack.modified_param_pct, True,
            reg, base_reg, 1.5, pdir / "stack_certificate.json",
        )
        steps_out.append(
            {
                "label": labels[idx], "all_tasks": all_t, "regression": reg,
                "stack_mod_pct": stack.modified_param_pct,
                "cert_status": cert["status"], "certificate": cert,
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

    print(f"[Phase 3A] Loading {args.model_id} in bf16 on CUDA...")
    model, tok = load_model_and_tokenizer(args.model_id, device="cuda", dtype=torch.bfloat16)
    base_hash = compute_model_checksum(model)
    wiki_texts = load_wikitext2_texts(max_chars=24000)
    gsm_dev = load_gsm8k(limit=args.gsm_dev_slice, split="test")

    pres = build_chat_preservation_corpus(
        model, tok, max_wiki_docs=16, num_gsm8k_train=24, max_seq_len=256,
        enable_thinking=False, device="cuda",
        cache_path=args.output_dir / "preservation_cache_v1_3.json",
    )
    base_kl = cache_balanced_kl_targets(
        model, pres, per_domain=6, max_kl_tokens=64, device=torch.device("cuda")
    )
    base_reg, _ = eval_regression_suite_with_diagnostics(
        model, tok, wiki_texts=wiki_texts, gsm_dev=gsm_dev, batch_size=32
    )
    splits: list[tuple[WallTaskSplit, int]] = [
        (build_policy_override_split(16, 60), 24),
        (build_schema_transform_split(16, 60), 48),
        (build_gsm8k_strict_split(16, 60), 384),
    ]

    # Part A: Single-Patch Unified RG-OSC v1.3 (+Chat-KL)
    part_a: dict[str, dict[str, Any]] = {}
    for split, max_toks in splits:
        print(f"\n[Phase 3A / Part A] Single-patch RG-OSC v1.3 on {split.task}...")
        t0 = time.perf_counter()
        plan = localize_contrastive_subspace(
            model, tok, split.support,
            config=LocalizationConfig(num_layers=6, neurons_per_layer=192, max_param_pct=0.35),
        )
        projs = collect_balanced_nullspace_projectors(
            model, plan, pres, tau_up=args.tau_up, tau_down=args.tau_down,
            domain_weights=DEFAULT_DOMAIN_WEIGHTS,
        )
        res = compile_rg_osc_patch(
            model, tok, split.support, plan, projs, base_model_id=args.model_id,
            config=CompileConfig(
                steps=args.steps, lr=args.lr, rho_trust=args.rho_trust,
                beta_kl=args.beta_kl, kl_batch_size=3, use_nullspace=True,
            ),
            kl_targets=base_kl,
        )
        wall = time.perf_counter() - t0
        pdir = args.output_dir / f"part_a_{split.task}"
        save_patch(res.patch, pdir)
        reloaded = load_patch(pdir)
        apply_patch(model, reloaded, verify_base=True, verify_patched=True)
        m = eval_wall_items(
            model, tok, split.test, few_shot=None, batch_size=args.batch_size,
            max_new_tokens=max_toks,
        )
        reg, _ = eval_regression_suite_with_diagnostics(
            model, tok, wiki_texts=wiki_texts, gsm_dev=gsm_dev, batch_size=32
        )
        rev_ok = revert_patch(model, reloaded, verify_reverted=True) == base_hash
        assert rev_ok, f"Rollback failed on Part A {split.task}"
        cert = _certify(
            "rg_osc_v1_3_chat_kl", split.task, args.model_id, reloaded.manifest.modified_param_pct,
            rev_ok, reg, base_reg, 0.5, pdir / "certificate.json",
        )
        part_a[split.task] = {
            "metrics": m, "regression": reg, "delta_rms_ratio": res.mean_delta_rms_ratio,
            "modified_param_pct": reloaded.manifest.modified_param_pct, "wall_sec": wall,
            "cert_status": cert["status"], "certificate": cert,
        }

    # Part B: Sequential LoRA (+Chat-KL) vs Sequential RG-OSC v1.3
    print("\n[Phase 3A / Part B] Sequential LoRA (+Chat-KL) stack...")
    part_b_lora, lora_stack = _run_stack(
        model, tok, mode="lora", args=args, splits=splits, pres=pres, base_hash=base_hash,
        base_reg=base_reg, wiki_texts=wiki_texts, gsm_dev=gsm_dev,
        out_dir=args.output_dir / "stack_lora",
    )
    assert lora_stack.revert_all(model) == base_hash, "Sequential LoRA rollback failed!"

    print("\n[Phase 3A / Part B] Sequential RG-OSC v1.3 stack...")
    part_b_rgosc, rg_stack = _run_stack(
        model, tok, mode="rg_osc", args=args, splits=splits, pres=pres, base_hash=base_hash,
        base_reg=base_reg, wiki_texts=wiki_texts, gsm_dev=gsm_dev,
        out_dir=args.output_dir / "stack_rgosc",
    )

    # Part C: Mid-Stack Surgical Uninstall (remove P2: schema_transform)
    print("\n[Phase 3A / Part C] Uninstalling P2 (schema_transform) from RG-OSC stack...")
    rg_stack.uninstall(model, "schema_transform")
    all_c = _eval_all(model, tok, splits, args.batch_size)
    reg_c, _ = eval_regression_suite_with_diagnostics(
        model, tok, wiki_texts=wiki_texts, gsm_dev=gsm_dev, batch_size=32
    )
    mod_c = rg_stack.modified_param_pct
    full_rev_ok = rg_stack.revert_all(model) == base_hash
    assert full_rev_ok, "Full stack bit-exact rollback failed!"
    cert_c = _certify(
        "rg_osc_v1_3_uninstall_p2", "+P1+P3", args.model_id, mod_c, full_rev_ok,
        reg_c, base_reg, 1.0, args.output_dir / "part_c_certificate.json",
    )
    part_c: dict[str, Any] = {
        "all_tasks": all_c, "regression": reg_c, "stack_mod_pct": mod_c,
        "full_rollback_bit_exact": full_rev_ok, "cert_status": cert_c["status"],
        "certificate": cert_c,
    }

    total_sec = time.perf_counter() - t_total
    md = format_phase3a_markdown(
        model_id=args.model_id, base_reg=base_reg, part_a=part_a,
        part_b_rgosc=part_b_rgosc, part_b_lora=part_b_lora,
        part_c=part_c, total_wall_sec=total_sec,
    )
    (args.output_dir / "phase3a_scorecard.md").write_text(md, encoding="utf-8")
    payload = {
        "model_id": args.model_id, "base_regression": base_reg, "part_a": part_a,
        "part_b_rgosc": part_b_rgosc, "part_b_lora": part_b_lora,
        "part_c": part_c, "total_wall_sec": total_sec,
    }
    (args.output_dir / "phase3a_scorecard.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    print("\n" + md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
