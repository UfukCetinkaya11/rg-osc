"""Phase 4A: 4.2B Fairness (LoRA +Full-Replay-KL) & Pure-Geometry (RG-OSC Pure 0-KL) Ablations."""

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
from rg_osc.eval.phase4a_scorecard import format_4way_ablation_markdown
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
    reg: dict[str, float], base_reg: dict[str, float], path: Path,
) -> dict[str, Any]:
    cert = certify_patch(
        method=method, task=task, base_model_id=model_id, modified_param_pct=mod_pct,
        bit_exact_rollback=rollback_ok, delta_wikitext2_ppl=reg["ppl"] - base_reg["ppl"],
        delta_gsm8k_acc=reg["gsm8k_acc"] - base_reg["gsm8k_acc"],
        delta_ifeval_pass_rate=reg["ifeval_rate"] - base_reg["ifeval_rate"],
        format_bleed_count=int(reg.get("format_bleed_count", 0)),
        thresholds=CertificationThresholds(max_modified_param_pct=1.50),
    )
    save_certificate(cert, path)
    return asdict(cert)


def _run_stack_with_uninstall(
    model: PreTrainedModel, tok: PreTrainedTokenizerBase, *, mode: str, model_id: str,
    args: argparse.Namespace, splits: list[tuple[WallTaskSplit, int]],
    pres: list[PreservationSample], base_hash: str, base_reg: dict[str, float],
    wiki_texts: list[str], gsm_dev: Any, out_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    stack = PatchStack(base_hash, sum(p.numel() for p in model.parameters()))
    labels = ["+P1", "+P1..P2", "+P1..P3", "+P1..P4", "+P1..P5"]
    steps_out: list[dict[str, Any]] = []

    for idx, (split, _) in enumerate(splits):
        print(f"[Phase 4A / {mode}] Step {idx + 1}/5: installing {split.task}...")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        cum = stack.cumulative_preservation_samples(pres, tok)
        has_prior = idx > 0
        seed = 42 + idx

        if mode == "rg_osc_pure":
            plan = localize_contrastive_subspace(
                model, tok, split.support,
                config=LocalizationConfig(num_layers=8, neurons_per_layer=256, max_param_pct=0.30),
                exclude_neurons_by_layer=stack.occupied_neurons_by_layer(),
            )
            projs = collect_balanced_nullspace_projectors(
                model, plan, cum, tau_up=args.tau_up, tau_down=args.tau_down,
                domain_weights=STACK_DOMAIN_WEIGHTS if has_prior else DEFAULT_DOMAIN_WEIGHTS,
            )
            patch = compile_rg_osc_patch(
                model, tok, split.support, plan, projs, base_model_id=model_id,
                config=CompileConfig(
                    steps=args.steps, lr=args.lr, micro_batch_size=1, rho_trust=args.rho_trust,
                    beta_kl=0.0, gradient_checkpointing=True, use_nullspace=True, seed=seed,
                ),
            ).patch
        else:
            # Fairness control: LoRA (+Full-Replay-KL) across ALL installed prior tasks + general
            plan = None
            kl_t = cache_balanced_kl_targets(
                model, cum, per_domain=4, max_kl_tokens=64, device=torch.device("cuda")
            )
            kl_bsz = 3 + idx  # 3 general domains + 1 per installed prior task
            patch = train_lora_baseline_patch(
                model, tok, split.support, base_model_id=model_id,
                config=LoRAConfig(
                    rank=12, alpha=24.0, steps=args.steps, lr=args.lr, micro_batch_size=1,
                    beta_kl=args.beta_kl, kl_batch_size=kl_bsz,
                    gradient_checkpointing=True, seed=seed,
                ),
                kl_targets=kl_t,
            ).patch

        train_sec = time.perf_counter() - t0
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
            f"stack_{mode}", labels[idx], model_id, stack.modified_param_pct, True,
            reg, base_reg, pdir / "stack_certificate.json",
        )
        steps_out.append(
            {
                "label": labels[idx], "all_tasks": all_t, "regression": reg,
                "stack_mod_pct": stack.modified_param_pct, "train_wall_sec": train_sec,
                "cert_status": cert["status"], "certificate": cert,
            }
        )

    overlaps = {
        f"{stack.entries[i].task}_vs_{stack.entries[j].task}": round(
            compute_patch_overlap_pct(stack.entries[i].patch, stack.entries[j].patch), 4
        )
        for i in range(len(stack.entries)) for j in range(i + 1, len(stack.entries))
    }

    # Double mid-stack uninstall test (remove P2 & P4)
    print(f"[Phase 4A / {mode}] Double mid-stack uninstall: removing P2 & P4...")
    stack.uninstall(model, "schema_transform")
    stack.uninstall(model, "tool_call_strict")
    all_u = _eval_all(model, tok, splits, args.batch_size)
    reg_u, _ = eval_regression_suite_with_diagnostics(
        model, tok, wiki_texts=wiki_texts, gsm_dev=gsm_dev, batch_size=32
    )
    mod_u = stack.modified_param_pct
    rev_ok = stack.revert_all(model) == base_hash
    if mode == "rg_osc_pure":
        assert rev_ok, "RG-OSC Pure full bit-exact rollback failed!"
    uninstall_rec = {
        "all_tasks": all_u, "regression": reg_u, "stack_mod_pct": mod_u,
        "full_rollback_bit_exact": rev_ok,
    }
    return {"steps": steps_out, "pairwise_overlap_pct": overlaps}, uninstall_rec


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase 4A: 4.2B Fairness & Pure-Geometry Ablations")
    for flag, val, typ in (
        ("--model-id", "Qwen/Qwen3.5-4B", str), ("--batch-size", 32, int),
        ("--gsm-dev-slice", 64, int), ("--steps", 48, int), ("--lr", 3e-4, float),
        ("--tau-up", 0.035, float), ("--tau-down", 0.18, float),
        ("--rho-trust", 0.14, float), ("--beta-kl", 0.25, float),
    ):
        p.add_argument(flag, type=typ, default=val)
    p.add_argument("--output-dir", type=Path, default=Path("artifacts/phase4a"))
    return p.parse_args()


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    t_total = time.perf_counter()

    model, tok = load_model_and_tokenizer(args.model_id, device="cuda", dtype=torch.bfloat16)
    base_hash = compute_model_checksum(model)
    wiki_texts = load_wikitext2_texts(max_chars=24000)
    gsm_dev = load_gsm8k(limit=args.gsm_dev_slice, split="test")
    splits: list[tuple[WallTaskSplit, int]] = [
        (build_policy_override_split(16, 60), 24),
        (build_schema_transform_split(16, 60), 48),
        (build_gsm8k_strict_split(16, 60), 384),
        (build_tool_call_strict_split(16, 60), 64),
        (build_abstention_guard_split(16, 60), 32),
    ]
    pres = build_chat_preservation_corpus(
        model, tok, max_wiki_docs=16, num_gsm8k_train=24, max_seq_len=256,
        enable_thinking=False, device="cuda",
        cache_path=Path("artifacts/phase3b/preservation_cache_4b.json"),
    )
    base_reg, _ = eval_regression_suite_with_diagnostics(
        model, tok, wiki_texts=wiki_texts, gsm_dev=gsm_dev, batch_size=32
    )

    pure_bundle, pure_u = _run_stack_with_uninstall(
        model, tok, mode="rg_osc_pure", model_id=args.model_id, args=args, splits=splits,
        pres=pres, base_hash=base_hash, base_reg=base_reg, wiki_texts=wiki_texts,
        gsm_dev=gsm_dev, out_dir=args.output_dir / "stack_rgosc_pure",
    )
    lora_fr_bundle, lora_fr_u = _run_stack_with_uninstall(
        model, tok, mode="lora_full_replay", model_id=args.model_id, args=args, splits=splits,
        pres=pres, base_hash=base_hash, base_reg=base_reg, wiki_texts=wiki_texts,
        gsm_dev=gsm_dev, out_dir=args.output_dir / "stack_lora_full_replay",
    )

    # Combine with saved Phase 3B RG-OSC (+Chat-KL) & LoRA (+Chat-KL) for 4-way table
    p3b = json.loads(Path("artifacts/phase3b/phase3b_scorecard.json").read_text(encoding="utf-8"))
    bundles = [
        ("RG-OSC v1.4 (+Chat-KL)", p3b["rgosc_stack"]),
        ("RG-OSC v1.4 (Pure, 0-KL)", pure_bundle),
        ("LoRA (+Full-Replay-KL)", lora_fr_bundle),
        ("LoRA (+Chat-KL, P3B)", p3b["lora_stack"]),
    ]
    uninstalls = {
        "RG-OSC v1.4 (+Chat-KL)": p3b["double_uninstall"],
        "RG-OSC v1.4 (Pure, 0-KL)": pure_u,
        "LoRA (+Full-Replay-KL)": lora_fr_u,
    }
    md = format_4way_ablation_markdown(
        model_id=args.model_id, base_reg=base_reg, bundles=bundles,
        uninstalls=uninstalls, total_wall_sec=time.perf_counter() - t_total,
    )
    (args.output_dir / "phase4a_ablations_scorecard.md").write_text(md, encoding="utf-8")
    (args.output_dir / "phase4a_ablations_scorecard.json").write_text(
        json.dumps(
            {
                "model_id": args.model_id, "base_regression": base_reg,
                "rgosc_pure": pure_bundle, "lora_full_replay": lora_fr_bundle,
                "uninstalls": uninstalls, "total_wall_sec": time.perf_counter() - t_total,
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
