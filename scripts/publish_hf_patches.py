"""Stage and publish certified RG-OSC .rgpatch artifacts to Hugging Face Hub."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi

STACK_SPECS: tuple[tuple[str, Path, int], ...] = (
    ("qwen3.5-4b-pure-0kl", Path("artifacts/phase4a/stack_rgosc_pure"), 5),
    ("qwen3.5-4b-chatkl-4p", Path("artifacts/phase3b/stack_rgosc"), 4),
    ("phi-4-mini-instruct-chatkl", Path("artifacts/phase4a/cross_arch/stack_rgosc"), 5),
)


def _stage_patches(staging_dir: Path) -> list[dict[str, Any]]:
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []

    for group_name, src_root, max_steps in STACK_SPECS:
        step_dirs = sorted(p for p in src_root.iterdir() if p.is_dir())[:max_steps]
        for sdir in step_dirs:
            dst = staging_dir / group_name / sdir.name
            dst.mkdir(parents=True, exist_ok=True)
            for fname in ("patch.safetensors", "manifest.json", "stack_certificate.json"):
                src_f = sdir / fname
                if src_f.exists():
                    shutil.copy2(src_f, dst / fname)
            cert_src = sdir / "stack_certificate.json"
            if cert_src.exists():
                shutil.copy2(cert_src, dst / "certificate.json")
            manifest = json.loads((dst / "manifest.json").read_text(encoding="utf-8"))
            cert = json.loads((dst / "certificate.json").read_text(encoding="utf-8"))
            size_mb = (dst / "patch.safetensors").stat().st_size / 1e6
            records.append(
                {
                    "group": group_name,
                    "patch": sdir.name,
                    "base_model_id": manifest["base_model_id"],
                    "mod_pct": float(manifest["modified_param_pct"]),
                    "stack_mod_pct": float(cert["modified_param_pct"]),
                    "dppl": float(cert["delta_wikitext2_ppl"]),
                    "dgsm": 100.0 * float(cert["delta_gsm8k_acc"]),
                    "difeval": 100.0 * float(cert["delta_ifeval_pass_rate"]),
                    "bleed": int(cert["format_bleed_count"]),
                    "status": str(cert["status"]),
                    "base_hash": str(manifest["base_checksum_sha256"])[:12],
                    "patch_hash": str(manifest["patched_checksum_sha256"])[:12],
                    "size_mb": size_mb,
                }
            )

    # Include Phi-4-mini double mid-stack uninstall certificate
    du_cert = Path("artifacts/phase4a/cross_arch/double_uninstall_certificate.json")
    if du_cert.exists():
        du_dst = staging_dir / "phi-4-mini-instruct-chatkl" / "double_uninstall_certificate.json"
        shutil.copy2(du_cert, du_dst)
    return records


def _build_hf_readme(records: list[dict[str, Any]], gh_repo_url: str, hf_repo_id: str) -> str:
    lines = [
        "---",
        "license: apache-2.0",
        "tags:",
        "  - rg-osc",
        "  - continual-learning",
        "  - weight-patching",
        "  - pytorch",
        "---",
        "",
        "# RG-OSC Certified `.rgpatch` Artifacts",
        "",
        "Compact, modular, and bit-exact reversible weight patches compiled by "
        f"[**RG-OSC**]({gh_repo_url}) (*Reasoning-Guided Orthogonal Subspace Compilation*).",
        "",
        "Each patch directory contains `patch.safetensors`, `manifest.json` (SHA-256 hashes & "
        "sparse tensor records), and `certificate.json` (deterministic zero-ML regression audit).",
        "",
        "## Quickstart",
        "",
        "```bash",
        f"pip install git+{gh_repo_url}.git",
        f'python -c "from huggingface_hub import snapshot_download; '
        f"snapshot_download('{hf_repo_id}', local_dir='./rg_osc_patches')\"",
        "rg-osc info ./rg_osc_patches/qwen3.5-4b-pure-0kl/rg_osc_pure_step5_abstention_guard",
        "```",
        "",
        "## Included Patch Stacks",
        "",
        "| Stack | Patch | Base Model | Patch %Mod | Stack %Mod | dPPL | dGSM8K | "
        "dIFEval | Bleed | Status | Base / Patch SHA-256 | Size |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: |",
    ]
    for r in records:
        lines.append(
            f"| `{r['group']}` | `{r['patch']}` | `{r['base_model_id']}` | "
            f"{r['mod_pct']:.3f}% | {r['stack_mod_pct']:.3f}% | {r['dppl']:+.3f} | "
            f"{r['dgsm']:+.1f}pp | {r['difeval']:+.1f}pp | {r['bleed']} | **{r['status']}** | "
            f"`{r['base_hash']}..` / `{r['patch_hash']}..` | {r['size_mb']:.1f} MB |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    p = argparse.ArgumentParser(description="Stage and publish RG-OSC patches to Hugging Face")
    p.add_argument("--staging-dir", type=Path, default=Path("dist_hf_patches"))
    p.add_argument("--repo-name", default="rg-osc-patches")
    p.add_argument("--gh-url", default="https://github.com/UfukCetinkaya11/rg-osc")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    api = HfApi()
    hf_user = str(api.whoami()["name"])
    repo_id = f"{hf_user}/{args.repo_name}"

    records = _stage_patches(args.staging_dir)
    readme_text = _build_hf_readme(records, args.gh_url, repo_id)
    (args.staging_dir / "README.md").write_text(readme_text, encoding="utf-8")

    total_mb = sum(f.stat().st_size for f in args.staging_dir.rglob("*") if f.is_file()) / 1e6
    print(f"Staged {len(records)} patches in {args.staging_dir} ({total_mb:.1f} MB total):")
    for r in records:
        print(f"  - {r['group']}/{r['patch']} ({r['size_mb']:.1f} MB, {r['status']})")

    if args.dry_run:
        print(f"[DRY-RUN] Skipping upload to https://huggingface.co/{repo_id}")
        return 0

    api.create_repo(repo_id=repo_id, repo_type="model", private=False, exist_ok=True)
    api.upload_folder(
        folder_path=str(args.staging_dir),
        repo_id=repo_id,
        repo_type="model",
        commit_message="Release RG-OSC v1.4 certified .rgpatch stacks (Qwen3.5-4B & Phi-4-mini)",
    )
    print(f"Uploaded successfully: https://huggingface.co/{repo_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
