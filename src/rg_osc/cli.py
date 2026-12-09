"""Public CLI for RG-OSC weight-patch inspection, application, uninstall, and rollback."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from rg_osc.model_loader import load_model_and_tokenizer
from rg_osc.rg_osc.composer import revert_single_patch
from rg_osc.weights.editor import apply_patch, compute_model_checksum, revert_patch
from rg_osc.weights.patch_format import PatchManifest, load_patch


def _find_certificate(patch_dir: Path) -> Path | None:
    for name in ("certificate.json", "stack_certificate.json"):
        cand = patch_dir / name
        if cand.exists():
            return cand
    return None


def _cmd_info(args: argparse.Namespace) -> int:
    patch_dir = Path(args.patch_dir)
    manifest = PatchManifest.from_dict(
        json.loads((patch_dir / "manifest.json").read_text(encoding="utf-8"))
    )
    cert_path = _find_certificate(patch_dir)
    cert_data: dict[str, Any] | None = (
        json.loads(cert_path.read_text(encoding="utf-8")) if cert_path is not None else None
    )
    dtype = manifest.modified_tensors[0].dtype if manifest.modified_tensors else "unknown"
    payload: dict[str, Any] = {
        "patch_dir": str(patch_dir),
        "format_version": manifest.format_version,
        "base_model_id": manifest.base_model_id,
        "dtype": dtype,
        "num_tensors": len(manifest.modified_tensors),
        "modified_param_count": manifest.modified_param_count,
        "total_model_params": manifest.total_model_params,
        "modified_param_pct": round(manifest.modified_param_pct, 6),
        "base_hash": manifest.base_checksum_sha256,
        "patched_hash": manifest.patched_checksum_sha256,
        "certificate": cert_data,
    }
    if args.json:
        print(json.dumps(payload, indent=2))
        return 0
    print(f"RG-OSC Patch: {patch_dir}")
    print(f"  Base Model : {manifest.base_model_id} ({dtype})")
    print(
        f"  Modified   : {manifest.modified_param_count:,} / {manifest.total_model_params:,} "
        f"({manifest.modified_param_pct:.4f}%) across {len(manifest.modified_tensors)} tensors"
    )
    print(f"  Base Hash  : {manifest.base_checksum_sha256}")
    print(f"  Patch Hash : {manifest.patched_checksum_sha256}")
    if cert_data is not None:
        print(
            f"  Certificate: {cert_data.get('status', 'UNKNOWN')} "
            f"(dPPL={cert_data.get('delta_wikitext2_ppl', 0.0):+.3f}, "
            f"dGSM8K={100.0 * float(cert_data.get('delta_gsm8k_acc', 0.0)):+.1f}pp, "
            f"dIFEval={100.0 * float(cert_data.get('delta_ifeval_pass_rate', 0.0)):+.1f}pp, "
            f"Bleed={cert_data.get('format_bleed_count', 0)})"
        )
    else:
        print("  Certificate: none found")
    return 0


def _cmd_apply(args: argparse.Namespace) -> int:
    model, tok = load_model_and_tokenizer(args.model, device=args.device)
    patch = load_patch(Path(args.patch))
    actual_hash = apply_patch(
        model, patch, verify_base=not args.no_verify, verify_patched=not args.no_verify
    )
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    print(f"Applied patch {args.patch} -> {out_dir} (hash={actual_hash[:16]}...)")
    return 0


def _discover_stack_patches(stack_dir: Path) -> list[Path]:
    return sorted(p.parent for p in stack_dir.glob("*/patch.safetensors"))


def _cmd_uninstall(args: argparse.Namespace) -> int:
    stack_dir = Path(args.stack)
    patch_dirs = _discover_stack_patches(stack_dir)
    if not patch_dirs:
        print(f"Error: no patches found under {stack_dir}", file=sys.stderr)
        return 1
    target_dirs = [p for p in patch_dirs if p.name == args.remove or args.remove in p.name]
    if len(target_dirs) != 1:
        print(
            f"Error: expected 1 patch matching '{args.remove}', found {len(target_dirs)}",
            file=sys.stderr,
        )
        return 1
    target_dir = target_dirs[0]

    model, tok = load_model_and_tokenizer(args.model, device=args.device)
    base_hash = compute_model_checksum(model)
    loaded = [(p, load_patch(p)) for p in patch_dirs]
    for p, patch in loaded:
        apply_patch(model, patch, verify_base=False, verify_patched=False)
        print(f"  Installed: {p.name}")

    target_patch = next(patch for p, patch in loaded if p == target_dir)
    after_hash = revert_single_patch(model, target_patch)
    print(f"Surgically removed '{target_dir.name}' (new hash={after_hash[:16]}...)")

    # Verify remaining patches roll back bit-exact to base_hash if requested
    if args.verify_rollback:
        for p, patch in reversed(loaded):
            if p != target_dir:
                revert_single_patch(model, patch)
        reverted_hash = compute_model_checksum(model)
        if reverted_hash != base_hash:
            print("Error: rollback hash mismatch after surgical removal!", file=sys.stderr)
            return 1
        print(f"Verified bit-exact rollback to base_hash ({base_hash[:16]}...).")
        return 0

    if args.out is not None:
        out_dir = Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(out_dir)
        tok.save_pretrained(out_dir)
        print(f"Saved post-uninstall model -> {out_dir}")
    return 0


def _cmd_verify_rollback(args: argparse.Namespace) -> int:
    model, _ = load_model_and_tokenizer(args.model, device=args.device)
    base_hash = compute_model_checksum(model)
    patches = [load_patch(Path(p)) for p in args.patches]
    for idx, patch in enumerate(patches):
        apply_patch(model, patch, verify_base=(idx == 0), verify_patched=(idx == 0))
    for idx, patch in enumerate(reversed(patches)):
        is_last = idx == len(patches) - 1
        if len(patches) == 1:
            revert_patch(model, patch, verify_reverted=True)
        else:
            revert_single_patch(model, patch)
            if is_last and compute_model_checksum(model) != base_hash:
                print("FAIL: reverted model hash != base_hash", file=sys.stderr)
                return 1
    final_hash = compute_model_checksum(model)
    ok = final_hash == base_hash
    print(f"Bit-exact rollback ({len(patches)} patch(es)): {'PASS' if ok else 'FAIL'}")
    print(f"  base_hash     = {base_hash}")
    print(f"  reverted_hash = {final_hash}")
    return 0 if ok else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rg-osc",
        description="RG-OSC: Certified, Modular, and Reversible Weight Patching CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser("info", help="Inspect patch manifest and certificate")
    p_info.add_argument("patch_dir", help="Directory containing patch.safetensors & manifest.json")
    p_info.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    p_info.set_defaults(func=_cmd_info)

    p_apply = sub.add_parser("apply", help="Apply a verified RG-OSC patch and save weights")
    p_apply.add_argument("--model", required=True, help="HF model ID or local path")
    p_apply.add_argument("--patch", required=True, help="Patch directory")
    p_apply.add_argument("--out", required=True, help="Output directory for patched model")
    p_apply.add_argument("--device", default="auto", help="Device map (default: auto)")
    p_apply.add_argument("--no-verify", action="store_true", help="Skip SHA-256 hash checks")
    p_apply.set_defaults(func=_cmd_apply)

    p_un = sub.add_parser("uninstall", help="Surgically uninstall one patch from a stack")
    p_un.add_argument("--model", required=True, help="HF model ID or local path")
    p_un.add_argument("--stack", required=True, help="Directory of stacked patch subdirectories")
    p_un.add_argument("--remove", required=True, help="Patch directory name or task substring")
    p_un.add_argument("--out", default=None, help="Optional output directory to save weights")
    p_un.add_argument("--device", default="auto", help="Device map (default: auto)")
    p_un.add_argument("--verify-rollback", action="store_true", help="Verify full rollback")
    p_un.set_defaults(func=_cmd_uninstall)

    p_ver = sub.add_parser("verify-rollback", help="Verify bit-exact SHA-256 rollback")
    p_ver.add_argument("--model", required=True, help="HF model ID or local path")
    p_ver.add_argument("--patches", nargs="+", required=True, help="Ordered patch directories")
    p_ver.add_argument("--device", default="auto", help="Device map (default: auto)")
    p_ver.set_defaults(func=_cmd_verify_rollback)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
