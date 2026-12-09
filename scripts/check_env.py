"""Environment and hardware verification for RG-OSC on Windows + CUDA."""

from __future__ import annotations

import importlib.metadata
import platform
import subprocess
import sys

import torch
import torch.nn.functional as F


def _pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "MISSING"


def _cli_version(module: str) -> str:
    try:
        proc = subprocess.run(
            [sys.executable, "-m", module, "--version"],
            capture_output=True,
            text=True,
            check=False,
        )
        out = (proc.stdout or proc.stderr).strip().splitlines()
        return out[0] if out else "MISSING"
    except OSError:
        return "MISSING"


def verify_sdpa_bf16() -> bool:
    """Run a tiny bfloat16 scaled_dot_product_attention smoke test on CUDA."""
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        return False
    q = torch.randn(1, 2, 16, 64, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(1, 2, 16, 64, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(1, 2, 16, 64, device="cuda", dtype=torch.bfloat16)
    out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    torch.cuda.synchronize()
    return out.dtype == torch.bfloat16 and out.shape == q.shape


def main() -> int:
    print("=== RG-OSC Environment & Hardware Check ===")
    print(f"OS           : {platform.platform()}")
    print(f"Python       : {sys.version.split()[0]} ({sys.executable})")
    print(f"PyTorch      : {torch.__version__}")

    cuda_ok = torch.cuda.is_available()
    print(f"CUDA         : {cuda_ok} (CUDA runtime {torch.version.cuda})")
    if not cuda_ok:
        print("ERROR: CUDA is not available.")
        return 1

    props = torch.cuda.get_device_properties(0)
    vram_gb = props.total_memory / (1024**3)
    bf16_ok = torch.cuda.is_bf16_supported()
    sdpa_ok = verify_sdpa_bf16()

    print(f"GPU          : {props.name}")
    print(f"VRAM         : {vram_gb:.2f} GiB")
    print(f"bfloat16     : {bf16_ok}")
    print(f"SDPA (bf16)  : {sdpa_ok}")

    packages = ["transformers", "safetensors", "datasets", "accelerate", "numpy"]
    missing = False
    for pkg in packages:
        ver = _pkg_version(pkg)
        print(f"{pkg:<13}: {ver}")
        if ver == "MISSING":
            missing = True

    for tool in ["ruff", "mypy", "pytest"]:
        ver = _cli_version(tool)
        print(f"{tool:<13}: {ver}")
        if ver == "MISSING":
            missing = True

    ok = cuda_ok and bf16_ok and sdpa_ok and not missing
    print(f"Status       : {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
