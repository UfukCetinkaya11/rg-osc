# RG-OSC: Reasoning-Guided Orthogonal Subspace Compilation

> **Certified, Modular, and Reversible Weight Patching for Continual LLM Adaptation.**  
> *"Git for Neural Weights"* — stack 5 independent enterprise behavioral patches into 3.8B–4.2B open-weight LLMs while modifying `<1.5%` of parameters, maintaining `0.0000%` pairwise patch overlap, `0` format-bleed corruptions, surgical mid-stack uninstallation, and **bit-exact SHA-256 rollback**.

---

## Headline Cross-Architecture Results (5-Patch Continual Stack: `P1 -> P2 -> P3 -> P4 -> P5`)

All numbers are generated directly from the locked JSON artifacts in `artifacts/phase3b/` and `artifacts/phase4a/` on a single RTX 4090 (24 GB, pure PyTorch `bfloat16`):

| Model (`Architecture`) | Method | AvgForgetting | dPPL | dGSM8K(64) | dIFEval(32) | Bleeds | % Modified | Overlap | Rollback |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **`Qwen/Qwen3.5-4B`** (`4.21B`, split `up_proj`) | **RG-OSC v1.4 (Pure, 0-KL)** | **+2.43pp** | **+0.163** | **+0.0pp** | **+0.0pp** | **0** | **1.23%** | **0.00%** | **`True` (CERTIFIED)** |
| `Qwen/Qwen3.5-4B` (`4.21B`) | RG-OSC v1.4 (+Chat-KL) | +2.64pp | +0.180 | -6.2pp\* | +0.0pp | 0 | 1.23% | 0.00% | `True` |
| `Qwen/Qwen3.5-4B` (`4.21B`) | LoRA (+Full-Replay-KL) | +4.38pp | +0.646 | +0.0pp | -18.8pp | 7 | 35.81% | Dense | `False` (breaks) |
| `Qwen/Qwen3.5-4B` (`4.21B`) | LoRA (+Chat-KL) | +71.04pp | +0.561 | +0.0pp | -28.1pp | 9 | 35.82% | Dense | `False` |
| **`microsoft/Phi-4-mini-instruct`** (`3.84B`, fused `gate_up_proj`) | **RG-OSC v1.4 (+Chat-KL)** | **-2.57pp** | +0.500 | **-1.6pp** | **+0.0pp** | **0** | **1.45%** | **0.00%** | **`True`** |
| `microsoft/Phi-4-mini-instruct` (`3.84B`) | LoRA (+Full-Replay-KL) | +7.22pp | +1.359 | -26.6pp | -25.0pp | 6 | 59.45% | Dense | `True` (all-revert) |

\*Diagnostic (`artifacts/phase4a/p5_gsm8k_diagnostic.md`): all 5 flipped GSM8K items hit the 512-token generation cap (100% truncation, 0% format bleed, 0% arithmetic error).

### Visual Highlights

![Sparsity-Containment Frontier Across 3.8B-4.2B Architectures](paper/figures/fig2_sparsity_frontier.png)

![Surgical Mid-Stack Uninstallation ("Git for Neural Weights")](paper/figures/fig4_surgical_uninstall.png)

---

## Architecture Overview

```text
 Support Set (16 items)       Preservation Corpus (WikiText + Chat-GSM8K + Chat-Instruct + Prior Tasks P1..Pk-1)
          |                                                          |
          v                                                          v
 +--------------------------+                             +------------------------------------+
 | Stage 1: Contrastive     |  exclude_neurons(P1..Pk-1)  | Stage 2: Scale-Invariant Balanced  |
 | Subspace Localization    | <-------------------------- | Ridge Null-Space Projector (P_perp)|
 | (Top-L layers, Top-k MLP |                             | P_perp = I - C (C + tau * mu * I)^-1|
 |  neurons, 0.0% overlap)  |                             +------------------------------------+
 +--------------------------+                                        |
          |                                                          v
          +------------------------------------------->  +------------------------------------+
                                                         | Stage 3: Exact Reparameterized     |
                                                         | Micro-Gradient Compilation         |
                                                         | DeltaW_eff = clamp(Theta @ P_perp) |
                                                         +------------------------------------+
                                                                     |
                                                                     v
                                                         +------------------------------------+
                                                         | Reversible .rgpatch + SHA-256 Cert |
                                                         | (patch.safetensors + manifest.json |
                                                         |  + stack_certificate.json)         |
                                                         +------------------------------------+
```

---

## Quickstart: Try Certified Patches in 60 Seconds

1. **Install `rg-osc`:**
   ```bash
   pip install git+https://github.com/UfukCetinkaya11/rg-osc.git
   # or for local development:
   git clone https://github.com/UfukCetinkaya11/rg-osc.git && cd rg-osc && pip install -e ".[dev,paper]"
   ```

2. **Download certified `.rgpatch` artifacts from Hugging Face ([`AgitByte/rg-osc-patches`](https://huggingface.co/AgitByte/rg-osc-patches)):**
   ```bash
   python -c "from huggingface_hub import snapshot_download; snapshot_download('AgitByte/rg-osc-patches', local_dir='./rg_osc_patches')"
   ```

3. **Inspect, apply, surgically uninstall, and verify bit-exact SHA-256 rollback:**
   ```bash
   # Inspect a certified patch manifest & certificate
   rg-osc info ./rg_osc_patches/qwen3.5-4b-pure-0kl/rg_osc_pure_step5_abstention_guard

   # Apply a verified patch and save patched weights
   rg-osc apply --model Qwen/Qwen3.5-4B \
     --patch ./rg_osc_patches/qwen3.5-4b-pure-0kl/rg_osc_pure_step5_abstention_guard \
     --out ./patched_qwen4b

   # Surgically uninstall a mid-stack patch (schema_transform) & verify full rollback
   rg-osc uninstall --model Qwen/Qwen3.5-4B \
     --stack ./rg_osc_patches/qwen3.5-4b-pure-0kl \
     --remove schema_transform --verify-rollback

   # Verify bit-exact SHA-256 rollback across stacked patches
   rg-osc verify-rollback --model Qwen/Qwen3.5-4B \
     --patches ./rg_osc_patches/qwen3.5-4b-pure-0kl/rg_osc_pure_step1_policy_override \
               ./rg_osc_patches/qwen3.5-4b-pure-0kl/rg_osc_pure_step2_schema_transform
   ```

---

## Reproducing All Experiments (Single 24 GB RTX 4090, Pure PyTorch `bf16`)

```bash
# Offline unit & contract tests (CPU, <10s)
pytest -q && ruff check src scripts tests && mypy src scripts tests

# Phase 1A–1B: Patch engine verification & calibrated Wall A benchmarks (0.8B)
python scripts/verify_phase1a.py
python scripts/verify_phase1b_walls.py

# Phase 2.1–2.2: RG-OSC v1.1/v1.2 + P_perp geometric ablation (0.8B)
python scripts/run_phase2_1_experiment.py
python scripts/run_phase2_2_experiment.py

# Phase 3A: 3-patch sequential stack + IFEval(32) bleed detector (0.8B)
python scripts/run_phase3a_experiment.py

# Phase 3B: 5-patch enterprise scale on Qwen/Qwen3.5-4B (4.2B)
python scripts/run_phase3b_experiment.py

# Phase 4A: P5 diagnostic, 4-way fairness/pure-geometry ablations, Phi-4-mini cross-arch
python scripts/diagnose_p5_gsm8k.py
python scripts/run_phase4a_ablations.py
python scripts/run_phase4a_cross_arch.py

# Phase 4B: Regenerate all LaTeX tables & vector figures from locked JSON artifacts
python scripts/build_paper_assets.py
```

---

## `.rgpatch` & `certificate.json` Specification

Each compiled RG-OSC patch directory is a self-contained, auditable artifact:
- `patch.safetensors`: Sparse `float32` delta tensors (`DeltaW_eff`) keyed by exact Hugging Face parameter names (supports both split `up_proj`/`down_proj` and fused `gate_up_proj`/`down_proj`).
- `manifest.json`: Stores `patch_format_version`, `base_model_id`, `dtype`, `base_hash` (full-model SHA-256), `patched_hash`, `modified_param_count`, `total_model_params`, `modified_param_pct`, and per-tensor shapes/nnz.
- `certificate.json` / `stack_certificate.json`: Deterministic zero-ML certification record (`CERTIFIED` iff `%Mod <= 1.5%`, `bit_exact_rollback == True`, `dPPL <= +0.50`, `dGSM8K >= -2.0pp`, `dIFEval >= -3.5pp`, and `format_bleed_count == 0`).
