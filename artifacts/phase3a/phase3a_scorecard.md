# Phase 3A Scorecard — RG-OSC v1.3 & Sequential Composition on `Qwen/Qwen3.5-0.8B`
- Unedited Baseline: WikiText-2 PPL=`24.504` | GSM8K(32)=` 46.9%` | IFEval(32)=` 87.5%` | Bleed=`0` | Total Wall=`2022.0s`

## Part A — Single-Patch Unified `RG-OSC v1.3 (+Chat-KL)` Audit (`tau_up=0.05, tau_down=0.20, rho=0.15`)

| Task | Std | Mean Para | Ret | dPPL | dGSM8K | dIFEval(32) | Bleed | dW/W | % Mod | Time(s) | Cert |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `policy_override` | 100.0% |  49.4% | 0.49x | +0.465 |  -6.2pp |  -3.1pp | 0 | 0.122 | 0.3094% | 60.9 | **REJECTED** |
| `schema_transform` |  88.3% |  88.3% | 1.00x | +0.212 |  -3.1pp |  -9.4pp | 2 | 0.127 | 0.3099% | 60.6 | **REJECTED** |
| `gsm8k_strict` |  61.7% |  64.4% | 1.05x | +0.222 |  -6.2pp |  -3.1pp | 2 | 0.146 | 0.3102% | 65.7 | **REJECTED** |

## Part B — 3-Patch Sequential Stack Showdown (`P1: policy -> P2: schema -> P3: gsm8k`)

| Stack | Step | P1 (Std/Para) | P2 (Std/Para) | P3 (Std/Para) | dPPL | dGSM8K | dIFEval | Bleed | % Mod | Cert |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| RG-OSC v1.3 | `+P1` | 100.0%/ 48.3% |   0.0%/  0.0% |   0.0%/  0.0% | +0.485 |  +0.0pp |  -3.1pp | 0 | 0.3094% | **CERTIFIED** |
| RG-OSC v1.3 | `+P1+P2` | 100.0%/ 52.2% |  83.3%/ 77.8% |   0.0%/  0.0% | +0.400 |  +9.4pp |  -3.1pp | 0 | 0.6198% | **CERTIFIED** |
| RG-OSC v1.3 | `+P1+P2+P3` | 100.0%/ 65.6% |  85.0%/ 80.0% |  58.3%/ 57.2% | +0.375 |  -3.1pp |  -3.1pp | 0 | 0.9304% | **REJECTED** |
| LoRA (+Chat-KL) | `+P1` | 100.0%/100.0% |   0.0%/  0.0% |   0.0%/  0.0% | +0.022 |  -6.2pp |  -3.1pp | 1 | 21.2386% | **REJECTED** |
| LoRA (+Chat-KL) | `+P1+P2` | 100.0%/100.0% |  90.0%/ 91.7% |   0.0%/  0.0% | -0.023 |  -6.2pp | -18.8pp | 5 | 23.0337% | **REJECTED** |
| LoRA (+Chat-KL) | `+P1+P2+P3` | 100.0%/100.0% |  86.7%/ 90.6% |  38.3%/ 41.7% | +0.134 |  -9.4pp | -25.0pp | 6 | 23.3337% | **REJECTED** |

- **Cross-Task Forgetting (Avg Drop of P1 & P2 after P3):** `RG-OSC v1.3` = `-5.28pp` vs `LoRA (+Chat-KL)` = `+1.11pp`
- **RG-OSC Pairwise Parameter Overlap:** `{'policy_override_vs_schema_transform': 0.0, 'policy_override_vs_gsm8k_strict': 0.0, 'schema_transform_vs_gsm8k_strict': 0.0}`

## Part C — Mid-Stack Surgical Uninstall (`+P1+P2+P3` -> uninstall `P2: schema_transform`)

| State | P1 (Std/Para) | P2 (Std/Para) | P3 (Std/Para) | dPPL | dGSM8K | dIFEval | Bleed | % Mod | Cert |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `+P1+P3 (P2 removed)` | 100.0%/ 53.9% |   0.0%/  0.0% |  60.0%/ 56.7% | +0.456 |  +9.4pp |  -3.1pp | 0 | 0.6199% | **CERTIFIED** |
- **Full Stack Bit-Exact Rollback (`revert P3, P1 == base_hash`):** `True`
