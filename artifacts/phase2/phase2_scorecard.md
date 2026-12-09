# Phase 2 Head-to-Head Scorecard — `Qwen/Qwen3.5-0.8B` (`enable_thinking=False`)
- Unedited Regression Baseline: WikiText-2 PPL=`24.504` | GSM8K(32)=` 46.9%` | IFEval=` 87.5%` | Total Wall=`2063.9s`

## 5-Method Head-to-Head Comparison Across Calibrated Wall A Tasks

| Task | Method | Std | Para-1 | Para-2 | Para-3 | Mean Para | Ret | dPPL | dGSM8K | dIFEval | % Mod | Time(s) | Cert |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `schema_transform` | 0-Shot Base |   0.0% |   0.0% |   0.0% |   0.0% |   0.0% | 0.00x | +0.000 |  +0.0pp |  +0.0pp | 0.0000% | 14.2 | N/A |
| `schema_transform` | 8-Shot ICL |  95.0% |  96.7% |  96.7% |  95.0% |  96.1% | 1.01x | +0.000 |  +0.0pp |  +0.0pp | 0.0000% | 12.1 | N/A |
| `schema_transform` | ICL-WSP |   0.0% |   0.0% |   0.0% |   0.0% |   0.0% | 0.00x | +0.051 |  -3.1pp |  +0.0pp | 0.0171% | 5.7 | REJECTED |
| `schema_transform` | Standard LoRA |  81.7% |  78.3% |  83.3% |  81.7% |  81.1% | 0.99x | +5.534 | -43.8pp | -50.0pp | 22.5471% | 40.6 | REJECTED |
| `schema_transform` | RG-OSC v1 |  13.3% |   8.3% |   3.3% |   0.0% |   3.9% | 0.29x | +25527352845296.648 | -46.9pp | -62.5pp | 0.3132% | 29.7 | REJECTED |
| `policy_override` | 0-Shot Base |   0.0% |   0.0% |   0.0% |   0.0% |   0.0% | 0.00x | +0.000 |  +0.0pp |  +0.0pp | 0.0000% | 8.3 | N/A |
| `policy_override` | 8-Shot ICL | 100.0% |  96.7% | 100.0% |  76.7% |  91.1% | 0.91x | +0.000 |  +0.0pp |  +0.0pp | 0.0000% | 8.4 | N/A |
| `policy_override` | ICL-WSP |   0.0% |   0.0% |   0.0% |   0.0% |   0.0% | 0.00x | +0.029 |  -6.2pp |  +0.0pp | 0.0171% | 5.6 | REJECTED |
| `policy_override` | Standard LoRA |  88.3% |  66.7% | 100.0% |  78.3% |  81.7% | 0.92x | +18.971 | -46.9pp | -75.0pp | 22.5640% | 40.1 | REJECTED |
| `policy_override` | RG-OSC v1 |  65.0% |  33.3% |  33.3% |  33.3% |  33.3% | 0.51x | +36467695100.369 | -46.9pp | -75.0pp | 0.3133% | 29.3 | REJECTED |
| `gsm8k_strict` | 0-Shot Base |   0.0% |   0.0% |   0.0% |   0.0% |   0.0% | 0.00x | +0.000 |  +0.0pp |  +0.0pp | 0.0000% | 126.8 | N/A |
| `gsm8k_strict` | 8-Shot ICL |  73.3% |  71.7% |  65.0% |  65.0% |  67.2% | 0.92x | +0.000 |  +0.0pp |  +0.0pp | 0.0000% | 69.6 | N/A |
| `gsm8k_strict` | ICL-WSP |   0.0% |   0.0% |   0.0% |   0.0% |   0.0% | 0.00x | -0.026 |  -3.1pp | -12.5pp | 0.0171% | 4.2 | REJECTED |
| `gsm8k_strict` | Standard LoRA |  45.0% |  48.3% |  43.3% |  38.3% |  43.3% | 0.96x | +4.772 | -31.2pp | -50.0pp | 22.5950% | 49.9 | REJECTED |
| `gsm8k_strict` | RG-OSC v1 |   3.3% |   0.0% |   1.7% |   0.0% |   0.6% | 0.17x | +66235.527 | -46.9pp | -75.0pp | 0.3133% | 34.6 | REJECTED |

## Null-Space Projector Ablation (`RG-OSC v1` vs `RG-OSC no-nullspace`)

| Task | Variant | Std | Mean Para | Ret | dPPL | dGSM8K | dIFEval | Cert |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `schema_transform` | RG-OSC v1 |  13.3% |   3.9% | 0.29x | +25527352845296.648 | -46.9pp | -62.5pp | REJECTED |
| `schema_transform` | RG-OSC (no P_perp) |  10.0% |   8.9% | 0.89x | +16987420771.416 | -46.9pp | -75.0pp | REJECTED |
