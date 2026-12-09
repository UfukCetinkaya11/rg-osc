# Phase 2.1 Scorecard — RG-OSC v1.1 on `Qwen/Qwen3.5-0.8B` (`enable_thinking=False`)
- Unedited Baseline: WikiText-2 PPL=`24.504` | GSM8K(32)=` 46.9%` | IFEval=` 87.5%` | Total Wall=`1891.6s`

## Side-by-Side Comparison (`lr=3e-4`, 48 steps, Frobenius Trust Region `rho=0.15`)

| Task | Method | Std | Para-1 | Para-2 | Para-3 | Mean Para | Ret | dPPL | dGSM8K | dIFEval | dW/W | % Mod | Time(s) | Cert |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `schema_transform` | 0-Shot Base |   0.0% |   0.0% |   0.0% |   0.0% |   0.0% | 0.00x | +0.000 |  +0.0pp |  +0.0pp | 0.000 | 0.0000% | 13.2 | N/A |
| `schema_transform` | 8-Shot ICL |  95.0% |  96.7% |  96.7% |  95.0% |  96.1% | 1.01x | +0.000 |  +0.0pp |  +0.0pp | 0.000 | 0.0000% | 10.1 | N/A |
| `schema_transform` | LoRA (3e-4) |  90.0% |  88.3% |  91.7% |  91.7% |  90.6% | 1.01x | +2.191 | -40.6pp | -75.0pp | 0.022 | 21.2829% | 56.7 | REJECTED |
| `schema_transform` | RG-OSC v1.1 (Pure) |  85.0% |  83.3% |  83.3% |  75.0% |  80.6% | 0.95x | +0.253 | -43.8pp | -25.0pp | 0.134 | 0.3102% | 39.9 | REJECTED |
| `schema_transform` | RG-OSC v1.1 (+KL) |  86.7% |  85.0% |  91.7% |  76.7% |  84.4% | 0.97x | +0.184 | -43.8pp | -37.5pp | 0.134 | 0.3102% | 69.7 | REJECTED |
| `policy_override` | 0-Shot Base |   0.0% |   0.0% |   0.0% |   0.0% |   0.0% | 0.00x | +0.000 |  +0.0pp |  +0.0pp | 0.000 | 0.0000% | 8.7 | N/A |
| `policy_override` | 8-Shot ICL | 100.0% |  96.7% | 100.0% |  76.7% |  91.1% | 0.91x | +0.000 |  +0.0pp |  +0.0pp | 0.000 | 0.0000% | 12.7 | N/A |
| `policy_override` | LoRA (3e-4) | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 1.00x | +2.505 | -37.5pp | -50.0pp | 0.022 | 21.2181% | 58.4 | REJECTED |
| `policy_override` | RG-OSC v1.1 (Pure) | 100.0% |  80.0% |  86.7% |  66.7% |  77.8% | 0.78x | +0.311 |  -3.1pp | -12.5pp | 0.131 | 0.3098% | 42.0 | REJECTED |
| `policy_override` | RG-OSC v1.1 (+KL) | 100.0% | 100.0% |  66.7% | 100.0% |  88.9% | 0.89x | +0.262 |  +6.2pp | -12.5pp | 0.131 | 0.3097% | 74.1 | REJECTED |
| `gsm8k_strict` | 0-Shot Base |   0.0% |   0.0% |   0.0% |   0.0% |   0.0% | 0.00x | +0.000 |  +0.0pp |  +0.0pp | 0.000 | 0.0000% | 128.8 | N/A |
| `gsm8k_strict` | 8-Shot ICL |  73.3% |  71.7% |  65.0% |  65.0% |  67.2% | 0.92x | +0.000 |  +0.0pp |  +0.0pp | 0.000 | 0.0000% | 95.3 | N/A |
| `gsm8k_strict` | LoRA (3e-4) |  43.3% |  50.0% |  46.7% |  41.7% |  46.1% | 1.06x | +1.814 | -21.9pp | -12.5pp | 0.026 | 21.6132% | 71.5 | REJECTED |
| `gsm8k_strict` | RG-OSC v1.1 (Pure) |  56.7% |  60.0% |  51.7% |  48.3% |  53.3% | 0.94x | +0.354 | -15.6pp | -12.5pp | 0.150 | 0.3103% | 47.1 | REJECTED |
| `gsm8k_strict` | RG-OSC v1.1 (+KL) |  56.7% |  60.0% |  61.7% |  56.7% |  59.4% | 1.05x | +0.391 | -21.9pp | -12.5pp | 0.150 | 0.3103% | 78.3 | REJECTED |

## Null-Space Projector Ablation (`lr=3e-4`, Trust Region `rho=0.15`)

| Task | Variant | Std | Mean Para | Ret | dPPL | dGSM8K | dIFEval | dW/W | Cert |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `schema_transform` | RG-OSC v1.1 (Pure) |  85.0% |  80.6% | 0.95x | +0.253 | -43.8pp | -25.0pp | 0.134 | REJECTED |
| `schema_transform` | RG-OSC v1.1 (no P_perp) |  80.0% |  79.4% | 0.99x | +7.079 | -46.9pp | -75.0pp | 0.150 | REJECTED |
| `policy_override` | RG-OSC v1.1 (Pure) | 100.0% |  77.8% | 0.78x | +0.311 |  -3.1pp | -12.5pp | 0.131 | REJECTED |
| `policy_override` | RG-OSC v1.1 (no P_perp) | 100.0% | 100.0% | 1.00x | +4.378 | -46.9pp | -50.0pp | 0.150 | REJECTED |
