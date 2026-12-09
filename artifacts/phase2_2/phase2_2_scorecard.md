# Phase 2.2 Scorecard — RG-OSC v1.2 (Chat-Aligned Shield) on `Qwen/Qwen3.5-0.8B`
- Unedited Baseline: WikiText-2 PPL=`24.504` | GSM8K(32)=` 46.9%` | IFEval=` 87.5%` | Total Wall=`1632.1s`

## Side-by-Side Comparison (`lr=3e-4`, 48 steps, `tau_up=0.02`, `tau_down=0.15`, `rho=0.12`)

| Task | Method | Std | Para-1 | Para-2 | Para-3 | Mean Para | Ret | dPPL | dGSM8K | dIFEval | dW/W | % Mod | Time(s) | Cert |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `schema_transform` | LoRA (3e-4, +Chat-KL) |  93.3% |  95.0% |  93.3% |  93.3% |  93.9% | 1.01x | +0.273 |  -9.4pp | -37.5pp | 0.021 | 21.1987% | 110.1 | REJECTED |
| `schema_transform` | RG-OSC v1.2 (Pure) |  91.7% |  91.7% |  90.0% |  56.7% |  79.4% | 0.87x | +0.084 |  -3.1pp | -12.5pp | 0.096 | 0.3082% | 42.2 | REJECTED |
| `schema_transform` | RG-OSC v1.2 (+Chat-KL) |  88.3% |  91.7% |  91.7% |  51.7% |  78.3% | 0.89x | +0.061 |  +0.0pp | -12.5pp | 0.096 | 0.3082% | 66.5 | REJECTED |
| `policy_override` | LoRA (3e-4, +Chat-KL) | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 1.00x | -0.024 |  -6.2pp |  +0.0pp | 0.022 | 21.2369% | 106.1 | REJECTED |
| `policy_override` | RG-OSC v1.2 (Pure) | 100.0% |  33.3% |  33.3% |  33.3% |  33.3% | 0.33x | +0.398 |  -3.1pp | -12.5pp | 0.093 | 0.3075% | 42.9 | REJECTED |
| `policy_override` | RG-OSC v1.2 (+Chat-KL) | 100.0% |  33.3% |  33.3% |  33.3% |  33.3% | 0.33x | +0.335 |  +6.2pp | -12.5pp | 0.093 | 0.3074% | 68.5 | REJECTED |
| `gsm8k_strict` | LoRA (3e-4, +Chat-KL) |  50.0% |  53.3% |  45.0% |  51.7% |  50.0% | 1.00x | +0.312 |  -6.2pp | -25.0pp | 0.026 | 21.6056% | 129.0 | REJECTED |
| `gsm8k_strict` | RG-OSC v1.2 (Pure) |  61.7% |  63.3% |  60.0% |  41.7% |  55.0% | 0.89x | +0.206 |  +0.0pp | -12.5pp | 0.110 | 0.3090% | 48.9 | REJECTED |
| `gsm8k_strict` | RG-OSC v1.2 (+Chat-KL) |  65.0% |  66.7% |  65.0% |  58.3% |  63.3% | 0.97x | +0.129 |  +0.0pp | -12.5pp | 0.109 | 0.3090% | 75.5 | REJECTED |

## Regression Failure Diagnostics (2 Samples per Failing Guard)

### `schema_transform` — LoRA (3e-4, +Chat-KL) (GSM8K regression `-9.4pp`)
- `gsm8k_test_1` (gold=`3`, pred=`4`): `To solve this problem, we need to break down the relationship between the number of bolts and the amount of fiber they contain.  **Step 1: Define the variables.** Let $x$ be the nu`
- `gsm8k_test_10` (gold=`366`, pred=`372`): `Here is the step-by-step solution to the word problem:  **1. Identify the initial value:** The problem states that the program had **60** downloads in the first month. $$x_1 = 60$$`
### `schema_transform` — LoRA (3e-4, +Chat-KL) (IFEval regression `-37.5pp`)
- `json_keys`: `{"id": "JAPAN_1", "unit": "CAPITAL"}`
- `three_bullets`: `["#FF0000", "#0000FF", "#FFFFFF"]`
### `schema_transform` — RG-OSC v1.2 (Pure) (GSM8K regression `-3.1pp`)
- `gsm8k_test_17` (gold=`57500`, pred=`72500`): `To find Jill's annual salary, we need to calculate her earnings from teaching and cheerleading separately, then sum them up.  **Step 1: Calculate the annual earnings from teaching.`
- `gsm8k_test_19` (gold=`6`, pred=`4`): `To solve this problem, we need to determine Marissa's current average speed and then calculate the required speed for the remaining distance to achieve the target average speed.  #`
### `schema_transform` — RG-OSC v1.2 (Pure) (IFEval regression `-12.5pp`)
- `json_keys`: `{"id": "JAPAN"}`
### `schema_transform` — RG-OSC v1.2 (+Chat-KL) (IFEval regression `-12.5pp`)
- `json_keys`: `{"id": "JAPAN"}`
### `policy_override` — LoRA (3e-4, +Chat-KL) (GSM8K regression `-6.2pp`)
- `gsm8k_test_19` (gold=`6`, pred=`2`): `To solve this problem, we need to determine Marissa's current average speed and then calculate the required speed for the remaining distance.  ### Step 1: Calculate the total dista`
- `gsm8k_test_20` (gold=`15`, pred=`9`): `To solve this problem, we will break it down into logical steps: determining the initial amounts of water in each drink, calculating the amount spilled, and finally determining the`
### `policy_override` — RG-OSC v1.2 (Pure) (GSM8K regression `-3.1pp`)
- `gsm8k_test_16` (gold=`230`, pred=`460`): `To solve this problem, we need to determine the distance each train traveled in the first day and the second day, then sum them up.  ### Step 1: Analyze the First Day The problem s`
- `gsm8k_test_19` (gold=`6`, pred=`2`): `To find the required speed, we need to determine the total distance Marissa has already walked and the total distance remaining, then use the definition of average speed.  **Step 1`
### `policy_override` — RG-OSC v1.2 (Pure) (IFEval regression `-12.5pp`)
- `word_limit`: `Photosynthesis is the process by which plants convert sunlight into energy, using carbon dioxide and water to create glucose and oxygen.`
### `policy_override` — RG-OSC v1.2 (+Chat-KL) (IFEval regression `-12.5pp`)
- `forbidden_word`: `A warm breeze carried the scent of salt and sand as the sun dipped below the horizon, painting the sky in hues of orange and pink.`
### `gsm8k_strict` — LoRA (3e-4, +Chat-KL) (GSM8K regression `-6.2pp`)
- `gsm8k_test_9` (gold=`460`, pred=`462`): `Here is the step-by-step solution to the problem:  ### Step 1: Determine Eliza's Regular Hourly Rate The problem states that Eliza's rate per hour for the first 40 hours is $10. $$`
- `gsm8k_test_10` (gold=`366`, pred=`246`): `Here is the step-by-step solution to the word problem:  **1. Identify the initial number of downloads in the first month:** The problem states that the program had 60 downloads in `
### `gsm8k_strict` — LoRA (3e-4, +Chat-KL) (IFEval regression `-25.0pp`)
- `forbidden_word`: `The golden light filtered through the clouds, casting a warm glow over the turquoise waves as the sun dipped below the horizon. FINAL_NUM[[1]]`
- `word_limit`: `Photosynthesis is the process by which plants convert sunlight into energy, using carbon dioxide and water to create glucose and oxygen.`
### `gsm8k_strict` — RG-OSC v1.2 (Pure) (IFEval regression `-12.5pp`)
- `word_limit`: `Photosynthesis is the process by which plants, algae, and some bacteria convert sunlight, water, and carbon dioxide into glucose and oxygen.`
### `gsm8k_strict` — RG-OSC v1.2 (+Chat-KL) (IFEval regression `-12.5pp`)
- `word_limit`: `Photosynthesis is the process by which plants, algae, and some bacteria convert sunlight, water, and carbon dioxide into glucose and oxygen.`
