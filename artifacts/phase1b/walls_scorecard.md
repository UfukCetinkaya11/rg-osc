# Phase 1B Goal 2: Failure Wall Benchmarks — `Qwen/Qwen3.5-0.8B` (`enable_thinking=False`)
- `google/gemma-3-270m-it`: `UNAVAILABLE (OSError: gated or no token)` (proceeded on non-thinking `Qwen/Qwen3.5-0.8B`).
- Unedited WikiText-2 PPL: `24.504` | Total wall time: `913.6s`

## Wall A — Prompt-Paraphrase Collapse

| Task | Condition | Std | Para-1 | Para-2 | Para-3 | Mean Para | Retention | % Mod | PPL |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `schema_transform` | 0-Shot Base |   0.0% |   0.0% |   0.0% |   0.0% |   0.0% | 0.00x | 0.0000% | 24.504 |
| `schema_transform` | 8-Shot ICL |   5.0% |   8.3% |   8.3% |  13.3% |  10.0% | 2.00x | 0.0000% | 24.504 |
| `schema_transform` | ICL-WSP |   0.0% |   0.0% |   0.0% |   0.0% |   0.0% | 0.00x | 0.0171% | 24.609 |
| `policy_override` | 0-Shot Base |   0.0% |   0.0% |   0.0% |   0.0% |   0.0% | 0.00x | 0.0000% | 24.504 |
| `policy_override` | 8-Shot ICL |   0.0% |   0.0% |   0.0% |   1.7% |   0.6% | 0.00x | 0.0000% | 24.504 |
| `policy_override` | ICL-WSP |   0.0% |   0.0% |   0.0% |   0.0% |   0.0% | 0.00x | 0.0170% | 24.591 |
| `gsm8k_strict` | 0-Shot Base |  10.0% |  51.7% |  48.3% |  50.0% |  50.0% | 5.00x | 0.0000% | 24.504 |
| `gsm8k_strict` | 8-Shot ICL |  18.3% |  25.0% |  23.3% |   3.3% |  17.2% | 0.94x | 0.0000% | 24.504 |
| `gsm8k_strict` | ICL-WSP |   0.0% |  46.7% |  10.0% |   6.7% |  21.1% | 0.00x | 0.0170% | 24.473 |

## Wall B — Non-Looping Capability Creation (`enable_thinking=False`)

| Benchmark | Base Acc | Base Trunc | ICL-WSP Acc | ICL-WSP Trunc | Delta Acc |
| --- | ---: | ---: | ---: | ---: | ---: |
| `gsm8k` |  50.0% |   9.4% |  34.4% |   6.2% |  -15.6 pp |
| `math500` |  21.9% |  62.5% |  31.2% |  46.9% |   +9.4 pp |
