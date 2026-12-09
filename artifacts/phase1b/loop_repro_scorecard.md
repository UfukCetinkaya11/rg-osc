# Phase 1B Goal 1: MIT Exp 8 Loop-Repair — `Qwen/Qwen3.5-0.8B` (dev-slice=32)

| Metric | Thinking=OFF (Ctrl) | Thinking=ON Base | Thinking=ON WSP | Delta |
| --- | ---: | ---: | ---: | ---: |
| GSM8K Accuracy |  50.0% |  15.6% |   9.4% |   -6.2 pp |
| GSM8K Truncation Rate |   9.4% |  96.9% |  90.6% |   -6.2 pp |
| GSM8K Avg Gen Tokens |  442.5 | 4087.1 | 3965.0 | -122.1 |
| MATH-500 Accuracy |  21.9% |   0.0% |   6.2% |   +6.2 pp |
| MATH-500 Truncation Rate |  62.5% | 100.0% |  96.9% |   -3.1 pp |
| MATH-500 Avg Gen Tokens |  827.6 | 4096.0 | 4030.5 |  -65.5 |
| WikiText-2 Perplexity | 24.504 | 24.504 | 24.503 | -0.002 |
| Wall Time (s) | 174.0 | 724.6 | 568.8 | -155.9 |

## Token-Level Loop-Onset Contrast & Alpha Sweep Audit
- Contrast: `token_level_loop_onset` (looping traces: `16/16`, loop toks: `1024`, healthy toks: `1024`)
- Selected alpha: `1.0` | sweep: `[{'alpha': 0.5, 'practice_accuracy': 0.0, 'practice_truncation_rate': 1.0, 'practice_loop_rate': 1.0, 'practice_avg_tokens': 4096.0}, {'alpha': 1.0, 'practice_accuracy': 0.125, 'practice_truncation_rate': 0.875, 'practice_loop_rate': 1.0, 'practice_avg_tokens': 3825.0625}, {'alpha': 1.5, 'practice_accuracy': 0.0, 'practice_truncation_rate': 1.0, 'practice_loop_rate': 1.0, 'practice_avg_tokens': 4096.0}]`
- Layers: `[15, 19]` (top-64 cols) | Modified: `128,460` (`0.01707%`)
- Bit-exact rollback: `True` | WSP build+sweep time: `1073.3s`
