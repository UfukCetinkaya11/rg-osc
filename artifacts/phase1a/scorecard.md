# Phase 1A Scorecard — `Qwen/Qwen3.5-0.8B` (dev-slice=50)

| Metric | Unedited Baseline | WSP Patched | Delta |
| --- | ---: | ---: | ---: |
| MATH-500 Acc (Std) |   2.0% |   2.0% |   +0.0 pp |
| MATH-500 Acc (Para) |   2.0% |   0.0% |   -2.0 pp |
| MATH-500 Paraphrase Drop |   0.0% |   2.0% |   +2.0 pp |
| MATH-500 Truncation (Std) | 100.0% | 100.0% |   +0.0 pp |
| GSM8K Acc (Std) |   2.0% |   6.0% |   +4.0 pp |
| GSM8K Acc (Para) |   0.0% |   6.0% |   +6.0 pp |
| GSM8K Paraphrase Drop |   2.0% |   0.0% |   -2.0 pp |
| GSM8K Truncation (Std) | 100.0% |  96.0% |   -4.0 pp |
| WikiText-2 Perplexity | 24.504 | 24.523 | +0.018 |
| IFEval Sanity Pass Rate |  87.5% |  87.5% |   +0.0 pp |
| Throughput (tok/s) | 845.7 | 848.3 | +2.6 |
| Peak VRAM (MiB) | 5153 | 5153 | +0 |

## Patch Audit Summary
- Layers edited: `[15, 19]` (top-64 cols, alpha=1.0)
- Modified params: `127,222` / `752,393,024` (`0.01691%`)
- Practice split: `8` looping/truncated vs `8` clean (`length_median_fallback`)
- Bit-exact rollback verified: `True`
- Step A wall time: `245.8s` | Step B wall time: `244.7s` | WSP build time: `64.9s`
