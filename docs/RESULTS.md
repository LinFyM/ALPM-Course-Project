# ALPM Result Tables

## Main Multi-QA Results

| Condition | Source visible | Hits | Interpretation |
| --- | --- | ---: | --- |
| Base Qwen question-only | No | 620 / 1792 | Same-protocol baseline |
| ALPM K8, masked BGE key | No | 736 / 1792 | Conservative source-hidden anchor |
| ALPM K8 + tiny value tune | No | 737 / 1792 | Flat ablation, not a new claim |
| ALPM K8, unmasked BGE key | No | 742 / 1792 | Strongest variant, weaker audit boundary |
| Source-derived ALPM, source-context route | No | 739 / 1792 | Strongest clean source-derived result |
| Learned source-text writer | No | 607 / 1792 | Negative versus Base |
| Learned Qwen-hidden source writer | No | 600 / 1792 | Negative versus Base |
| True-source visible teacher | Yes | 1016 / 1792 | Upper bound only |

## Dataset Breakdown For Masked ALPM

| Dataset | Rows | Base | ALPM | Net |
| --- | ---: | ---: | ---: | ---: |
| NQ | 512 | 146 | 194 | +48 |
| TriviaQA | 512 | 243 | 300 | +57 |
| WebQuestions | 512 | 184 | 186 | +2 |
| HotpotQA | 256 | 47 | 56 | +9 |
| Total | 1792 | 620 | 736 | +116 |

## Coverage-Control Summary

| Dataset | Rows | Direct coverage | True slot in top-k |
| --- | ---: | ---: | ---: |
| NQ | 512 | 509 | 431 |
| TriviaQA | 512 | 360 | 306 |
| WebQuestions | 512 | 283 | 64 |
| HotpotQA | 256 | 128 | 118 |
| Total | 1792 | 1280 | 919 |

