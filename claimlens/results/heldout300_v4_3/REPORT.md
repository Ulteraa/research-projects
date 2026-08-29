# ClaimLens evaluation

## System summary

| System | N | Accuracy (95% CI) | Macro-F1 | Coverage | Schema valid | Mean latency |
|---|---:|---:|---:|---:|---:|---:|
| agent | 300 | 0.590 (0.533–0.650) | 0.586 | 1.000 | 1.000 | 4.40s |
| baseline | 300 | 0.570 (0.517–0.627) | 0.584 | 0.943 | 0.993 | 13.23s |

## Failure-sensitive checks

| System | SUPPORT recall | CONTRADICT recall | NEUTRAL recall | S/C pair separation | Exact triplets |
|---|---:|---:|---:|---:|---:|
| agent | 0.480 | 0.580 | 0.710 | 0.650 | 0.290 |
| baseline | 0.690 | 0.560 | 0.460 | 0.600 | 0.170 |

## Prediction distribution

| System | SUPPORT | CONTRADICT | NEUTRAL | ABSTAIN |
|---|---:|---:|---:|---:|
| agent | 84 | 95 | 121 | 0 |
| baseline | 118 | 101 | 64 | 17 |

## Agent tool audit

| Trace complete | OCR available | Crop selected | Crop observed | Crop cited | Masked plan | Cache hits | Schema retries | Semantic normalizations | Prompt-invariant S/C pairs |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 300/300 | 300/300 | 300/300 | 26/300 | 26/300 | 300/300 | 100/300 | 0 | 2 | 100/100 |

## Input-label conflict audit

Exact cross-label input conflicts: **0** signatures / 0 examples / 0 base claims. The clean protocol requires all three values to be zero.

## Paired comparison

Agent minus baseline accuracy: **+0.020** (95% paired cluster-bootstrap CI -0.063 to +0.100; N=300 examples / 100 base claims).

> This held-out selection excludes the development base claims. Inference is zero-shot with frozen prompts; no model weights were trained.
