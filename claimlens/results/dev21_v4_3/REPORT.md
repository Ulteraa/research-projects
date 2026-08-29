# ClaimLens evaluation

## System summary

| System | N | Accuracy (95% CI) | Macro-F1 | Coverage | Schema valid | Mean latency |
|---|---:|---:|---:|---:|---:|---:|
| agent | 21 | 0.714 (0.524–0.905) | 0.717 | 1.000 | 1.000 | 4.42s |
| baseline | 21 | 0.429 (0.190–0.619) | 0.451 | 0.952 | 1.000 | 13.08s |

## Failure-sensitive checks

| System | SUPPORT recall | CONTRADICT recall | NEUTRAL recall | S/C pair separation | Exact triplets |
|---|---:|---:|---:|---:|---:|
| agent | 0.714 | 0.714 | 0.714 | 0.857 | 0.429 |
| baseline | 0.429 | 0.429 | 0.429 | 0.714 | 0.000 |

## Prediction distribution

| System | SUPPORT | CONTRADICT | NEUTRAL | ABSTAIN |
|---|---:|---:|---:|---:|
| agent | 8 | 6 | 7 | 0 |
| baseline | 5 | 10 | 5 | 1 |

## Agent tool audit

| Trace complete | OCR available | Crop selected | Crop observed | Crop cited | Masked plan | Cache hits | Schema retries | Semantic normalizations | Prompt-invariant S/C pairs |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 21/21 | 21/21 | 21/21 | 2/21 | 2/21 | 21/21 | 7/21 | 1 | 2 | 7/7 |

## Input-label conflict audit

Exact cross-label input conflicts: **0** signatures / 0 examples / 0 base claims. The clean protocol requires all three values to be zero.

## Paired comparison

Agent minus baseline accuracy: **+0.286** (95% paired cluster-bootstrap CI +0.143 to +0.429; N=21 examples / 7 base claims).

> This is a development-set diagnostic. Do not present these values as held-out performance; they may be used to revise prompts and protocol.
