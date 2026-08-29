# Frozen held-out audit: ClaimLens v0.4.3

## Audit decision

The 300-example v0.4.3 held-out run is complete, internally consistent, and reproducible from the
archived predictions. It supports a **statistical tie on overall accuracy**, not a performance-win
claim.

- ClaimLens agent: **177/300 = 59.0%**
- Direct VLM baseline: **171/300 = 57.0%**
- Paired difference: **+2.0 percentage points**
- Paired base-claim cluster-bootstrap 95% CI: **−6.3 to +10.0 points**

The experiment did produce meaningful diagnostic differences: ClaimLens improved NEUTRAL recall,
SUPPORT/CONTRADICT pair separation, and exact-triplet accuracy, while substantially reducing SUPPORT
recall. A post-hoc trace review also found one false-positive semantic normalization. The frozen output
is preserved and a no-normalization sensitivity analysis is reported below.

## Artifact identity

| Item | Value |
|---|---|
| Official uploaded archive | `claimlens_heldout300_v4_3_results.zip` |
| Archive SHA-256 | `7dc35b792f2f0410cd294f335aeb260774a4aad3990ab627483aa98c90829450` |
| Archive size | 641,461 bytes |
| Prediction rows | 600 |
| Selection rows | 300 |
| Base-claim clusters | 100 |
| Source version | 0.4.3 |
| Frozen source-bundle SHA-256 | `5c295967ff786b247c61ffcc23cbd5c5643e4852f1ce9143b5351a78d4016927` |

The archive contains exactly:

- `predictions.jsonl`
- `metrics.json`
- `REPORT.md`
- `run_config.json`
- `selection.jsonl`

## Protocol verification

The archived configuration records:

| Field | Frozen value |
|---|---|
| Phase | `heldout` |
| Model | `Qwen/Qwen3-VL-8B-Instruct` |
| Systems | `baseline,agent` |
| Examples | 300 |
| Seed | 20260829 |
| Plan fingerprint | `852af8672dc59700aa8ae7d22ec82bf6e267475b1f2e4db9d01abd0a0d6bbdbf` |
| Selection fingerprint | `f9dabde62805683dfd2e00c270606df1c9104f602e239916623a3cb64c22c908` |
| Globally conflicted bases excluded | 110 |
| Development bases excluded | 7 |
| Training or prompt tuning | None |

Independent checks confirmed:

1. The held-out selection has zero overlap with the seven v4.3 development clusters.
2. It contains zero exact cross-label input conflicts.
3. The selected-example SHA-256 and paired-plan SHA-256 reproduce exactly.
4. All 100 SUPPORT/CONTRADICT transactions have identical prompt fingerprints, source lists, cache
   keys, and raw measurements across both members.
5. The first paired member performs the VLM transaction and the second uses the persisted result,
   yielding 100/100 expected pair cache hits.
6. Gold labels and evidence-panel annotations are absent from agent prompt construction.

## Independent metric reproduction

The metrics were regenerated from `predictions.jsonl` with the frozen source.

- `metrics.json` reproduced byte-for-byte.
- `REPORT.md` reproduced byte-for-byte.
- All 598 valid model outputs reparsed and reproduced field-for-field.
- The two invalid baseline outputs were independently rejected and remained schema-invalid ABSTAIN.

### File hashes

| File | SHA-256 |
|---|---|
| `REPORT.md` | `1bab8608a9cefe59b6757cb9af1c13c4094cabcfc58be59e6ac004f56e752c34` |
| `metrics.json` | `e7b3f053db824ba39eedac2bcbb7f01a6d076fd8e8dc98a831ca5728526fde2d` |
| `predictions.jsonl` | `86ae55e6a036437b1836efd732414f288a226fa2034ecd91b751493cc937ac01` |
| `run_config.json` | `2cb794db77840d2a235e67c40546a43573134c9da1b186eda2dc535c1c43787e` |
| `selection.jsonl` | `6394580aa8cf4f0db86f92130473f79ec76afb6a2528a7c56dd23dac247cac09` |

## Frozen results

### System summary

| Metric | ClaimLens agent | Direct baseline |
|---|---:|---:|
| Accuracy | **0.590** | 0.570 |
| Accuracy 95% CI | 0.533–0.650 | 0.517–0.627 |
| Macro-F1 | **0.586** | 0.584 |
| Coverage | **1.000** | 0.943 |
| Schema validity | **1.000** | 0.993 |
| Selective accuracy | 0.590 | **0.604** |
| Mean latency | **4.40 s** | 13.23 s |

The accuracy intervals in this table are per-system cluster intervals. The prespecified comparison is the
paired difference: **+0.020, 95% CI −0.063 to +0.100**.

### Failure-sensitive outcomes

| Metric | ClaimLens agent | Direct baseline | Difference |
|---|---:|---:|---:|
| SUPPORT recall | 0.480 | **0.690** | −0.210 |
| CONTRADICT recall | **0.580** | 0.560 | +0.020 |
| NEUTRAL recall | **0.710** | 0.460 | +0.250 |
| S/C pair separation | **0.650** | 0.600 | +0.050 |
| Exact triplets | **0.290** | 0.170 | +0.120 |

Exploratory post-hoc paired cluster-bootstrap intervals, not prespecified primary tests:

| Difference | Exploratory 95% CI |
|---|---:|
| SUPPORT recall | −0.330 to −0.090 |
| CONTRADICT recall | −0.130 to +0.170 |
| NEUTRAL recall | +0.140 to +0.360 |
| S/C pair separation | −0.080 to +0.180 |
| Exact triplets | +0.010 to +0.230 |
| Coverage | +0.033 to +0.083 |

These intervals describe failure modes; none replaces the inconclusive primary endpoint.

### Confusion matrices

ClaimLens agent:

| Gold \ Predicted | SUPPORT | CONTRADICT | NEUTRAL | ABSTAIN |
|---|---:|---:|---:|---:|
| SUPPORT | 48 | 27 | 25 | 0 |
| CONTRADICT | 17 | 58 | 25 | 0 |
| NEUTRAL | 19 | 10 | 71 | 0 |

Direct baseline:

| Gold \ Predicted | SUPPORT | CONTRADICT | NEUTRAL | ABSTAIN |
|---|---:|---:|---:|---:|
| SUPPORT | 69 | 21 | 7 | 3 |
| CONTRADICT | 32 | 56 | 11 | 1 |
| NEUTRAL | 17 | 24 | 46 | 13 |

### Paired outcomes

| Outcome | Examples |
|---|---:|
| Both correct | 106 |
| Agent only correct | 71 |
| Baseline only correct | 65 |
| Both wrong | 58 |

Agent-only wins were concentrated in NEUTRAL (32) and CONTRADICT (29) examples. Baseline-only wins
were concentrated in SUPPORT (31) examples. This is consistent with the agent shifting errors away
from false support and toward excessive neutrality.

### Domain accuracy

| Domain | ClaimLens agent | Direct baseline |
|---|---:|---:|
| Biology | **0.706** | 0.608 |
| Chemistry | **0.545** | 0.515 |
| Physics | 0.515 | **0.586** |

Domain comparisons are descriptive; the study was not powered or prespecified for domain claims.

## Tool and trace audit

| Check | Result |
|---|---:|
| Complete agent traces | 300/300 |
| OCR available | 300/300 |
| Crops selected | 300/300 |
| Crops observed and cited | 26/300 |
| Masked plans present | 300/300 |
| Expected pair cache hits | 100/100 |
| Schema retries | 0 |
| Prompt-invariant S/C pairs | 100/100 |
| Semantic-normalization events | 2 |

Crop attribution is too low to support a claim that crop tools improved performance. The result
supports traceability and deterministic reuse, not tool-use effectiveness.

All 300 agent outputs used HIGH certainty and the agent never abstained. This makes the certainty field
an uncalibrated ordinal token rather than a useful confidence estimate.

## Post-hoc semantic-normalization defect

Both normalization events belong to one paired transaction:

`s41567_025_02843_7_14`

The probe compared alignment for less versus more elliptical geometry. The raw VLM selected option B,
`lower`, and observed:

> Figure f shows alignment values are higher for e=1.8 (more anisotropic) than for e=1.2 (more isotropic).

That sentence supports `lower` for e=1.2. The v4.3 lexical rule noticed the word `higher` but ignored
which geometry it described, flipping B/`lower` to A/`higher`. This is a comparator-scoping false
positive.

The rule was symmetric, label-free, and fully logged, but it was not semantically reliable. A correct
future validator should parse the comparison's subject and reference entity or reject ambiguous prose;
it should not use an unscoped keyword match.

### Sensitivity with normalization disabled

Recomputing the frozen predictions while restoring the raw option for both cached pair members gives:

| Metric | Frozen | No-normalization sensitivity |
|---|---:|---:|
| Agent accuracy | 0.5900 | 0.5867 |
| Agent macro-F1 | 0.5864 | 0.5827 |
| S/C pair separation | 0.650 | 0.640 |
| Exact triplets | 0.290 | 0.280 |
| Agent − baseline accuracy | +0.0200 | +0.0167 |
| Paired 95% CI | −0.0633 to +0.1000 | −0.0633 to +0.0933 |

One example changes from correct to incorrect. The primary conclusion remains a statistical tie.

## Development-to-held-out change

The 21-example native v4.3 development run showed:

- agent accuracy 15/21 = 71.4%;
- baseline accuracy 9/21 = 42.9%;
- paired difference +28.6 points, 95% CI +14.3 to +42.9.

That apparent advantage shrank to +2.0 points on the frozen 300-example held-out set. This is exactly
why the small development set was kept separate and why the held-out result was not tuned away.

## Permitted public claims

Accurate:

> On 300 frozen held-out scientific-claim examples, ClaimLens and a direct Qwen3-VL-8B baseline were
> statistically tied on accuracy (59% vs 57%; paired Δ +2 points, 95% CI −6.3 to +10.0). The
> pair-blinded agent improved NEUTRAL recall and exact-triplet consistency, reduced SUPPORT recall, and
> exposed a comparator-scoping defect through its audit traces.

Not supported:

- “ClaimLens beat the baseline.”
- “The agent is state of the art.”
- “OCR crops improved performance.”
- “Semantic normalization was reliable.”
- “HIGH certainty means calibrated confidence.”

## Final assessment

ClaimLens is portfolio-worthy as a compact study in VLM reliability, experimental design, data
contract auditing, deterministic orchestration, and honest negative-result analysis. It is not evidence
of a statistically significant overall accuracy improvement.
