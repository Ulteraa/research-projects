# ClaimLens

**Pair-blinded visual probes for auditable scientific-claim verification.**

ClaimLens tests whether a scientific figure and caption **SUPPORT**, **CONTRADICT**, or are **NEUTRAL**
to a claim. It was built around a specific reliability problem: a vision-language model can describe
the same curve differently after one word in the question changes from `maximum` to `minimum`.

Instead of asking the VLM for a verdict, ClaimLens finds the changed spans in a counterfactual claim
pair, hides those values, and asks one symmetric visual question. Deterministic host code maps the
observed value back to both claims. The paired claims share the same prompt, image sources, raw
generation, and cache entry.

> **Frozen held-out result:** on 300 zero-shot MuSciClaims examples, overall accuracy was statistically
> tied: **59.0% agent vs 57.0% direct baseline**, a **+2.0 percentage-point** paired difference with
> **95% CI −6.3 to +10.0 points**. ClaimLens improved exact-triplet consistency from **17% to 29%** and
> NEUTRAL recall from **46% to 71%**, but reduced SUPPORT recall from **69% to 48%**. This is an
> evaluation-and-audit result, not a state-of-the-art claim.

![Frozen held-out scorecard](assets/heldout_scorecard.png)

## What this project contains

The contribution is not a larger model or a tuned leaderboard number. It is an end-to-end reliability
system with:

- label-free counterfactual differencing and blinded visual measurement;
- deterministic verdict mapping instead of model-authored labels;
- strict structured-output validation, one logged repair attempt, and fail-closed abstention;
- byte-level paired-prompt invariance and persisted transaction caching;
- data-contract auditing that found impossible cross-label duplicates in the benchmark;
- cluster-level paired uncertainty, frozen development/held-out splits, and reproducible result files;
- a post-hoc sensitivity analysis that discloses a comparator-scoping bug without retuning on held-out.

## System design

```mermaid
flowchart TD
    A["Paired claims + shared figure"] --> B["Label-free text diff"]
    B --> C["Masked statement + symmetric options"]
    C --> D["Full figure + OCR-ranked crops"]
    D --> E["One blinded VLM observation"]
    E --> F["Schema validation + trace"]
    F --> G["Deterministic verdicts for both claims"]
    H["Direct VLM baseline"] --> I["Paired cluster evaluation"]
    G --> I
```

For example, these claims:

```text
The current exhibits a maximum near K/J ≈ 1.5.
The current exhibits a minimum near K/J ≈ 1.5.
```

become one probe:

```text
The current exhibits a [P1] near K/J ≈ 1.5.
P1 options: A = maximum, B = minimum
```

If the VLM observes `maximum`, host code returns SUPPORT for the first claim and CONTRADICT for the
second. The model never sees which option is associated with a target label. A NEUTRAL example applies
the same masked plan to a different figure and should return `NOT_ADDRESSED`.

## Frozen held-out evaluation

The held-out set contains 300 examples from 100 complete SUPPORT/CONTRADICT/NEUTRAL triplets. It
excludes all seven development triplets. Qwen3-VL-8B-Instruct, prompts, parsing, source policy, and
decision rules were frozen before held-out inference.

| Metric | ClaimLens agent | Direct VLM baseline |
|---|---:|---:|
| Accuracy (cluster-bootstrap 95% CI) | **59.0%** (53.3–65.0) | 57.0% (51.7–62.7) |
| Macro-F1 | **58.6%** | 58.4% |
| SUPPORT recall | 48.0% | **69.0%** |
| CONTRADICT recall | **58.0%** | 56.0% |
| NEUTRAL recall | **71.0%** | 46.0% |
| SUPPORT/CONTRADICT pair separation | **65.0%** | 60.0% |
| Exact triplets | **29.0%** | 17.0% |
| Coverage | **100.0%** | 94.3% |
| Schema validity | **100.0%** | 99.3% |
| Mean latency per prediction | **4.40 s** | 13.23 s |

The prespecified primary endpoint—agent minus baseline accuracy—was **+2.0 points** with a paired
base-claim bootstrap interval of **−6.3 to +10.0 points**. Because the interval crosses zero, the
experiment does **not** establish an overall accuracy improvement.

The full tradeoff matters:

- ClaimLens refused more often: for 71 of 100 claims paired with another figure (baseline: 59, counting
  ABSTAIN), but also for 50 of 200 claims paired with their own figure (baseline: 22). This is a shift
  toward NEUTRAL, not evidence of better recognition.
- It produced more complete three-label triplets and slightly better contradiction separation.
- It became too eager to say NEUTRAL, losing 21 points of SUPPORT recall.
- Every agent answer reported HIGH certainty and none abstained, so certainty is not calibrated.
- The baseline's selective accuracy was 60.4%, slightly above the agent's 59.0%.
- Crops were selected for every example but cited in only 26/300; no crop-benefit claim is justified.

## Clean benchmark contract

MuSciClaims contains 1,515 examples / 505 triplets. An exact audit over the declared inputs—claim,
full figure, and caption—found 110 base claims touching at least one cross-label duplicate. These
records cannot all be classified correctly from the declared inputs.

ClaimLens excludes each complete affected triplet before sampling. The frozen held-out selection:

- contains 100 complete, conflict-free triplets;
- contains zero development base claims;
- has zero exact cross-label input conflicts;
- records exclusion IDs and SHA-256 fingerprints in `run_config.json`;
- preserves labels only for scoring, never for prompt construction or inference.

This filter is a deterministic validity rule, not a performance-based exclusion.

## Audit finding after the freeze

The frozen v4.3 protocol includes a narrow semantic-normalization rule intended to reconcile a selected
A/B option with an explicit predicate in the model's observation. A post-hoc review found one
comparator-scope false positive: the phrase “higher for e=1.8” was incorrectly treated as evidence that
the value for e=1.2 was “higher.”

The frozen output remains unchanged. A sensitivity analysis with both normalization events removed
changes one correct example:

| Result | Frozen v4.3 | No-normalization sensitivity |
|---|---:|---:|
| Agent accuracy | 59.0% | 58.7% |
| Agent macro-F1 | 58.6% | 58.3% |
| Agent − baseline accuracy | +2.0 points | +1.7 points |
| Paired 95% CI | −6.3 to +10.0 | −6.3 to +9.3 |

The bug does not change the study's conclusion, but it shows why lexical consistency checks need
subject-aware comparison parsing. See [FROZEN_HELDOUT_AUDIT.md](FROZEN_HELDOUT_AUDIT.md) for the full
audit.

## Reproduce

Recommended hardware: one NVIDIA A40-class GPU with about 48 GB VRAM.

```bash
cd /workspace/ClaimLens
bash scripts/bootstrap_runpod.sh
bash scripts/run_preflight.sh
bash scripts/run_pilot300.sh
```

Both inference scripts are resumable. `run_pilot300.sh` refuses to start without the development
selection and excludes those base claims from held-out sampling.

Run the test suite:

```bash
python3 -m unittest discover -s tests -v
```

The 41 tests cover pair construction, conflict exclusion, split disjointness, prompt invariance,
deterministic mapping, schema repair, semantic-normalization accounting, cache reuse, image loading,
crop ranking, and paired statistics. A full-corpus contract check also passed for all 395 clean
triplets.

## Reproducibility artifacts

- [Evaluation protocol](PROTOCOL.md)
- [Development audit history](DEV_AUDIT_21.md)
- [Frozen held-out audit](FROZEN_HELDOUT_AUDIT.md)
- [Native v4.3 development outputs](results/dev21_v4_3/)
- [Frozen v4.3 held-out outputs](results/heldout300_v4_3/)
- [Artifact provenance and hashes](ARTIFACT_PROVENANCE.md)

Each result directory contains raw generations and traces (`predictions.jsonl`), the exact selection,
run configuration, machine-readable metrics, and a generated report.

## Scope and limitations

- This is a disclosed **pair-aware** system; it requires counterfactual variants at evaluation time.
- MuSciClaims contradictions are controlled perturbations, not natural scientific disputes.
- Exact filtering cannot detect every semantic collision among constructed NEUTRAL examples.
- The agent still misreads figures; deterministic host logic prevents label inconsistency, not
  perception error.
- Exact-triplet accuracy is only 29%, so substantial headroom remains.
- The frozen primary result is inconclusive and must not be described as a benchmark win.

## Model and data

- Model: [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct)
- Benchmark: [MuSciClaims paper](https://aclanthology.org/2025.ijcnlp-long.175/) and
  [preprint](https://arxiv.org/abs/2506.04585)
- Training: none; no model weights were updated

## License

MIT. MuSciClaims and Qwen artifacts retain their own licenses and terms.
