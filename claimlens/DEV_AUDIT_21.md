# ClaimLens development audit history

All reported runs are development diagnostics. They were used to change the system and are not
held-out performance.

## v0.1: apparent gain, no contradiction sensitivity

| Metric | Agent | Baseline |
|---|---:|---:|
| Accuracy (base-claim bootstrap 95% CI) | 0.476 (0.381–0.619) | 0.333 (0.190–0.476) |
| Macro-F1 | 0.394 | 0.292 |
| Coverage | 1.000 | 0.857 |
| Schema validity | 1.000 | 0.952 |
| Mean latency | 21.77 s | 9.26 s |
| Exact triplets | 0/7 | 0/7 |
| SUPPORT/CONTRADICT pair separation | 0/7 | 2/7 |

Agent minus baseline accuracy was +0.143 with a paired base-claim bootstrap interval from -0.095 to
+0.381. The agent correctly classified every SUPPORT claim but classified all seven CONTRADICT claims
as SUPPORT. All 21 agent confidences copied the template's literal `0.82`, all cited only `FULL`, and
the result did not retain intermediate evidence/OCR state.

## v0.2: explicit for/against reasoning broke the contract

| Metric | Agent | Baseline |
|---|---:|---:|
| Accuracy (base-claim bootstrap 95% CI) | 0.190 (0.095–0.286) | 0.286 (0.190–0.333) |
| Macro-F1 | 0.199 | 0.238 |
| Coverage | 0.524 | 0.905 |
| Schema validity | 0.524 | 1.000 |
| Mean latency | 26.62 s | 9.37 s |
| CONTRADICT recall | 1/7 | 0/7 |
| NEUTRAL recall | 0/7 | 4/7 |
| Exact triplets | 0/7 | 0/7 |
| Pair separation | 1/7 | 0/7 |

Agent minus baseline accuracy was -0.095 with a paired interval from -0.238 to +0.095. Five outputs
omitted a decisive span and five repeated observations until JSON truncation. Surviving outputs still
changed their visual descriptions with the original claim. One rationale concluded CONTRADICT while
its earlier JSON label remained SUPPORT.

The v0.2 OCR ranker also used `associated_figure_panels`. MuSciClaims exposes those annotations for the
separate EvidenceLocalization diagnostic, not as input to ordinary ClaimVerification. Later versions
remove them from all prompt and retrieval paths.

## v0.3: masking worked, and the audit found a benchmark defect

| Metric | Agent | Baseline |
|---|---:|---:|
| Accuracy (base-claim bootstrap 95% CI) | 0.619 (0.381–0.857) | 0.286 (0.143–0.429) |
| Macro-F1 | 0.613 | 0.297 |
| Coverage | 1.000 | 0.857 |
| Schema validity | 1.000 | 0.905 |
| Mean latency | 7.77 s | 12.28 s |
| SUPPORT recall | 4/7 | 3/7 |
| CONTRADICT recall | 6/7 | 1/7 |
| NEUTRAL recall | 3/7 | 2/7 |
| Exact triplets | 2/7 | 0/7 |
| Pair separation | 5/7 | 2/7 |

Agent minus baseline accuracy was +0.333 with a paired cluster-bootstrap interval from +0.048 to
+0.619. On the 21 records:

- raw probe JSON reparsed 21/21;
- deterministic host labels recomputed 21/21;
- trace completeness and schema validity were 21/21;
- paired prompt fingerprints, source lists, and raw generations were identical 7/7;
- agent beat baseline alone on nine examples, baseline beat agent alone on two, both were correct on
  four, and both were wrong on six;
- all 21 agent certainty values were HIGH;
- all 39 probe rows cited `FULL`; selected crops were never attributed.

### Manual figure audit

The masked mechanism eliminated claim-conditioned descriptions: each paired generation was literally
identical. It did not eliminate perception errors.

- Four of seven central paired readings were visually correct.
- Two pairs contained genuine plot-reading mistakes.
- One probe selected `lower` while its own observation said the comparison condition was downregulated,
  implying the opposite relation. The host correctly followed the structured option, exposing why the
  option and observation need a lexical consistency check.
- Three correct NEUTRAL cases were genuine `NOT_ADDRESSED` decisions. Four neutral figures were judged
  addressed; at least two contained closely related visual evidence despite their constructed NEUTRAL
  labels.

### Exact contradiction in the selected labels

One development base claim contained a SUPPORT record and a NEUTRAL record with the exact same claim,
full figure, and caption. They differed only in diagnostic panel metadata (`Panel E` versus `Panel C`).
Since panel metadata was correctly withheld, no deterministic model could classify both records.

## Full MuSciClaims input-contract audit

We then audited all 1,515 rows / 505 base-claim triplets using the exact declared ClaimVerification
signature: normalized claim text, resolved full-figure path, and caption.

| Finding | Count |
|---|---:|
| Within-base identical SUPPORT/CONTRADICT triplets | 48 |
| Within-base identical SUPPORT/NEUTRAL triplets | 59 |
| Within-base conflicted triplets | 107 |
| Base claims touching any global cross-label conflict | 110 |
| Clean base claims | 395 |

The paper states that NEUTRAL examples are paired with an unassociated figure. The 59 identical
SUPPORT/NEUTRAL inputs violate that declared contract at full-figure granularity. The 48 identical
SUPPORT/CONTRADICT inputs indicate perturbations that did not change the final claim text. These are
data-validity findings, not model errors.

## v0.4: clean data contract, contaminated response template

v0.4 applied the global conflict filter and selected 21 examples from seven clean triplets. The
selection contained zero exact cross-label input conflicts, and all seven SUPPORT/CONTRADICT pairs
shared the same prompt, source list, raw generation, and persisted cache entry.

| Metric | Agent | Baseline |
|---|---:|---:|
| Accuracy (base-claim bootstrap 95% CI) | 0.286 (0.143–0.429) | 0.429 (0.190–0.619) |
| Macro-F1 | 0.370 | 0.458 |
| Coverage | 0.524 | 0.905 |
| Schema validity | 0.524 | 0.952 |
| Mean latency | 3.80 s | not used for the gate |
| SUPPORT recall | 1/7 | 3/7 |
| CONTRADICT recall | 1/7 | 3/7 |
| NEUTRAL recall | 4/7 | 3/7 |
| Exact triplets | 0/7 | 0/7 |
| Pair separation | 3/7 | 5/7 |

Agent minus baseline accuracy was -0.143 with a paired cluster-bootstrap interval from -0.381 to
+0.095. The clean development gate therefore failed, independently of the schema problem.

### Reproduction and trace audit

- The archive contained 42 prediction rows and 21 selected records.
- Reported metrics, selection fingerprint, and probe-plan fingerprint recomputed exactly.
- The selection contained none of the 110 conflicted base claims.
- All 11 valid agent generations reparsed, and all 11 host verdicts recomputed exactly.
- Paired prompt bytes, sources, raw responses, and cache reuse matched 7/7.
- OCR ran for 21/21 agent records and two crops were selected for 21/21, but a crop was actually cited
  for only 2/21.

Ten agent records were rejected by the strict schema validator. The prompt told the model to write the
literal placeholder `Observed OPTION` and included an unrelated worked sentence about a curve turning
near 1.5. Qwen copied those strings instead of grounding the observation in the current figure. Other
rows selected text such as `similar`, `quickly adapted`, or `in accordance with` but paraphrased it in
the observation; the validator intentionally required an exact lexical match.

A diagnostic-only reparse that ignored the lexical check and the three-value cap would accept 14/21
labels and separate 7/7 pairs. That counterfactual is **not an experimental result**: it changes the
parser after reading development outputs and must never be presented as performance.

### Manual figure audit

Every selected full figure was inspected against its raw probe response.

- Four neutral figures were genuine `NOT_ADDRESSED` successes.
- Two central pairs contained genuine visual or scientific-reading errors: a transferred-cell decrease
  was selected as an increase, and a Mott-gap comparison was read in the wrong direction.
- Three neutral figures contained related same-paper content that the model over-interpreted. One is a
  particularly close semantic collision, showing that exact conflict filtering cannot remove every
  ambiguous constructed NEUTRAL.
- Several raw option choices were visually plausible even though their observations copied template
  text. This supports repairing the schema, but does not excuse the invalid v0.4 outputs.
- The crop path showed little attributable use, so no crop-benefit claim is warranted.

## v0.4.1 correction

1. Exclude every full base-claim cluster touching an exact cross-label input signature.
2. Identify the epistemic pair without labels as the two distinct claims attached to the same figure
   and caption inside a clean `base_claim_id`.
3. Token-diff the pair and mask every replaced, inserted, or deleted span.
4. Reuse the matching plan for the NEUTRAL record on its separate figure.
5. Require a separate `observed_option` field to copy the selected A/B option exactly; keep the
   free-text visual observation independent and under 25 words.
6. Prefer an OCR-selected crop when it contains the evidence, while reporting actual crop attribution.
7. Keep the VLM label-free and compute verdicts in deterministic host code.
8. Remove literal placeholder text and unrelated worked examples from the generation prompt.
9. Permit one logged, label-free schema-repair attempt per baseline or fresh agent transaction; retain
   both attempts and cache the final paired transaction outcome.

This pair construction uses pair metadata and claim text but never gold labels or panel annotations. A
pre-inference contract check succeeded for all 395 clean triplets: every pair produced one to four
probes and an identical visual dictionary. v0.4.1 therefore evaluates a disclosed pair-aware system.

## v0.4.1: numerical pass, one auditable self-contradiction

The corrected-schema run used the same fixed clean development selection. Its result archive has
SHA-256 `6ad8d47cc35cebd77981bd3d981c85b9137835910e138feee00a4d6f8f47cfe5`.

| Metric | Agent | Baseline |
|---|---:|---:|
| Accuracy (base-claim bootstrap 95% CI) | 0.667 (0.476–0.857) | 0.429 (0.190–0.619) |
| Macro-F1 | 0.678 | 0.451 |
| Coverage | 1.000 | 0.952 |
| Schema validity | 1.000 | 1.000 |
| SUPPORT recall | 4/7 | 3/7 |
| CONTRADICT recall | 5/7 | 3/7 |
| NEUTRAL recall | 5/7 | 3/7 |
| Exact triplets | 2/7 | 0/7 |
| Pair separation | 6/7 | 5/7 |

Agent minus baseline accuracy was +0.238 with a paired cluster-bootstrap interval from +0.095 to
+0.429. All 21 agent outputs reparsed and all deterministic verdicts recomputed. The metrics and
report regenerated byte-for-byte, the selection and probe-plan fingerprints matched, and paired
prompts, sources, raw responses, cache keys, and cache reuse were invariant 7/7. The agent required no
schema retry; one baseline transaction used the permitted retry. Five correct NEUTRAL decisions all
came from `NOT_ADDRESSED`. Crops were selected for every example but cited for only 2/21, so no crop
benefit is claimed.

### Manual source audit

- The transferred-IELp pair was genuinely misread: panel J shows a marked decrease in pregnant
  recipients, while the response selected `increased`.
- The Mott-gap pair selected `large` rather than `exponentially small`; this is a scientific-reading
  failure rather than a schema failure.
- Two NEUTRAL figures were overinterpreted. The Au@Pt nanosphere figure identifies high-index facets
  but does not establish many nucleation sites; the actin-reporter figure contains orientation stick
  maps but not the claimed comparison across all stress fibers.
- On the density-correlation pair, the structured response selected `positive`, while its own
  observation correctly stated that the plotted rung correlator was `negative`. This is a direct,
  mechanically detectable self-contradiction.
- The remaining paired readings and five `NOT_ADDRESSED` neutral decisions were visually defensible.

All four failure categories remain counted as errors in the development accuracy. Only the explicit
density-correlation self-contradiction motivates a protocol change: an auditable host should not accept
an answer that selects one option while its observation directly asserts only the other.

## v0.4.2 correction

v0.4.2 retains the exact model, selection, data filter, paired construction, source policy, decision
mapping, and one-retry allowance. It adds one label-free validation rule: if the observation directly
asserts the unselected option and does not name the selected option, validation fails and the existing
schema-repair path is invoked. Synonyms and incidental mentions remain accepted, so this does not
restore v0.4's brittle requirement that prose repeat the selected option verbatim.

## v0.4.2: validator worked, launch gates failed

The native v0.4.2 archive has SHA-256
`12a597ee71c04952a950063dedab15588cdf1a8cc0c58b1490dc8470b91b7654`.

| Metric | Agent | Baseline |
|---|---:|---:|
| Accuracy (base-claim bootstrap 95% CI) | 0.619 (0.429–0.810) | 0.429 (0.190–0.619) |
| Macro-F1 | 0.651 | 0.451 |
| Coverage | 0.905 | 0.952 |
| Schema validity | 0.905 | 1.000 |
| SUPPORT recall | 4/7 | 3/7 |
| CONTRADICT recall | 4/7 | 3/7 |
| NEUTRAL recall | 5/7 | 3/7 |
| Exact triplets | 2/7 | 0/7 |
| Pair separation | 5/7 | 5/7 |

Agent minus baseline accuracy was +0.190 with a paired cluster-bootstrap interval from -0.048 to
+0.429. Independent reproduction regenerated `metrics.json` and `REPORT.md` byte-for-byte. All 42
records were structurally complete; 40 final outputs reparsed and reproduced their stored predictions
field-for-field, while the two schema-invalid records were independently rejected for the recorded
reason. All seven SUPPORT/CONTRADICT pairs preserved identical prompt hashes, sources, cache keys, and
raw visual measurements.

The two abstentions were the two members of one cached density-correlation transaction. The model
selected `positive` while its observation said the correlator was `negative`, then repeated the exact
contradiction during the one allowed repair. The validator therefore behaved as designed. Relative to
v0.4.1, this removed one previously correct CONTRADICT verdict and one incorrect SUPPORT verdict. A
separate Mott-gap transaction changed to `NOT_ADDRESSED` after a length repair, producing
NEUTRAL/NEUTRAL; both labels remained wrong, but pair separation fell by one.

v0.4.2 missed the frozen requirements of at least 5/7 CONTRADICT recall and 6/7 pair separation. The
300-example run remained blocked. The gates were not weakened and the v0.4.1 numerical pass was not
cherry-picked after discovering its semantic defect.

## v0.4.3 correction

v0.4.3 replaces only the fail-closed action for the narrow contradiction predicate. When the selected
letter and copied `observed_option` agree with each other but the independent observation directly uses
only the opposite exact option as a measured predicate, host code symmetrically aligns the letter and
copied option to the observation. It logs the rule and both before/after values in `probe_evidence`.
The rule is label-free, uses neither claim value nor correctness, works A→B and B→A, and does not infer
synonyms or act on incidental mentions. Every other parser check and the one-retry policy is unchanged.

A saved-output regression replay was used only to verify the rule's mechanical scope before a native
run: it normalized the two records from one cached transaction and left the other 19 agent verdicts
unchanged.

## v0.4.3: native development gate pass

The native v0.4.3 development run used Qwen3-VL-8B-Instruct on the same frozen 21 examples / seven
clean triplets.

| Metric | Agent | Baseline |
|---|---:|---:|
| Accuracy (base-claim bootstrap 95% CI) | 0.714 (0.524–0.905) | 0.429 (0.190–0.619) |
| Macro-F1 | 0.717 | 0.451 |
| Coverage | 1.000 | 0.952 |
| Schema validity | 1.000 | 1.000 |
| CONTRADICT recall | 5/7 | 3/7 |
| Exact triplets | 3/7 | 0/7 |
| Pair separation | 6/7 | 5/7 |

Agent minus baseline accuracy was +0.286 with a paired cluster-bootstrap interval from +0.143 to
+0.429. Trace completeness and schema validity were 21/21, prompt invariance was 7/7, and the
selection contained zero input-label conflicts. The run therefore passed every unchanged launch gate.

The source was frozen with SHA-256
`5c295967ff786b247c61ffcc23cbd5c5643e4852f1ce9143b5351a78d4016927`, and the disjoint 300-example
held-out run was launched without changing inference behavior.

## Publication rule and held-out outcome

The v0.3 through v0.4.3 21-example values remain development diagnostics, not homepage performance.
The only headline evaluation is the frozen, disjoint 300-example held-out run:

- agent accuracy 0.590;
- baseline accuracy 0.570;
- paired difference +0.020, 95% CI −0.063 to +0.100.

Because the primary interval crosses zero, public language must describe overall accuracy as a
statistical tie. Exact filtering, the pair-aware setting, secondary tradeoffs, and the post-hoc
comparator-scoping defect must be disclosed. See `FROZEN_HELDOUT_AUDIT.md`.
