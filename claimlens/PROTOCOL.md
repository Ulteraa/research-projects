# ClaimLens v4.3 evaluation protocol

## Question

With Qwen3-VL-8B-Instruct fixed, does label-free pair differencing, blinded visual measurement, and a
deterministic decision policy improve scientific-figure verification over an independent direct VLM
baseline on a conflict-free MuSciClaims subset?

## Data contract and split

The main ClaimVerification inputs are claim text, full figure, and caption. Before random selection:

1. Group the 1,515 manifest rows by their exact normalized input signature.
2. If a signature has more than one gold label, exclude every `base_claim_id` touching that signature.
3. Preserve complete SUPPORT/CONTRADICT/NEUTRAL clusters; never remove individual rows.
4. Record the excluded count, ID fingerprint, and selected-example fingerprint.

The audited manifest contains 110 affected base claims and 395 clean base claims. This exclusion uses
labels only to detect an impossible target contract; it does not use model outputs or measured
performance.

- Development: 21 examples / seven clean triplets, seed `20260829`.
- Held-out: 300 examples / 100 different clean triplets, selected only after excluding every
  development `base_claim_id`.
- The generated metrics must report zero exact input-label conflicts in both selections.
- Once held-out inference begins, prompts, source policy, parsing, mapping, and exclusions are frozen.

## Systems

| Property | Baseline | Agent |
|---|---|---|
| Checkpoint | Qwen3-VL-8B-Instruct | Qwen3-VL-8B-Instruct |
| Decoding | Greedy, fixed seed | Greedy, fixed seed |
| Claim access | One original claim | Two paired claim texts during host planning |
| Figure | Full image | Full image + two OCR-ranked quadrants |
| Gold labels in inference | No | No |
| Gold panel annotations | No | No |
| VLM verdict | Yes, emitted last | No |
| Final policy | Generated | Deterministic host mapping |

The agent is explicitly pair-aware and therefore is not presented as an independent-example model.
The pair is identified without labels: within a clean `base_claim_id`, the two distinct claim texts
attached to the same full figure and caption form the pair.

## Pair-blinded probe construction

Token-align the two claims case-insensitively. Replace every non-equal span—replacement, insertion, or
deletion—with `[P1]` through `[Pn]`. Each probe contains the two changed spans in canonical lexical
order; a missing span is represented as `<ABSENT>`. The two target records differ only in the withheld
`claim_value`. Their masked statement, options, caption, OCR, crop ranking, source order, and complete
visual prompt must be identical.

The first member's raw visual response is persisted under a prompt-and-image fingerprint and reused
for its paired member. This makes the pair one measurement rather than two nominally deterministic
repetitions and remains resumable across process restarts.

The NEUTRAL record reuses the plan belonging to its identical claim text but applies it to its separate
figure. Across the 395 clean corpus triplets, this construction yields one to four probes and 395/395
identical paired visual dictionaries before inference.

## Agent decision rule

For every probe, the VLM returns one bounded row containing an A/B answer, `observed_option`, source,
and visual observation. For an addressed choice, `observed_option` must exactly copy the option selected
by A/B; the independent visual observation contains at most 25 words. No unrelated worked example is
included in the prompt.

Before the verdict mapping, one symmetric semantic-normalization rule is applied. If the observation
uses the unselected exact option as an explicit measured predicate and never names the selected option,
the host aligns A/B and `observed_option` to that predicate. The trace records the rule plus the answer
and option before and after normalization. This rule does not infer synonyms, resolve ambiguous prose,
inspect labels, or change any option text. Incidental mentions do not trigger it.

- observed option equals the withheld claim value → evidence FOR;
- observed option equals the paired alternative → evidence AGAINST;
- `NOT_ADDRESSED` → unresolved;
- `UNREADABLE` → unreadable.

Final host mapping:

1. global `NOT_ADDRESSED` → NEUTRAL;
2. any unreadable material probe → ABSTAIN;
3. any evidence AGAINST → CONTRADICT;
4. any unresolved material probe without contradiction → NEUTRAL;
5. every material probe FOR → SUPPORT;
6. otherwise → ABSTAIN.

The host-generated rationale lists each selected and withheld option. Model prose cannot override the
label except through the explicit normalization rule above. Invalid JSON, missing/duplicate rows,
invented sources, excessive observation length, or an `observed_option` inconsistent with A/B triggers
at most one label-free schema-repair retry. Both the baseline and agent receive the same retry allowance.
Every attempt and validator error is retained; a second failure becomes schema-invalid ABSTAIN. The
final paired agent response is cached and reused.

## Outcomes

Primary:

- paired agent-minus-baseline accuracy on the held-out 300.

Primary interval:

- 95% percentile interval from 2,000 paired bootstrap resamples of base claims.

Secondary:

- macro-F1 and per-label precision/recall;
- SUPPORT/CONTRADICT pair separation and exact-triplet accuracy;
- coverage, selective accuracy, schema validity, and citation presence;
- prediction and ordinal-certainty distributions;
- OCR, crop selection/observation/citation, calculator, host-decision, and trace utilization;
- count and full trace of semantic-normalization events;
- byte-level visual-prompt invariance across paired claims;
- exact input-label conflict count;
- mean latency.

No secondary metric replaces a negative or inconclusive primary endpoint. Certainty is ordinal and is
not reported as calibrated probability.

## Development launch gates

Before held-out inference:

- zero selected input-label conflicts;
- agent schema validity and trace completeness at least 0.90;
- prompt fingerprint invariance 7/7;
- every valid A/B answer has an exact, consistent `observed_option`;
- every semantic normalization is symmetric, label-free, predicate-triggered, and manually audited;
- contradiction recall at least 5/7 and pair separation at least 6/7;
- agent development accuracy is not below the direct baseline;
- correct NEUTRAL decisions come from `NOT_ADDRESSED`, not parser failure;
- raw observations and all cited visual sources are manually inspected for hidden prompt contamination,
  fabricated attribution, or unresolved internal contradiction; ordinary perception errors remain in
  the scored denominator and do not by themselves redefine the numerical gates;
- crop attribution is reported honestly; zero crop use invalidates any crop-benefit claim, not the core
  pair-blinding experiment.

Failure triggers another development revision, not held-out inference.

## Freeze record

After v4.3 development approval, record the source-bundle SHA-256 and run `scripts/run_pilot300.sh`
unchanged. The held-out script must consume the development selection for cluster exclusion. A weak
held-out result is still the result and must not be tuned away.

### Executed freeze

- Native v4.3 development passed every written launch gate.
- Frozen source-bundle SHA-256:
  `5c295967ff786b247c61ffcc23cbd5c5643e4852f1ce9143b5351a78d4016927`.
- Held-out selection: 300 examples / 100 complete base-claim clusters.
- Held-out selection SHA-256:
  `f9dabde62805683dfd2e00c270606df1c9104f602e239916623a3cb64c22c908`.
- Agent accuracy: 0.590.
- Baseline accuracy: 0.570.
- Prespecified paired difference: +0.020, 95% CI −0.063 to +0.100.

The primary endpoint is inconclusive. No held-out-driven inference change is part of v4.3. The
post-hoc semantic-normalization sensitivity analysis is documented separately in
`FROZEN_HELDOUT_AUDIT.md` and does not replace the frozen score.
