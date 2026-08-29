# ClaimLens portfolio and interview copy

All wording below is consistent with the frozen 300-example held-out result.

## Homepage title

**ClaimLens — Auditable, pair-blinded VLM verification for scientific figures**

## One-line project description

I built a tool-augmented VLM system that turns counterfactual claim pairs into one blinded visual
measurement, maps that evidence to deterministic verdicts, and preserves a complete audit trace.

## Compact project card

ClaimLens verifies whether a scientific figure supports, contradicts, or does not address a claim.
Instead of letting a VLM author the verdict, it masks the words that differ between paired claims,
asks one symmetric visual question, and maps the observed value back to both claims in deterministic
code. On 300 frozen held-out MuSciClaims examples, it was statistically tied with a direct
Qwen3-VL-8B baseline on accuracy (59% vs 57%; paired 95% CI for the difference: −6.3 to +10.0 points),
while improving NEUTRAL recall from 46% to 71% and exact-triplet consistency from 17% to 29%.

## Expanded homepage description

Scientific-figure verification has an uncomfortable failure mode: a VLM can describe the same plot
differently when a claim swaps one epistemically important word, such as “increases” for “decreases.”
I built ClaimLens to make that behavior measurable and auditable.

The system identifies the changed spans in a counterfactual claim pair without using gold labels,
replaces them with masked alternatives, retrieves OCR-ranked image crops, and asks the VLM one blinded
visual question. The paired claims reuse the same prompt, visual sources, raw generation, and cache
entry. Deterministic host code—not model prose—then produces SUPPORT, CONTRADICT, or NEUTRAL.

I also built the evaluation protocol: exact benchmark-conflict detection, cluster-preserving
development/held-out splits, strict JSON validation, resumable inference, complete transaction traces,
paired cluster-bootstrap uncertainty, and reproducible reports.

On 300 frozen held-out MuSciClaims examples, overall accuracy was statistically tied with a direct
Qwen3-VL-8B baseline: 59% versus 57%, with a paired difference of +2 points and 95% CI from −6.3 to
+10.0. ClaimLens improved NEUTRAL recall from 46% to 71% and exact-triplet accuracy from 17% to 29%,
but SUPPORT recall fell from 69% to 48%. A post-hoc trace audit found a comparator-scoping bug in one
normalization rule; a sensitivity analysis changed one answer and left the conclusion unchanged.

The project demonstrates the part of applied AI I care about most: designing systems whose behavior
can be reproduced, challenged, and explained—even when the honest result is not a headline win.

## Homepage metric strip

| Label | Value |
|---|---:|
| Frozen held-out claims | 300 |
| Overall accuracy | 59% |
| Direct baseline | 57% |
| Paired accuracy difference | +2 pp (95% CI −6.3 to +10.0) |
| NEUTRAL recall | 71% vs 46% |
| Exact triplets | 29% vs 17% |
| Paired prompt invariance | 100/100 |
| Agent schema validity | 300/300 |

Use the confidence interval next to the accuracy comparison. Do not display “+2 pp” by itself.

## Resume bullets

- Built **ClaimLens**, a pair-aware VLM verification system that converts counterfactual scientific
  claims into blinded visual probes and deterministic SUPPORT/CONTRADICT/NEUTRAL decisions.
- Designed a frozen evaluation protocol over 300 held-out claims with label-free prompt construction,
  base-claim cluster bootstrapping, split fingerprinting, resumable inference, and complete JSON traces.
- Audited 1,515 benchmark records and detected 110 base-claim groups with impossible cross-label input
  duplicates; implemented cluster-level validity filtering with reproducible exclusion fingerprints.
- Achieved 59% held-out accuracy versus 57% for a direct Qwen3-VL-8B baseline (paired Δ +2 pp, 95% CI
  −6.3 to +10.0), while improving NEUTRAL recall 46%→71% and exact-triplet accuracy 17%→29%.
- Found and quantified a comparator-scoping defect through post-hoc trace analysis; preserved the
  frozen result and showed the sensitivity analysis did not change the statistical conclusion.

For a one-page résumé, use the first, second, and fourth bullets. Add the fifth when targeting
evaluation, safety, or ML platform roles.

## LinkedIn project post

I built ClaimLens, a tool-augmented VLM system for verifying claims against scientific figures.

The idea came from a reliability problem: ask a vision-language model whether a curve reaches a
“maximum,” then swap one word to “minimum,” and the model may change its description of the same
pixels. ClaimLens removes that cue. It converts paired counterfactual claims into one masked visual
probe, reuses one VLM measurement for both claims, and computes the final verdict in deterministic
host code.

I froze the system and evaluated it on 300 held-out MuSciClaims examples with Qwen3-VL-8B-Instruct.
The honest result was nuanced: 59% accuracy for ClaimLens versus 57% for a direct baseline, with a
paired 95% confidence interval of −6.3 to +10.0 percentage points. That is a statistical tie—not a
benchmark win. ClaimLens did improve NEUTRAL recall from 46% to 71% and exact-triplet consistency from
17% to 29%, while SUPPORT recall fell from 69% to 48%.

The audit trail also did its job: it exposed a comparator-scoping bug in one normalization rule. I
kept the frozen output, ran a sensitivity analysis, and documented that the conclusion was unchanged.

The project became less about squeezing out a score and more about building a VLM experiment that can
survive skeptical review: clean data contracts, blind paired measurements, deterministic decisions,
resumable runs, complete traces, and uncertainty at the right unit of analysis.

## 30-second interview answer

ClaimLens tests whether a scientific figure supports, contradicts, or does not address a claim. The
core issue is that a VLM's description can be biased by the claim wording. I use counterfactual claim
pairs to create one masked, symmetric visual question, reuse the same model observation for both
claims, and compute labels deterministically. On 300 frozen held-out examples, it tied a direct
baseline on overall accuracy but improved neutrality detection and complete-triplet consistency. The
most important outcome was an auditable system: it exposed both benchmark conflicts and a bug in my
own semantic validator.

## 90-second interview answer

The problem I wanted to solve was epistemic sensitivity in vision-language models. If I show the same
scientific plot but change “higher” to “lower” in the claim, a direct VLM may give a different visual
description because it is trying to agree with the prompt.

ClaimLens separates measurement from judgment. Inside each counterfactual pair, it computes a
label-free text diff, masks the changed values, and gives the VLM symmetric options. Both claims share
the same prompt, source images, and raw generation. The model only reports what it sees; deterministic
code maps that observation to SUPPORT or CONTRADICT. A different figure using the same probe tests
NEUTRAL. I added strict schema validation, persisted pair caching, trace logging, conflict-free
cluster selection, and paired bootstrap uncertainty.

The frozen held-out result on 300 examples was 59% accuracy versus 57% for the direct baseline, but
the paired confidence interval crossed zero, so I call it a tie. The agent improved NEUTRAL recall
from 46% to 71% and exact triplets from 17% to 29%, but SUPPORT recall dropped from 69% to 48%.

The part I would emphasize is the audit. A small development set looked much stronger, but the
advantage collapsed held-out. Then the traces exposed a subject-scoping bug in one semantic
normalization. I froze the result, quantified the sensitivity, and documented the failure instead of
tuning it away. That is the kind of evaluation discipline I would bring to a production VLM system.

## Architecture walkthrough

1. **Audit the data contract.** Detect identical declared inputs with different labels and remove the
   entire affected base-claim cluster.
2. **Build a blinded plan.** Diff two counterfactual claims and replace every changed span with
   canonical A/B alternatives.
3. **Retrieve visual evidence.** Send the full figure plus two OCR-ranked crops; retain exact source
   order and fingerprints.
4. **Measure once.** Ask the VLM for bounded JSON containing only its selected option, copied option
   text, source, and short observation.
5. **Validate and cache.** Enforce the schema, allow one logged repair, and reuse the same transaction
   for the paired claim.
6. **Decide deterministically.** Compare the observed option with each withheld claim value in host
   code.
7. **Evaluate by cluster.** Score complete triplets and bootstrap base claims, not individual rows.

## Likely interview questions

### Why not simply prompt the VLM to be unbiased?

A natural-language instruction does not guarantee that the visual description is independent of the
claim. ClaimLens makes invariance testable: paired claims use byte-identical visual prompts and the
same cached raw generation.

### Are you using the gold labels to build the probe?

No. The agent uses the public base-claim grouping, the two claim texts, shared figure path, and caption.
Gold labels are used only for evaluation. Labels are used once before sampling to detect impossible
cross-label duplicates, and the full affected cluster is excluded by a deterministic data-validity
rule.

### Is this a fair comparison to an independent classifier?

It answers a different, explicitly pair-aware question. The baseline sees each claim independently;
the agent uses the benchmark's counterfactual pair structure. I disclose that requirement and do not
present ClaimLens as a general single-claim classifier.

### Did ClaimLens beat the baseline?

No statistically defensible overall win was established. The point estimate was 59% versus 57%, but
the paired 95% interval for the difference was −6.3 to +10.0 points. The result shows a tradeoff:
better NEUTRAL detection and triplet consistency, worse SUPPORT recall.

### Why did the 21-example development result look much better?

Seven triplets are too small and noisy to estimate the final effect. Development was used to test
gates and revise the protocol; the 100 held-out triplets were kept separate. The collapse from a
+28.6-point development difference to +2.0 held-out is evidence that the freeze mattered.

### What is the most important failure?

The agent over-predicted NEUTRAL and lost SUPPORT recall. Separately, a lexical semantic-normalization
rule ignored comparator scope—for example, “higher for B” does not mean “higher for A.” That error was
visible because the system retained the raw selection, observation, normalization event, and host
decision.

### What would you change next?

I would remove semantic normalization from the decision path and make ambiguity trigger abstention.
Then I would calibrate abstention on a new development split, add subject-aware structured comparison
extraction, and run an ablation that measures whether OCR crops add value. I would not modify v4.3 or
rescore the frozen held-out set as a new headline result.

### Why did the agent run faster than the baseline?

The paired agent performs one measurement for each SUPPORT/CONTRADICT transaction and reuses it for the
second claim, while the baseline generates independently per example. Latency is implementation- and
hardware-dependent, so I treat it as a run diagnostic rather than a universal speed claim.

### What makes this production-relevant?

The patterns generalize beyond this benchmark: separate observation from policy, make invariants
machine-checkable, fail closed on malformed output, persist raw traces, fingerprint splits and prompts,
evaluate at the correct dependency unit, and preserve negative held-out results.

## Safe claims checklist

Say:

- “statistically tied on overall held-out accuracy”;
- “improved NEUTRAL recall and exact-triplet consistency”;
- “pair-aware, zero-shot, and frozen before held-out inference”;
- “found and disclosed a post-hoc comparator-scoping flaw.”

Do not say:

- “beat the baseline” or “state of the art”;
- “confidence was calibrated”;
- “the crops improved accuracy”;
- “works on arbitrary independent scientific claims”;
- “semantic normalization was correct.”
