from __future__ import annotations

import json

from .counterfactual import ProbePlan
from .models import ClaimExample


LABEL_DEFINITIONS = """Label definitions:
- SUPPORT: the supplied figure/caption provides evidence for every material part of the claim.
- CONTRADICT: readable evidence directly reverses at least one material part of the claim.
- NEUTRAL: the supplied figure/caption does not address the claim sufficiently.
- ABSTAIN: relevant evidence should be present but is unreadable, or the process failed."""


DECISION_PROTOCOL = """Inspect the exact direction and polarity before deciding. In particular, do not
drop or reinterpret terms such as higher/lower, increase/decrease, maximum/minimum, presence/absence,
narrow/broad, more/less, or positive/negative. List concise evidence before emitting the label.
Certainty is ordinal rather than a calibrated probability: HIGH means directly readable, MEDIUM means
partly indirect, and LOW means weak or ambiguous."""


def _decision_schema() -> dict:
    # Label is intentionally last so the model compares evidence before committing.
    return {
        "decisive_claim_span": "<short verbatim span from the claim>",
        "cited_sources": ["<FULL or CAPTION>"],
        "evidence_for": ["<at most two concise items>"],
        "evidence_against": ["<at most two concise items>"],
        "extracted_values": ["<at most three values actually read>"],
        "calculation": "<arithmetic or empty string>",
        "reasoning": "<brief comparison of exact claim and evidence>",
        "certainty": "<HIGH | MEDIUM | LOW>",
        "label": "<SUPPORT | CONTRADICT | NEUTRAL | ABSTAIN>",
    }


def baseline_prompt(example: ClaimExample) -> str:
    return f"""You verify a scientific claim using only the supplied figure and caption.
Do not use outside knowledge and do not assume a plausible claim is supported.

{LABEL_DEFINITIONS}

{DECISION_PROTOCOL}

Claim:
{example.claim}

Caption:
{example.caption[:9000]}

Allowed source IDs are FULL and CAPTION. Return one JSON object with no markdown:
{json.dumps(_decision_schema(), indent=2)}
"""


def contrast_planner_prompt(claim: str) -> str:
    schema = {
        "masked_claim": "<claim with one decisive phrase replaced by [P1]>",
        "claim_value": "<the removed phrase>",
        "alternative": "<a short mutually exclusive alternative>",
    }
    return f"""You create a contrastive visual test from a scientific claim. You do not see the figure.
Replace exactly one decisive, visually testable phrase with [P1]. Give the original phrase and one
short mutually exclusive alternative. Preserve all other wording. Do not judge the claim.

Claim:
{claim}

Return exactly one compact JSON object:
{json.dumps(schema, indent=2)}
"""


def probe_prompt(
    plan: ProbePlan,
    caption: str,
    ocr: dict[str, str],
    allowed_sources: tuple[str, ...],
) -> str:
    result_rows = []
    for probe in plan.probes:
        allowed_answers = "A | B | NOT_ADDRESSED | UNREADABLE" if probe.kind == "choice" else (
            "<observed numeric value | NOT_ADDRESSED | UNREADABLE>"
        )
        row = {
            "probe_id": probe.probe_id,
            "answer": f"<{allowed_answers}>",
            "source": "<one allowed source ID>",
            "observation": "<at most 25 words describing this figure's visible cue>",
        }
        if probe.kind == "choice":
            row["observed_option"] = (
                f"<if answer is A, copy exactly {probe.option_a!r}; "
                f"if B, copy exactly {probe.option_b!r}; otherwise use an empty string>"
            )
        result_rows.append(row)
    schema = {
        "probes": result_rows,
        "extracted_values": ["<at most five values actually read; use [] when unnecessary>"],
        "calculation_expression": "<numbers-only arithmetic or empty string>",
        "certainty": "<HIGH | MEDIUM | LOW>",
        "relevance": "<ADDRESSED | NOT_ADDRESSED | UNREADABLE>",
    }
    return f"""You are a blinded visual measurement worker. The original words hidden at the [P#]
masks are not provided. Choose between symmetric options using only the figure, caption, and OCR.
Do not guess the most natural wording and do not reconstruct the original claim.

First check whether the same variables, entities, and experimental condition in the masked statement
are addressed by this figure/caption. If they are not, set relevance to NOT_ADDRESSED and every probe
answer to NOT_ADDRESSED; use FULL as the inspected source. Use UNREADABLE only when the relevant
content is present but cannot be read.

For an addressed probe, inspect the selected quadrant crops before FULL. Cite the most zoomed crop
that contains the evidence. Cite FULL only when the evidence spans quadrants or neither crop contains
enough context. The source ID must name the image actually used.

For an A/B answer, set observed_option by mechanically copying the exact option text associated with
the selected letter. Never emit placeholder words such as OPTION, and never put A or B in that field.
The observation must independently describe this figure's visible cue in at most 25 words. Do not say
an option matches or contradicts the claim: the original hidden value is unknown to you. For
NOT_ADDRESSED or UNREADABLE, use an empty observed_option.

Before returning JSON, compare each observation with its selected option. The observation must not
explicitly describe the unselected alternative. If they disagree, re-inspect the cited source and
correct the answer, observed_option, or observation.

Masked statement and probes:
{json.dumps(plan.visual_dict(), indent=2)}

Caption:
{caption[:9000]}

Allowed source IDs:
{json.dumps(allowed_sources)}

OCR (noisy; verify visually):
{json.dumps(ocr, indent=2)[:9000]}

Return exactly one result for each listed probe, in the same order. Do not duplicate rows. Keep every
observation under 25 words. Return one compact JSON object with no markdown:
{json.dumps(schema, indent=2)}
"""


def schema_repair_prompt(original_prompt: str, prior_output: str, error: str) -> str:
    """Request one bounded JSON correction without adding task or label information."""
    return f"""{original_prompt}

Your previous response failed strict JSON validation for this reason:
{error}

Correct only the formatting or field consistency while solving the same visual task. Do not copy
placeholder text, do not add markdown, and return exactly one complete JSON object. Previous response:
{prior_output[:6000]}
"""
