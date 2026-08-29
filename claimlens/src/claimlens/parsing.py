from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from .counterfactual import ProbePlan
from .models import CERTAINTY_SCORES, OUTPUT_LABELS, Prediction


class OutputParseError(ValueError):
    pass


def _explicitly_names(text: str, option: str) -> bool:
    """Match a complete option phrase without treating substrings as evidence."""
    normalized_text = " ".join(text.casefold().split())
    normalized_option = " ".join(option.casefold().split())
    if not normalized_option or normalized_option == "<absent>":
        return False
    return re.search(
        rf"(?<!\w){re.escape(normalized_option)}(?!\w)",
        normalized_text,
    ) is not None


def _directly_asserts(text: str, option: str) -> bool:
    """Detect an option used as a measured predicate, not incidental context."""
    normalized_text = " ".join(text.casefold().split())
    normalized_option = " ".join(option.casefold().split())
    if not normalized_option or normalized_option == "<absent>":
        return False
    cue = r"(?:is|are|was|were|remains?|became|becomes?|appears?|shows?|indicates?)"
    modifiers = (
        r"(?:\s+(?:significantly|clearly|strongly|visibly|predominantly|mostly|"
        r"largely|consistently|markedly|slightly))?"
    )
    return re.search(
        rf"(?<!\w){cue}{modifiers}\s+{re.escape(normalized_option)}(?!\w)",
        normalized_text,
    ) is not None


@dataclass(frozen=True)
class EvidenceDraft:
    decisive_claim_spans: tuple[str, ...]
    observations: tuple[dict[str, str], ...]
    relevant_sources: tuple[str, ...]
    extracted_values: tuple[str, ...]
    calculation_expression: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "decisive_claim_spans": list(self.decisive_claim_spans),
            "observations": list(self.observations),
            "relevant_sources": list(self.relevant_sources),
            "extracted_values": list(self.extracted_values),
            "calculation_expression": self.calculation_expression,
        }


@dataclass(frozen=True)
class ProbeEvidence:
    probes: tuple[dict[str, str], ...]
    extracted_values: tuple[str, ...]
    calculation_expression: str
    certainty: str
    relevance: str
    normalizations: tuple[dict[str, str], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "probes": list(self.probes),
            "extracted_values": list(self.extracted_values),
            "calculation_expression": self.calculation_expression,
            "certainty": self.certainty,
            "relevance": self.relevance,
            "normalizations": list(self.normalizations),
        }


def extract_json_object(text: str) -> dict[str, Any]:
    start = text.find("{")
    if start < 0:
        raise OutputParseError("no JSON object found")
    depth = 0
    in_string = False
    escaped = False
    for index, character in enumerate(text[start:], start=start):
        if escaped:
            escaped = False
        elif character == "\\" and in_string:
            escaped = True
        elif character == '"':
            in_string = not in_string
        elif not in_string:
            if character == "{":
                depth += 1
            elif character == "}":
                depth -= 1
                if depth == 0:
                    try:
                        value = json.loads(text[start : index + 1])
                    except json.JSONDecodeError as exc:
                        raise OutputParseError(str(exc)) from exc
                    if not isinstance(value, dict):
                        raise OutputParseError("output JSON must be an object")
                    return value
    raise OutputParseError("incomplete JSON object")


def _string_list(value: Any, field: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list):
        raise OutputParseError(f"{field} must be a list")
    return tuple(str(item).strip() for item in value if str(item).strip())


def parse_evidence_draft(text: str, allowed_sources: set[str]) -> EvidenceDraft:
    data = extract_json_object(text)
    observations_value = data.get("observations", [])
    if not isinstance(observations_value, list):
        raise OutputParseError("observations must be a list")
    observations: list[dict[str, str]] = []
    for item in observations_value:
        if not isinstance(item, dict):
            raise OutputParseError("each observation must be an object")
        source = str(item.get("source", "")).strip().upper()
        observation = str(item.get("observation", "")).strip()
        relation = str(item.get("relation_to_claim", "")).strip().upper()
        if source not in allowed_sources:
            raise OutputParseError(f"invalid observation source: {source}")
        if relation not in {"FOR", "AGAINST", "CONTEXT"}:
            raise OutputParseError(f"invalid relation_to_claim: {relation}")
        if observation:
            observations.append({
                "source": source,
                "observation": observation,
                "relation_to_claim": relation,
            })
    decisive_spans = _string_list(
        data.get("decisive_claim_spans", []),
        "decisive_claim_spans",
    )
    if not decisive_spans:
        raise OutputParseError("at least one decisive claim span is required")
    relevant = tuple(item.upper() for item in _string_list(data.get("relevant_sources", []), "relevant_sources"))
    invalid = set(relevant) - allowed_sources
    if invalid:
        raise OutputParseError("invented relevant sources: " + ", ".join(sorted(invalid)))
    expression = str(data.get("calculation_expression", "")).strip()
    if expression.lower() in {"none", "null", "n/a"}:
        expression = ""
    return EvidenceDraft(
        decisive_claim_spans=decisive_spans,
        observations=tuple(observations),
        relevant_sources=relevant,
        extracted_values=_string_list(data.get("extracted_values", []), "extracted_values"),
        calculation_expression=expression,
    )


def parse_probe_evidence(
    text: str,
    plan: ProbePlan,
    allowed_sources: set[str],
) -> ProbeEvidence:
    data = extract_json_object(text)
    rows = data.get("probes")
    if not isinstance(rows, list):
        raise OutputParseError("probes must be a list")
    if len(rows) != len(plan.probes):
        raise OutputParseError(
            f"expected {len(plan.probes)} probe rows, received {len(rows)}"
        )
    parsed: list[dict[str, str]] = []
    normalizations: list[dict[str, str]] = []
    for expected, row in zip(plan.probes, rows):
        if not isinstance(row, dict):
            raise OutputParseError("each probe result must be an object")
        probe_id = str(row.get("probe_id", "")).strip().upper()
        if probe_id != expected.probe_id:
            raise OutputParseError(
                f"expected probe_id {expected.probe_id}, received {probe_id or '[missing]'}"
            )
        answer_raw = str(row.get("answer", "")).strip()
        answer_control = answer_raw.upper()
        if expected.kind == "choice":
            if answer_raw.casefold() == expected.option_a.casefold():
                answer_control = "A"
            elif answer_raw.casefold() == expected.option_b.casefold():
                answer_control = "B"
            if answer_control not in {"A", "B", "NOT_ADDRESSED", "UNREADABLE"}:
                raise OutputParseError(f"invalid answer for {probe_id}: {answer_raw}")
            answer = answer_control
        else:
            if not answer_raw:
                raise OutputParseError(f"missing numeric answer for {probe_id}")
            answer = answer_control if answer_control in {"NOT_ADDRESSED", "UNREADABLE"} else answer_raw
        source = str(row.get("source", "")).strip().upper()
        if answer in {"NOT_ADDRESSED", "UNREADABLE"} and source in {"", "NONE", "N/A"}:
            source = "FULL" if "FULL" in allowed_sources else sorted(allowed_sources)[0]
        if source not in allowed_sources:
            raise OutputParseError(f"invalid probe source: {source or '[missing]'}")
        observation = str(row.get("observation", "")).strip()
        if answer not in {"NOT_ADDRESSED", "UNREADABLE"} and not observation:
            raise OutputParseError(f"addressed probe {probe_id} requires an observation")
        if len(observation.split()) > 25:
            raise OutputParseError(f"probe {probe_id} observation exceeds 25 words")
        if expected.kind == "choice" and answer in {"A", "B"}:
            selected_option = expected.option_a if answer == "A" else expected.option_b
            unselected_option = expected.option_b if answer == "A" else expected.option_a
            observed_option = str(row.get("observed_option", "")).strip()
            if observed_option.casefold() != selected_option.casefold():
                raise OutputParseError(
                    f"probe {probe_id} observed_option must equal selected option {selected_option!r}"
                )
            if (
                _directly_asserts(observation, unselected_option)
                and not _explicitly_names(observation, selected_option)
            ):
                original_answer = answer
                original_observed_option = observed_option
                answer = "B" if answer == "A" else "A"
                observed_option = unselected_option
                normalizations.append({
                    "probe_id": probe_id,
                    "rule": "observation_directly_asserts_opposite_option",
                    "answer_before": original_answer,
                    "answer_after": answer,
                    "observed_option_before": original_observed_option,
                    "observed_option_after": observed_option,
                })
        else:
            observed_option = str(row.get("observed_option", "")).strip()
            if expected.kind == "choice" and observed_option:
                raise OutputParseError(
                    f"probe {probe_id} must use an empty observed_option for {answer}"
                )
        parsed.append({
            "probe_id": probe_id,
            "answer": answer,
            "observed_option": observed_option,
            "source": source,
            "observation": observation,
        })

    certainty = str(data.get("certainty", "")).strip().upper()
    if certainty not in CERTAINTY_SCORES:
        raise OutputParseError(f"invalid certainty: {certainty or '[missing]'}")
    relevance = str(data.get("relevance", "")).strip().upper()
    if relevance not in {"ADDRESSED", "NOT_ADDRESSED", "UNREADABLE"}:
        raise OutputParseError(f"invalid relevance: {relevance or '[missing]'}")
    if relevance == "NOT_ADDRESSED" and any(
        row["answer"] != "NOT_ADDRESSED" for row in parsed
    ):
        raise OutputParseError("NOT_ADDRESSED relevance requires NOT_ADDRESSED probe answers")
    expression = str(data.get("calculation_expression", "")).strip()
    if expression.lower() in {"none", "null", "n/a"}:
        expression = ""
    extracted_values = _string_list(data.get("extracted_values", []), "extracted_values")
    if len(extracted_values) > 5:
        raise OutputParseError("extracted_values may contain at most five items")
    return ProbeEvidence(
        probes=tuple(parsed),
        extracted_values=extracted_values,
        calculation_expression=expression,
        certainty=certainty,
        relevance=relevance,
        normalizations=tuple(normalizations),
    )


def parse_prediction(
    text: str,
    *,
    claim_id: str,
    system: str,
    allowed_sources: set[str],
    primary_sources: set[str] | None = None,
    confidence_threshold: float,
    latency_seconds: float,
) -> Prediction:
    data = extract_json_object(text)
    label = str(data.get("label", "ABSTAIN")).strip().upper()
    if label not in OUTPUT_LABELS:
        raise OutputParseError(f"invalid label: {label}")
    certainty = str(data.get("certainty", "")).strip().upper()
    if certainty not in CERTAINTY_SCORES:
        raise OutputParseError(f"invalid certainty: {certainty or '[missing]'}")
    confidence = CERTAINTY_SCORES[certainty]
    citations = tuple(item.upper() for item in _string_list(data.get("cited_sources", []), "cited_sources"))
    invalid = set(citations) - allowed_sources
    if invalid:
        raise OutputParseError("invented citations: " + ", ".join(sorted(invalid)))
    if label != "ABSTAIN" and not citations:
        raise OutputParseError("a decided prediction must cite evidence")
    if label != "ABSTAIN" and primary_sources is not None and not set(citations) & primary_sources:
        raise OutputParseError("a decided prediction must cite a primary figure or caption source")
    decisive_claim_span = str(data.get("decisive_claim_span", "")).strip()
    if label != "ABSTAIN" and not decisive_claim_span:
        raise OutputParseError("a decided prediction must identify the decisive claim span")
    evidence_for = _string_list(data.get("evidence_for", []), "evidence_for")
    evidence_against = _string_list(data.get("evidence_against", []), "evidence_against")
    if label == "SUPPORT" and not evidence_for:
        raise OutputParseError("SUPPORT requires evidence_for")
    if label == "CONTRADICT" and not evidence_against:
        raise OutputParseError("CONTRADICT requires evidence_against")
    if confidence < confidence_threshold:
        label = "ABSTAIN"
    return Prediction(
        claim_id=claim_id,
        system=system,  # type: ignore[arg-type]
        label=label,  # type: ignore[arg-type]
        confidence=confidence,
        cited_sources=citations,
        reasoning=str(data.get("reasoning", "")).strip(),
        certainty=certainty,  # type: ignore[arg-type]
        decisive_claim_span=decisive_claim_span,
        evidence_for=evidence_for,
        evidence_against=evidence_against,
        extracted_values=_string_list(data.get("extracted_values", []), "extracted_values"),
        calculation=str(data.get("calculation", "")).strip(),
        valid_schema=True,
        latency_seconds=latency_seconds,
        raw_output=text,
    )
