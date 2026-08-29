import json
import unittest

from claimlens.counterfactual import ContrastProbe, ProbePlan, build_probe_plan
from claimlens.parsing import (
    OutputParseError,
    parse_evidence_draft,
    parse_prediction,
    parse_probe_evidence,
)


class ParsingTests(unittest.TestCase):
    def test_extracts_evidence_json(self) -> None:
        raw = json.dumps({
            "decisive_claim_spans": ["A is higher"],
            "observations": [{
                "source": "top_left",
                "observation": "bar A is higher",
                "relation_to_claim": "for",
            }],
            "relevant_sources": ["top_left"],
            "extracted_values": ["81.2"],
            "calculation_expression": "81.2 - 72.4",
        })
        draft = parse_evidence_draft(raw, {"FULL", "TOP_LEFT"})
        self.assertEqual(("TOP_LEFT",), draft.relevant_sources)
        self.assertEqual("FOR", draft.observations[0]["relation_to_claim"])

    def test_rejects_invented_source(self) -> None:
        raw = json.dumps({
            "label": "SUPPORT",
            "certainty": "HIGH",
            "decisive_claim_span": "A is higher",
            "cited_sources": ["INVENTED"],
            "evidence_for": ["A is higher"],
            "evidence_against": [],
        })
        with self.assertRaises(OutputParseError):
            parse_prediction(
                raw,
                claim_id="c1",
                system="baseline",
                allowed_sources={"FULL", "CAPTION"},
                primary_sources={"FULL", "CAPTION"},
                confidence_threshold=0.55,
                latency_seconds=1.0,
            )

    def test_low_confidence_becomes_abstention(self) -> None:
        raw = json.dumps({
            "label": "CONTRADICT",
            "certainty": "LOW",
            "decisive_claim_span": "A is higher",
            "cited_sources": ["FULL"],
            "evidence_for": [],
            "evidence_against": ["A is lower"],
            "reasoning": "weak evidence",
        })
        prediction = parse_prediction(
            raw,
            claim_id="c1",
            system="baseline",
            allowed_sources={"FULL", "CAPTION"},
            primary_sources={"FULL", "CAPTION"},
            confidence_threshold=0.55,
            latency_seconds=1.0,
        )
        self.assertEqual("ABSTAIN", prediction.label)

    def test_decision_requires_citation(self) -> None:
        raw = json.dumps({
            "label": "NEUTRAL",
            "certainty": "HIGH",
            "decisive_claim_span": "A is higher",
            "cited_sources": [],
            "evidence_for": [],
            "evidence_against": [],
        })
        with self.assertRaises(OutputParseError):
            parse_prediction(
                raw,
                claim_id="c1",
                system="agent",
                allowed_sources={"FULL"},
                primary_sources={"FULL"},
                confidence_threshold=0.55,
                latency_seconds=1.0,
            )

    def test_calculator_only_is_not_primary_evidence(self) -> None:
        raw = json.dumps({
            "label": "SUPPORT",
            "certainty": "HIGH",
            "decisive_claim_span": "A is higher",
            "cited_sources": ["CALCULATOR"],
            "evidence_for": ["calculation is positive"],
            "evidence_against": [],
        })
        with self.assertRaises(OutputParseError):
            parse_prediction(
                raw,
                claim_id="c1",
                system="agent",
                allowed_sources={"FULL", "CALCULATOR"},
                primary_sources={"FULL"},
                confidence_threshold=0.55,
                latency_seconds=1.0,
            )

    def test_support_requires_for_evidence(self) -> None:
        raw = json.dumps({
            "label": "SUPPORT",
            "certainty": "HIGH",
            "decisive_claim_span": "A is higher",
            "cited_sources": ["FULL"],
            "evidence_for": [],
            "evidence_against": ["A is lower"],
        })
        with self.assertRaises(OutputParseError):
            parse_prediction(
                raw,
                claim_id="c1",
                system="agent",
                allowed_sources={"FULL"},
                primary_sources={"FULL"},
                confidence_threshold=0.0,
                latency_seconds=1.0,
            )

    def test_parses_exact_bounded_probe_rows(self) -> None:
        plan = build_probe_plan("The curve has a maximum.")
        raw = json.dumps({
            "probes": [{
                "probe_id": "P1",
                "answer": "A",
                "observed_option": "maximum",
                "source": "TOP_RIGHT",
                "observation": "The curve visibly peaks.",
            }],
            "extracted_values": [],
            "calculation_expression": "",
            "certainty": "HIGH",
            "relevance": "ADDRESSED",
        })
        parsed = parse_probe_evidence(raw, plan, {"FULL", "TOP_RIGHT", "CAPTION"})
        self.assertEqual("A", parsed.probes[0]["answer"])

    def test_rejects_probe_answer_observed_option_disagreement(self) -> None:
        plan = build_probe_plan("The curve has a maximum.")
        raw = json.dumps({
            "probes": [{
                "probe_id": "P1",
                "answer": "A",
                "observed_option": "minimum",
                "source": "TOP_RIGHT",
                "observation": "The curve visibly dips.",
            }],
            "extracted_values": [],
            "calculation_expression": "",
            "certainty": "HIGH",
            "relevance": "ADDRESSED",
        })
        with self.assertRaises(OutputParseError):
            parse_probe_evidence(raw, plan, {"FULL", "TOP_RIGHT", "CAPTION"})

    def test_observation_may_use_a_synonym_when_observed_option_is_exact(self) -> None:
        plan = build_probe_plan("The patterns are similar.")
        selected = plan.probes[0].option_b
        answer = "B"
        raw = json.dumps({
            "probes": [{
                "probe_id": "P1",
                "answer": answer,
                "observed_option": selected,
                "source": "FULL",
                "observation": "The patterns have consistent organization.",
            }],
            "extracted_values": [],
            "calculation_expression": "",
            "certainty": "HIGH",
            "relevance": "ADDRESSED",
        })
        parsed = parse_probe_evidence(raw, plan, {"FULL", "CAPTION"})
        self.assertEqual(selected, parsed.probes[0]["observed_option"])

    def test_normalizes_answer_to_directly_asserted_opposite_option(self) -> None:
        plan = ProbePlan(
            masked_claim="The correlator is [P1].",
            probes=(ContrastProbe(
                probe_id="P1",
                kind="choice",
                claim_value="negative",
                option_a="negative",
                option_b="positive",
            ),),
            source="paired_text_diff",
        )
        payload = {
            "probes": [{
                "probe_id": "P1",
                "answer": "B",
                "observed_option": "positive",
                "source": "FULL",
                "observation": "The plotted correlator remains negative across the displayed range.",
            }],
            "extracted_values": [],
            "calculation_expression": "",
            "certainty": "HIGH",
            "relevance": "ADDRESSED",
        }
        parsed = parse_probe_evidence(json.dumps(payload), plan, {"FULL"})
        self.assertEqual("A", parsed.probes[0]["answer"])
        self.assertEqual("negative", parsed.probes[0]["observed_option"])
        self.assertEqual(1, len(parsed.normalizations))
        self.assertEqual(
            "observation_directly_asserts_opposite_option",
            parsed.normalizations[0]["rule"],
        )

    def test_normalization_is_symmetric_for_a_to_b(self) -> None:
        plan = ProbePlan(
            masked_claim="The correlator is [P1].",
            probes=(ContrastProbe(
                probe_id="P1",
                kind="choice",
                claim_value="negative",
                option_a="negative",
                option_b="positive",
            ),),
            source="paired_text_diff",
        )
        payload = {
            "probes": [{
                "probe_id": "P1",
                "answer": "A",
                "observed_option": "negative",
                "source": "FULL",
                "observation": "The plotted correlator is clearly positive across the displayed range.",
            }],
            "extracted_values": [],
            "calculation_expression": "",
            "certainty": "HIGH",
            "relevance": "ADDRESSED",
        }
        parsed = parse_probe_evidence(json.dumps(payload), plan, {"FULL"})
        self.assertEqual("B", parsed.probes[0]["answer"])
        self.assertEqual("positive", parsed.probes[0]["observed_option"])
        self.assertEqual(1, len(parsed.normalizations))

    def test_unselected_word_in_incidental_context_is_not_a_contradiction(self) -> None:
        plan = ProbePlan(
            masked_claim="The structures have [P1] organization.",
            probes=(ContrastProbe(
                probe_id="P1",
                kind="choice",
                claim_value="similar",
                option_a="different",
                option_b="similar",
            ),),
            source="paired_text_diff",
        )
        payload = {
            "probes": [{
                "probe_id": "P1",
                "answer": "B",
                "observed_option": "similar",
                "source": "FULL",
                "observation": "Filament alignment is consistent across different actin structures.",
            }],
            "extracted_values": [],
            "calculation_expression": "",
            "certainty": "HIGH",
            "relevance": "ADDRESSED",
        }
        parsed = parse_probe_evidence(json.dumps(payload), plan, {"FULL"})
        self.assertEqual("B", parsed.probes[0]["answer"])
        self.assertEqual((), parsed.normalizations)

    def test_rejects_duplicate_probe_rows(self) -> None:
        plan = build_probe_plan("The curve has a maximum.")
        raw = json.dumps({
            "probes": [
                {"probe_id": "P1", "answer": "A", "source": "FULL", "observation": "peak"},
                {"probe_id": "P1", "answer": "A", "source": "FULL", "observation": "peak"},
            ],
            "certainty": "HIGH",
            "relevance": "ADDRESSED",
        })
        with self.assertRaises(OutputParseError):
            parse_probe_evidence(raw, plan, {"FULL", "CAPTION"})


if __name__ == "__main__":
    unittest.main()
