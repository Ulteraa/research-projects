import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from claimlens.counterfactual import ContrastProbe, ProbePlan
from claimlens.models import ClaimExample
from claimlens.runner import _build_selection_probe_plans, run_agent, run_baseline


class FakeBackend:
    def __init__(self) -> None:
        self.calls = 0

    def generate(self, visual_sources, prompt, **kwargs):
        self.calls += 1
        if "blinded visual measurement worker" in prompt:
            return json.dumps({
                "probes": [{
                    "probe_id": "P1",
                    "answer": "A",
                    "observed_option": "above",
                    "source": "TOP_LEFT",
                    "observation": "A is visibly above B",
                }],
                "extracted_values": ["81.2", "72.4"],
                "calculation_expression": "81.2 - 72.4",
                "certainty": "HIGH",
                "relevance": "ADDRESSED",
            }), 0.2
        return json.dumps({
            "label": "SUPPORT",
            "certainty": "HIGH",
            "decisive_claim_span": "A is above B",
            "cited_sources": ["FULL"],
            "evidence_for": ["A is visibly above B"],
            "evidence_against": [],
            "extracted_values": ["81.2", "72.4"],
            "calculation": "",
            "reasoning": "visible comparison",
        }), 0.1


class RunnerTests(unittest.TestCase):
    def test_selection_plans_use_pair_structure_without_labels(self) -> None:
        shared = dict(
            base_claim_id="base-pair",
            paper_id="paper",
            figure_number="1",
            panels=(),
            caption="A shared caption",
            domain="test",
        )
        examples = [
            ClaimExample(
                **shared,
                claim_id="first",
                claim="The curve has a maximum.",
                label="NEUTRAL",
                image_path=Path("shared.png"),
            ),
            ClaimExample(
                **shared,
                claim_id="second",
                claim="The curve has a minimum.",
                label="SUPPORT",
                image_path=Path("shared.png"),
            ),
            ClaimExample(
                **shared,
                claim_id="third",
                claim="The curve has a maximum.",
                label="CONTRADICT",
                image_path=Path("neutral.png"),
            ),
        ]
        plans = _build_selection_probe_plans(examples)
        self.assertEqual(plans["first"].visual_dict(), plans["second"].visual_dict())
        self.assertEqual(plans["first"].to_dict(), plans["third"].to_dict())

    def test_baseline_and_agent_dry_run(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image_path = root / "figure.png"
            Image.new("RGB", (120, 80), "white").save(image_path)
            example = ClaimExample(
                base_claim_id="base-1",
                claim_id="claim-1",
                claim="A is above B",
                label="SUPPORT",
                paper_id="paper",
                image_path=image_path,
                figure_number="1",
                panels=(),
                caption="A comparison",
                domain="test",
            )
            backend = FakeBackend()
            baseline = run_baseline(example, backend, 0.55)  # type: ignore[arg-type]
            with patch("claimlens.runner.extract_ocr", return_value={"FULL": "A B"}):
                agent = run_agent(example, backend, root / "cache", 0.55)  # type: ignore[arg-type]
            self.assertEqual("SUPPORT", baseline.label)
            self.assertEqual("SUPPORT", agent.label)
            self.assertIn("81.2 - 72.4", agent.calculation)
            self.assertEqual("HIGH", agent.certainty)
            self.assertIn("TOP_LEFT", agent.trace["final_source_ids"])
            self.assertIn("probe_raw", agent.trace)
            self.assertEqual("masked_counterfactual_agent", agent.trace["protocol_stage"])
            self.assertEqual(2, backend.calls)

    def test_identical_visual_probe_is_reused_from_cache(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image_path = root / "figure.png"
            Image.new("RGB", (120, 80), "white").save(image_path)
            first = ClaimExample(
                base_claim_id="base",
                claim_id="first",
                claim="A is above B",
                label="SUPPORT",
                paper_id="paper",
                image_path=image_path,
                figure_number="1",
                panels=(),
                caption="A comparison",
                domain="test",
            )
            second = ClaimExample(
                **{**first.__dict__, "claim_id": "second", "claim": "A is below B", "label": "CONTRADICT"}
            )
            plans = _build_selection_probe_plans([
                first,
                second,
                ClaimExample(
                    **{**first.__dict__, "claim_id": "neutral", "image_path": root / "neutral.png", "label": "NEUTRAL"}
                ),
            ])
            Image.new("RGB", (120, 80), "white").save(root / "neutral.png")
            backend = FakeBackend()
            with patch("claimlens.runner.extract_ocr", return_value={"FULL": "A B"}):
                first_result = run_agent(first, backend, root / "cache", 0.0, plans["first"])
                second_result = run_agent(second, backend, root / "cache", 0.0, plans["second"])
            self.assertFalse(first_result.trace["probe_cache_hit"])
            self.assertTrue(second_result.trace["probe_cache_hit"])
            self.assertEqual(1, backend.calls)

    def test_agent_retries_one_invalid_schema_and_caches_final_response(self) -> None:
        class RetryBackend(FakeBackend):
            def generate(self, visual_sources, prompt, **kwargs):
                self.calls += 1
                if "previous response failed strict JSON validation" in prompt:
                    return json.dumps({
                        "probes": [{
                            "probe_id": "P1",
                            "answer": "A",
                            "observed_option": "above",
                            "source": "FULL",
                            "observation": "A is visibly above B",
                        }],
                        "extracted_values": [],
                        "calculation_expression": "",
                        "certainty": "HIGH",
                        "relevance": "ADDRESSED",
                    }), 0.2
                return json.dumps({
                    "probes": [{
                        "probe_id": "P1",
                        "answer": "A",
                        "observed_option": "OPTION",
                        "source": "FULL",
                        "observation": "A is visibly above B",
                    }],
                    "extracted_values": [],
                    "calculation_expression": "",
                    "certainty": "HIGH",
                    "relevance": "ADDRESSED",
                }), 0.2

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image_path = root / "figure.png"
            Image.new("RGB", (120, 80), "white").save(image_path)
            first = ClaimExample(
                base_claim_id="base",
                claim_id="first",
                claim="A is above B",
                label="SUPPORT",
                paper_id="paper",
                image_path=image_path,
                figure_number="1",
                panels=(),
                caption="A comparison",
                domain="test",
            )
            second = ClaimExample(
                **{**first.__dict__, "claim_id": "second", "claim": "A is below B", "label": "CONTRADICT"}
            )
            neutral = ClaimExample(
                **{**first.__dict__, "claim_id": "neutral", "image_path": root / "neutral.png", "label": "NEUTRAL"}
            )
            Image.new("RGB", (120, 80), "white").save(neutral.image_path)
            plans = _build_selection_probe_plans([first, second, neutral])
            backend = RetryBackend()
            with patch("claimlens.runner.extract_ocr", return_value={"FULL": "A B"}):
                first_result = run_agent(first, backend, root / "cache", 0.0, plans["first"])
                second_result = run_agent(second, backend, root / "cache", 0.0, plans["second"])
            self.assertTrue(first_result.valid_schema)
            self.assertEqual(1, first_result.trace["schema_retry_count"])
            self.assertTrue(second_result.trace["probe_cache_hit"])
            self.assertEqual(first_result.raw_output, second_result.raw_output)
            self.assertEqual(2, backend.calls)

    def test_agent_logs_observation_anchored_normalization_without_retry(self) -> None:
        class NormalizationBackend:
            def __init__(self) -> None:
                self.calls = 0

            def generate(self, visual_sources, prompt, **kwargs):
                self.calls += 1
                return json.dumps({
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
                }), 0.2

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image_path = root / "figure.png"
            Image.new("RGB", (120, 80), "white").save(image_path)
            support = ClaimExample(
                base_claim_id="base",
                claim_id="support",
                claim="The correlator is negative.",
                label="SUPPORT",
                paper_id="paper",
                image_path=image_path,
                figure_number="1",
                panels=(),
                caption="A correlation plot",
                domain="test",
            )
            contradict = ClaimExample(
                **{
                    **support.__dict__,
                    "claim_id": "contradict",
                    "claim": "The correlator is positive.",
                    "label": "CONTRADICT",
                }
            )
            shared = dict(
                masked_claim="The correlator is [P1].",
                source="paired_text_diff",
            )
            support_plan = ProbePlan(
                **shared,
                probes=(ContrastProbe("P1", "choice", "negative", "negative", "positive"),),
            )
            contradict_plan = ProbePlan(
                **shared,
                probes=(ContrastProbe("P1", "choice", "positive", "negative", "positive"),),
            )
            backend = NormalizationBackend()
            with patch("claimlens.runner.extract_ocr", return_value={"FULL": "correlator"}):
                support_result = run_agent(
                    support, backend, root / "cache", 0.0, support_plan  # type: ignore[arg-type]
                )
                contradict_result = run_agent(
                    contradict, backend, root / "cache", 0.0, contradict_plan  # type: ignore[arg-type]
                )
            self.assertEqual("SUPPORT", support_result.label)
            self.assertEqual("CONTRADICT", contradict_result.label)
            self.assertEqual(0, support_result.trace["schema_retry_count"])
            self.assertTrue(contradict_result.trace["probe_cache_hit"])
            self.assertEqual(1, backend.calls)
            for result in (support_result, contradict_result):
                events = result.trace["probe_evidence"]["normalizations"]
                self.assertEqual(1, len(events))
                self.assertEqual("B", events[0]["answer_before"])
                self.assertEqual("A", events[0]["answer_after"])

    def test_baseline_retries_one_invalid_schema(self) -> None:
        class BaselineRetryBackend:
            def __init__(self) -> None:
                self.calls = 0

            def generate(self, visual_sources, prompt, **kwargs):
                self.calls += 1
                if self.calls == 1:
                    return json.dumps({
                        "label": "CONTRADICT",
                        "certainty": "HIGH",
                        "decisive_claim_span": "A is above B",
                        "cited_sources": ["FULL"],
                        "evidence_for": ["A appears above B"],
                        "evidence_against": [],
                    }), 0.1
                return json.dumps({
                    "label": "SUPPORT",
                    "certainty": "HIGH",
                    "decisive_claim_span": "A is above B",
                    "cited_sources": ["FULL"],
                    "evidence_for": ["A appears above B"],
                    "evidence_against": [],
                }), 0.1

        with tempfile.TemporaryDirectory() as directory:
            image_path = Path(directory) / "figure.png"
            Image.new("RGB", (32, 32), "white").save(image_path)
            example = ClaimExample(
                base_claim_id="base",
                claim_id="claim",
                claim="A is above B",
                label="SUPPORT",
                paper_id="paper",
                image_path=image_path,
                figure_number="1",
                panels=(),
                caption="A comparison",
                domain="test",
            )
            backend = BaselineRetryBackend()
            result = run_baseline(example, backend, 0.0)  # type: ignore[arg-type]
            self.assertTrue(result.valid_schema)
            self.assertEqual("SUPPORT", result.label)
            self.assertEqual(1, result.trace["schema_retry_count"])
            self.assertEqual(2, len(result.trace["generation_attempts"]))
            self.assertEqual(2, backend.calls)


if __name__ == "__main__":
    unittest.main()
