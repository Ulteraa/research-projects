import unittest
from pathlib import Path

from claimlens.counterfactual import build_paired_probe_plans, build_probe_plan
from claimlens.models import ClaimExample
from claimlens.parsing import ProbeEvidence
from claimlens.prompts import probe_prompt
from claimlens.runner import _probe_prediction


def example(claim: str, label: str = "SUPPORT") -> ClaimExample:
    return ClaimExample(
        base_claim_id="base",
        claim_id=f"claim-{label}",
        claim=claim,
        label=label,  # type: ignore[arg-type]
        paper_id="paper",
        image_path=Path("figure.png"),
        figure_number="1",
        panels=("GOLD_PANEL_MUST_NOT_ENTER_PROMPT",),
        caption="The current is plotted against K/J.",
        domain="test",
    )


class CounterfactualTests(unittest.TestCase):
    def test_paired_text_diff_masks_every_changed_span(self) -> None:
        support, contradict = build_paired_probe_plans(
            "The gap is exponentially small and correlations are negative.",
            "The gap is large and correlations are positive.",
        )
        self.assertEqual(support.visual_dict(), contradict.visual_dict())
        self.assertEqual(2, len(support.probes))
        self.assertNotIn("small", support.masked_claim)
        self.assertNotIn("large", support.masked_claim)
        self.assertNotEqual(
            [probe.expected_answer for probe in support.probes],
            [probe.expected_answer for probe in contradict.probes],
        )

    def test_paired_text_diff_handles_insertions(self) -> None:
        support, contradict = build_paired_probe_plans(
            "The pattern shows three peaks.",
            "The pattern only shows two peaks.",
        )
        self.assertEqual(support.visual_dict(), contradict.visual_dict())
        self.assertTrue(any(
            "<ABSENT>" in {probe.option_a, probe.option_b}
            for probe in support.probes
        ))

    def test_paired_claims_create_identical_visual_plan(self) -> None:
        support = build_probe_plan("The curve has a maximum near 1.5.")
        contradict = build_probe_plan("The curve has a minimum near 1.5.")
        self.assertEqual(support.masked_claim, contradict.masked_claim)
        self.assertEqual(support.visual_dict(), contradict.visual_dict())
        self.assertNotEqual(support.probes[0].expected_answer, contradict.probes[0].expected_answer)

    def test_visual_prompt_hides_original_choice_and_gold_panels(self) -> None:
        item = example("The curve has a maximum near 1.5.")
        plan = build_probe_plan(item.claim)
        prompt = probe_prompt(
            plan,
            item.caption,
            {"FULL": "curve 1.5"},
            ("FULL", "CAPTION"),
        )
        self.assertIn("[P1]", prompt)
        self.assertIn("observed_option", prompt)
        self.assertNotIn("Observed maximum", prompt)
        self.assertNotIn("Observed OPTION", prompt)
        self.assertNotIn("GOLD_PANEL_MUST_NOT_ENTER_PROMPT", prompt)
        self.assertNotIn('"label"', prompt)

    def test_same_observation_maps_to_opposite_pair_labels(self) -> None:
        support_example = example("The curve has a maximum near 1.5.", "SUPPORT")
        contradict_example = example("The curve has a minimum near 1.5.", "CONTRADICT")
        evidence = ProbeEvidence(
            probes=({
                "probe_id": "P1",
                "answer": "A",
                "source": "FULL",
                "observation": "The curve peaks near 1.5.",
            },),
            extracted_values=("1.5",),
            calculation_expression="",
            certainty="HIGH",
            relevance="ADDRESSED",
        )
        support_prediction = _probe_prediction(
            support_example,
            build_probe_plan(support_example.claim),
            evidence,
            confidence_threshold=0.0,
            latency=1.0,
            raw="{}",
            calculation="",
        )
        contradict_prediction = _probe_prediction(
            contradict_example,
            build_probe_plan(contradict_example.claim),
            evidence,
            confidence_threshold=0.0,
            latency=1.0,
            raw="{}",
            calculation="",
        )
        self.assertEqual("SUPPORT", support_prediction.label)
        self.assertEqual("CONTRADICT", contradict_prediction.label)


if __name__ == "__main__":
    unittest.main()
