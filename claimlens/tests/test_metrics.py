import unittest

from claimlens.metrics import evaluate, markdown_report


def record(claim_id: str, gold: str, predicted: str, system: str) -> dict:
    return {
        "base_claim_id": "base-1",
        "claim_id": claim_id,
        "domain": "test",
        "claim": f"claim text {claim_id}",
        "image_path": f"figure-{claim_id}.png",
        "caption": "caption",
        "ground_truth": gold,
        "system": system,
        "prediction": {
            "label": predicted,
            "valid_schema": True,
            "cited_sources": ["FULL"],
            "latency_seconds": 1.0,
        },
    }


class MetricsTests(unittest.TestCase):
    def test_paired_metrics(self) -> None:
        baseline = [
            record("c1", "SUPPORT", "SUPPORT", "baseline"),
            record("c2", "CONTRADICT", "SUPPORT", "baseline"),
            record("c3", "NEUTRAL", "SUPPORT", "baseline"),
        ]
        agent = [
            record("c1", "SUPPORT", "SUPPORT", "agent"),
            record("c2", "CONTRADICT", "CONTRADICT", "agent"),
            record("c3", "NEUTRAL", "NEUTRAL", "agent"),
        ]
        metrics = evaluate(baseline + agent)
        self.assertAlmostEqual(1 / 3, metrics["systems"]["baseline"]["accuracy"])
        self.assertEqual(1.0, metrics["systems"]["agent"]["accuracy"])
        self.assertAlmostEqual(2 / 3, metrics["paired_comparison"]["agent_minus_baseline_accuracy"])
        self.assertIn("paired cluster-bootstrap", markdown_report(metrics))
        self.assertEqual(0, metrics["data_quality"]["conflicting_signature_count"])

    def test_counterfactual_prompt_invariance_is_audited(self) -> None:
        support = record("c1", "SUPPORT", "SUPPORT", "agent")
        contradict = record("c2", "CONTRADICT", "CONTRADICT", "agent")
        support["prediction"]["trace"] = {
            "probe_plan": {"masked_claim": "The curve has a [P1]."},
            "visual_prompt_sha256": "same-prompt",
            "host_decision": {"label": "SUPPORT"},
        }
        contradict["prediction"]["trace"] = {
            "probe_plan": {"masked_claim": "The curve has a [P1]."},
            "visual_prompt_sha256": "same-prompt",
            "host_decision": {"label": "CONTRADICT"},
        }
        usage = evaluate([support, contradict])["systems"]["agent"]["tool_usage"]
        self.assertEqual(1, usage["counterfactual_pairs_compared"])
        self.assertEqual(1, usage["counterfactual_prompt_invariant_count"])
        self.assertEqual(1.0, usage["counterfactual_prompt_invariance_rate"])

    def test_semantic_normalizations_are_counted_and_reported(self) -> None:
        agent = record("c1", "SUPPORT", "SUPPORT", "agent")
        agent["prediction"]["trace"] = {
            "probe_evidence": {
                "normalizations": [{
                    "probe_id": "P1",
                    "rule": "observation_directly_asserts_opposite_option",
                }],
            },
        }
        metrics = evaluate([agent])
        usage = metrics["systems"]["agent"]["tool_usage"]
        self.assertEqual(1, usage["semantic_normalization_count"])
        self.assertIn("Semantic normalizations", markdown_report(metrics))

    def test_exact_cross_label_inputs_are_reported(self) -> None:
        support = record("support", "SUPPORT", "SUPPORT", "agent")
        neutral = record("neutral", "NEUTRAL", "SUPPORT", "agent")
        neutral["claim"] = support["claim"]
        neutral["image_path"] = support["image_path"]
        neutral["caption"] = support["caption"]
        metrics = evaluate([support, neutral])
        self.assertEqual(1, metrics["data_quality"]["conflicting_signature_count"])
        self.assertEqual(2, metrics["data_quality"]["conflicting_example_count"])
        self.assertIn("Exact cross-label input conflicts", markdown_report(metrics))


if __name__ == "__main__":
    unittest.main()
