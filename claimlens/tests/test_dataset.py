import unittest
import json
import tempfile
from pathlib import Path

from PIL import Image

from claimlens.dataset import (
    find_input_conflict_base_ids,
    load_examples,
    select_paired_subset,
)
from claimlens.models import ClaimExample, GOLD_LABELS


def make_example(base: int, label: str, domain: str) -> ClaimExample:
    claim = "The result is high" if label != "CONTRADICT" else "The result is low"
    image = f"figure-{base}.png" if label != "NEUTRAL" else f"neutral-{base}.png"
    return ClaimExample(
        base_claim_id=f"base-{base}",
        claim_id=f"base-{base}-{label}",
        claim=claim,
        label=label,  # type: ignore[arg-type]
        paper_id="paper",
        image_path=Path(image),
        figure_number="1",
        panels=(),
        caption=f"caption-{base}",
        domain=domain,
    )


class DatasetTests(unittest.TestCase):
    def setUp(self) -> None:
        self.examples = [
            make_example(base, label, "biology" if base < 4 else "computer-science")
            for base in range(8)
            for label in GOLD_LABELS
        ]

    def test_balanced_complete_and_deterministic(self) -> None:
        first = select_paired_subset(self.examples, 12, seed=11)
        second = select_paired_subset(self.examples, 12, seed=11)
        self.assertEqual([item.claim_id for item in first], [item.claim_id for item in second])
        self.assertEqual({label: 4 for label in GOLD_LABELS}, {
            label: sum(item.label == label for item in first) for label in GOLD_LABELS
        })
        self.assertEqual(4, len({item.base_claim_id for item in first}))
        self.assertEqual({"biology", "computer-science"}, {item.domain for item in first})

    def test_public_dict_excludes_label(self) -> None:
        self.assertNotIn("label", self.examples[0].public_dict())

    def test_requires_triplet_multiple(self) -> None:
        with self.assertRaises(ValueError):
            select_paired_subset(self.examples, 10)

    def test_excludes_development_base_claims(self) -> None:
        selected = select_paired_subset(
            self.examples,
            12,
            seed=11,
            excluded_base_ids={"base-0", "base-4"},
        )
        self.assertFalse({"base-0", "base-4"} & {item.base_claim_id for item in selected})

    def test_excludes_impossible_cross_label_inputs(self) -> None:
        conflicted = [
            ClaimExample(
                base_claim_id="conflict",
                claim_id=f"conflict-{label}",
                claim="Identical visible claim",
                label=label,  # type: ignore[arg-type]
                paper_id="paper",
                image_path=Path("same.png" if label != "NEUTRAL" else "neutral.png"),
                figure_number="1",
                panels=(),
                caption="same caption",
                domain="biology",
            )
            for label in GOLD_LABELS
        ]
        material = [*self.examples, *conflicted]
        self.assertEqual({"conflict"}, find_input_conflict_base_ids(material))
        selected = select_paired_subset(material, 24, seed=11)
        self.assertNotIn("conflict", {item.base_claim_id for item in selected})

    def test_resolves_upstream_chemistry_prefix_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            figures = root / "paper_figures"
            figures.mkdir()
            actual = figures / "chem_10.1021_jacs.demo_images_figure_1.jpg"
            Image.new("RGB", (8, 8), "white").save(actual)
            row = {
                "base_claim_id": "base",
                "claim_id": "claim",
                "claim_text": "claim",
                "label_3class": "SUPPORT",
                "paper_id": "10.1021/jacs.demo",
                "associated_figure_filepath": "paper_figures/jacs_data_10.1021_jacs.demo_images_figure_1.jpg",
                "associated_figure_number": "Figure 1",
                "associated_figure_panels": [],
                "caption": "caption",
                "domain": "chemistry",
            }
            (root / "test_set.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
            loaded = load_examples(root)
            self.assertEqual(actual, loaded[0].image_path)


if __name__ == "__main__":
    unittest.main()
