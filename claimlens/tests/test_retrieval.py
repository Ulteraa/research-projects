import unittest
from pathlib import Path

from claimlens.models import ClaimExample
from claimlens.retrieval import rank_crop_sources


class RetrievalTests(unittest.TestCase):
    def test_masked_claim_and_caption_terms_rank_matching_crop_first(self) -> None:
        example = ClaimExample(
            base_claim_id="base",
            claim_id="claim",
            claim="The temperature maximum occurs in panel G",
            label="SUPPORT",
            paper_id="paper",
            image_path=Path("figure.png"),
            figure_number="1",
            panels=("G",),
            caption="Temperature response",
            domain="test",
        )
        ocr = {
            "TOP_LEFT": "unrelated text",
            "TOP_RIGHT": "(G) temperature maximum response",
            "BOTTOM_LEFT": "temperature",
            "BOTTOM_RIGHT": "other panel",
        }
        self.assertEqual(
            "TOP_RIGHT",
            rank_crop_sources(example.claim, example.caption, ocr)[0],
        )


if __name__ == "__main__":
    unittest.main()
