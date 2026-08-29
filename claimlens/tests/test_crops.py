import tempfile
import unittest
from pathlib import Path

from PIL import Image

from claimlens.crops import SOURCE_LABELS, create_multiscale_sources


class CropTests(unittest.TestCase):
    def test_creates_and_reuses_five_sources(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image_path = root / "figure.png"
            Image.new("RGB", (120, 80), "white").save(image_path)
            first = create_multiscale_sources(image_path, root / "cache")
            second = create_multiscale_sources(image_path, root / "cache")
            self.assertEqual(SOURCE_LABELS, tuple(item.source_id for item in first))
            self.assertTrue(all(item.path.exists() for item in first))
            self.assertEqual(tuple(item.path for item in first), tuple(item.path for item in second))


if __name__ == "__main__":
    unittest.main()
