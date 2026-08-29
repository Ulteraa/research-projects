import tempfile
import unittest
from pathlib import Path

from PIL import Image

from claimlens.backend import Qwen3VLBackend


class _Batch(dict):
    input_ids = [[1, 2]]

    def to(self, _device):
        return self


class _Processor:
    def __init__(self) -> None:
        self.messages = None

    def apply_chat_template(self, messages, **_kwargs):
        self.messages = messages
        return _Batch()

    def batch_decode(self, *_args, **_kwargs):
        return ['{"label":"ABSTAIN"}']


class _Model:
    device = "cpu"

    def generate(self, **_kwargs):
        return [[1, 2, 3]]


class _InferenceMode:
    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False


class _Torch:
    @staticmethod
    def manual_seed(_seed):
        return None

    @staticmethod
    def inference_mode():
        return _InferenceMode()


class BackendTests(unittest.TestCase):
    def test_local_image_is_passed_as_absolute_path_not_file_uri(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            image_path = Path(directory) / "figure.png"
            Image.new("RGB", (8, 8), "white").save(image_path)
            backend = object.__new__(Qwen3VLBackend)
            backend.processor = _Processor()
            backend.model = _Model()
            backend.torch = _Torch()
            backend.generate([("FULL", image_path)], "prompt")
            content = backend.processor.messages[0]["content"]
            image_reference = next(item["image"] for item in content if item["type"] == "image")
            self.assertEqual(str(image_path.resolve()), image_reference)
            self.assertFalse(image_reference.startswith("file://"))


if __name__ == "__main__":
    unittest.main()
