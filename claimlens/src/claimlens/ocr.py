from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from .crops import VisualSource


def extract_ocr(
    sources: tuple[VisualSource, ...],
    cache_file: Path,
    *,
    characters_per_source: int = 1800,
) -> dict[str, str]:
    if cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))
    try:
        import pytesseract
    except ImportError:
        return {source.source_id: "[OCR unavailable: ImportError]" for source in sources}
    result: dict[str, str] = {}
    for source in sources:
        try:
            with Image.open(source.path) as image:
                text = pytesseract.image_to_string(image.convert("RGB"), config="--psm 6")
            compact = " ".join(text.split())
            result[source.source_id] = compact[:characters_per_source]
        except (pytesseract.TesseractNotFoundError, RuntimeError) as exc:
            result[source.source_id] = f"[OCR unavailable: {type(exc).__name__}]"
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result
