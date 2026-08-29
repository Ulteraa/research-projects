from __future__ import annotations

import re

from .crops import SOURCE_LABELS


_TOKEN = re.compile(r"[a-z0-9]+")
_STOPWORDS = {
    "about", "after", "also", "among", "both", "could", "figure", "from",
    "have", "into", "more", "only", "panel", "show", "shown", "than", "that",
    "their", "these", "this", "those", "toward", "using", "were", "with",
}


def _keywords(text: str) -> set[str]:
    return {
        token for token in _TOKEN.findall(text.lower())
        if len(token) >= 3 and token not in _STOPWORDS
    }


def rank_crop_sources(query: str, caption: str, ocr: dict[str, str]) -> tuple[str, ...]:
    """Rank crops using masked query text and OCR, without gold panel annotations."""
    query_terms = _keywords(query)
    caption_terms = _keywords(caption[:4000])
    source_order = {source_id: index for index, source_id in enumerate(SOURCE_LABELS)}
    scored: list[tuple[int, int, str]] = []
    for source_id in SOURCE_LABELS[1:]:
        text = ocr.get(source_id, "").lower()
        terms = _keywords(text)
        score = 3 * len(query_terms & terms) + len(caption_terms & terms)
        scored.append((-score, source_order[source_id], source_id))
    scored.sort()
    return tuple(source_id for _, _, source_id in scored)
