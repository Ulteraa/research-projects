from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal


GoldLabel = Literal["SUPPORT", "CONTRADICT", "NEUTRAL"]
OutputLabel = Literal["SUPPORT", "CONTRADICT", "NEUTRAL", "ABSTAIN"]
Certainty = Literal["HIGH", "MEDIUM", "LOW"]
GOLD_LABELS = ("SUPPORT", "CONTRADICT", "NEUTRAL")
OUTPUT_LABELS = (*GOLD_LABELS, "ABSTAIN")
CERTAINTY_SCORES = {"HIGH": 0.85, "MEDIUM": 0.65, "LOW": 0.40}


@dataclass(frozen=True)
class ClaimExample:
    base_claim_id: str
    claim_id: str
    claim: str
    label: GoldLabel
    paper_id: str
    image_path: Path
    figure_number: str
    panels: tuple[str, ...]
    caption: str
    domain: str

    def public_dict(self) -> dict[str, Any]:
        """Fields available to inference code; deliberately excludes the label."""
        return {
            "base_claim_id": self.base_claim_id,
            "claim_id": self.claim_id,
            "claim": self.claim,
            "paper_id": self.paper_id,
            "image_path": str(self.image_path),
            "figure_number": self.figure_number,
            "panels": list(self.panels),
            "caption": self.caption,
            "domain": self.domain,
        }


@dataclass(frozen=True)
class Prediction:
    claim_id: str
    system: Literal["baseline", "agent"]
    label: OutputLabel
    confidence: float
    cited_sources: tuple[str, ...]
    reasoning: str
    certainty: Certainty = "LOW"
    decisive_claim_span: str = ""
    evidence_for: tuple[str, ...] = field(default_factory=tuple)
    evidence_against: tuple[str, ...] = field(default_factory=tuple)
    extracted_values: tuple[str, ...] = field(default_factory=tuple)
    calculation: str = ""
    valid_schema: bool = True
    latency_seconds: float = 0.0
    raw_output: str = ""
    error: str = ""
    trace: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.label not in OUTPUT_LABELS:
            raise ValueError(f"invalid prediction label: {self.label}")
        if self.certainty not in CERTAINTY_SCORES:
            raise ValueError(f"invalid certainty: {self.certainty}")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be in [0, 1]")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
