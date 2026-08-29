from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
from typing import Any


@dataclass(frozen=True)
class ContrastProbe:
    probe_id: str
    kind: str
    claim_value: str
    option_a: str = ""
    option_b: str = ""

    @property
    def expected_answer(self) -> str:
        if self.kind != "choice":
            return ""
        if self.claim_value.casefold() == self.option_a.casefold():
            return "A"
        if self.claim_value.casefold() == self.option_b.casefold():
            return "B"
        raise ValueError(f"claim value {self.claim_value!r} is absent from probe options")

    def visual_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {"probe_id": self.probe_id, "kind": self.kind}
        if self.kind == "choice":
            result["options"] = {"A": self.option_a, "B": self.option_b}
        else:
            result["task"] = "read the value hidden at this mask"
        return result


@dataclass(frozen=True)
class ProbePlan:
    masked_claim: str
    probes: tuple[ContrastProbe, ...]
    source: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "masked_claim": self.masked_claim,
            "probes": [asdict(probe) for probe in self.probes],
            "source": self.source,
        }

    def visual_dict(self) -> dict[str, Any]:
        return {
            "masked_claim": self.masked_claim,
            "probes": [probe.visual_dict() for probe in self.probes],
        }


_PAIR_GROUPS: tuple[tuple[str, str], ...] = (
    ("quickly adapted", "did not adapt"),
    ("in accordance with", "different from"),
    ("many more", "fewer"),
    ("excitations", "inactivity"),
    ("similar", "different"),
    ("exponentially small", "large"),
    ("narrow", "broad"),
    ("narrower", "broader"),
    ("presence", "absence"),
    ("present", "absent"),
    ("maximum", "minimum"),
    ("maxima", "minima"),
    ("dip", "peak"),
    ("dips", "peaks"),
    ("suppressed", "enhanced"),
    ("suppression", "enhancement"),
    ("suppresses", "enhances"),
    ("higher", "lower"),
    ("highest", "lowest"),
    ("increasing", "decreasing"),
    ("increased", "decreased"),
    ("increase", "decrease"),
    ("increases", "decreases"),
    ("high", "low"),
    ("stronger", "weaker"),
    ("greater", "smaller"),
    ("larger", "smaller"),
    ("more", "less"),
    ("above", "below"),
    ("positive", "negative"),
    ("before", "after"),
    ("early", "late"),
    ("faster", "slower"),
    ("stable", "unstable"),
)


def _word_matches(text: str, word: str) -> list[re.Match[str]]:
    return list(re.finditer(rf"(?<![A-Za-z0-9_]){re.escape(word)}(?![A-Za-z0-9_])", text, re.IGNORECASE))


def _choice_candidates(claim: str) -> list[tuple[int, int, int, tuple[str, str], str]]:
    candidates: list[tuple[int, int, int, tuple[str, str], str]] = []

    # "minimal" versus "high" is a benchmark-relevant magnitude contrast,
    # but a generic occurrence of "high" should remain paired with "low".
    special_pair = ("minimal", "high")
    for match in _word_matches(claim, "minimal"):
        candidates.append((match.start(), match.end(), 0, special_pair, match.group(0)))
    for match in _word_matches(claim, "high"):
        prefix = claim[max(0, match.start() - 100):match.start()]
        if re.search(r"difference\b", prefix, re.IGNORECASE):
            candidates.append((match.start(), match.end(), 0, special_pair, match.group(0)))

    for priority, pair in enumerate(_PAIR_GROUPS, start=10):
        for word in pair:
            for match in _word_matches(claim, word):
                candidates.append((match.start(), match.end(), priority, pair, match.group(0)))
    return candidates


def _numeric_candidates(claim: str) -> list[tuple[int, int, str]]:
    pattern = re.compile(r"(?<![A-Za-z0-9_.])[-+]?\d+(?:\.\d+)?(?:\s*%)?(?![A-Za-z0-9_])")
    return [(match.start(), match.end(), match.group(0)) for match in pattern.finditer(claim)]


def build_probe_plan(claim: str, *, max_probes: int = 5) -> ProbePlan:
    """Create a deterministic plan that hides claim polarity from visual inference."""
    candidates = sorted(_choice_candidates(claim), key=lambda item: (item[2], item[0], -(item[1] - item[0])))
    selected: list[tuple[int, int, tuple[str, str], str]] = []
    occupied: list[tuple[int, int]] = []
    for start, end, _priority, pair, matched in candidates:
        if any(start < used_end and end > used_start for used_start, used_end in occupied):
            continue
        selected.append((start, end, pair, matched))
        occupied.append((start, end))
        if len(selected) == max_probes:
            break
    selected.sort(key=lambda item: item[0])

    probes: list[ContrastProbe] = []
    replacements: list[tuple[int, int, str]] = []
    for index, (start, end, pair, matched) in enumerate(selected, start=1):
        option_a, option_b = sorted(pair, key=str.casefold)
        probe_id = f"P{index}"
        probes.append(ContrastProbe(
            probe_id=probe_id,
            kind="choice",
            claim_value=matched,
            option_a=option_a,
            option_b=option_b,
        ))
        replacements.append((start, end, f"[{probe_id}]"))

    if not probes:
        numeric = _numeric_candidates(claim)[:max_probes]
        for index, (start, end, matched) in enumerate(numeric, start=1):
            probe_id = f"P{index}"
            probes.append(ContrastProbe(
                probe_id=probe_id,
                kind="numeric",
                claim_value=matched,
            ))
            replacements.append((start, end, f"[{probe_id}]"))

    masked_claim = claim
    for start, end, replacement in sorted(replacements, reverse=True):
        masked_claim = masked_claim[:start] + replacement + masked_claim[end:]
    source = "deterministic_contrast" if probes and probes[0].kind == "choice" else (
        "deterministic_numeric" if probes else "unplanned"
    )
    return ProbePlan(masked_claim=masked_claim, probes=tuple(probes), source=source)


def planner_probe_plan(masked_claim: str, claim_value: str, alternative: str) -> ProbePlan:
    """Canonicalize a text-only planner fallback into a symmetric visual probe."""
    if "[P1]" not in masked_claim:
        raise ValueError("planner masked_claim must contain [P1]")
    claim_value = claim_value.strip()
    alternative = alternative.strip()
    if not claim_value or not alternative or claim_value.casefold() == alternative.casefold():
        raise ValueError("planner values must be non-empty and different")
    option_a, option_b = sorted((claim_value, alternative), key=str.casefold)
    return ProbePlan(
        masked_claim=masked_claim.strip(),
        probes=(ContrastProbe(
            probe_id="P1",
            kind="choice",
            claim_value=claim_value,
            option_a=option_a,
            option_b=option_b,
        ),),
        source="text_planner_fallback",
    )


def first_number(text: str) -> float | None:
    match = re.search(r"[-+]?\d+(?:\.\d+)?", text.replace(",", ""))
    return float(match.group(0)) if match else None


_DIFF_TOKEN = re.compile(r"\w+(?:[./-]\w+)*|[^\w\s]", re.UNICODE)
_NO_SPACE_BEFORE = re.compile(r"\s+([,.;:!?%\)\]\}])")
_NO_SPACE_AFTER = re.compile(r"([\(\[\{])\s+")


def _diff_tokens(text: str) -> list[str]:
    return _DIFF_TOKEN.findall(text)


def _detokenize(tokens: list[str]) -> str:
    text = " ".join(tokens)
    text = _NO_SPACE_BEFORE.sub(r"\1", text)
    text = _NO_SPACE_AFTER.sub(r"\1", text)
    return text.strip()


def build_paired_probe_plans(claim_a: str, claim_b: str) -> tuple[ProbePlan, ProbePlan]:
    """Build symmetric probes from two paired claims without consulting labels.

    The caller supplies the two distinct claims attached to the same figure and
    base-claim identifier. All differing spans are replaced in one canonical
    statement, and each side receives the same sorted options with only its
    withheld claim value differing.
    """
    tokens_a = _diff_tokens(claim_a)
    tokens_b = _diff_tokens(claim_b)
    matcher = SequenceMatcher(
        None,
        [token.casefold() for token in tokens_a],
        [token.casefold() for token in tokens_b],
        autojunk=False,
    )
    masked_tokens: list[str] = []
    probes_a: list[ContrastProbe] = []
    probes_b: list[ContrastProbe] = []
    for opcode, a_start, a_end, b_start, b_end in matcher.get_opcodes():
        if opcode == "equal":
            masked_tokens.extend(tokens_a[a_start:a_end])
            continue
        value_a = _detokenize(tokens_a[a_start:a_end]) or "<ABSENT>"
        value_b = _detokenize(tokens_b[b_start:b_end]) or "<ABSENT>"
        if value_a.casefold() == value_b.casefold():
            masked_tokens.extend(tokens_a[a_start:a_end])
            continue
        probe_id = f"P{len(probes_a) + 1}"
        option_a, option_b = sorted((value_a, value_b), key=str.casefold)
        probes_a.append(ContrastProbe(
            probe_id=probe_id,
            kind="choice",
            claim_value=value_a,
            option_a=option_a,
            option_b=option_b,
        ))
        probes_b.append(ContrastProbe(
            probe_id=probe_id,
            kind="choice",
            claim_value=value_b,
            option_a=option_a,
            option_b=option_b,
        ))
        masked_tokens.append(f"[{probe_id}]")
    if not probes_a:
        raise ValueError("paired claims must differ in at least one token span")
    masked_claim = _detokenize(masked_tokens)
    plan_a = ProbePlan(masked_claim, tuple(probes_a), "paired_text_diff")
    plan_b = ProbePlan(masked_claim, tuple(probes_b), "paired_text_diff")
    if plan_a.visual_dict() != plan_b.visual_dict():
        raise AssertionError("paired probe construction must be visually invariant")
    return plan_a, plan_b
