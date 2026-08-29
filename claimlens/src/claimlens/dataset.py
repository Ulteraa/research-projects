from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Iterable

from .models import ClaimExample, GOLD_LABELS


DATASET_ID = "StonyBrookNLP/MuSciClaims"


def _resolve_figure_path(root: Path, relative_path: str, line_number: int) -> tuple[Path, bool]:
    """Resolve the dataset's documented chemistry-prefix mismatch without guessing."""
    declared = root / relative_path
    if declared.exists():
        return declared, False
    name = Path(relative_path).name
    if name.startswith("jacs_data_"):
        corrected = declared.with_name(name.replace("jacs_data_", "chem_", 1))
        if corrected.exists():
            return corrected, True
    raise FileNotFoundError(f"line {line_number}: missing figure {declared}")


def download_dataset(output: Path) -> Path:
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise RuntimeError("install ClaimLens dependencies before downloading MuSciClaims") from exc
    output.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=DATASET_ID,
        repo_type="dataset",
        local_dir=output,
    )
    manifest = output / "test_set.jsonl"
    if not manifest.exists():
        raise FileNotFoundError(f"dataset download is missing {manifest}")
    return output


def _normalize_label(value: str) -> str:
    label = value.strip().upper()
    aliases = {
        "SUPPORT": "SUPPORT",
        "SUPPORTED": "SUPPORT",
        "ENTAILMENT": "SUPPORT",
        "CONTRADICT": "CONTRADICT",
        "CONTRADICTION": "CONTRADICT",
        "NEUTRAL": "NEUTRAL",
    }
    if label not in aliases:
        raise ValueError(f"unexpected MuSciClaims label: {value}")
    return aliases[label]


def load_examples(root: Path) -> list[ClaimExample]:
    manifest = root / "test_set.jsonl"
    if not manifest.exists():
        raise FileNotFoundError(f"missing {manifest}; run claimlens-download first")
    examples: list[ClaimExample] = []
    resolved_aliases: set[tuple[str, str]] = set()
    for line_number, line in enumerate(manifest.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        record = json.loads(line)
        relative_path = str(record["associated_figure_filepath"])
        image_path, used_alias = _resolve_figure_path(root, relative_path, line_number)
        if used_alias:
            resolved_aliases.add((relative_path, str(image_path.relative_to(root))))
        raw_panels = record.get("associated_figure_panels") or []
        if isinstance(raw_panels, str):
            raw_panels = [raw_panels]
        examples.append(ClaimExample(
            base_claim_id=str(record["base_claim_id"]),
            claim_id=str(record["claim_id"]),
            claim=str(record["claim_text"]).strip(),
            label=_normalize_label(record["label_3class"]),  # type: ignore[arg-type]
            paper_id=str(record["paper_id"]),
            image_path=image_path,
            figure_number=str(record.get("associated_figure_number", "")),
            panels=tuple(str(item) for item in raw_panels),
            caption=str(record.get("caption", "")).strip(),
            domain=str(record.get("domain", "unknown")).strip().lower(),
        ))
    if resolved_aliases:
        print(
            f"resolved {len(resolved_aliases)} MuSciClaims chemistry paths "
            "with the documented jacs_data_ -> chem_ filename mapping"
        )
    return examples


def inference_signature(example: ClaimExample) -> tuple[str, str, str]:
    """Fields visible to the claim-verification systems, excluding identifiers and labels."""
    return (
        example.claim.strip(),
        str(example.image_path.resolve()),
        example.caption.strip(),
    )


def find_input_conflict_base_ids(examples: Iterable[ClaimExample]) -> set[str]:
    """Find base claims participating in an identical-input, cross-label conflict.

    MuSciClaims contains records for which the claim, full figure, and caption are
    identical even though the target labels differ. No system restricted to the
    benchmark's declared ClaimVerification inputs can classify both correctly.
    Every base claim touching such a signature is excluded as one cluster.
    """
    material = list(examples)
    by_signature: dict[tuple[str, str, str], list[ClaimExample]] = defaultdict(list)
    for example in material:
        by_signature[inference_signature(example)].append(example)
    conflicts: set[str] = set()
    for group in by_signature.values():
        if len({item.label for item in group}) > 1:
            conflicts.update(item.base_claim_id for item in group)
    return conflicts


def select_paired_subset(
    examples: Iterable[ClaimExample],
    example_count: int,
    seed: int = 20260829,
    excluded_base_ids: Iterable[str] = (),
) -> list[ClaimExample]:
    """Select clean complete triplets, stratified by domain."""
    if example_count <= 0 or example_count % 3:
        raise ValueError("example_count must be a positive multiple of three")
    material = list(examples)
    excluded = set(excluded_base_ids) | find_input_conflict_base_ids(material)
    by_base: dict[str, list[ClaimExample]] = defaultdict(list)
    for example in material:
        if example.base_claim_id not in excluded:
            by_base[example.base_claim_id].append(example)
    complete: dict[str, list[ClaimExample]] = {}
    for base_id, group in by_base.items():
        labels = {item.label for item in group}
        if set(GOLD_LABELS).issubset(labels):
            complete[base_id] = [
                next(item for item in group if item.label == label)
                for label in GOLD_LABELS
            ]
    by_domain: dict[str, list[str]] = defaultdict(list)
    for base_id, group in complete.items():
        by_domain[group[0].domain].append(base_id)
    base_count = example_count // 3
    domains = sorted(by_domain)
    if not domains:
        raise ValueError("no complete claim triplets found")
    rng = random.Random(seed)
    for domain in domains:
        rng.shuffle(by_domain[domain])
    if sum(len(group) for group in by_domain.values()) < base_count:
        raise ValueError(f"only {len(complete)} complete claims are available")
    selected_ids: list[str] = []
    offsets = {domain: 0 for domain in domains}
    while len(selected_ids) < base_count:
        made_progress = False
        for domain in domains:
            offset = offsets[domain]
            if offset < len(by_domain[domain]):
                selected_ids.append(by_domain[domain][offset])
                offsets[domain] += 1
                made_progress = True
                if len(selected_ids) == base_count:
                    break
        if not made_progress:
            raise AssertionError("balanced selection exhausted all complete claims")
    rng.shuffle(selected_ids)
    selected = [item for base_id in selected_ids for item in complete[base_id]]
    if len(selected) != example_count:
        raise AssertionError("paired subset selection produced the wrong size")
    return selected


def load_excluded_base_ids(path: Path) -> set[str]:
    """Read base-claim IDs from a prior selection JSONL."""
    if not path.is_file():
        raise FileNotFoundError(f"missing exclusion selection: {path}")
    base_ids: set[str] = set()
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        record = json.loads(line)
        value = str(record.get("base_claim_id", "")).strip()
        if not value:
            raise ValueError(f"line {line_number}: missing base_claim_id in {path}")
        base_ids.add(value)
    if not base_ids:
        raise ValueError(f"no base_claim_id values found in {path}")
    return base_ids


def write_selection(examples: Iterable[ClaimExample], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for example in examples:
            handle.write(json.dumps({**example.public_dict(), "label": example.label}) + "\n")


def download_main() -> None:
    parser = argparse.ArgumentParser(description="Download the public MuSciClaims benchmark")
    parser.add_argument("--output", type=Path, default=Path("data/MuSciClaims"))
    args = parser.parse_args()
    root = download_dataset(args.output.resolve())
    print(f"MuSciClaims is ready at {root}")


if __name__ == "__main__":
    download_main()
