from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

try:
    from tqdm import tqdm
except ImportError:  # Keeps local unit tests independent of the RunPod install.
    def tqdm(iterable, **_kwargs):  # type: ignore[no-untyped-def]
        return iterable

from .backend import Qwen3VLBackend
from .calculator import CalculationError, safe_calculate
from .counterfactual import (
    ProbePlan,
    build_paired_probe_plans,
    build_probe_plan,
    first_number,
    planner_probe_plan,
)
from .crops import create_multiscale_sources
from .dataset import (
    find_input_conflict_base_ids,
    load_examples,
    load_excluded_base_ids,
    select_paired_subset,
    write_selection,
)
from .models import CERTAINTY_SCORES, ClaimExample, Prediction
from .ocr import extract_ocr
from .parsing import OutputParseError, ProbeEvidence, extract_json_object, parse_prediction, parse_probe_evidence
from .prompts import baseline_prompt, contrast_planner_prompt, probe_prompt, schema_repair_prompt
from .retrieval import rank_crop_sources


BASELINE_ALLOWED_SOURCES = {"FULL", "CAPTION"}


def _load_completed(path: Path) -> set[tuple[str, str]]:
    if not path.exists():
        return set()
    completed = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            record = json.loads(line)
            completed.add((record["claim_id"], record["system"]))
    return completed


def _abstention(
    example: ClaimExample,
    system: str,
    *,
    error: Exception,
    raw: str = "",
    latency: float = 0.0,
    trace: dict | None = None,
) -> Prediction:
    return Prediction(
        claim_id=example.claim_id,
        system=system,  # type: ignore[arg-type]
        label="ABSTAIN",
        confidence=0.0,
        cited_sources=(),
        reasoning="the inference output failed validation",
        valid_schema=False,
        latency_seconds=latency,
        raw_output=raw,
        error=f"{type(error).__name__}: {error}",
        trace=trace or {},
    )


def run_baseline(
    example: ClaimExample,
    backend: Qwen3VLBackend,
    confidence_threshold: float,
) -> Prediction:
    raw = ""
    latency = 0.0
    trace: dict = {
        "protocol_stage": "direct_baseline",
        "final_source_ids": ["FULL"],
        "generation_attempts": [],
        "schema_retry_count": 0,
    }
    try:
        prompt = baseline_prompt(example)
        raw, attempt_latency = backend.generate(
            [("FULL", example.image_path)],
            prompt,
            max_new_tokens=560,
        )
        latency += attempt_latency
        trace["generation_attempts"].append(raw)
        try:
            prediction = parse_prediction(
                raw,
                claim_id=example.claim_id,
                system="baseline",
                allowed_sources=BASELINE_ALLOWED_SOURCES,
                primary_sources=BASELINE_ALLOWED_SOURCES,
                confidence_threshold=confidence_threshold,
                latency_seconds=latency,
            )
        except OutputParseError as first_error:
            trace["initial_validation_error"] = str(first_error)
            repair = schema_repair_prompt(prompt, raw, str(first_error))
            trace["repair_prompt_sha256"] = hashlib.sha256(repair.encode("utf-8")).hexdigest()
            raw, attempt_latency = backend.generate(
                [("FULL", example.image_path)],
                repair,
                max_new_tokens=560,
            )
            latency += attempt_latency
            trace["generation_attempts"].append(raw)
            trace["schema_retry_count"] = 1
            prediction = parse_prediction(
                raw,
                claim_id=example.claim_id,
                system="baseline",
                allowed_sources=BASELINE_ALLOWED_SOURCES,
                primary_sources=BASELINE_ALLOWED_SOURCES,
                confidence_threshold=confidence_threshold,
                latency_seconds=latency,
            )
        return replace(prediction, trace=trace)
    except (OutputParseError, RuntimeError, ValueError) as exc:
        return _abstention(
            example,
            "baseline",
            error=exc,
            raw=raw,
            latency=latency,
            trace=trace,
        )


def _probe_prediction(
    example: ClaimExample,
    plan: ProbePlan,
    evidence: ProbeEvidence,
    *,
    confidence_threshold: float,
    latency: float,
    raw: str,
    calculation: str,
) -> Prediction:
    for_evidence: list[str] = []
    against_evidence: list[str] = []
    unresolved = False
    unreadable = evidence.relevance == "UNREADABLE"
    details: list[str] = []

    for probe, row in zip(plan.probes, evidence.probes):
        answer = row["answer"]
        source = row["source"]
        observation = row["observation"]
        if answer == "NOT_ADDRESSED":
            unresolved = True
            details.append(f"{probe.probe_id} was not addressed by {source}")
            continue
        if answer == "UNREADABLE":
            unreadable = True
            details.append(f"{probe.probe_id} was unreadable in {source}")
            continue

        if probe.kind == "choice":
            observed = probe.option_a if answer == "A" else probe.option_b
            agrees = answer == probe.expected_answer
        else:
            observed = answer
            expected_number = first_number(probe.claim_value)
            observed_number = first_number(answer)
            if expected_number is None or observed_number is None:
                unreadable = True
                details.append(f"{probe.probe_id} did not yield a comparable number")
                continue
            tolerance = max(0.01, 0.02 * max(abs(expected_number), 1.0))
            agrees = abs(expected_number - observed_number) <= tolerance

        statement = (
            f"{probe.probe_id} [{source}]: observed {observed!r}; "
            f"claim asserts {probe.claim_value!r}. {observation}"
        ).strip()
        if agrees:
            for_evidence.append(statement)
            details.append(f"{probe.probe_id} matches the claim")
        else:
            against_evidence.append(statement)
            details.append(f"{probe.probe_id} reverses the claim")

    if evidence.relevance == "NOT_ADDRESSED":
        label = "NEUTRAL"
    elif unreadable:
        label = "ABSTAIN"
    elif against_evidence:
        label = "CONTRADICT"
    elif unresolved:
        label = "NEUTRAL"
    elif for_evidence and len(for_evidence) == len(plan.probes):
        label = "SUPPORT"
    else:
        label = "ABSTAIN"

    confidence = CERTAINTY_SCORES[evidence.certainty]
    if confidence < confidence_threshold:
        label = "ABSTAIN"
    cited_sources = tuple(dict.fromkeys(row["source"] for row in evidence.probes))
    reasoning = "; ".join(details) + f". Deterministic policy => {label}."
    return Prediction(
        claim_id=example.claim_id,
        system="agent",
        label=label,  # type: ignore[arg-type]
        confidence=confidence,
        cited_sources=cited_sources,
        reasoning=reasoning,
        certainty=evidence.certainty,  # type: ignore[arg-type]
        decisive_claim_span="; ".join(probe.claim_value for probe in plan.probes),
        evidence_for=tuple(for_evidence),
        evidence_against=tuple(against_evidence),
        extracted_values=evidence.extracted_values,
        calculation=calculation,
        valid_schema=True,
        latency_seconds=latency,
        raw_output=raw,
    )


def run_agent(
    example: ClaimExample,
    backend: Qwen3VLBackend,
    cache_root: Path,
    confidence_threshold: float,
    precomputed_plan: ProbePlan | None = None,
) -> Prediction:
    raw_plan = ""
    raw_probe = ""
    latency = 0.0
    trace: dict = {"protocol_stage": "masked_counterfactual_agent"}
    try:
        sources = create_multiscale_sources(example.image_path, cache_root / "figures")
        source_ids = tuple(source.source_id for source in sources)
        ocr = extract_ocr(sources, sources[0].path.parent / "ocr.json")
        trace.update({
            "visual_source_ids": list(source_ids),
            "ocr_by_source": ocr,
        })

        plan = precomputed_plan or build_probe_plan(example.claim)
        if not plan.probes:
            raw_plan, planner_latency = backend.generate(
                [],
                contrast_planner_prompt(example.claim),
                max_new_tokens=260,
            )
            latency += planner_latency
            plan_data = extract_json_object(raw_plan)
            plan = planner_probe_plan(
                str(plan_data.get("masked_claim", "")),
                str(plan_data.get("claim_value", "")),
                str(plan_data.get("alternative", "")),
            )
        trace.update({
            "planner_raw": raw_plan,
            "probe_plan": plan.to_dict(),
        })

        # Retrieval uses the masked claim only. MuSciClaims gold panel annotations
        # remain in output records for evaluation but never enter inference.
        ranked_crops = rank_crop_sources(plan.masked_claim, example.caption, ocr)
        selected_crop_ids = list(ranked_crops[:2])
        source_by_id = {source.source_id: source for source in sources}
        final_sources = [sources[0], *(source_by_id[source_id] for source_id in selected_crop_ids)]
        final_source_ids = tuple(source.source_id for source in final_sources)
        allowed_sources = (*final_source_ids, "CAPTION")
        prompt_ocr = {source_id: ocr.get(source_id, "") for source_id in final_source_ids}
        visual_prompt = probe_prompt(plan, example.caption, prompt_ocr, allowed_sources)
        prompt_sha256 = hashlib.sha256(visual_prompt.encode("utf-8")).hexdigest()
        source_material = "\n".join(
            f"{source.path.resolve()}:{source.path.stat().st_size}:{source.path.stat().st_mtime_ns}"
            for source in final_sources
        )
        probe_cache_key = hashlib.sha256(
            f"{prompt_sha256}\n{source_material}".encode("utf-8")
        ).hexdigest()
        response_cache_dir = cache_root / "probe_responses"
        response_cache_dir.mkdir(parents=True, exist_ok=True)
        response_cache_path = response_cache_dir / f"{probe_cache_key}.txt"
        trace.update({
            "ocr_ranked_crops": list(ranked_crops),
            "final_source_ids": list(final_source_ids),
            "visual_prompt_sha256": prompt_sha256,
            "probe_cache_key": probe_cache_key,
        })

        probe_attempts: list[str] = []
        if response_cache_path.is_file():
            raw_probe = response_cache_path.read_text(encoding="utf-8")
            probe_attempts.append(raw_probe)
            trace["probe_cache_hit"] = True
            trace["schema_retry_count"] = 0
            trace["probe_attempts"] = list(probe_attempts)
            evidence = parse_probe_evidence(raw_probe, plan, set(allowed_sources))
        else:
            raw_probe, attempt_latency = backend.generate(
                [(source.source_id, source.path) for source in final_sources],
                visual_prompt,
                max_new_tokens=460,
            )
            latency += attempt_latency
            probe_attempts.append(raw_probe)
            trace["probe_cache_hit"] = False
            trace["schema_retry_count"] = 0
            trace["probe_attempts"] = list(probe_attempts)
            try:
                evidence = parse_probe_evidence(raw_probe, plan, set(allowed_sources))
            except OutputParseError as first_error:
                trace["initial_validation_error"] = str(first_error)
                repair = schema_repair_prompt(visual_prompt, raw_probe, str(first_error))
                trace["repair_prompt_sha256"] = hashlib.sha256(repair.encode("utf-8")).hexdigest()
                raw_probe, retry_latency = backend.generate(
                    [(source.source_id, source.path) for source in final_sources],
                    repair,
                    max_new_tokens=460,
                )
                latency += retry_latency
                probe_attempts.append(raw_probe)
                trace["schema_retry_count"] = 1
                trace["probe_attempts"] = list(probe_attempts)
                try:
                    evidence = parse_probe_evidence(raw_probe, plan, set(allowed_sources))
                finally:
                    # Persist the final transaction result even when the retry remains invalid,
                    # so the paired claim receives the exact same measurement outcome.
                    response_cache_path.write_text(raw_probe, encoding="utf-8")
            else:
                response_cache_path.write_text(raw_probe, encoding="utf-8")
        trace.update({
            "probe_raw": raw_probe,
            "probe_evidence": evidence.to_dict(),
        })

        calculation_result = ""
        calculation_status = "not_requested"
        if evidence.calculation_expression:
            try:
                value = safe_calculate(evidence.calculation_expression)
                calculation_result = f"{evidence.calculation_expression} = {value:.8g}"
                calculation_status = "succeeded"
            except CalculationError as exc:
                calculation_result = f"REJECTED EXPRESSION: {exc}"
                calculation_status = "rejected"
        trace["calculator"] = {
            "status": calculation_status,
            "expression": evidence.calculation_expression,
            "result": calculation_result,
        }
        prediction = _probe_prediction(
            example,
            plan,
            evidence,
            confidence_threshold=confidence_threshold,
            latency=latency,
            raw=raw_probe,
            calculation=calculation_result,
        )
        trace["host_decision"] = {
            "label": prediction.label,
            "reasoning": prediction.reasoning,
        }
        return replace(prediction, trace=trace)
    except (OutputParseError, RuntimeError, ValueError, OSError) as exc:
        combined_raw = json.dumps({"planner": raw_plan, "probe": raw_probe})
        if raw_probe and "probe_raw" not in trace:
            trace["probe_raw"] = raw_probe
        return _abstention(
            example,
            "agent",
            error=exc,
            raw=combined_raw,
            latency=latency,
            trace=trace,
        )


def _environment() -> dict:
    details = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
    }
    try:
        import torch
        import transformers

        details.update({
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "cuda_available": torch.cuda.is_available(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        })
    except ImportError:
        pass
    return details


def _selection_fingerprint(examples: list[ClaimExample]) -> str:
    material = "\n".join(
        f"{item.base_claim_id}\t{item.claim_id}\t{item.label}"
        for item in examples
    ).encode("utf-8")
    return hashlib.sha256(material).hexdigest()


def _build_selection_probe_plans(examples: list[ClaimExample]) -> dict[str, ProbePlan]:
    """Create pair-aware plans using only base/figure grouping and claim text.

    Gold labels and diagnostic panel annotations are deliberately not consulted.
    In every clean MuSciClaims triplet, the two distinct claims attached to the
    same full figure form the epistemic pair; the neutral record reuses the plan
    for its identical claim text on a different figure.
    """
    by_base: dict[str, list[ClaimExample]] = {}
    for example in examples:
        by_base.setdefault(example.base_claim_id, []).append(example)
    plans: dict[str, ProbePlan] = {}
    for base_id, group in by_base.items():
        by_figure: dict[tuple[str, str], list[ClaimExample]] = {}
        for example in group:
            figure_key = (str(example.image_path.resolve()), example.caption.strip())
            by_figure.setdefault(figure_key, []).append(example)
        candidates = [
            figure_group for figure_group in by_figure.values()
            if len({item.claim for item in figure_group}) == 2
        ]
        if len(candidates) != 1:
            raise ValueError(
                f"base claim {base_id} does not contain exactly one label-free paired-claim figure"
            )
        unique_by_claim = {item.claim: item for item in candidates[0]}
        paired = sorted(unique_by_claim.values(), key=lambda item: item.claim)
        if len(paired) != 2:
            raise AssertionError("paired-claim selection must contain two distinct claims")
        first_plan, second_plan = build_paired_probe_plans(paired[0].claim, paired[1].claim)
        plan_by_claim = {
            paired[0].claim: first_plan,
            paired[1].claim: second_plan,
        }
        for example in group:
            if example.claim not in plan_by_claim:
                raise ValueError(
                    f"base claim {base_id} contains an unpaired third claim text"
                )
            plans[example.claim_id] = plan_by_claim[example.claim]
    return plans


def _probe_plan_fingerprint(plans: dict[str, ProbePlan]) -> str:
    material = "\n".join(
        f"{claim_id}\t{json.dumps(plan.to_dict(), sort_keys=True)}"
        for claim_id, plan in sorted(plans.items())
    ).encode("utf-8")
    return hashlib.sha256(material).hexdigest()


def _base_id_fingerprint(base_ids: set[str]) -> str:
    material = "\n".join(sorted(base_ids)).encode("utf-8")
    return hashlib.sha256(material).hexdigest()


def _prepare_run_config(path: Path, protocol: dict) -> None:
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing.get("protocol") != protocol:
            raise ValueError(
                f"{path} belongs to a different protocol; choose a new output directory"
            )
        return
    path.write_text(
        json.dumps({"protocol": protocol, "environment": _environment()}, indent=2) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the reproducible ClaimLens MuSciClaims protocol")
    parser.add_argument("--data-root", type=Path, default=Path("data/MuSciClaims"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/development_v4_3"))
    parser.add_argument("--examples", type=int, default=300, help="positive multiple of 3")
    parser.add_argument("--seed", type=int, default=20260829)
    parser.add_argument("--systems", default="baseline,agent")
    parser.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    parser.add_argument(
        "--confidence-threshold",
        type=float,
        default=0.0,
        help="optional threshold on the ordinal certainty proxy; 0 disables thresholding",
    )
    parser.add_argument("--max-image-tokens", type=int, default=640)
    parser.add_argument("--phase", choices=("development", "heldout"), default="development")
    parser.add_argument(
        "--exclude-selection",
        type=Path,
        help="prior selection.jsonl whose base claims must be excluded",
    )
    args = parser.parse_args()

    systems = [item.strip() for item in args.systems.split(",") if item.strip()]
    invalid_systems = set(systems) - {"baseline", "agent"}
    if invalid_systems:
        parser.error("invalid systems: " + ", ".join(sorted(invalid_systems)))
    if not systems:
        parser.error("at least one system is required")
    if not 0.0 <= args.confidence_threshold <= 1.0:
        parser.error("confidence threshold must be in [0, 1]")
    if args.phase == "heldout" and args.exclude_selection is None:
        parser.error("--phase heldout requires --exclude-selection")

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    data_root = args.data_root.resolve()
    excluded_base_ids: set[str] = set()
    exclusion_path = None
    if args.exclude_selection is not None:
        exclusion_path = args.exclude_selection.resolve()
        try:
            excluded_base_ids = load_excluded_base_ids(exclusion_path)
        except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
            parser.error(str(exc))
    all_examples = load_examples(data_root)
    input_conflict_base_ids = find_input_conflict_base_ids(all_examples)
    selected = select_paired_subset(
        all_examples,
        args.examples,
        args.seed,
        excluded_base_ids,
    )
    try:
        probe_plans = _build_selection_probe_plans(selected)
    except ValueError as exc:
        parser.error(str(exc))
    if {item.base_claim_id for item in selected} & excluded_base_ids:
        raise AssertionError("held-out selection overlaps excluded development claims")
    if {item.base_claim_id for item in selected} & input_conflict_base_ids:
        raise AssertionError("selection contains an exact cross-label input conflict")
    protocol = {
        "name": "ClaimLens MuSciClaims pair-blinded counterfactual protocol v4.3",
        "phase": args.phase,
        "dataset": "StonyBrookNLP/MuSciClaims",
        "data_root": str(data_root),
        "model": args.model,
        "examples": args.examples,
        "seed": args.seed,
        "systems": systems,
        "confidence_threshold": args.confidence_threshold,
        "certainty_mapping": {"HIGH": 0.85, "MEDIUM": 0.65, "LOW": 0.40},
        "confidence_note": "ordinal certainty proxy; not a calibrated probability",
        "agent_decision_policy": "masked visual probes plus deterministic host mapping",
        "schema_retry_policy": "at most one label-free JSON repair retry per inference transaction",
        "semantic_normalization_policy": (
            "when an observation directly asserts only the opposite choice, align the answer and "
            "observed_option to that explicit predicate and log the normalization"
        ),
        "agent_probe_planning": "label-free paired text differencing within base claim and full figure",
        "uses_pair_metadata": True,
        "uses_gold_labels_for_probe_planning": False,
        "probe_plan_sha256": _probe_plan_fingerprint(probe_plans),
        "uses_gold_panel_annotations": False,
        "input_conflict_policy": "exclude every base claim touching an identical-input cross-label signature",
        "excluded_input_conflict_base_claims": len(input_conflict_base_ids),
        "excluded_input_conflict_base_ids_sha256": _base_id_fingerprint(input_conflict_base_ids),
        "max_image_tokens": args.max_image_tokens,
        "selection_sha256": _selection_fingerprint(selected),
        "excluded_development_base_claims": len(excluded_base_ids),
        "excluded_base_ids_sha256": _base_id_fingerprint(excluded_base_ids),
        "exclude_selection_path": str(exclusion_path) if exclusion_path else "",
        "prompt_development": (
            "prompts revised after a separate 21-example development audit; "
            "no weights were trained"
        ),
    }
    try:
        _prepare_run_config(output_dir / "run_config.json", protocol)
    except ValueError as exc:
        parser.error(str(exc))
    write_selection(selected, output_dir / "selection.jsonl")
    predictions_path = output_dir / "predictions.jsonl"
    completed = _load_completed(predictions_path)
    jobs = [
        (example, system)
        for example in selected
        for system in systems
        if (example.claim_id, system) not in completed
    ]
    if not jobs:
        print(f"all {len(selected) * len(systems)} predictions already exist in {predictions_path}")
        return

    print(f"loading {args.model}; {len(jobs)} predictions remain")
    backend = Qwen3VLBackend(args.model, max_image_tokens=args.max_image_tokens)
    cache_root = output_dir / "cache"
    with predictions_path.open("a", encoding="utf-8") as destination:
        for example, system in tqdm(jobs, desc="ClaimLens", unit="prediction"):
            if system == "baseline":
                prediction = run_baseline(example, backend, args.confidence_threshold)
            else:
                prediction = run_agent(
                    example,
                    backend,
                    cache_root,
                    args.confidence_threshold,
                    precomputed_plan=probe_plans[example.claim_id],
                )
            result = {
                **example.public_dict(),
                "ground_truth": example.label,
                "system": system,
                "prediction": prediction.to_dict(),
            }
            destination.write(json.dumps(result) + "\n")
            destination.flush()
    print(f"wrote resumable predictions to {predictions_path}")


if __name__ == "__main__":
    main()
