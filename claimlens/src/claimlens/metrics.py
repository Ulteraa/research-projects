from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from .models import GOLD_LABELS, OUTPUT_LABELS


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _accuracy(records: list[dict]) -> float:
    if not records:
        return 0.0
    return sum(record["prediction"]["label"] == record["ground_truth"] for record in records) / len(records)


def _bootstrap_ci(values: list[float], seed: int = 20260829, samples: int = 2000) -> list[float]:
    if not values:
        return [0.0, 0.0]
    rng = random.Random(seed)
    estimates = [mean(rng.choice(values) for _ in values) for _ in range(samples)]
    estimates.sort()
    return [estimates[int(0.025 * samples)], estimates[int(0.975 * samples)]]


def _cluster_accuracy_ci(records: list[dict]) -> list[float]:
    """Bootstrap base claims, the independent units behind the three variants."""
    clusters: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        clusters[record["base_claim_id"]].append(record)
    cluster_accuracies = [
        mean(float(item["prediction"]["label"] == item["ground_truth"]) for item in group)
        for group in clusters.values()
    ]
    return _bootstrap_ci(cluster_accuracies)


def _agent_tool_usage(records: list[dict]) -> dict:
    total = len(records)
    traces = [record["prediction"].get("trace") or {} for record in records]
    crop_ids = {"TOP_LEFT", "TOP_RIGHT", "BOTTOM_LEFT", "BOTTOM_RIGHT"}
    crop_selected = sum(bool(set(trace.get("final_source_ids", [])) & crop_ids) for trace in traces)
    crop_observed = sum(
        (
            any(
                row.get("source") in crop_ids
                for row in (trace.get("probe_evidence") or {}).get("probes", [])
            )
            or any(
                observation.get("source") in crop_ids
                for observation in (trace.get("evidence_draft") or {}).get("observations", [])
            )
        )
        for trace in traces
    )
    crop_cited = sum(
        bool(set(record["prediction"].get("cited_sources", [])) & crop_ids)
        for record in records
    )
    ocr_available = sum(
        any(
            text and not str(text).startswith("[OCR unavailable")
            for text in (trace.get("ocr_by_source") or {}).values()
        )
        for trace in traces
    )
    calculator_requested = sum(
        (trace.get("calculator") or {}).get("status") in {"succeeded", "rejected"}
        for trace in traces
    )
    calculator_succeeded = sum(
        (trace.get("calculator") or {}).get("status") == "succeeded"
        for trace in traces
    )
    trace_complete = sum(
        (
            {"visual_source_ids", "ocr_by_source", "probe_plan", "probe_raw", "probe_evidence", "final_source_ids"}
            <= set(trace)
            or {"visual_source_ids", "ocr_by_source", "evidence_raw", "evidence_draft", "final_source_ids"}
            <= set(trace)
        )
        for trace in traces
    )
    masked_plan = sum(bool(trace.get("probe_plan")) for trace in traces)
    host_decision = sum(bool(trace.get("host_decision")) for trace in traces)
    probe_cache_hits = sum(trace.get("probe_cache_hit") is True for trace in traces)
    schema_retries = sum(int(trace.get("schema_retry_count", 0)) for trace in traces)
    semantic_normalizations = sum(
        len((trace.get("probe_evidence") or {}).get("normalizations", []))
        for trace in traces
    )
    by_base: dict[str, dict[str, str]] = defaultdict(dict)
    for record, trace in zip(records, traces):
        if record["ground_truth"] in {"SUPPORT", "CONTRADICT"}:
            by_base[record["base_claim_id"]][record["ground_truth"]] = str(
                trace.get("visual_prompt_sha256", "")
            )
    comparable_pairs = [
        pair for pair in by_base.values()
        if pair.get("SUPPORT") and pair.get("CONTRADICT")
    ]
    invariant_pairs = sum(
        pair["SUPPORT"] == pair["CONTRADICT"] for pair in comparable_pairs
    )

    def rate(count: int) -> float:
        return count / total if total else 0.0

    return {
        "denominator": total,
        "trace_complete_count": trace_complete,
        "trace_complete_rate": rate(trace_complete),
        "ocr_available_count": ocr_available,
        "ocr_available_rate": rate(ocr_available),
        "crop_selected_count": crop_selected,
        "crop_selected_rate": rate(crop_selected),
        "crop_observed_count": crop_observed,
        "crop_observed_rate": rate(crop_observed),
        "crop_cited_count": crop_cited,
        "crop_cited_rate": rate(crop_cited),
        "calculator_requested_count": calculator_requested,
        "calculator_succeeded_count": calculator_succeeded,
        "masked_plan_count": masked_plan,
        "host_decision_count": host_decision,
        "probe_cache_hit_count": probe_cache_hits,
        "schema_retry_count": schema_retries,
        "semantic_normalization_count": semantic_normalizations,
        "counterfactual_pairs_compared": len(comparable_pairs),
        "counterfactual_prompt_invariant_count": invariant_pairs,
        "counterfactual_prompt_invariance_rate": (
            invariant_pairs / len(comparable_pairs) if comparable_pairs else 0.0
        ),
    }


def _system_metrics(records: list[dict]) -> dict:
    total = len(records)
    decided = [record for record in records if record["prediction"]["label"] != "ABSTAIN"]
    correct = [record for record in records if record["prediction"]["label"] == record["ground_truth"]]
    confusion = {
        gold: {predicted: 0 for predicted in OUTPUT_LABELS}
        for gold in GOLD_LABELS
    }
    for record in records:
        confusion[record["ground_truth"]][record["prediction"]["label"]] += 1

    per_label = {}
    f1_values = []
    for label in GOLD_LABELS:
        tp = confusion[label][label]
        fp = sum(confusion[other][label] for other in GOLD_LABELS if other != label)
        fn = sum(confusion[label][other] for other in OUTPUT_LABELS if other != label)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        f1_values.append(f1)
        per_label[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": sum(confusion[label].values()),
        }

    triplets: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        triplets[record["base_claim_id"]].append(record)
    complete_triplets = [group for group in triplets.values() if {item["ground_truth"] for item in group} == set(GOLD_LABELS)]
    correct_triplets = sum(
        all(item["prediction"]["label"] == item["ground_truth"] for item in group)
        for group in complete_triplets
    )
    separated_pairs = 0
    for group in complete_triplets:
        by_gold = {item["ground_truth"]: item["prediction"]["label"] for item in group}
        separated_pairs += by_gold["SUPPORT"] != by_gold["CONTRADICT"]

    by_domain = {}
    for domain in sorted({record["domain"] for record in records}):
        domain_records = [record for record in records if record["domain"] == domain]
        by_domain[domain] = {"examples": len(domain_records), "accuracy": _accuracy(domain_records)}

    prediction_counts = Counter(record["prediction"]["label"] for record in records)
    certainty_counts = Counter(record["prediction"].get("certainty", "UNSPECIFIED") for record in records)
    result = {
        "examples": total,
        "accuracy": len(correct) / total if total else 0.0,
        "accuracy_95ci": _cluster_accuracy_ci(records),
        "accuracy_ci_method": "base-claim cluster bootstrap, 2000 resamples",
        "macro_f1": mean(f1_values) if f1_values else 0.0,
        "coverage": len(decided) / total if total else 0.0,
        "selective_accuracy": (
            sum(record["prediction"]["label"] == record["ground_truth"] for record in decided) / len(decided)
            if decided else 0.0
        ),
        "abstention_rate": (total - len(decided)) / total if total else 0.0,
        "schema_validity": (
            sum(record["prediction"].get("valid_schema", False) for record in records) / total
            if total else 0.0
        ),
        "citation_presence_on_decisions": (
            sum(bool(record["prediction"].get("cited_sources")) for record in decided) / len(decided)
            if decided else 1.0
        ),
        "claim_span_presence_on_decisions": (
            sum(bool(record["prediction"].get("decisive_claim_span")) for record in decided) / len(decided)
            if decided else 1.0
        ),
        "mean_latency_seconds": (
            mean(record["prediction"].get("latency_seconds", 0.0) for record in records)
            if records else 0.0
        ),
        "triplet_consistency": correct_triplets / len(complete_triplets) if complete_triplets else 0.0,
        "support_contradict_separation": separated_pairs / len(complete_triplets) if complete_triplets else 0.0,
        "predicted_distribution": {label: prediction_counts.get(label, 0) for label in OUTPUT_LABELS},
        "certainty_distribution": dict(sorted(certainty_counts.items())),
        "per_label": per_label,
        "per_domain": by_domain,
        "confusion": confusion,
    }
    if records and records[0]["system"] == "agent":
        result["tool_usage"] = _agent_tool_usage(records)
    return result


def _input_conflict_audit(records: list[dict]) -> dict:
    unique: dict[str, dict] = {}
    for record in records:
        unique.setdefault(record["claim_id"], record)
    by_signature: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for record in unique.values():
        if not all(field in record for field in ("claim", "image_path", "caption")):
            continue
        signature = (
            str(record["claim"]).strip(),
            str(record["image_path"]).strip(),
            str(record["caption"]).strip(),
        )
        by_signature[signature].append(record)
    conflicts = [
        group for group in by_signature.values()
        if len({item["ground_truth"] for item in group}) > 1
    ]
    return {
        "unique_examples_checked": len(by_signature),
        "conflicting_signature_count": len(conflicts),
        "conflicting_example_count": sum(len(group) for group in conflicts),
        "affected_base_claim_count": len({
            item["base_claim_id"] for group in conflicts for item in group
        }),
    }


def evaluate(records: list[dict]) -> dict:
    by_system: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        by_system[record["system"]].append(record)
    result = {
        "data_quality": _input_conflict_audit(records),
        "systems": {system: _system_metrics(group) for system, group in sorted(by_system.items())},
    }
    if {"baseline", "agent"}.issubset(by_system):
        baseline = {record["claim_id"]: record for record in by_system["baseline"]}
        agent = {record["claim_id"]: record for record in by_system["agent"]}
        shared = sorted(set(baseline) & set(agent))
        deltas_by_base: dict[str, list[float]] = defaultdict(list)
        for key in shared:
            deltas_by_base[agent[key]["base_claim_id"]].append(
                float(agent[key]["prediction"]["label"] == agent[key]["ground_truth"])
                - float(baseline[key]["prediction"]["label"] == baseline[key]["ground_truth"])
            )
        cluster_deltas = [mean(group) for group in deltas_by_base.values()]
        result["paired_comparison"] = {
            "shared_examples": len(shared),
            "base_claim_clusters": len(cluster_deltas),
            "agent_minus_baseline_accuracy": mean(cluster_deltas) if cluster_deltas else 0.0,
            "delta_95ci": _bootstrap_ci(cluster_deltas, seed=20260830),
            "ci_method": "paired base-claim cluster bootstrap, 2000 resamples",
        }
    return result


def markdown_report(metrics: dict) -> str:
    lines = [
        "# ClaimLens evaluation",
        "",
        "## System summary",
        "",
        "| System | N | Accuracy (95% CI) | Macro-F1 | Coverage | Schema valid | Mean latency |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for system, values in metrics["systems"].items():
        low, high = values["accuracy_95ci"]
        lines.append(
            f"| {system} | {values['examples']} | {values['accuracy']:.3f} ({low:.3f}–{high:.3f}) | "
            f"{values['macro_f1']:.3f} | {values['coverage']:.3f} | {values['schema_validity']:.3f} | "
            f"{values['mean_latency_seconds']:.2f}s |"
        )

    lines.extend([
        "",
        "## Failure-sensitive checks",
        "",
        "| System | SUPPORT recall | CONTRADICT recall | NEUTRAL recall | S/C pair separation | Exact triplets |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for system, values in metrics["systems"].items():
        lines.append(
            f"| {system} | {values['per_label']['SUPPORT']['recall']:.3f} | "
            f"{values['per_label']['CONTRADICT']['recall']:.3f} | "
            f"{values['per_label']['NEUTRAL']['recall']:.3f} | "
            f"{values['support_contradict_separation']:.3f} | {values['triplet_consistency']:.3f} |"
        )

    lines.extend([
        "",
        "## Prediction distribution",
        "",
        "| System | SUPPORT | CONTRADICT | NEUTRAL | ABSTAIN |",
        "|---|---:|---:|---:|---:|",
    ])
    for system, values in metrics["systems"].items():
        counts = values["predicted_distribution"]
        lines.append(
            f"| {system} | {counts['SUPPORT']} | {counts['CONTRADICT']} | "
            f"{counts['NEUTRAL']} | {counts['ABSTAIN']} |"
        )

    agent_values = metrics["systems"].get("agent", {})
    tool_usage = agent_values.get("tool_usage")
    if tool_usage:
        denominator = tool_usage["denominator"]
        lines.extend([
            "",
            "## Agent tool audit",
            "",
            "| Trace complete | OCR available | Crop selected | Crop observed | Crop cited | Masked plan | Cache hits | Schema retries | Semantic normalizations | Prompt-invariant S/C pairs |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            f"| {tool_usage['trace_complete_count']}/{denominator} | "
            f"{tool_usage['ocr_available_count']}/{denominator} | "
            f"{tool_usage['crop_selected_count']}/{denominator} | "
            f"{tool_usage['crop_observed_count']}/{denominator} | "
            f"{tool_usage['crop_cited_count']}/{denominator} | "
            f"{tool_usage['masked_plan_count']}/{denominator} | "
            f"{tool_usage['probe_cache_hit_count']}/{denominator} | "
            f"{tool_usage['schema_retry_count']} | "
            f"{tool_usage['semantic_normalization_count']} | "
            f"{tool_usage['counterfactual_prompt_invariant_count']}/"
            f"{tool_usage['counterfactual_pairs_compared']} |",
        ])

    quality = metrics.get("data_quality") or {}
    if quality:
        lines.extend([
            "",
            "## Input-label conflict audit",
            "",
            f"Exact cross-label input conflicts: **{quality['conflicting_signature_count']}** signatures / "
            f"{quality['conflicting_example_count']} examples / "
            f"{quality['affected_base_claim_count']} base claims. The clean protocol requires all three values to be zero.",
        ])

    comparison = metrics.get("paired_comparison")
    if comparison:
        lines.extend([
            "",
            "## Paired comparison",
            "",
            f"Agent minus baseline accuracy: **{comparison['agent_minus_baseline_accuracy']:+.3f}** "
            f"(95% paired cluster-bootstrap CI {comparison['delta_95ci'][0]:+.3f} to "
            f"{comparison['delta_95ci'][1]:+.3f}; N={comparison['shared_examples']} examples / "
            f"{comparison['base_claim_clusters']} base claims).",
        ])

    phase = (metrics.get("evaluation_context") or {}).get("phase")
    if phase == "development":
        note = (
            "This is a development-set diagnostic. Do not present these values as held-out performance; "
            "they may be used to revise prompts and protocol."
        )
    elif phase == "heldout":
        note = (
            "This held-out selection excludes the development base claims. Inference is zero-shot with "
            "frozen prompts; no model weights were trained."
        )
    else:
        note = "Evaluation context was not supplied; do not infer held-out status from this report."
    lines.extend(["", f"> {note}"])
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate ClaimLens JSONL predictions")
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    metrics = evaluate(load_jsonl(args.predictions))
    run_config_path = args.predictions.parent / "run_config.json"
    if run_config_path.is_file():
        run_config = json.loads(run_config_path.read_text(encoding="utf-8"))
        protocol = run_config.get("protocol") or {}
        metrics["evaluation_context"] = {
            "protocol_name": protocol.get("name", ""),
            "phase": protocol.get("phase", ""),
            "selection_sha256": protocol.get("selection_sha256", ""),
            "excluded_development_base_claims": protocol.get("excluded_development_base_claims", 0),
            "excluded_input_conflict_base_claims": protocol.get("excluded_input_conflict_base_claims", 0),
            "probe_plan_sha256": protocol.get("probe_plan_sha256", ""),
        }
    output_dir = (args.output_dir or args.predictions.parent).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    report = markdown_report(metrics)
    (output_dir / "REPORT.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
