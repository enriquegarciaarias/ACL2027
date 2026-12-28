#!/usr/bin/env python3
"""Varianza de ``J`` y ``R`` entre semillas en los brazos con repeticiones WESAD.

Lee las réplicas ya generadas (sin llamadas nuevas al LLM), agrupa por
``repetition`` y recalcula las métricas condicionadas de coherencia con la
misma máscara y el mismo patrón empírico que el informe primario. Escribe un
JSON junto a los informes de WESAD.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import analyze_coherence_companion as companion  # noqa: E402
from scripts import analyze_empirical_signature as wesad_analysis  # noqa: E402
from sources.phase2.development_split import TEST_SUBJECTS  # noqa: E402

PHASE2 = ROOT / "results" / "output" / "WESAD" / "PHASE2"
OUTPUT = PHASE2 / "repetition_coherence_report.json"
REP_ARMS: tuple[dict[str, str], ...] = (
    {
        "name": "qwen2_5_7b_numeric_c5",
        "path": str(PHASE2 / "degradation_binary_schmidt_notemp_rep3" / "qwen2_5_7b"),
        "condition": "C5_total_both",
    },
    {
        "name": "qwen2_5_7b_text_c5",
        "path": str(
            PHASE2 / "degradation_text_binary_schmidt_notemp_rep3" / "qwen2_5_7b"
        ),
        "condition": "C5_total_both",
    },
)

METRICS = (
    "joint_index",
    "coherence_rate",
    "coherence_denominator",
    "veracity",
    "coverage",
    "balanced_accuracy_decided",
)


def summarize_values(values: Sequence[float | None]) -> dict[str, Any]:
    """Media, desviación poblacional y rango de una serie de réplicas."""
    usable = [float(value) for value in values if value is not None]
    if not usable:
        return {"n": 0, "mean": None, "sd": None, "min": None, "max": None}
    return {
        "n": len(usable),
        "mean": statistics.mean(usable),
        "sd": statistics.pstdev(usable),
        "min": min(usable),
        "max": max(usable),
    }


def _fold_setup() -> tuple[frozenset[str], Mapping[str, Mapping[str, int]], dict[str, str]]:
    labels = wesad_analysis.load_labels()
    subjects = list(TEST_SUBJECTS)
    first_values = wesad_analysis.load_features(
        wesad_analysis.INGEST_DIR, "C0_clean", subjects[0], include_temperature=False
    )
    features = frozenset(next(iter(first_values.values())).keys())
    rows_by_subject = wesad_analysis.z_rows_for_subjects(
        subjects,
        condition="C0_clean",
        features=sorted(features),
        include_temperature=False,
    )
    loso = companion.loso_subject_equal_patterns(
        rows_by_subject, labels, subjects, features
    )
    truth = {
        window_id: companion.WESAD_TRUTH[label]
        for window_id, label in labels.items()
        if label in companion.WESAD_TRUTH
    }
    return features, companion.fold_sign_map(loso), truth


def build_report() -> dict[str, Any]:
    """Recalcula ``J`` y ``R`` por semilla para los brazos con repeticiones."""
    labels = wesad_analysis.load_labels()
    features, fold_signs, truth = _fold_setup()
    arms: dict[str, Any] = {}
    for spec in REP_ARMS:
        path = Path(spec["path"])
        if not path.is_dir():
            arms[spec["name"]] = {"status": "missing", "path": spec["path"]}
            continue
        loaded = wesad_analysis.load_arm_records(
            path, {spec["condition"]}, labels
        )
        if loaded.get("status") != "evaluated":
            arms[spec["name"]] = {
                "status": loaded.get("status", "not_evaluated"),
                "path": spec["path"],
            }
            continue
        records = loaded["by_condition"].get(spec["condition"], [])
        by_repetition: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for record in records:
            by_repetition[int(record.get("repetition") or 0)].append(record)
        per_repetition: list[dict[str, Any]] = []
        for repetition in sorted(by_repetition):
            subset = by_repetition[repetition]
            block = companion.summarize_condition(
                subset,
                fold_signs=fold_signs,
                features=features,
                decided_values=companion.WESAD_DECIDED,
                truth_by_window=truth,
                subject_of=lambda record: str(record.get("subject") or ""),
            )
            block["_decided_ids"] = companion._condition_decided_ids(
                subset, companion.WESAD_DECIDED
            )
            arm = {spec["condition"]: block}
            companion.add_channel_conditioned(
                arm, [spec["condition"]], companion.WESAD_CHANNEL_MASKS
            )
            conditioned = block["channel_conditioned"]["strict"]
            per_repetition.append(
                {
                    "repetition": repetition,
                    "seed": sorted(
                        {
                            int(record.get("seed") or 0)
                            for record in subset
                            if record.get("seed") is not None
                        }
                    ),
                    "n": len(subset),
                    **{
                        metric: conditioned.get(metric, block.get(metric))
                        for metric in METRICS
                    },
                }
            )
        summary = {
            metric: summarize_values([row[metric] for row in per_repetition])
            for metric in METRICS
        }
        arms[spec["name"]] = {
            "status": "evaluated",
            "condition": spec["condition"],
            "path": spec["path"],
            "n_repetitions": len(per_repetition),
            "per_repetition": per_repetition,
            "summary": summary,
        }
    return {
        "corpus": "WESAD",
        "new_llm_calls": 0,
        "protocol": "v2_extended_channel_conditioned_strict",
        "arms": arms,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=str(OUTPUT))
    args = parser.parse_args(argv)
    report = build_report()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    print(f"WESAD repeticiones: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
