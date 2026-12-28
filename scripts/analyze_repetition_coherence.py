#!/usr/bin/env python3
"""Varianza de ``J`` y ``R`` entre semillas en los brazos con repeticiones WESAD.

Lee las réplicas ya generadas (sin llamadas nuevas al LLM), agrupa por
``repetition`` o por ``seed`` y recalcula las métricas condicionadas de
coherencia con la misma máscara y el mismo patrón empírico que el informe
primario. Escribe un JSON junto a los informes de WESAD.

Dos bloques:

- ``arms``: brazos ``_rep3`` de 7B (``C5``), agrupados por ``repetition``.
- ``replica``: réplica acotada de coherencia, semillas 42 (corpus primario) +
  43/44 (directorio ``replica_coherence``), en los brazos textuales de 7B y 14B
  y las condiciones ``C0_clean``, ``C4_total_eda`` y ``C5_total_both``.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter, defaultdict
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
REPLICA_ARMS: tuple[dict[str, str], ...] = (
    {
        "name": "qwen2_5_7b_text",
        "primary": str(
            PHASE2 / "degradation_text_binary_schmidt_notemp" / "qwen2_5_7b"
        ),
        "replica": str(PHASE2 / "replica_coherence" / "qwen2_5_7b"),
    },
    {
        "name": "qwen3_14b_text",
        "primary": str(
            PHASE2 / "degradation_text_binary_schmidt_notemp" / "qwen3_14b"
        ),
        "replica": str(PHASE2 / "replica_coherence" / "qwen3_14b"),
    },
)
REPLICA_CONDITIONS = ("C0_clean", "C4_total_eda", "C5_total_both")
REPLICA_METRICS = (
    "joint_index",
    "coherence_rate",
    "coherence_denominator",
    "veracity",
    "against_supported_share",
    "coverage",
    "balanced_accuracy_decided",
)
#: Campo del bloque condicionado (``strict``) con el IC 95 % de cada métrica.
CI_FIELDS = {
    "joint_index": "joint_index_ci95",
    "coherence_rate": "bootstrap_ci95",
    "veracity": "veracity_ci95",
    "against_supported_share": "against_supported_ci95",
    "coverage": "coverage_ci95",
    "balanced_accuracy_decided": "balanced_accuracy_decided_ci95",
}
DECIDED_DECISIONS = frozenset({"stress", "non-stress"})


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


def record_seed(record: Mapping[str, Any]) -> int:
    """Semilla del registro; los corpus anteriores sin campo son semilla 42."""
    value = record.get("seed")
    if value in (None, ""):
        return 42
    return int(value)


def group_by_seed(
    records: Sequence[Mapping[str, Any]],
) -> dict[int, list[Mapping[str, Any]]]:
    """Agrupa registros por ``seed`` (no por ``repetition``)."""
    grouped: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[record_seed(record)].append(record)
    return dict(grouped)


def effective_decision(record: Mapping[str, Any]) -> str:
    """Decisión efectiva de una ventana: ``stress``/``non-stress``/``abstain``/``invalid``."""
    if record.get("status") not in ("valid_response", "valid_abstention"):
        return "invalid"
    decision = str(record.get("decision") or "")
    if decision in DECIDED_DECISIONS:
        return decision
    return "abstain"


def modal_agreement(
    decisions_by_seed: Mapping[int, Mapping[str, str]],
) -> dict[str, Any]:
    """Acuerdo modal por ventana entre las semillas disponibles.

    Cada ventana se puntúa con la fracción de semillas que comparten su decisión
    más frecuente (``modal_share``); ``unanimous_fraction`` es la fracción de
    ventanas idénticas en todas las semillas. Se separan las unánimes con
    decisión válida, con abstención y con salida inválida para que una tasa de
    abstención alta no se lea como acuerdo sobre la decisión.
    """
    seeds = sorted(decisions_by_seed)
    if not seeds:
        return {
            "n_seeds": 0,
            "n_windows": 0,
            "mean_modal_share": None,
            "unanimous_fraction": None,
            "unanimous_valid_fraction": None,
            "unanimous_abstain_fraction": None,
            "unanimous_invalid_fraction": None,
            "non_unanimous_fraction": None,
        }
    windows = set.intersection(
        *(set(decisions_by_seed[seed]) for seed in seeds)
    )
    if not windows:
        return {
            "n_seeds": len(seeds),
            "n_windows": 0,
            "mean_modal_share": None,
            "unanimous_fraction": None,
            "unanimous_valid_fraction": None,
            "unanimous_abstain_fraction": None,
            "unanimous_invalid_fraction": None,
            "non_unanimous_fraction": None,
        }
    shares: list[float] = []
    counts_unanimous = Counter()
    for window_id in sorted(windows):
        values = [decisions_by_seed[seed][window_id] for seed in seeds]
        top = Counter(values).most_common(1)[0][1]
        shares.append(top / len(seeds))
        if top == len(seeds):
            value = values[0]
            if value in DECIDED_DECISIONS:
                counts_unanimous["valid"] += 1
            elif value == "abstain":
                counts_unanimous["abstain"] += 1
            else:
                counts_unanimous["invalid"] += 1
    n_windows = len(windows)
    unanimous = sum(counts_unanimous.values())
    return {
        "n_seeds": len(seeds),
        "n_windows": n_windows,
        "mean_modal_share": statistics.mean(shares),
        "unanimous_fraction": unanimous / n_windows,
        "unanimous_valid_fraction": counts_unanimous["valid"] / n_windows,
        "unanimous_abstain_fraction": counts_unanimous["abstain"] / n_windows,
        "unanimous_invalid_fraction": counts_unanimous["invalid"] / n_windows,
        "non_unanimous_fraction": (n_windows - unanimous) / n_windows,
    }


def _replica_seed_entry(
    subset: Sequence[Mapping[str, Any]],
    condition: str,
    *,
    fold_signs: Mapping[str, Mapping[str, int]],
    features: frozenset[str],
    truth: Mapping[str, str],
) -> dict[str, Any]:
    """Métricas condicionadas (``strict``) de una semilla en una condición."""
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
    arm = {condition: block}
    companion.add_channel_conditioned(
        arm, [condition], companion.WESAD_CHANNEL_MASKS
    )
    strict = block["channel_conditioned"]["strict"]
    return {
        "metrics": {
            metric: strict.get(metric) for metric in REPLICA_METRICS
        },
        "ci95": {
            metric: strict.get(field)
            for metric, field in CI_FIELDS.items()
        },
        "status_counts": dict(
            sorted(Counter(str(record.get("status")) for record in subset).items())
        ),
        "n_recovered": sum(
            1 for record in subset if bool(record.get("recovered"))
        ),
    }


def _build_replica_arm(
    spec: Mapping[str, str],
    labels: Mapping[str, str],
    *,
    fold_signs: Mapping[str, Mapping[str, int]],
    features: frozenset[str],
    truth: Mapping[str, str],
) -> dict[str, Any]:
    """Reconstruye la varianza entre semillas de un brazo textual."""
    primary_path = Path(spec["primary"])
    replica_path = Path(spec["replica"])
    if not primary_path.is_dir() or not replica_path.is_dir():
        return {
            "status": "missing",
            "primary_path": spec["primary"],
            "replica_path": spec["replica"],
        }
    records_by_seed: dict[int, dict[str, list[Mapping[str, Any]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    paths: dict[str, Path] = {
        "primary": primary_path,
        "replica": replica_path,
    }
    for source, path in paths.items():
        loaded = wesad_analysis.load_arm_records(
            path, set(REPLICA_CONDITIONS), labels
        )
        if loaded.get("status") != "evaluated":
            return {
                "status": loaded.get("status", "not_evaluated"),
                "source": source,
                "primary_path": spec["primary"],
                "replica_path": spec["replica"],
            }
        for record in loaded["records"]:
            condition = str(record.get("condition_id"))
            if condition not in REPLICA_CONDITIONS:
                continue
            records_by_seed[record_seed(record)][condition].append(record)
    seeds = sorted(records_by_seed)
    conditions_block: dict[str, Any] = {}
    for condition in REPLICA_CONDITIONS:
        per_seed: list[dict[str, Any]] = []
        decisions_by_seed: dict[int, dict[str, str]] = {}
        for seed in seeds:
            subset = records_by_seed[seed].get(condition, [])
            if not subset:
                continue
            entry = _replica_seed_entry(
                subset,
                condition,
                fold_signs=fold_signs,
                features=features,
                truth=truth,
            )
            entry = {"seed": seed, "n": len(subset), **entry}
            per_seed.append(entry)
            decisions_by_seed[seed] = {
                str(record.get("window_id")): effective_decision(record)
                for record in subset
            }
        conditions_block[condition] = {
            "n_seeds": len(per_seed),
            "n_windows": per_seed[0]["n"] if per_seed else 0,
            "per_seed": per_seed,
            "summary": {
                metric: summarize_values(
                    [row["metrics"].get(metric) for row in per_seed]
                )
                for metric in REPLICA_METRICS
            },
            "modal_agreement": modal_agreement(decisions_by_seed),
        }
    return {
        "status": "evaluated",
        "primary_path": spec["primary"],
        "replica_path": spec["replica"],
        "seeds": seeds,
        "conditions": conditions_block,
    }


def build_replica_report(
    *,
    labels: Mapping[str, str] | None = None,
    fold_signs: Mapping[str, Mapping[str, int]] | None = None,
    features: frozenset[str] | None = None,
    truth: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Informe de la réplica acotada (semillas 42/43/44, brazos textuales)."""
    if labels is None:
        labels = wesad_analysis.load_labels()
    if features is None or fold_signs is None or truth is None:
        fold_features, fold_map, fold_truth = _fold_setup()
        features = features or fold_features
        fold_signs = fold_signs or fold_map
        truth = truth or fold_truth
    return {
        "protocol": "v2_extended_channel_conditioned_strict",
        "conditions": list(REPLICA_CONDITIONS),
        "metrics": list(REPLICA_METRICS),
        "ci_fields": dict(CI_FIELDS),
        "arms": {
            spec["name"]: _build_replica_arm(
                spec,
                labels,
                fold_signs=fold_signs,
                features=features,
                truth=truth,
            )
            for spec in REPLICA_ARMS
        },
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
        "replica": build_replica_report(
            labels=labels,
            fold_signs=fold_signs,
            features=features,
            truth=truth,
        ),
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
