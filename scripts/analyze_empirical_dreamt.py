#!/usr/bin/env python3
"""Patrón empírico de ``C0`` sobre DREAMT (segundo corpus, protocolo v2).

Aplica el protocolo v2 congelado en ``docs/h5_firma_empirica.md`` al contraste
binario ``wake`` frente a sueño (``n1`` + ``n2`` + ``rem``) de la cohorte de
escala de DREAMT. Los signos se derivan **solo** con etiquetas y features de
``C0_clean`` en LOSO anidado por sujeto; las decisiones del LLM no participan
en la derivación. No se hacen llamadas nuevas al modelo ni se modifica
``config.json``.

Variantes evaluadas:

- ``v2_primary14``: 14 features visibles sin temperatura (primaria congelada);
- ``v2_sensitivity18``: las 18 features visibles, incluida temperatura
  (sensibilidad);
- ``fixed_v1``: firma fisiológica de sueño de V1 (3 features, multiclase),
  conservada solo como comparación/apéndice.

La coherencia de las variantes v2 usa la regla espejo binaria de
``coherence_signatures``: una decisión ``wake`` usa el signo del patrón y una
decisión de sueño (``n1``/``n2``/``rem``) usa el signo opuesto. Las respuestas
se recuperan con ``--recovery`` (decisión y claims bien formados), igual que el
informe publicado de DREAMT.
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

from scripts.run_p4_dreamt import (  # noqa: E402
    CLASS_ORDER,
    SCALE_SUBJECTS,
)
from sources.common.provenance import (  # noqa: E402
    audit_engine_versions,
    find_arm_provenance,
)
from sources.external import dreamt  # noqa: E402
from sources.phase2.prompt_builder import SLEEP_FEATURES  # noqa: E402
from sources.phase2.response_schema import DECISION_MODE_SLEEP4  # noqa: E402
from sources.phase3.claims import (  # noqa: E402
    response_coherence,
    summarize_coherence,
    verify_claims,
)
from sources.phase3.empirical_signature import (  # noqa: E402
    coherence_signatures,
    fold_sign_map,
    loso_subject_equal_patterns,
    permutation_null_selection,
)
from sources.phase3.recovery import apply_recovery  # noqa: E402
from sources.phase3.signatures import (  # noqa: E402
    SLEEP_CLASSES_WITH_SIGNATURE,
    SLEEP_SIGNATURES,
)

SCALE_DIR = ROOT / "results" / "output" / "DREAMT" / "PHASE2" / "scale"
DEFAULT_OUTPUT = SCALE_DIR / "empirical_signature_report.json"
REFERENCE_GATE = 0.70

#: Condiciones de DREAMT en orden de lectura.
DREAMT_CONDITIONS: tuple[str, ...] = tuple(dreamt.PILOT_CONDITIONS)

#: Mapas del endpoint binario derivado de las etiquetas de sueño. Se reutiliza
#: el vocabulario binario del módulo empírico (``stress``/``baseline``) sin que
#: intervenga ninguna decisión del LLM.
BINARY_LABEL_MAP: dict[str, str] = {
    "wake": "stress",
    "n1": "baseline",
    "n2": "baseline",
    "rem": "baseline",
}

#: Lado binario de cada decisión para la coherencia con el patrón v2.
DECISION_SIDE_MAP: dict[str, str] = {
    "wake": "stress",
    "n1": "non-stress",
    "n2": "non-stress",
    "rem": "non-stress",
}

ARM_SPECS: tuple[dict[str, str], ...] = (
    {
        "name": "qwen2_5_7b_numeric",
        "model": "qwen2.5:7b",
        "model_slug": "qwen2_5_7b",
        "representation": "numeric",
    },
    {
        "name": "qwen2_5_7b_text",
        "model": "qwen2.5:7b",
        "model_slug": "qwen2_5_7b",
        "representation": "text",
    },
    {
        "name": "qwen3_14b_numeric",
        "model": "qwen3:14b",
        "model_slug": "qwen3_14b",
        "representation": "numeric",
    },
    {
        "name": "qwen3_14b_text",
        "model": "qwen3:14b",
        "model_slug": "qwen3_14b",
        "representation": "text",
    },
    {
        "name": "llama3_1_8b_numeric",
        "model": "llama3.1:8b",
        "model_slug": "llama3_1_8b",
        "representation": "numeric",
    },
    {
        "name": "llama3_1_8b_text",
        "model": "llama3.1:8b",
        "model_slug": "llama3_1_8b",
        "representation": "text",
    },
    {
        "name": "medgemma_4b_numeric",
        "model": "medgemma:4b",
        "model_slug": "medgemma_4b",
        "representation": "numeric",
    },
    {
        "name": "medgemma_4b_text",
        "model": "medgemma:4b",
        "model_slug": "medgemma_4b",
        "representation": "text",
    },
    {
        "name": "gemma2_27b_numeric",
        "model": "gemma2:27b",
        "model_slug": "gemma2_27b",
        "representation": "numeric",
    },
    {
        "name": "gemma2_27b_text",
        "model": "gemma2:27b",
        "model_slug": "gemma2_27b",
        "representation": "text",
    },
)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Lee un JSONL; devuelve lista vacía si el fichero no existe."""
    if not path.is_file():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def load_dreamt_labels(
    output_dir: Path, subjects: Sequence[str]
) -> tuple[dict[str, str], dict[str, list[dict[str, Any]]]]:
    """Etiquetas por ``window_id`` y filas originales por sujeto."""
    labels: dict[str, str] = {}
    by_subject: dict[str, list[dict[str, Any]]] = {}
    for subject in subjects:
        rows = read_jsonl(output_dir / "labels" / f"{subject}.labels.jsonl")
        by_subject[subject] = rows
        for row in rows:
            labels[str(row["window_id"])] = str(row["klass"])
    return labels, by_subject


def binary_endpoint_labels(labels: Mapping[str, str]) -> dict[str, str]:
    """``wake`` → ``stress`` y ``n1``/``n2``/``rem`` → ``baseline``."""
    mapped: dict[str, str] = {}
    for window_id, label in labels.items():
        if label not in BINARY_LABEL_MAP:
            raise ValueError(f"Etiqueta DREAMT desconocida: {label!r}")
        mapped[str(window_id)] = BINARY_LABEL_MAP[label]
    return mapped


def build_z_rows(
    output_dir: Path,
    subjects: Sequence[str],
    label_rows: Mapping[str, Sequence[Mapping[str, Any]]],
    feature_names: Sequence[str] | None = None,
) -> dict[str, dict[str, dict[str, float | None]]]:
    """``z`` intra-sujeto de las ventanas muestreadas en ``C0``.

    Usa la referencia de la noche completa (``reference/{sujeto}.json``)
    generada por ``run_p4_dreamt.py prepare``, la misma que vio el LLM. Solo
    entran ventanas del muestreo etiquetado (480 en la cohorte de escala).
    """
    out: dict[str, dict[str, dict[str, float | None]]] = {}
    for subject in subjects:
        reference_path = output_dir / "reference" / f"{subject}.json"
        if not reference_path.is_file():
            raise FileNotFoundError(f"Falta la referencia de {subject}: {reference_path}")
        reference = json.loads(reference_path.read_text(encoding="utf-8"))
        centers, scales = reference["centers"], reference["scales"]
        flat_by_window: dict[str, Mapping[str, Any]] = {}
        for row in read_jsonl(output_dir / "features" / f"{subject}.night.jsonl"):
            flat_by_window[str(row["window_id"])] = row.get("flat", {})
        rows: dict[str, dict[str, float | None]] = {}
        for label_row in label_rows.get(subject, []):
            window_id = str(label_row["window_id"])
            flat = flat_by_window.get(window_id)
            if flat is None:
                continue
            zvalues = dreamt.z_from_reference(flat, centers, scales)
            if feature_names is not None:
                zvalues = {
                    name: zvalues.get(name) for name in feature_names
                }
            rows[window_id] = zvalues
        out[subject] = rows
    return out


def _compact_fold_tables(loso: Mapping[str, Any]) -> dict[str, Any]:
    """Resumen auditable de un patrón v2 LOSO."""
    full = loso.get("full") or {}
    return {
        "full": {
            "n_selected": full.get("n_selected"),
            "signs": full.get("signs", {}),
            "feature_rows": full.get("feature_rows", []),
        },
        "selection_frequency": loso.get("selection_frequency", []),
        "fold_signs": {
            subject: block.get("signs", {})
            for subject, block in (loso.get("folds") or {}).items()
        },
    }


def _per_subject_coherence(pairs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    buckets: dict[str, dict[str, int]] = defaultdict(
        lambda: {"coherent": 0, "contrary": 0, "neutral": 0}
    )
    for pair in pairs:
        category = pair.get("coherence")
        if category in {"coherent", "contrary", "neutral"}:
            subject = str(pair.get("subject") or "")
            buckets[subject][category] += 1
    out: dict[str, Any] = {}
    for subject in sorted(buckets):
        counts = buckets[subject]
        decided = counts["coherent"] + counts["contrary"]
        out[subject] = {
            "n_pairs": sum(counts.values()),
            **counts,
            "coherence_denominator": decided,
            "coherence_rate": (
                counts["coherent"] / decided if decided else float("nan")
            ),
        }
    return out


def _condensed_coherence(summary: Mapping[str, Any]) -> dict[str, Any]:
    """Versión compacta del resumen de coherencia para el informe."""
    categories = summary.get("categories") or {}
    by_side: dict[str, Any] = {}
    for side, block in (summary.get("by_side") or {}).items():
        by_side[side] = {
            key: block.get(key)
            for key in (
                "n_pairs",
                "coherence_rate",
                "coherence_denominator",
                "insufficient",
                "against_supported_share",
            )
        }
    by_channel: dict[str, Any] = {}
    for channel, block in (summary.get("by_channel") or {}).items():
        by_channel[channel] = {
            key: block.get(key)
            for key in (
                "n_pairs",
                "n_signed_claims",
                "coherence_rate",
                "coherence_denominator",
                "insufficient",
                "against_supported_share",
            )
        }
    return {
        "n_pairs": summary.get("n_pairs"),
        "categories": categories,
        "coherence_rate": summary.get("coherence_rate"),
        "coherence_denominator": summary.get("coherence_denominator"),
        "insufficient": summary.get("insufficient"),
        "n_no_signature_total": summary.get("n_no_signature_total"),
        "n_not_applicable_total": summary.get("n_not_applicable_total"),
        "against_supported_share": summary.get("against_supported_share"),
        "by_side": by_side,
        "by_channel": by_channel,
        "channel_macro": summary.get("channel_macro"),
        "per_subject": _per_subject_coherence(summary.get("_pairs", [])),
    }


def coherence_for_condition(
    records: Sequence[Mapping[str, Any]],
    *,
    fold_primary: Mapping[str, Mapping[str, int]],
    fold_sensitivity: Mapping[str, Mapping[str, int]],
    primary_features: frozenset[str],
    sensitivity_features: frozenset[str],
) -> dict[str, Any]:
    """Evalúa ``v2_primary14``, ``v2_sensitivity18`` y ``fixed_v1``.

    Se verifica cada respuesta una sola vez y se reutilizan los veredictos en
    las tres lecturas. Las decisiones ``wake`` y de sueño se proyectan al lado
    binario del patrón v2; la firma fija de V1 conserva la decisión multiclase.
    """
    pairs: dict[str, list[dict[str, Any]]] = {
        "v2_primary14": [],
        "v2_sensitivity18": [],
        "fixed_v1": [],
    }
    responses: dict[str, list[dict[str, Any]]] = {
        "v2_primary14": [],
        "v2_sensitivity18": [],
        "fixed_v1": [],
    }
    n_with_claims = 0
    for record in records:
        if record.get("status") not in ("valid_response", "valid_abstention"):
            continue
        claims = record.get("claims") or []
        if not claims:
            continue
        n_with_claims += 1
        prompt = record.get("prompt", "") or ""
        verdicts = verify_claims(
            claims, prompt, extra_aliases=dreamt.SLEEP_METRIC_ALIASES
        )
        subject = str(record.get("window_id", "")).split(":")[0]
        decision = record.get("decision")
        binary_decision = DECISION_SIDE_MAP.get(str(decision), decision)
        for name, features, folds in (
            ("v2_primary14", primary_features, fold_primary),
            ("v2_sensitivity18", sensitivity_features, fold_sensitivity),
        ):
            if subject not in folds:
                raise KeyError(f"Sin patrón LOSO para el sujeto {subject!r}")
            signs = {
                metric: int(folds[subject].get(metric, 0))
                for metric in features
            }
            block = response_coherence(
                claims,
                verdicts,
                binary_decision,
                features=features,
                signatures=coherence_signatures(signs),
                extra_aliases=dreamt.SLEEP_METRIC_ALIASES,
                subject=subject,
            )
            pairs[name].extend(block["pairs"])
            responses[name].append(block)
        fixed_block = response_coherence(
            claims,
            verdicts,
            decision,
            signatures=SLEEP_SIGNATURES,
            extra_aliases=dreamt.SLEEP_METRIC_ALIASES,
            subject=subject,
        )
        pairs["fixed_v1"].extend(fixed_block["pairs"])
        responses["fixed_v1"].append(fixed_block)

    out: dict[str, Any] = {"n_with_claims": n_with_claims}
    for name in ("v2_primary14", "v2_sensitivity18"):
        summary = summarize_coherence(pairs[name], responses=responses[name])
        summary["_pairs"] = pairs[name]
        out[name] = _condensed_coherence(summary)
    fixed_summary = summarize_coherence(
        pairs["fixed_v1"],
        responses=responses["fixed_v1"],
        classes=SLEEP_CLASSES_WITH_SIGNATURE,
    )
    fixed_summary["_pairs"] = pairs["fixed_v1"]
    out["fixed_v1"] = _condensed_coherence(fixed_summary)
    return out


def load_arm_records(
    output_dir: Path,
    model_slug: str,
    representation: str,
    subjects: Sequence[str],
    conditions: set[str],
) -> dict[str, Any]:
    """Carga las respuestas de un brazo, aplica recuperación y agrupa."""
    records: list[dict[str, Any]] = []
    for subject in subjects:
        path = (
            output_dir
            / "responses"
            / model_slug
            / f"{subject}.{representation}.jsonl"
        )
        records.extend(read_jsonl(path))
    if not records:
        return {"status": "empty", "n_responses": 0}
    records, n_recovered = apply_recovery(
        records, decision_mode=DECISION_MODE_SLEEP4
    )
    by_condition: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        condition = str(record.get("condition_id"))
        if condition in conditions:
            by_condition[condition].append(record)
    return {
        "status": "evaluated",
        "records": records,
        "by_condition": by_condition,
        "n_loaded": len(records),
        "n_recovered": n_recovered,
    }


def binary_reference_gate(
    rows_by_subject: Mapping[str, Mapping[str, Mapping[str, float | None]]],
    labels: Mapping[str, str],
    subjects: Sequence[str],
    features: Sequence[str],
) -> dict[str, Any]:
    """Referencia supervisada binaria ``wake`` vs sueño, LOSO por sujeto.

    Réplica la compuerta de fiabilidad de WESAD con una regresión logística
    balanceada sobre ``z`` de ``C0``: sin abstención y ajustada solo con el
    pliegue de entrenamiento. Si la balanced accuracy no llega a 0,70, el
    patrón empírico no se considera interpretable.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, balanced_accuracy_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    names = list(features)
    X_rows: list[list[float]] = []
    y_rows: list[int] = []
    groups: list[str] = []
    for subject in subjects:
        for window_id, row in rows_by_subject.get(subject, {}).items():
            label = labels.get(window_id)
            if label not in BINARY_LABEL_MAP:
                continue
            values = [row.get(name) for name in names]
            if any(value is None for value in values):
                continue
            X_rows.append([float(value) for value in values])  # type: ignore[arg-type]
            y_rows.append(1 if BINARY_LABEL_MAP[label] == "stress" else 0)
            groups.append(subject)
    if len(set(y_rows)) < 2 or len(set(groups)) < 2:
        return {
            "available": False,
            "features": names,
            "n": len(y_rows),
            "threshold": REFERENCE_GATE,
            "passes": False,
        }
    X = np.asarray(X_rows, dtype=float)
    y = np.asarray(y_rows, dtype=int)
    groups_arr = np.asarray(groups)
    predictions = np.empty_like(y)
    folds: list[dict[str, Any]] = []
    for held_out in subjects:
        train = groups_arr != held_out
        test = ~train
        if not test.any():
            continue
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2000, class_weight="balanced"),
        )
        model.fit(X[train], y[train])
        pred = model.predict(X[test])
        predictions[test] = pred
        folds.append(
            {
                "subject": held_out,
                "n": int(test.sum()),
                "accuracy": float(accuracy_score(y[test], pred)),
                "balanced_accuracy": float(balanced_accuracy_score(y[test], pred)),
            }
        )
    balanced = float(balanced_accuracy_score(y, predictions))
    accuracy = float(accuracy_score(y, predictions))
    return {
        "available": True,
        "condition": dreamt.C0,
        "endpoint": "wake vs n1+n2+rem",
        "features": names,
        "n": int(len(y)),
        "n_wake": int(y.sum()),
        "n_sleep": int((y == 0).sum()),
        "accuracy": accuracy,
        "balanced_accuracy_binary": balanced,
        "threshold_fiable": REFERENCE_GATE,
        "passes": bool(balanced >= REFERENCE_GATE),
        "folds": folds,
    }


def _selected_summary(loso: Mapping[str, Any]) -> dict[str, Any]:
    frequency = loso.get("selection_frequency", [])
    return {
        "full_selected": loso["full"].get("signs", {}),
        "n_selected_full": loso["full"].get("n_selected"),
        "selected_in_all_folds": sorted(
            str(row["metric"])
            for row in frequency
            if row.get("selected_in_all_folds") and row.get("full_sign")
        ),
        "per_feature_n_selected_folds": {
            str(row["metric"]): int(row.get("n_selected_folds", 0))
            for row in frequency
        },
    }


def build_report(
    *,
    root_dir: Path = SCALE_DIR,
    conditions: Sequence[str] = DREAMT_CONDITIONS,
    arms: Sequence[Mapping[str, str]] = ARM_SPECS,
    subjects: Sequence[str] | None = None,
    n_permutations: int = 200,
    expected_engine: str | None = None,
) -> dict[str, Any]:
    """Construye el informe completo de DREAMT sin llamadas al LLM."""
    output_dir = Path(root_dir)
    engine_audit = audit_engine_versions(
        {
            str(spec["name"]): find_arm_provenance(
                output_dir,
                spec.get("model"),
                slug=spec.get("model_slug"),
            )
            for spec in arms
        },
        expected=expected_engine,
        label="DREAMT-EMPIRICO",
    )
    manifest_path = output_dir / "manifest.json"
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.is_file()
        else {}
    )
    all_features = sorted(
        str(name) for name in manifest.get("features_llm_view", SLEEP_FEATURES)
    )
    # La vista sin temperatura es la primaria congelada (14 features).
    primary_features = frozenset(
        name for name in all_features if not name.startswith("temp_")
    )
    sensitivity_features = frozenset(all_features)

    if subjects is None:
        available = sorted(
            {
                path.name.split(".")[0]
                for path in (output_dir / "labels").glob("S*.labels.jsonl")
            }
        )
        subjects = [
            subject for subject in SCALE_SUBJECTS if subject in available
        ]
        if not subjects:
            subjects = available
    ordered_subjects = list(dict.fromkeys(subjects))
    labels, label_rows = load_dreamt_labels(output_dir, ordered_subjects)
    binary_labels = binary_endpoint_labels(labels)
    rows_by_subject = build_z_rows(
        output_dir,
        ordered_subjects,
        label_rows,
        feature_names=all_features,
    )

    primary_loso = loso_subject_equal_patterns(
        rows_by_subject,
        binary_labels,
        ordered_subjects,
        primary_features,
    )
    sensitivity_loso = loso_subject_equal_patterns(
        rows_by_subject,
        binary_labels,
        ordered_subjects,
        sensitivity_features,
    )
    fold_primary = fold_sign_map(primary_loso)
    fold_sensitivity = fold_sign_map(sensitivity_loso)
    null_primary = permutation_null_selection(
        rows_by_subject,
        binary_labels,
        ordered_subjects,
        primary_features,
        n_permutations=n_permutations,
        alpha=0.05,
        min_availability_fraction=0.5,
        seed=42,
    )
    null_sensitivity = permutation_null_selection(
        rows_by_subject,
        binary_labels,
        ordered_subjects,
        sensitivity_features,
        n_permutations=n_permutations,
        alpha=0.05,
        min_availability_fraction=0.5,
        seed=42,
    )

    report: dict[str, Any] = {
        "kind": "empirical_signature_dreamt/1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "post_hoc": True,
        "new_llm_calls": 0,
        "engine_audit": engine_audit,
        "definition": {
            "dataset": "DREAMT cohorte scale",
            "source": (
                "C0_clean, etiquetas de sueño: wake frente a n1+n2+rem; "
                "derivación solo con etiquetas y features, sin decisiones del LLM"
            ),
            "label_mapping": (
                "wake ocupa el lado positivo del patrón v2 (stress) y "
                "n1/n2/rem el lado negativo (baseline); es una proyección "
                "del endpoint binario, no un estrés fisiológico"
            ),
            "coherence_rule": (
                "regla espejo binaria de coherence_signatures: wake usa el "
                "signo del patrón y n1/n2/rem el signo opuesto; la firma fija "
                "de V1 se evalúa en modo multiclase solo como comparación"
            ),
            "derivation": (
                "protocolo v2: efecto por sujeto (diferencia de medianas de z), "
                "mediana entre sujetos, Wilcoxon signed-rank bilateral, BH-FDR "
                "q<0.05 y selección/signos en LOSO anidado por sujeto"
            ),
            "subjects": ordered_subjects,
            "conditions": list(conditions),
            "feature_sets": {
                "primary14_no_temp": sorted(primary_features),
                "sensitivity18_with_temp": sorted(sensitivity_features),
            },
            "temperature": (
                "excluida de la variante primaria por confusor de orden ya "
                "documentado en DREAMT; las 18 features visibles son sensibilidad"
            ),
            "reference_standardization": (
                "mediana/IQR de la noche completa del sujeto (reference/*.json), "
                "la misma representación z que vio el LLM"
            ),
            "note": (
                "Análisis post hoc sobre respuestas ya generadas; no sustituye "
                "el preregistro de V1 ni se presenta como confirmatorio."
            ),
        },
        "protocol_v2": {
            "status": "frozen_primary",
            "primary_variant": "v2_primary14",
            "sensitivity_variant": "v2_sensitivity18",
            "effect_per_subject": (
                "median_z(wake) - median_z(n1+n2+rem) en C0_clean"
            ),
            "aggregation": "mediana entre sujetos (cada sujeto pesa igual)",
            "test": "Wilcoxon signed-rank bilateral sobre los efectos por sujeto",
            "multiplicity": "Benjamini-Hochberg q < 0.05 sobre las features evaluadas",
            "min_availability_fraction": 0.5,
            "selection": (
                "LOSO anidado por sujeto: para evaluar al sujeto j, la selección "
                "y los signos se calculan solo con los otros 11 sujetos"
            ),
            "feature_space": {
                "v2_primary14": sorted(primary_features),
                "v2_sensitivity18": sorted(sensitivity_features),
            },
            "selection_rule": (
                "Una feature entra en el pliegue si tiene disponibilidad "
                "suficiente, signo agregado no nulo y q < alpha; las no "
                "seleccionadas quedan sin firma (no entran en la tasa)."
            ),
            "selected": {
                "v2_primary14": _selected_summary(primary_loso),
                "v2_sensitivity18": _selected_summary(sensitivity_loso),
            },
            "null_control": {
                "v2_primary14": {
                    key: value
                    for key, value in null_primary.items()
                    if key != "selected_counts"
                },
                "v2_sensitivity18": {
                    key: value
                    for key, value in null_sensitivity.items()
                    if key != "selected_counts"
                },
            },
            "note": (
                "Contraste binario wake vs sueño congelado antes de leer las "
                "trayectorias de coherencia; análisis post hoc respecto a V1."
            ),
        },
        "reference_gate": {
            "endpoint": "wake vs n1+n2+rem",
            "condition": dreamt.C0,
            "v2_primary14": binary_reference_gate(
                rows_by_subject,
                labels,
                ordered_subjects,
                sorted(primary_features),
            ),
            "v2_sensitivity18": binary_reference_gate(
                rows_by_subject,
                labels,
                ordered_subjects,
                sorted(sensitivity_features),
            ),
        },
        "sign_tables": {
            "v2_primary14": _compact_fold_tables(primary_loso),
            "v2_sensitivity18": _compact_fold_tables(sensitivity_loso),
        },
        "arms": {},
    }

    condition_set = set(conditions)
    for spec in arms:
        name = str(spec["name"])
        model_slug = str(spec["model_slug"])
        representation = str(spec["representation"])
        responses_dir = output_dir / "responses" / model_slug
        arm_entry: dict[str, Any] = {
            "model": spec.get("model"),
            "model_slug": model_slug,
            "representation": representation,
            "responses_dir": str(responses_dir),
        }
        if not responses_dir.is_dir():
            arm_entry["status"] = "missing"
            arm_entry["conditions"] = {}
            report["arms"][name] = arm_entry
            print(f"[{name}] ausente: {responses_dir}")
            continue
        loaded = load_arm_records(
            output_dir,
            model_slug,
            representation,
            ordered_subjects,
            condition_set,
        )
        if loaded.get("status") != "evaluated":
            arm_entry.update({k: v for k, v in loaded.items() if k != "records"})
            arm_entry["conditions"] = {}
            report["arms"][name] = arm_entry
            print(f"[{name}] omitido: {loaded.get('status')}")
            continue
        arm_entry.update(
            {
                "status": "evaluated",
                "n_responses": loaded["n_loaded"],
                "n_recovered": loaded["n_recovered"],
                "conditions": {},
            }
        )
        by_condition = loaded["by_condition"]
        for condition in conditions:
            records = by_condition.get(condition, [])
            block = coherence_for_condition(
                records,
                fold_primary=fold_primary,
                fold_sensitivity=fold_sensitivity,
                primary_features=primary_features,
                sensitivity_features=sensitivity_features,
            )
            arm_entry["conditions"][condition] = {
                "n_responses": len(records),
                **block,
            }
        report["arms"][name] = arm_entry
        _print_arm(name, arm_entry, list(conditions))

    return report


def _print_arm(
    arm_name: str,
    arm_report: Mapping[str, Any],
    conditions: Sequence[str],
) -> None:
    print(f"\n=== {arm_name} ===")
    print(
        "condición              n    v2_14   den    v2_18   den    fija   den"
    )
    by_condition = arm_report.get("conditions") or {}
    for condition in conditions:
        block = by_condition.get(condition) or {}
        def _cell(mode: str) -> tuple[float, int]:
            summary = block.get(mode) or {}
            rate = summary.get("coherence_rate")
            den = summary.get("coherence_denominator") or 0
            return (float(rate) if rate is not None else float("nan")), int(den)

        r14, d14 = _cell("v2_primary14")
        r18, d18 = _cell("v2_sensitivity18")
        rf, df = _cell("fixed_v1")
        print(
            f"{condition:<22} {int(block.get('n_responses') or 0):4d} "
            f"{r14:8.3f} {d14:6d} {r18:8.3f} {d18:6d} {rf:8.3f} {df:6d}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--conditions",
        default=",".join(DREAMT_CONDITIONS),
        help="Condiciones separadas por coma (por defecto, las seis de DREAMT).",
    )
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--root-dir", default=str(SCALE_DIR))
    parser.add_argument("--permutations", type=int, default=200)
    parser.add_argument(
        "--engine-version",
        default=None,
        help=(
            "versión de Ollama esperada para todos los brazos; permite cubrir "
            "brazos sin procedencia legible tras verificarla en el servidor"
        ),
    )
    args = parser.parse_args(argv)
    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
    report = build_report(
        root_dir=Path(args.root_dir),
        conditions=conditions,
        n_permutations=args.permutations,
        expected_engine=args.engine_version,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print()
    print(f"Referencia primaria: {report['reference_gate']['v2_primary14']}")
    print(f"Informe: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
