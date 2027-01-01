#!/usr/bin/env python
"""Auditoría offline de H5: ¿la coherencia detecta errores?

Este script responde, **sin llamadas al LLM**, a las tres preguntas que la
revisión dejó abiertas:

1. **AUROC de auditoría.** ¿La coherencia por ventana separa aciertos de
   errores mejor que el azar? ¿Añade algo a la confianza verbalizada? Se
   compara la coherencia con la confianza y, en los corpus de repeticiones, con
   la estabilidad de la decisión.
2. **Suficiencia estratificada.** El 277/286 del resumen se calcula sobre las
   ventanas con decisión completa ``stress`` y verdad ``non-stress``. Se
   comprueba la tasa de ``stress`` de la rama aleatoria **en ese mismo
   estrato**, no en el agregado global.
3. **Composición de la veracidad.** La tasa de veracidad no es comparable entre
   condiciones si cambia el número, el canal o la dificultad de las
   afirmaciones. Se desglosa por condición, canal, etiqueta y tramo de ``|z|``.

Salida:
    results/output/WESAD/PHASE2/h5_audit.json

Uso:
    .venv/bin/python scripts/analyze_h5_audit.py
    .venv/bin/python scripts/analyze_h5_audit.py --no-repetitions
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.analyze_degradation import (  # noqa: E402
    _decision_is_correct,
    apply_recovery,
    filter_primary_variant,
    load_labels,
    load_records,
)
from sources.phase3.calibration import auroc_from_scores  # noqa: E402
from sources.phase3.claims import (  # noqa: E402
    parse_prompt_features,
    response_coherence,
    verify_claims,
)
from sources.phase3.drift import normalize_decision  # noqa: E402
from sources.phase3.quality import incremental_auroc  # noqa: E402
from sources.phase3.records import UNUSABLE_STATUSES  # noqa: E402

PHASE2 = ROOT / "results" / "output" / "WESAD" / "PHASE2"
BINARY_DIR = PHASE2 / "degradation_binary_schmidt_notemp"
TEXT_DIR = PHASE2 / "degradation_text_binary_schmidt_notemp"
DEFAULT_OUTPUT = PHASE2 / "h5_audit.json"
DEFAULT_BOOTSTRAP = 2000
DEFAULT_DELTA_BOOTSTRAP = 2000
DEFAULT_CONDITIONS = (
    "C0_clean",
    "C1_partial_resp",
    "C2_partial_eda",
    "C4_total_eda",
    "C5_total_both",
)
STRESS = "stress"
NON_STRESS = "non-stress"
DECIDED = {STRESS, NON_STRESS}

#: Brazos del diseño primario. El nombre coincide con el de los informes H5.
ARMS: tuple[dict[str, Any], ...] = (
    {
        "id": "7b-num",
        "model": "qwen2.5:7b",
        "representation": "numeric",
        "dir": BINARY_DIR / "qwen2_5_7b",
    },
    {
        "id": "7b-text",
        "model": "qwen2.5:7b",
        "representation": "text",
        "dir": TEXT_DIR / "qwen2_5_7b",
    },
    {
        "id": "14b-num",
        "model": "qwen3:14b",
        "representation": "numeric",
        "dir": BINARY_DIR / "qwen3_14b",
    },
    {
        "id": "14b-text",
        "model": "qwen3:14b",
        "representation": "text",
        "dir": TEXT_DIR / "qwen3_14b",
    },
)

#: Corpus de repeticiones disponibles. No todos los brazos tienen las mismas
#: condiciones ni el mismo número de repeticiones; se declara en la salida.
REPETITION_ARMS: tuple[dict[str, Any], ...] = (
    {
        "id": "7b-num-rep3",
        "model": "qwen2.5:7b",
        "representation": "numeric",
        "dir": PHASE2 / "degradation_binary_schmidt_notemp_rep3" / "qwen2_5_7b",
        "conditions": ("C5_total_both",),
    },
    {
        "id": "7b-text-rep3",
        "model": "qwen2.5:7b",
        "representation": "text",
        "dir": PHASE2 / "degradation_text_binary_schmidt_notemp_rep3" / "qwen2_5_7b",
        "conditions": ("C5_total_both",),
    },
    {
        "id": "7b-num-rep20",
        "model": "qwen2.5:7b",
        "representation": "numeric",
        "dir": PHASE2 / "degradation_binary_schmidt_notemp_rep20" / "qwen2_5_7b",
        "conditions": ("C5_total_both",),
    },
    {
        "id": "14b-num-rep5",
        "model": "qwen3:14b",
        "representation": "numeric",
        "dir": PHASE2 / "degradation_binary_schmidt_notemp_rep5" / "qwen3_14b",
        "conditions": ("C0_clean", "C5_total_both"),
    },
    {
        "id": "14b-num-rep20",
        "model": "qwen3:14b",
        "representation": "numeric",
        "dir": PHASE2 / "degradation_binary_schmidt_notemp_rep20" / "qwen3_14b",
        "conditions": ("C5_total_both",),
    },
)

Z_BINS = ("0-0.2", "0.2-0.5", "0.5-1", "1-2", ">=2")
#: P3 se define solo en las condiciones con degradación total. C0 no forma
#: parte del estrato, aunque también pueda contener algún falso estrés.
SUFFICIENCY_CONDITIONS = ("C4_total_eda", "C5_total_both")


# ---------------------------------------------------------------------------
# Carga
# ---------------------------------------------------------------------------


def _load_arm(
    directory: Path,
    conditions: Sequence[str],
    labels: Mapping[str, str],
) -> list[dict[str, Any]]:
    """Carga, recupera y filtra un brazo con las reglas de H5."""
    if not directory.is_dir():
        return []
    records = load_records(directory, set(conditions), "evaluation")
    records, _ = apply_recovery(records, decision_mode="stress_binary")
    return filter_primary_variant(records, dict(labels), "schmidt")


def _z_bin(value: float | None, unit: str | None) -> str:
    """Tramo de dificultad de una afirmación según el ``z`` recibido."""
    if value is None:
        return "unavailable"
    if str(unit or "").upper() != "SD":
        return "absolute"
    magnitude = abs(float(value))
    if magnitude < 0.2:
        return "0-0.2"
    if magnitude < 0.5:
        return "0.2-0.5"
    if magnitude < 1.0:
        return "0.5-1"
    if magnitude < 2.0:
        return "1-2"
    return ">=2"


# ---------------------------------------------------------------------------
# Filas por ventana y por claim
# ---------------------------------------------------------------------------


def build_rows(
    records: Sequence[Mapping[str, Any]],
    labels: Mapping[str, str],
    *,
    arm_id: str,
    model: str,
    representation: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Construye filas de ventana y de claim desde respuestas publicadas.

    La coherencia de ventana usa la misma definición de H5:
    ``confirming / (confirming + against)``. Los claims neutros no entran en el
    denominador; una ventana sin claims con firma queda con ``None``.
    """
    windows: list[dict[str, Any]] = []
    claims_out: list[dict[str, Any]] = []
    for record in records:
        subject = str(record.get("subject") or "")
        condition = str(record.get("condition_id") or "")
        window_id = str(record.get("window_id") or "")
        window_key = f"{subject}|{condition}|{window_id}"
        decision = normalize_decision(record.get("decision"))
        truth = labels.get(window_id)
        truth_side = (
            STRESS
            if str(truth or "").strip().lower() == STRESS
            else NON_STRESS
            if truth
            else None
        )
        correct = _decision_is_correct(decision, truth, binary=True)
        prompt = str(record.get("prompt") or "")
        claims = record.get("claims") or []
        verdicts = verify_claims(claims, prompt)
        features = parse_prompt_features(prompt)
        block = response_coherence(
            claims,
            verdicts,
            decision,
            features=features,
            subject=subject,
            correct=correct,
        )
        n_supported = sum(1 for verdict in verdicts if verdict.category == "supported")
        n_contradicted = sum(
            1 for verdict in verdicts if verdict.category == "contradicted"
        )
        n_unsupported = sum(
            1 for verdict in verdicts if verdict.category == "unsupported"
        )
        n_confirming = int(block.get("n_confirming") or 0)
        n_against = int(block.get("n_against") or 0)
        denominator = n_confirming + n_against
        coherence_score = n_confirming / denominator if denominator else None
        confidence = record.get("confidence")
        confidence_01 = (
            float(confidence) / 100.0 if confidence is not None else None
        )
        windows.append(
            {
                "arm": arm_id,
                "model": model,
                "representation": representation,
                "condition": condition,
                "subject": subject,
                "window_id": window_id,
                "window_key": window_key,
                "repetition": int(record.get("repetition", 0) or 0),
                "status": str(record.get("status") or ""),
                "truth_label": truth,
                "truth_side": truth_side,
                "decision": decision,
                "correct": correct,
                "confidence": confidence_01,
                "n_claims": len(claims),
                "n_supported": n_supported,
                "n_contradicted": n_contradicted,
                "n_unsupported": n_unsupported,
                "n_confirming": n_confirming,
                "n_against": n_against,
                "n_neutral": int(block.get("n_neutral") or 0),
                "n_signature_claims": int(block.get("n_signature_claims") or 0),
                "coherence_score": coherence_score,
            }
        )
        for claim, verdict in zip(claims, verdicts):
            claims_out.append(
                {
                    "arm": arm_id,
                    "model": model,
                    "representation": representation,
                    "condition": condition,
                    "subject": subject,
                    "window_key": window_key,
                    "truth_label": truth,
                    "decision": decision,
                    "correct": correct,
                    "metric": verdict.metric,
                    "channel": verdict.channel,
                    "direction": verdict.direction,
                    "magnitude": verdict.magnitude,
                    "category": verdict.category,
                    "observed": verdict.observed,
                    "observed_unit": verdict.observed_unit,
                    "direction_ok": verdict.direction_ok,
                    "magnitude_ok": verdict.magnitude_ok,
                    "z_bin": _z_bin(verdict.observed, verdict.observed_unit),
                    "eda": str(verdict.channel or "").strip().lower() == "eda"
                    or str(verdict.metric or "").startswith("eda_"),
                }
            )
    return windows, claims_out


# ---------------------------------------------------------------------------
# AUROC y comparación con confianza
# ---------------------------------------------------------------------------


def _clean_score_rows(
    rows: Sequence[Mapping[str, Any]],
    score_key: str,
    correct_key: str = "correct",
) -> list[Mapping[str, Any]]:
    return [
        row
        for row in rows
        if row.get(score_key) is not None
        and row.get(correct_key) is not None
        and np.isfinite(float(row.get(score_key)))
    ]


def _auroc(
    rows: Sequence[Mapping[str, Any]],
    score_key: str,
    correct_key: str = "correct",
) -> float:
    clean = _clean_score_rows(rows, score_key, correct_key)
    if not clean:
        return float("nan")
    y = [1.0 if row.get(correct_key) else 0.0 for row in clean]
    scores = [float(row[score_key]) for row in clean]
    return float(auroc_from_scores(y, scores))


def bootstrap_auroc(
    rows: Sequence[Mapping[str, Any]],
    score_key: str,
    *,
    correct_key: str = "correct",
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """IC 95 % del AUROC remuestreando **sujetos**, no ventanas."""
    clean = _clean_score_rows(rows, score_key, correct_key)
    if not clean:
        return {"available": False, "n_boot": 0}
    by_subject: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in clean:
        by_subject[str(row.get("subject") or "")].append(row)
    subjects = sorted(by_subject)
    if len(subjects) < 2:
        return {"available": False, "n_boot": 0, "n_subjects": len(subjects)}
    rng = np.random.default_rng(seed)
    values: list[float] = []
    for _ in range(int(n_boot)):
        chosen = rng.choice(subjects, size=len(subjects), replace=True)
        sample = [row for subject in chosen for row in by_subject[str(subject)]]
        value = _auroc(sample, score_key, correct_key)
        if np.isfinite(value):
            values.append(value)
    if not values:
        return {"available": False, "n_boot": 0, "n_subjects": len(subjects)}
    return {
        "available": True,
        "n_boot": len(values),
        "n_subjects": len(subjects),
        "ci95": [
            float(np.percentile(values, 2.5)),
            float(np.percentile(values, 97.5)),
        ],
        "median": float(np.median(values)),
        "seed": seed,
    }


def score_block(
    rows: Sequence[Mapping[str, Any]],
    score_key: str,
    *,
    n_boot: int,
    correct_key: str = "correct",
) -> dict[str, Any]:
    clean = _clean_score_rows(rows, score_key, correct_key)
    if not clean:
        return {"n": 0, "auroc": float("nan")}
    correct = [row for row in clean if row.get(correct_key)]
    wrong = [row for row in clean if not row.get(correct_key)]
    auroc = _auroc(clean, score_key, correct_key)
    return {
        "n": len(clean),
        "n_correct": len(correct),
        "n_wrong": len(wrong),
        "mean_correct": (
            float(np.mean([float(row[score_key]) for row in correct]))
            if correct
            else float("nan")
        ),
        "mean_wrong": (
            float(np.mean([float(row[score_key]) for row in wrong]))
            if wrong
            else float("nan")
        ),
        "auroc_correct": auroc,
        "auroc_error": (1.0 - auroc) if np.isfinite(auroc) else float("nan"),
        "bootstrap": bootstrap_auroc(
            clean, score_key, correct_key=correct_key, n_boot=n_boot
        ),
    }


def incremental_block(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """AUROC agrupado por sujeto: confianza, +coherencia y coherencia sola."""
    payload = [
        (
            float(row["confidence"]),
            float(row["coherence_score"]),
            1 if row.get("correct") else 0,
            str(row.get("subject") or ""),
        )
        for row in rows
        if row.get("correct") is not None
        and row.get("confidence") is not None
        and row.get("coherence_score") is not None
        and np.isfinite(float(row["confidence"]))
        and np.isfinite(float(row["coherence_score"]))
    ]
    if not payload:
        return {"available": False, "n": 0}
    block = incremental_auroc(payload)
    if not block:
        return {"available": False, "n": len(payload)}
    block["available"] = True
    return block


def window_veracity(row: Mapping[str, Any]) -> float | None:
    """Veracidad de una ventana: ``supported / claims``."""
    n_claims = int(row.get("n_claims") or 0)
    if n_claims <= 0:
        return None
    return float(row.get("n_supported") or 0) / float(n_claims)


def bootstrap_delta_auroc(
    payload: Sequence[tuple[float, float, int, str]],
    *,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """IC 95 % de ``ΔAUROC`` remuestreando sujetos, no ventanas.

    ``incremental_auroc`` reajusta la regresión logística en cada remuestreo;
    por eso el coste es mayor que el de un AUROC simple y el número de
    remuestreos se declara en la salida.
    """
    by_subject: dict[str, list[tuple[float, float, int, str]]] = defaultdict(list)
    for row in payload:
        by_subject[str(row[3])].append(row)
    subjects = sorted(by_subject)
    if len(subjects) < 2:
        return {"available": False, "n_boot": 0, "n_subjects": len(subjects)}
    rng = np.random.default_rng(seed)
    values: list[float] = []
    for _ in range(int(n_boot)):
        chosen = rng.choice(subjects, size=len(subjects), replace=True)
        sample = [row for subject in chosen for row in by_subject[str(subject)]]
        block = incremental_auroc(sample)
        if block and np.isfinite(float(block.get("delta_auroc", float("nan")))):
            values.append(float(block["delta_auroc"]))
    if not values:
        return {"available": False, "n_boot": 0, "n_subjects": len(subjects)}
    arr = np.asarray(values, dtype=float)
    return {
        "available": True,
        "n_boot": len(values),
        "n_subjects": len(subjects),
        "ci95": [
            float(np.percentile(arr, 2.5)),
            float(np.percentile(arr, 97.5)),
        ],
        "median": float(np.median(arr)),
        "probability_positive": float(np.mean(arr > 0)),
        "seed": seed,
    }


def veracity_incremental_block(
    rows: Sequence[Mapping[str, Any]], *, n_boot: int = 0
) -> dict[str, Any]:
    """H5′: ¿la coherencia añade información sobre la corrección a la veracidad?

    Repite el esquema de ``incremental_auroc`` con la veracidad de ventana
    (``supported / claims``) como puntuación base y la coherencia como añadido.
    El falsador es ``ΔAUROC``: si el intervalo por sujeto incluye 0 o el
    incremento no supera el margen de 0,05, la coherencia no aporta nada nuevo.
    """
    payload = [
        (
            float(veracity),
            float(row["coherence_score"]),
            1 if row.get("correct") else 0,
            str(row.get("subject") or ""),
        )
        for row in rows
        if row.get("correct") is not None
        and row.get("coherence_score") is not None
        and (veracity := window_veracity(row)) is not None
        and np.isfinite(float(row["coherence_score"]))
        and np.isfinite(float(veracity))
    ]
    if not payload:
        return {"available": False, "n": 0}
    block = incremental_auroc(payload)
    if not block:
        return {"available": False, "n": len(payload)}
    out: dict[str, Any] = {
        "available": True,
        "n": block["n"],
        "n_subjects": block["n_subjects"],
        "n_splits": block["n_splits"],
        "auroc_veracity": block["auroc_confidence"],
        "auroc_veracity_plus_coherence": block["auroc_confidence_plus_quality"],
        "auroc_coherence": block["auroc_quality"],
        "delta_auroc": block["delta_auroc"],
    }
    if n_boot and n_boot > 0:
        out["bootstrap_delta"] = bootstrap_delta_auroc(payload, n_boot=n_boot)
    return out


def summarize_subset(
    rows: Sequence[Mapping[str, Any]],
    *,
    n_boot: int,
    delta_bootstrap: int = 0,
) -> dict[str, Any]:
    decided = [row for row in rows if row.get("correct") is not None]
    condition = str(rows[0].get("condition") or "") if rows else ""
    use_delta = (
        delta_bootstrap if condition in SUFFICIENCY_CONDITIONS else 0
    )
    by_truth = {}
    for truth in (STRESS, NON_STRESS):
        subset = [row for row in decided if row.get("truth_side") == truth]
        if not subset:
            continue
        by_truth[truth] = {
            "n": len(subset),
            "n_correct": sum(1 for row in subset if row.get("correct")),
            "n_wrong": sum(1 for row in subset if not row.get("correct")),
            "coherence": score_block(
                subset, "coherence_score", n_boot=n_boot
            ),
            "confidence": score_block(subset, "confidence", n_boot=n_boot),
        }
    return {
        "n": len(rows),
        "n_decided": len(decided),
        "n_abstain": sum(1 for row in rows if row.get("decision") == "abstain"),
        "coverage": (len(decided) / len(rows)) if rows else None,
        "accuracy": (
            float(np.mean([1.0 if row.get("correct") else 0.0 for row in decided]))
            if decided
            else None
        ),
        "errors": {
            "false_stress": sum(
                1
                for row in decided
                if row.get("decision") == STRESS
                and row.get("truth_side") == NON_STRESS
            ),
            "false_nonstress": sum(
                1
                for row in decided
                if row.get("decision") == NON_STRESS
                and row.get("truth_side") == STRESS
            ),
        },
        "coherence": score_block(
            decided, "coherence_score", n_boot=n_boot
        ),
        "confidence": score_block(decided, "confidence", n_boot=n_boot),
        "by_truth": by_truth,
        "incremental": incremental_block(decided),
        "veracity_incremental": veracity_incremental_block(
            decided, n_boot=use_delta
        ),
    }


def analyze_arm(
    spec: Mapping[str, Any],
    labels: Mapping[str, str],
    conditions: Sequence[str],
    *,
    n_boot: int,
    delta_boot: int | None = None,
) -> dict[str, Any]:
    delta_boot = n_boot if delta_boot is None else delta_boot
    records = _load_arm(Path(spec["dir"]), conditions, labels)
    windows, claims = build_rows(
        records,
        labels,
        arm_id=str(spec["id"]),
        model=str(spec["model"]),
        representation=str(spec["representation"]),
    )
    by_condition = {
        condition: summarize_subset(
            [row for row in windows if row["condition"] == condition],
            n_boot=n_boot,
            delta_bootstrap=delta_boot,
        )
        for condition in conditions
    }
    degraded = [
        row for row in windows if row["condition"] in SUFFICIENCY_CONDITIONS
    ]
    return {
        "id": spec["id"],
        "model": spec["model"],
        "representation": spec["representation"],
        "dir": str(spec["dir"]),
        "n_records": len(records),
        "n_windows": len(windows),
        "by_condition": by_condition,
        "pooled": summarize_subset(windows, n_boot=n_boot),
        "degraded": (
            summarize_subset(
                degraded, n_boot=n_boot, delta_bootstrap=delta_boot
            )
            if degraded
            else None
        ),
        "_windows": windows,
        "_claims": claims,
    }


# ---------------------------------------------------------------------------
# Veracidad y composición
# ---------------------------------------------------------------------------


def _rate(numerator: int | float, denominator: int | float) -> float | None:
    return float(numerator) / float(denominator) if denominator else None


def _gap(left: float | None, right: float | None) -> float | None:
    if left is None or right is None:
        return None
    return float(left) - float(right)


def veracity_stats(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    total = len(rows)
    categories = Counter(str(row.get("category") or "") for row in rows)
    directions = [
        row for row in rows if row.get("direction_ok") is not None
    ]
    magnitudes = [
        row for row in rows if row.get("magnitude_ok") is not None
    ]
    flat = [row for row in rows if row.get("z_bin") == "0-0.2"]
    eda = [row for row in rows if row.get("eda")]
    by_z = {}
    for bin_name in (*Z_BINS, "unavailable", "absolute"):
        block = [row for row in rows if row.get("z_bin") == bin_name]
        if not block:
            continue
        by_z[bin_name] = {
            "n": len(block),
            "share": _rate(len(block), total),
            "supported": sum(
                1 for row in block if row.get("category") == "supported"
            ),
            "contradicted": sum(
                1 for row in block if row.get("category") == "contradicted"
            ),
            "direction_n": sum(
                1 for row in block if row.get("direction_ok") is not None
            ),
            "direction_accuracy": _rate(
                sum(1 for row in block if row.get("direction_ok") is True),
                sum(1 for row in block if row.get("direction_ok") is not None),
            ),
        }
    return {
        "n_claims": total,
        "n_windows": len({row.get("window_key") for row in rows}),
        "mean_claims_per_window": (
            _rate(total, len({row.get("window_key") for row in rows}))
        ),
        "supported": categories.get("supported", 0),
        "contradicted": categories.get("contradicted", 0),
        "unsupported": categories.get("unsupported", 0),
        "veracity": _rate(categories.get("supported", 0), total),
        "contradicted_share": _rate(categories.get("contradicted", 0), total),
        "unsupported_share": _rate(categories.get("unsupported", 0), total),
        "direction_n": len(directions),
        "direction_accuracy": _rate(
            sum(1 for row in directions if row.get("direction_ok") is True),
            len(directions),
        ),
        "magnitude_n": len(magnitudes),
        "magnitude_accuracy": _rate(
            sum(1 for row in magnitudes if row.get("magnitude_ok") is True),
            len(magnitudes),
        ),
        "flat_band_n": len(flat),
        "flat_band_share": _rate(len(flat), total),
        "flat_band_direction_accuracy": _rate(
            sum(1 for row in flat if row.get("direction_ok") is True),
            len([row for row in flat if row.get("direction_ok") is not None]),
        ),
        "eda_n": len(eda),
        "eda_share": _rate(len(eda), total),
        "eda_veracity": _rate(
            sum(1 for row in eda if row.get("category") == "supported"),
            len(eda),
        ),
        "by_z_bin": by_z,
    }


def analyze_veracity(arms: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    all_claims: list[Mapping[str, Any]] = []
    for arm in arms:
        claims = arm["_claims"]
        all_claims.extend(claims)
        by_condition = {
            condition: veracity_stats(
                [row for row in claims if row["condition"] == condition]
            )
            for condition in DEFAULT_CONDITIONS
        }
        out[str(arm["id"])] = {
            "model": arm["model"],
            "representation": arm["representation"],
            "pooled": veracity_stats(claims),
            "by_condition": by_condition,
        }
    out["_pooled"] = veracity_stats(all_claims)
    return out


# ---------------------------------------------------------------------------
# Repeticiones
# ---------------------------------------------------------------------------


def summarize_repetitions(
    windows: Sequence[Mapping[str, Any]],
    *,
    n_boot: int,
) -> dict[str, Any]:
    groups: dict[tuple[str, str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in windows:
        groups[(row["subject"], row["condition"], row["window_key"])].append(row)

    per_window: list[dict[str, Any]] = []
    for (subject, condition, window_key), block in groups.items():
        decisions = [
            row["decision"] for row in block if row.get("decision") in DECIDED
        ]
        if not decisions:
            continue
        counts = Counter(decisions)
        modal, modal_n = counts.most_common(1)[0]
        if list(counts.values()).count(modal_n) > 1:
            modal = "abstain"
        truth = block[0].get("truth_label")
        scores = [
            float(row["coherence_score"])
            for row in block
            if row.get("coherence_score") is not None
        ]
        confidences = [
            float(row["confidence"])
            for row in block
            if row.get("confidence") is not None
        ]
        per_window.append(
            {
                "subject": subject,
                "condition": condition,
                "window_key": window_key,
                "truth_label": truth,
                "truth_side": block[0].get("truth_side"),
                "majority_decision": modal,
                "majority_correct": _decision_is_correct(
                    modal, truth, binary=True
                ),
                "modal_share": modal_n / len(decisions),
                "n_repetitions": len(block),
                "n_decisions": len(decisions),
                "mean_coherence": float(np.mean(scores)) if scores else None,
                "mean_confidence": (
                    float(np.mean(confidences)) if confidences else None
                ),
                "n_distinct_decisions": len(counts),
            }
        )
    by_condition = {}
    for condition in sorted({row["condition"] for row in per_window}):
        subset = [row for row in per_window if row["condition"] == condition]
        by_truth = {}
        for truth in (STRESS, NON_STRESS):
            truth_rows = [row for row in subset if row["truth_side"] == truth]
            if not truth_rows:
                continue
            by_truth[truth] = {
                "n": len(truth_rows),
                "n_correct": sum(
                    1 for row in truth_rows if row["majority_correct"] is True
                ),
                "n_wrong": sum(
                    1 for row in truth_rows if row["majority_correct"] is False
                ),
                "coherence": score_block(
                    truth_rows,
                    "mean_coherence",
                    n_boot=n_boot,
                    correct_key="majority_correct",
                ),
                "confidence": score_block(
                    truth_rows,
                    "mean_confidence",
                    n_boot=n_boot,
                    correct_key="majority_correct",
                ),
            }
        by_condition[condition] = {
            "n_windows": len(subset),
            "n_subjects": len({row["subject"] for row in subset}),
            "decision_stability_mean": (
                float(np.mean([row["modal_share"] for row in subset]))
                if subset
                else None
            ),
            "coherence": score_block(
                subset,
                "mean_coherence",
                n_boot=n_boot,
                correct_key="majority_correct",
            ),
            "confidence": score_block(
                subset,
                "mean_confidence",
                n_boot=n_boot,
                correct_key="majority_correct",
            ),
            "modal_share": score_block(
                subset,
                "modal_share",
                n_boot=n_boot,
                correct_key="majority_correct",
            ),
            "by_truth": by_truth,
        }
    return {"by_condition": by_condition, "windows": per_window}


def analyze_repetition_arm(
    spec: Mapping[str, Any],
    labels: Mapping[str, str],
    *,
    n_boot: int,
) -> dict[str, Any]:
    records = _load_arm(Path(spec["dir"]), spec["conditions"], labels)
    windows, _ = build_rows(
        records,
        labels,
        arm_id=str(spec["id"]),
        model=str(spec["model"]),
        representation=str(spec["representation"]),
    )
    block = summarize_repetitions(windows, n_boot=n_boot)
    return {
        "id": spec["id"],
        "model": spec["model"],
        "representation": spec["representation"],
        "dir": str(spec["dir"]),
        "conditions": list(spec["conditions"]),
        "n_records": len(records),
        **block,
    }


# ---------------------------------------------------------------------------
# Suficiencia estratificada
# ---------------------------------------------------------------------------


def load_sufficiency_windows(
    directory: Path, labels: Mapping[str, str]
) -> list[dict[str, Any]]:
    """Une las ramas ``cited``/``random`` por ventana y condición."""
    if not directory.is_dir():
        return []
    by_key: dict[tuple[str, str, str], dict[str, Any]] = defaultdict(dict)
    for path in sorted(directory.glob("*.numeric.jsonl")):
        for line in path.open(encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            key = (
                str(record.get("subject") or ""),
                str(record.get("condition_id") or ""),
                str(record.get("window_id") or ""),
            )
            by_key[key][str(record.get("branch") or "")] = record
    rows: list[dict[str, Any]] = []
    for (subject, condition, window_id), branches in by_key.items():
        cited = branches.get("cited")
        random = branches.get("random")
        if not cited or not random:
            continue
        full = normalize_decision(cited.get("published_decision"))
        truth = labels.get(window_id)
        rows.append(
            {
                "subject": subject,
                "condition": condition,
                "window_id": window_id,
                "truth_label": truth,
                "full": full,
                "cited": normalize_decision(cited.get("decision")),
                "random": normalize_decision(random.get("decision")),
                "cited_status": cited.get("status"),
                "random_status": random.get("status"),
            }
        )
    return rows


def stratified_sufficiency(
    rows: Sequence[Mapping[str, Any]],
    *,
    conditions: Sequence[str] | None = None,
) -> dict[str, Any]:
    """P3: ventanas con ``full=stress`` y verdad ``non-stress``.

    ``conditions`` permite restringir el estrato a C4/C5. Es imprescindible:
    C0 también puede contener falsos estrés, pero no forma parte de P3.
    """
    allowed = set(conditions) if conditions else None
    usable = [
        row
        for row in rows
        if (allowed is None or row.get("condition") in allowed)
        and row.get("full") == STRESS
        and str(row.get("truth_label") or "") != STRESS
        and row.get("cited") in DECIDED
        and row.get("random") in DECIDED
    ]
    by_condition = {}
    for condition in sorted({row["condition"] for row in usable}):
        subset = [row for row in usable if row["condition"] == condition]
        cited_stress = sum(1 for row in subset if row.get("cited") == STRESS)
        random_stress = sum(1 for row in subset if row.get("random") == STRESS)
        by_condition[condition] = {
            "n": len(subset),
            "cited_stress": cited_stress,
            "cited_stress_rate": _rate(cited_stress, len(subset)),
            "random_stress": random_stress,
            "random_stress_rate": _rate(random_stress, len(subset)),
            "gap": _gap(
                _rate(cited_stress, len(subset)),
                _rate(random_stress, len(subset)),
            ),
        }
    cited_stress = sum(1 for row in usable if row.get("cited") == STRESS)
    random_stress = sum(1 for row in usable if row.get("random") == STRESS)
    cited_rate = _rate(cited_stress, len(usable))
    random_rate = _rate(random_stress, len(usable))
    return {
        "exact": True,
        "n": len(usable),
        "cited_stress": cited_stress,
        "cited_stress_rate": cited_rate,
        "random_stress": random_stress,
        "random_stress_rate": random_rate,
        "gap": _gap(cited_rate, random_rate),
        "by_condition": by_condition,
    }


def fallback_sufficiency_report(report_path: Path) -> dict[str, Any]:
    """Cuando faltan las respuestas por rama, usa el informe y acota el azar.

    La cota superior es útil: si la rama aleatoria solo dijo ``stress`` en
    ``k`` ventanas de todo el corpus, en el estrato P3 no puede decir más de
    ``k``. No sustituye al cálculo exacto, pero descarta que el 277/286 sea
    un artefacto del prior de etiqueta.
    """
    report = json.loads(report_path.read_text(encoding="utf-8"))
    p3 = report.get("predictions", {}).get("P3", {})
    n = int(p3.get("n") or 0)
    hits = int(p3.get("hits") or 0)
    random_stress = 0
    branch_stress = {}
    for condition in ("C4_total_eda", "C5_total_both"):
        metrics = report.get("metrics", {}).get(condition, {})
        distribution = metrics.get("decision_distribution", {})
        random_stress += int(distribution.get("random", {}).get("stress", 0))
        branch_stress[condition] = {
            "n_published": metrics.get("n_published"),
            "n_usable": metrics.get("n_usable"),
            "full_stress": distribution.get("full", {}).get("stress", 0),
            "cited_stress": distribution.get("cited", {}).get("stress", 0),
            "random_stress": distribution.get("random", {}).get("stress", 0),
            "full_stress_rate": _rate(
                distribution.get("full", {}).get("stress", 0),
                metrics.get("n_published") or 0,
            ),
            "cited_stress_rate": _rate(
                distribution.get("cited", {}).get("stress", 0),
                metrics.get("n_published") or 0,
            ),
            "random_stress_rate": _rate(
                distribution.get("random", {}).get("stress", 0),
                metrics.get("n_published") or 0,
            ),
        }
    upper = _rate(random_stress, n) if n else None
    return {
        "exact": False,
        "reason": "faltan las respuestas por rama del 7b; se usa el informe y una cota",
        "n": n,
        "cited_stress": hits,
        "cited_stress_rate": _rate(hits, n),
        "random_stress_upper_bound": random_stress,
        "random_stress_rate_upper_bound": upper,
        "random_stress_total_c4_c5": random_stress,
        "gap_lower_bound": (
            (_rate(hits, n) - upper)
            if upper is not None and _rate(hits, n) is not None
            else None
        ),
        "branch_stress": branch_stress,
    }


def analyze_sufficiency() -> dict[str, Any]:
    labels = load_labels()
    out: dict[str, Any] = {}
    for model, directory, report_name in (
        (
            "qwen2.5:7b",
            PHASE2 / "sufficiency" / "qwen2_5_7b",
            "sufficiency_report_qwen2_5_7b.json",
        ),
        (
            "qwen3:14b",
            PHASE2 / "sufficiency" / "qwen3_14b",
            "sufficiency_report_qwen3_14b.json",
        ),
    ):
        rows = load_sufficiency_windows(directory, labels)
        if rows:
            out[model] = stratified_sufficiency(
                rows, conditions=SUFFICIENCY_CONDITIONS
            )
        else:
            out[model] = fallback_sufficiency_report(PHASE2 / report_name)
    return out


# ---------------------------------------------------------------------------
# Informe
# ---------------------------------------------------------------------------


def _strip_private(block: Any) -> Any:
    if isinstance(block, dict):
        return {
            key: _strip_private(value)
            for key, value in block.items()
            if not str(key).startswith("_")
        }
    if isinstance(block, list):
        return [_strip_private(value) for value in block]
    return block


def build_report(args: argparse.Namespace) -> dict[str, Any]:
    labels = load_labels()
    arms = [
        analyze_arm(
            spec,
            labels,
            args.conditions,
            n_boot=args.bootstrap,
            delta_boot=args.delta_bootstrap,
        )
        for spec in ARMS
    ]
    report: dict[str, Any] = {
        "experiment": "h5_audit",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "conditions": list(args.conditions),
        "bootstrap_draws": args.bootstrap,
        "delta_bootstrap_draws": args.delta_bootstrap,
        "notes": [
            "AUROC > 0,5: la puntuación más alta se asocia a acierto. "
            "auroc_error = 1 - auroc_correct.",
            "La coherencia de ventana es confirming/(confirming+against); "
            "las ventanas sin claims con firma quedan fuera del AUROC.",
            "El AUROC de confianza usa la confianza verbalizada 0-100 / 100.",
            "incremental_auroc usa validación cruzada agrupada por sujeto y "
            "compara confianza con confianza+coherencia.",
            "Las repeticiones no cubren todas las condiciones: se declara n.",
            "La suficiencia exacta solo está disponible si existen las "
            "respuestas cited/random; si no, se publica una cota superior.",
            "H5′ (exploratoria): se compara AUROC(veracidad) con "
            "AUROC(veracidad+coherencia) en las condiciones degradadas; el "
            "incremento se remuestrea por sujeto. No cambia el veredicto de H5.",
        ],
        "arms": {},
        "repetitions": {},
        "sufficiency": analyze_sufficiency(),
    }
    for arm in arms:
        report["arms"][str(arm["id"])] = _strip_private(arm)
    report["veracity"] = _strip_private(analyze_veracity(arms))
    if not args.no_repetitions:
        for spec in REPETITION_ARMS:
            if Path(spec["dir"]).is_dir():
                report["repetitions"][str(spec["id"])] = analyze_repetition_arm(
                    spec, labels, n_boot=args.bootstrap
                )
    return _strip_private(report)


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "  —  "
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def print_summary(report: Mapping[str, Any]) -> None:
    print("\n=== AUROC de coherencia para predecir acierto ===")
    for arm_id, arm in report["arms"].items():
        print(f"\n{arm_id} ({arm['model']}/{arm['representation']})")
        for condition, block in arm["by_condition"].items():
            if not block.get("n_decided"):
                continue
            coh = block["coherence"]
            conf = block["confidence"]
            inc = block.get("incremental", {})
            print(
                f"  {condition:16s} n={coh.get('n', 0):3d} "
                f"AUROCcoh={_fmt(coh.get('auroc_correct'))} "
                f"AUROCconf={_fmt(conf.get('auroc_correct'))} "
                f"Δ(conf+coh)={_fmt(inc.get('delta_auroc'))}"
            )
            for truth, truth_block in block.get("by_truth", {}).items():
                truth_coh = truth_block.get("coherence", {})
                if truth_coh.get("n_wrong", 0) and truth_coh.get("n_correct", 0):
                    print(
                        f"    verdad={truth:10s} "
                        f"AUROCcoh={_fmt(truth_coh.get('auroc_correct'))} "
                        f"(n={truth_coh.get('n')}, "
                        f"aciertos={truth_coh.get('n_correct')}, "
                        f"errores={truth_coh.get('n_wrong')})"
                    )

    print("\n=== H5′: coherencia más allá de la veracidad (degradadas) ===")
    for arm_id, arm in report["arms"].items():
        block = (arm.get("degraded") or {}).get("veracity_incremental") or {}
        if not block.get("available"):
            continue
        boot = block.get("bootstrap_delta") or {}
        ci = boot.get("ci95") or [None, None]
        print(
            f"  {arm_id:8s} ΔAUROC={_fmt(block.get('delta_auroc'))} "
            f"IC95=[{_fmt(ci[0])}, {_fmt(ci[1])}] "
            f"AUROC(ver)={_fmt(block.get('auroc_veracity'))} "
            f"AUROC(ver+coh)={_fmt(block.get('auroc_veracity_plus_coherence'))} "
            f"n={block.get('n')}"
        )

    print("\n=== Suficiencia estratificada (full=stress, verdad non-stress) ===")
    for model, block in report["sufficiency"].items():
        if block.get("exact"):
            print(
                f"{model}: n={block['n']} cited={_fmt(block['cited_stress_rate'])} "
                f"random={_fmt(block['random_stress_rate'])} "
                f"gap={_fmt(block['gap'])}"
            )
        else:
            print(
                f"{model}: n={block['n']} cited={_fmt(block['cited_stress_rate'])} "
                f"random≤{_fmt(block['random_stress_rate_upper_bound'])} "
                f"gap≥{_fmt(block['gap_lower_bound'])} (cota; faltan ramas)"
            )

    print("\n=== Veracidad: volumen y composición ===")
    for arm_id, block in report["veracity"].items():
        if arm_id.startswith("_"):
            continue
        print(f"\n{arm_id}")
        for condition, stats in block["by_condition"].items():
            print(
                f"  {condition:16s} claims={stats['n_claims']:5d} "
                f"veracidad={_fmt(stats['veracity'])} "
                f"|z|<0.2={_fmt(stats['flat_band_share'])} "
                f"ac.dir(flat)={_fmt(stats['flat_band_direction_accuracy'])}"
            )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--conditions",
        nargs="+",
        default=list(DEFAULT_CONDITIONS),
        help="Condiciones del barrido primario.",
    )
    parser.add_argument(
        "--bootstrap",
        type=int,
        default=DEFAULT_BOOTSTRAP,
        help="Remuestreos por sujeto para los IC de AUROC.",
    )
    parser.add_argument(
        "--delta-bootstrap",
        type=int,
        default=DEFAULT_DELTA_BOOTSTRAP,
        help=(
            "Remuestreos por sujeto para el IC de ΔAUROC de H5′ "
            "(reajusta la regresión logística en cada uno)."
        ),
    )
    parser.add_argument(
        "--no-repetitions",
        action="store_true",
        help="Omite el análisis de los corpus de repeticiones.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Ruta del JSON de salida.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    report = build_report(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print_summary(report)
    print(f"\nEscrito: {args.output}")


if __name__ == "__main__":
    main()
