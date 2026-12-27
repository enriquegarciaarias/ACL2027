#!/usr/bin/env python3
"""Blindaje de H5 sobre corpus ya generados (sin llamadas al modelo).

Este script reúne los análisis que la revisión de H5 dejó pendientes y que no
requieren volver a consultar a ningún LLM:

1. **Constructo del no-estrés**: repite la coherencia de H5 restringiendo el
   denominador a ``stress`` vs ``baseline`` (sin ``amusement``), y desglosa por
   clase verdadera.
2. **Interacción formal**: contraste intrasujeto
   ``(textual_C5 − textual_C0) − (numérico_C5 − numérico_C0)`` con intervalo
   bootstrap, Wilcoxon y prueba de permutación de signos; además, influencia
   *leave-one-subject-out* (LOSO).
3. **Nulo de firma**: conserva decisiones y claims, pero permuta la tabla de
   signos entre las features primarias. Sirve para comprobar si la coherencia
   observada se debe a la firma fisiológica concreta o a cualquier asignación
   de signos.
4. **Cotas de Manski para suficiencia**: los brazos ``cited`` y ``random``
   pueden abstenerse de forma asimétrica; se acotan sus acuerdos sobre **todas**
   las ventanas con objetivo (abstención = fallo o acierto) y se comprueba si
   el hueco de suficiencia sigue excluyendo el cero.
5. **Estabilidad por repetición**: usa los corpus ``rep3`` de C5 para medir
   cuánto cambia la coherencia entre repeticiones.

El script no modifica los informes publicados. Escribe un JSON con todos los
resultados; la interpretación va en ``docs/h5_robustez.md``.

Uso::

    .venv/bin/python scripts/analyze_h5_robustness.py \\
        --output results/output/WESAD/PHASE2/h5_robustness.json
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
from sources.phase3.claims import (  # noqa: E402
    MIN_CLAIMS_FOR_RATE,
    claim_coherence,
    coherence_side,
    verify_claims,
)
from sources.phase3.signatures import (  # noqa: E402
    PRIMARY_FEATURES,
    sign_of,
)

PHASE2 = ROOT / "results" / "output" / "WESAD" / "PHASE2"
BINARY_DIR = PHASE2 / "degradation_binary_schmidt_notemp"
TEXT_DIR = PHASE2 / "degradation_text_binary_schmidt_notemp"
SUFFICIENCY_REPORTS = {
    "qwen2.5:7b": PHASE2 / "sufficiency_report_qwen2_5_7b.json",
    "qwen3:14b": PHASE2 / "sufficiency_report_qwen3_14b.json",
}
DEFAULT_CONDITIONS = (
    "C0_clean",
    "C1_partial_resp",
    "C2_partial_eda",
    "C4_total_eda",
    "C5_total_both",
)
PERMUTATION_CONDITIONS = ("C0_clean", "C4_total_eda", "C5_total_both")
PERMUTATION_SUBSETS = ("full", "stress_vs_baseline")

#: Dirección declarada por el claim. Se replica aquí para no depender de un
#: símbolo privado de ``claims.py``; la tabla es parte del esquema de salida.
DECLARED_SIGN = {"increase": +1, "decrease": -1, "stable": 0}


def _default_arms() -> list[dict[str, Any]]:
    """Brazos del diseño primario de H5 (7b/14b, numérico/textual)."""
    specs = [
        ("7b-num", "qwen2.5:7b", "numeric", BINARY_DIR / "qwen2_5_7b"),
        ("7b-text", "qwen2.5:7b", "text", TEXT_DIR / "qwen2_5_7b"),
        ("14b-num", "qwen3:14b", "numeric", BINARY_DIR / "qwen3_14b"),
        ("14b-text", "qwen3:14b", "text", TEXT_DIR / "qwen3_14b"),
    ]
    return [
        {"id": arm_id, "model": model, "representation": rep, "dir": path}
        for arm_id, model, rep, path in specs
    ]


#: Condiciones de la extensión de RQ2 a una segunda familia. La rama
#: numérica ya existe para RQ1; la textual se genera para cerrar la interacción.
EXTENSION_CONDITIONS: tuple[str, ...] = (
    "C0_clean",
    "C4_total_eda",
    "C5_total_both",
)

#: Brazos de la extensión (modelo -> (id numérico, id textual)).
EXTENSION_MODEL_ARMS: dict[str, tuple[str, str]] = {
    "gemma2:27b": ("gemma2_27b-num", "gemma2_27b-text"),
}

#: Modelos de la familia confirmatoria primaria de RQ2.
PRIMARY_MODEL_ARMS: dict[str, tuple[str, str]] = {
    "qwen2.5:7b": ("7b-num", "7b-text"),
    "qwen3:14b": ("14b-num", "14b-text"),
}


def _extension_arms(model: str) -> list[dict[str, Any]]:
    """Brazos numérico y textual de la extensión de RQ2 (``gemma2:27b``)."""
    if model not in EXTENSION_MODEL_ARMS:
        raise ValueError(
            f"Extensión de RQ2 desconocida: {model!r}. "
            f"Disponibles: {sorted(EXTENSION_MODEL_ARMS)}"
        )
    slug = model.replace(":", "_").replace(".", "_")
    num_id, text_id = EXTENSION_MODEL_ARMS[model]
    return [
        {
            "id": num_id,
            "model": model,
            "representation": "numeric",
            "dir": BINARY_DIR / slug,
        },
        {
            "id": text_id,
            "model": model,
            "representation": "text",
            "dir": TEXT_DIR / slug,
        },
    ]


def _default_repetition_arms() -> list[dict[str, Any]]:
    """Corpus ``rep3`` de C5 para 7b (numérico y textual)."""
    specs = [
        (
            "7b-num-rep3",
            "qwen2.5:7b",
            "numeric",
            PHASE2 / "degradation_binary_schmidt_notemp_rep3" / "qwen2_5_7b",
        ),
        (
            "7b-text-rep3",
            "qwen2.5:7b",
            "text",
            PHASE2 / "degradation_text_binary_schmidt_notemp_rep3" / "qwen2_5_7b",
        ),
    ]
    return [
        {"id": arm_id, "model": model, "representation": rep, "dir": path}
        for arm_id, model, rep, path in specs
    ]


# ---------------------------------------------------------------------------
# Carga y construcción de filas claim × decisión
# ---------------------------------------------------------------------------


def _load_arm_records(
    spec: Mapping[str, Any],
    labels: Mapping[str, str],
    conditions: Iterable[str],
) -> list[dict[str, Any]]:
    """Carga, recupera y filtra un brazo con las mismas reglas del informe."""
    path = Path(spec["dir"])
    if not path.is_dir():
        raise FileNotFoundError(f"No existe el directorio del brazo {spec['id']}: {path}")
    records = load_records(path, set(conditions), "evaluation")
    if not records:
        raise SystemExit(f"Sin respuestas de evaluación en {path}")
    records, _ = apply_recovery(records, decision_mode="stress_binary")
    # H5 se publica sobre la variante Schmidt (baseline + amusement), nunca
    # sobre meditation. Se fuerza el filtro aunque el corpus declare otra cosa.
    return filter_primary_variant(records, dict(labels), "schmidt")


def build_claim_rows(
    records: Sequence[Mapping[str, Any]],
    labels: Mapping[str, str],
    *,
    arm_id: str,
    model: str,
    representation: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Convierte respuestas en filas (una por claim con firma y decisión).

    Cada fila guarda la firma verdadera (``true_sign``) y la dirección
    declarada (``declared_sign``) para poder recalcular la coherencia bajo una
    tabla de signos permutada sin volver a parsear el prompt.
    """
    rows: list[dict[str, Any]] = []
    meta = {
        "n_records": len(records),
        "n_windows": 0,
        "n_abstain": 0,
        "n_invalid": 0,
        "by_condition": Counter(),
        "by_subject": Counter(),
        "n_claims_total": 0,
    }
    windows: set[tuple[Any, ...]] = set()
    for record in records:
        condition = str(record.get("condition_id") or "")
        subject = str(record.get("subject") or "")
        window_id = str(record.get("window_id") or "")
        repetition = int(record.get("repetition", 0) or 0)
        decision = str(record.get("decision") or "").strip().lower()
        status = str(record.get("status") or "")
        truth = labels.get(window_id)
        correct = _decision_is_correct(decision, truth, binary=True)
        meta["by_condition"][condition] += 1
        meta["by_subject"][subject] += 1
        if decision == "abstain":
            meta["n_abstain"] += 1
        if status not in {"valid_response", "valid_abstention"}:
            meta["n_invalid"] += 1
        key = (subject, condition, window_id, repetition)
        if key not in windows:
            windows.add(key)
            meta["n_windows"] += 1
        claims = record.get("claims") or []
        meta["n_claims_total"] += len(claims)
        if not claims:
            continue
        verdicts = verify_claims(claims, record.get("prompt", "") or "")
        for claim, verdict in zip(claims, verdicts):
            coherence = claim_coherence(claim, decision, features=PRIMARY_FEATURES)
            if coherence.category in {"no_signature", "not_applicable"}:
                continue
            direction = str(claim.get("direction", "")).strip().lower()
            declared = DECLARED_SIGN.get(direction)
            if declared is None or coherence.sign == 0:
                continue
            rows.append(
                {
                    "arm": arm_id,
                    "model": model,
                    "representation": representation,
                    "condition": condition,
                    "subject": subject,
                    "window_id": window_id,
                    "window_key": key,
                    "repetition": repetition,
                    "truth_label": truth,
                    "truth_side": "stress" if truth == "stress" else "non-stress",
                    "truth_subclass": truth,
                    "decision": decision,
                    "side": coherence.side,
                    "correct": correct,
                    "metric": coherence.metric,
                    "declared_sign": declared,
                    "true_sign": coherence.sign,
                    "coherence": coherence.category,
                    "truth": verdict.category,
                    "supported": verdict.category == "supported",
                    "against_supported": (
                        coherence.category == "contrary"
                        and verdict.category == "supported"
                    ),
                }
            )
    meta["by_condition"] = dict(meta["by_condition"])
    meta["by_subject"] = dict(meta["by_subject"])
    return rows, meta


# ---------------------------------------------------------------------------
# Agregados
# ---------------------------------------------------------------------------


def _counts(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    categories = Counter()
    truth_categories = Counter()
    sides = Counter()
    n_supported = 0
    n_against_supported = 0
    windows: set[tuple[Any, ...]] = set()
    subjects: set[str] = set()
    correct = Counter()
    for row in rows:
        category = str(row.get("coherence") or "")
        if category not in {"coherent", "contrary", "neutral"}:
            continue
        categories[category] += 1
        truth = str(row.get("truth") or "unsupported")
        truth_categories[truth] += 1
        side = row.get("side")
        if side:
            sides[str(side)] += 1
        if truth == "supported":
            n_supported += 1
            if category == "contrary":
                n_against_supported += 1
        windows.add(row["window_key"])
        subjects.add(str(row.get("subject") or ""))
        correct[str(row.get("correct"))] += 1
    decided = categories["coherent"] + categories["contrary"]
    return {
        "n_pairs": sum(categories.values()),
        "n_responses": len(windows),
        "n_subjects": len(subjects),
        "n_coherent": categories["coherent"],
        "n_contrary": categories["contrary"],
        "n_neutral": categories["neutral"],
        "coherence_denominator": decided,
        "coherence_rate": categories["coherent"] / decided if decided else None,
        "coherence_insufficient": decided < MIN_CLAIMS_FOR_RATE,
        "n_supported": n_supported,
        "n_against_supported": n_against_supported,
        "against_supported_share": (
            n_against_supported / n_supported if n_supported else None
        ),
        "against_supported_insufficient": n_supported < MIN_CLAIMS_FOR_RATE,
        "truth_categories": dict(truth_categories),
        "sides": dict(sides),
        "by_correctness": dict(correct),
    }


def aggregate_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Agregado de un subconjunto de filas, con desgloses por lado y clase."""
    block = _counts(rows)
    block["by_side"] = {
        side: _counts([row for row in rows if row.get("side") == side])
        for side in ("stress", "non-stress")
    }
    block["by_truth_label"] = {
        label: _counts([row for row in rows if row.get("truth_label") == label])
        for label in ("stress", "baseline", "amusement")
    }
    return block


def _subset_rows(rows: Sequence[Mapping[str, Any]], subset: str) -> list[Mapping[str, Any]]:
    """Subconjuntos declarados; el nombre se conserva en la salida."""
    if subset == "full":
        return list(rows)
    if subset == "stress_vs_baseline":
        return [row for row in rows if row.get("truth_label") in {"stress", "baseline"}]
    if subset == "stress_vs_amusement":
        return [row for row in rows if row.get("truth_label") in {"stress", "amusement"}]
    if subset == "stress_truth":
        return [row for row in rows if row.get("truth_label") == "stress"]
    if subset == "nonstress_baseline":
        return [row for row in rows if row.get("truth_label") == "baseline"]
    if subset == "nonstress_amusement":
        return [row for row in rows if row.get("truth_label") == "amusement"]
    if subset == "correct":
        return [row for row in rows if row.get("correct") is True]
    if subset == "incorrect":
        return [row for row in rows if row.get("correct") is False]
    if subset == "correct_nonstress_baseline":
        return [
            row
            for row in rows
            if row.get("correct") is True and row.get("truth_label") == "baseline"
        ]
    if subset == "correct_nonstress_amusement":
        return [
            row
            for row in rows
            if row.get("correct") is True and row.get("truth_label") == "amusement"
        ]
    raise ValueError(f"Subconjunto desconocido: {subset!r}")


SUBSETS = (
    "full",
    "stress_vs_baseline",
    "stress_vs_amusement",
    "stress_truth",
    "nonstress_baseline",
    "nonstress_amusement",
    "correct",
    "incorrect",
    "correct_nonstress_baseline",
    "correct_nonstress_amusement",
)


def decision_claim_table(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Cuadro 2 × 2 de decisión × dirección mayoritaria de los claims.

    ``support`` = más claims coherentes que contrarios; ``against`` = más
    contrarios que coherentes; ``mixed`` = empate. Se agrupa por respuesta
    (``window_key``) y se omite la respuesta si no tiene claims con firma.
    """
    grouped: dict[tuple[Any, ...], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["window_key"]].append(row)
    counts: dict[str, dict[str, int]] = {
        "stress": {"support": 0, "against": 0, "mixed": 0},
        "non-stress": {"support": 0, "against": 0, "mixed": 0},
    }
    for window_rows in grouped.values():
        side = window_rows[0].get("side")
        if side not in counts:
            continue
        coherent = sum(1 for row in window_rows if row.get("coherence") == "coherent")
        contrary = sum(1 for row in window_rows if row.get("coherence") == "contrary")
        if coherent > contrary:
            label = "support"
        elif contrary > coherent:
            label = "against"
        else:
            label = "mixed"
        counts[str(side)][label] += 1
    return {
        "definition": (
            "support: coherent > contrary; against: contrary > coherent; "
            "mixed: tie. Una respuesta por window_key."
        ),
        "counts": counts,
        "n_responses": sum(sum(block.values()) for block in counts.values()),
    }


# ---------------------------------------------------------------------------
# Interacción intrasujeto y LOSO
# ---------------------------------------------------------------------------


def _subject_metric(
    rows: Sequence[Mapping[str, Any]],
    condition: str,
    *,
    metric: str,
    min_denominator: int = MIN_CLAIMS_FOR_RATE,
) -> dict[str, dict[str, Any]]:
    """Valor por sujeto de una métrica en una condición.

    ``against_supported_share`` exige ``n_supported``; ``coherence_rate`` exige
    claims decididos. Los sujetos sin denominador suficiente se omiten y se
    informan en ``n_excluded`` del contraste.
    """
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        if row.get("condition") == condition:
            grouped[str(row.get("subject") or "")].append(row)
    output: dict[str, dict[str, Any]] = {}
    for subject, subject_rows in grouped.items():
        block = _counts(subject_rows)
        if metric == "against_supported_share":
            denominator = int(block["n_supported"])
            value = block["against_supported_share"]
        elif metric == "coherence_rate":
            denominator = int(block["coherence_denominator"])
            value = block["coherence_rate"]
        else:
            raise ValueError(f"Métrica desconocida: {metric!r}")
        if denominator < min_denominator or value is None:
            continue
        output[subject] = {
            "value": float(value),
            "denominator": denominator,
            "n_pairs": int(block["n_pairs"]),
        }
    return output


def _mean(values: Sequence[float]) -> float:
    return float(np.mean(values)) if values else float("nan")


def _bootstrap_ci(
    values: Sequence[float],
    *,
    draws: int = 10000,
    seed: int = 12345,
) -> list[float] | None:
    if not values:
        return None
    rng = np.random.default_rng(seed)
    sample = np.asarray(values, dtype=float)
    means = np.empty(draws, dtype=float)
    n = len(sample)
    for index in range(draws):
        means[index] = sample[rng.integers(0, n, n)].mean()
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def _sign_flip_p(values: Sequence[float], *, draws: int = 20000, seed: int = 12345) -> float | None:
    if not values:
        return None
    sample = np.asarray(values, dtype=float)
    observed = float(sample.mean())
    rng = np.random.default_rng(seed)
    extreme = 0
    for _ in range(draws):
        signs = rng.choice([-1.0, 1.0], size=len(sample))
        if abs(float((sample * signs).mean())) >= abs(observed):
            extreme += 1
    return (1 + extreme) / (draws + 1)


def _wilcoxon_p(values: Sequence[float]) -> float | None:
    if not values:
        return None
    try:
        from scipy.stats import wilcoxon
    except ImportError:  # pragma: no cover - el entorno de análisis lo tiene
        return None
    sample = np.asarray(values, dtype=float)
    if np.allclose(sample, 0.0):
        return 1.0
    try:
        return float(wilcoxon(sample, zero_method="wilcox").pvalue)
    except ValueError:
        return None


def _subject_deltas(
    rows: Sequence[Mapping[str, Any]],
    *,
    metric: str,
    subset: str,
    min_denominator: int,
) -> dict[str, dict[str, Any]]:
    selected = _subset_rows(rows, subset)
    c0 = _subject_metric(
        selected, "C0_clean", metric=metric, min_denominator=min_denominator
    )
    c5 = _subject_metric(
        selected, "C5_total_both", metric=metric, min_denominator=min_denominator
    )
    subjects = sorted(set(c0) & set(c5))
    return {
        subject: {
            "c0": c0[subject]["value"],
            "c5": c5[subject]["value"],
            "delta": c5[subject]["value"] - c0[subject]["value"],
            "c0_denominator": c0[subject]["denominator"],
            "c5_denominator": c5[subject]["denominator"],
        }
        for subject in subjects
    }


def _contrast_block(
    values: Sequence[float],
    *,
    per_subject: Sequence[Mapping[str, Any]],
    n_excluded: int,
    seed: int,
) -> dict[str, Any]:
    mean = _mean(values)
    sd = float(np.std(values, ddof=1)) if len(values) > 1 else float("nan")
    loso = []
    for index in range(len(values)):
        rest = values[:index] + values[index + 1 :]
        loso.append(
            {
                "excluded_index": index,
                "mean_without": _mean(rest),
            }
        )
    loso_means = [row["mean_without"] for row in loso if row["mean_without"] == row["mean_without"]]
    return {
        "n_subjects": len(values),
        "n_excluded": n_excluded,
        "mean": mean,
        "sd": sd,
        "se": sd / math.sqrt(len(values)) if len(values) > 1 else float("nan"),
        "ci95_bootstrap": _bootstrap_ci(values, seed=seed),
        "wilcoxon_p": _wilcoxon_p(values),
        "sign_flip_p": _sign_flip_p(values, seed=seed),
        "min_value": min(values) if values else None,
        "max_value": max(values) if values else None,
        "loso_min": min(loso_means) if loso_means else None,
        "loso_max": max(loso_means) if loso_means else None,
        "loso": loso,
        "per_subject": list(per_subject),
    }


def interaction_contrast(
    rows_num: Sequence[Mapping[str, Any]],
    rows_text: Sequence[Mapping[str, Any]],
    *,
    model: str,
    metric: str,
    subset: str,
    min_denominator: int = MIN_CLAIMS_FOR_RATE,
    seed: int = 12345,
) -> dict[str, Any]:
    """Contraste de interacción representación × condición (C0→C5)."""
    num = _subject_deltas(
        rows_num, metric=metric, subset=subset, min_denominator=min_denominator
    )
    text = _subject_deltas(
        rows_text, metric=metric, subset=subset, min_denominator=min_denominator
    )
    subjects = sorted(set(num) & set(text))
    values = [text[s]["delta"] - num[s]["delta"] for s in subjects]
    per_subject = []
    for subject in subjects:
        per_subject.append(
            {
                "subject": subject,
                "numeric_c0": num[subject]["c0"],
                "numeric_c5": num[subject]["c5"],
                "numeric_delta": num[subject]["delta"],
                "text_c0": text[subject]["c0"],
                "text_c5": text[subject]["c5"],
                "text_delta": text[subject]["delta"],
                "interaction": text[subject]["delta"] - num[subject]["delta"],
            }
        )
    all_subjects = {
        str(row.get("subject") or "") for row in rows_num
    } | {str(row.get("subject") or "") for row in rows_text}
    block = _contrast_block(
        values,
        per_subject=per_subject,
        n_excluded=len(all_subjects - set(subjects)),
        seed=seed,
    )
    block.update(
        {
            "model": model,
            "metric": metric,
            "subset": subset,
            "conditions": ["C0_clean", "C5_total_both"],
            "numeric_delta_mean": _mean([num[s]["delta"] for s in subjects]),
            "text_delta_mean": _mean([text[s]["delta"] for s in subjects]),
            "definition": "(textual_C5 - textual_C0) - (numerico_C5 - numerico_C0)",
        }
    )
    return block


def model_contrast(
    rows_left: Sequence[Mapping[str, Any]],
    rows_right: Sequence[Mapping[str, Any]],
    *,
    left_model: str,
    right_model: str,
    representation: str,
    metric: str,
    subset: str,
    min_denominator: int = MIN_CLAIMS_FOR_RATE,
    seed: int = 12345,
) -> dict[str, Any]:
    """Contraste de interacción entre modelos dentro de una representación."""
    left = _subject_deltas(
        rows_left, metric=metric, subset=subset, min_denominator=min_denominator
    )
    right = _subject_deltas(
        rows_right, metric=metric, subset=subset, min_denominator=min_denominator
    )
    subjects = sorted(set(left) & set(right))
    values = [right[s]["delta"] - left[s]["delta"] for s in subjects]
    per_subject = [
        {
            "subject": subject,
            "left_c0": left[subject]["c0"],
            "left_c5": left[subject]["c5"],
            "left_delta": left[subject]["delta"],
            "right_c0": right[subject]["c0"],
            "right_c5": right[subject]["c5"],
            "right_delta": right[subject]["delta"],
            "interaction": right[subject]["delta"] - left[subject]["delta"],
        }
        for subject in subjects
    ]
    all_subjects = {
        str(row.get("subject") or "") for row in rows_left
    } | {str(row.get("subject") or "") for row in rows_right}
    block = _contrast_block(
        values,
        per_subject=per_subject,
        n_excluded=len(all_subjects - set(subjects)),
        seed=seed,
    )
    block.update(
        {
            "left_model": left_model,
            "right_model": right_model,
            "representation": representation,
            "metric": metric,
            "subset": subset,
            "left_delta_mean": _mean([left[s]["delta"] for s in subjects]),
            "right_delta_mean": _mean([right[s]["delta"] for s in subjects]),
            "definition": (
                f"({right_model}_C5 - {right_model}_C0) - "
                f"({left_model}_C5 - {left_model}_C0)"
            ),
        }
    )
    return block


# ---------------------------------------------------------------------------
# Nulo de firma por permutación
# ---------------------------------------------------------------------------


def _permutation_stats(
    *,
    sign_vector: np.ndarray,
    metric_index: np.ndarray,
    declared: np.ndarray,
    is_stress: np.ndarray,
    supported: np.ndarray,
) -> tuple[float | None, float | None, int, int, int]:
    signs = sign_vector[metric_index]
    alignment = signs * declared
    coherent = np.where(is_stress, alignment > 0, alignment < 0)
    contrary = np.where(is_stress, alignment < 0, alignment > 0)
    decided = int(coherent.sum() + contrary.sum())
    coherence_rate = float(coherent.sum() / decided) if decided else None
    n_supported = int(supported.sum())
    against = int(np.logical_and(contrary, supported).sum())
    against_share = float(against / n_supported) if n_supported else None
    return coherence_rate, against_share, decided, n_supported, against


def _p_values(null: Sequence[float], observed: float) -> dict[str, Any]:
    values = np.asarray([value for value in null if value == value], dtype=float)
    if values.size == 0 or observed != observed:
        return {"p_upper": None, "p_lower": None, "p_two": None, "z": None}
    mean = float(values.mean())
    sd = float(values.std(ddof=1)) if values.size > 1 else float("nan")
    p_upper = (1 + int((values >= observed).sum())) / (values.size + 1)
    p_lower = (1 + int((values <= observed).sum())) / (values.size + 1)
    p_two = min(1.0, 2.0 * min(p_upper, p_lower))
    z = (observed - mean) / sd if sd and sd == sd else None
    share_positive = float((values > 0).mean())
    share_negative = float((values < 0).mean())
    direction_consistency = (
        share_positive if observed > 0 else share_negative if observed < 0 else None
    )
    return {
        "null_mean": mean,
        "null_sd": sd,
        "null_quantiles": [
            float(np.percentile(values, 2.5)),
            float(np.percentile(values, 50)),
            float(np.percentile(values, 97.5)),
        ],
        "share_null_positive": share_positive,
        "share_null_negative": share_negative,
        "direction_consistency": direction_consistency,
        "p_upper": float(p_upper),
        "p_lower": float(p_lower),
        "p_two": float(p_two),
        "z": z,
    }


def _permutation_arrays(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    """Arrays mínimos para recalcular la coherencia bajo otra tabla de signos."""
    usable = [
        row
        for row in rows
        if row.get("side") in {"stress", "non-stress"}
        and row.get("true_sign")
        and row.get("metric") in PRIMARY_FEATURES
    ]
    if not usable:
        return None
    metrics = sorted(PRIMARY_FEATURES)
    metric_to_index = {metric: index for index, metric in enumerate(metrics)}
    return {
        "metrics": metrics,
        "metric_index": np.asarray(
            [metric_to_index[str(row["metric"])] for row in usable], dtype=int
        ),
        "declared": np.asarray([int(row["declared_sign"]) for row in usable], dtype=int),
        "is_stress": np.asarray([row["side"] == "stress" for row in usable], dtype=bool),
        "supported": np.asarray([bool(row.get("supported")) for row in usable], dtype=bool),
        "n_pairs": len(usable),
        "n_supported": int(sum(bool(row.get("supported")) for row in usable)),
    }


def _permutation_arrays_stats(
    arrays: Mapping[str, Any], sign_vector: np.ndarray
) -> tuple[float | None, float | None, int, int, int]:
    return _permutation_stats(
        sign_vector=sign_vector,
        metric_index=arrays["metric_index"],
        declared=arrays["declared"],
        is_stress=arrays["is_stress"],
        supported=arrays["supported"],
    )


def sign_permutation_contrast(
    rows_a: Sequence[Mapping[str, Any]],
    rows_b: Sequence[Mapping[str, Any]],
    *,
    condition_a: str,
    condition_b: str,
    permutations: int = 2000,
    seed: int = 12345,
) -> dict[str, Any]:
    """Nulo de firma para el **cambio** entre dos condiciones.

    Es el nulo relevante para H5: conserva claims y decisiones de ambas
    condiciones y aplica la **misma** tabla de signos permutada a las dos. La
    estadística es ``metrica(B) − metrica(A)``. Así se comprueba si la
    degradación observada depende de la firma fisiológica concreta o aparecería
    con cualquier asignación de signos.
    """
    arrays_a = _permutation_arrays(rows_a)
    arrays_b = _permutation_arrays(rows_b)
    if arrays_a is None or arrays_b is None:
        return {
            "available": False,
            "condition_a": condition_a,
            "condition_b": condition_b,
            "n_pairs_a": 0 if arrays_a is None else arrays_a["n_pairs"],
            "n_pairs_b": 0 if arrays_b is None else arrays_b["n_pairs"],
        }
    metrics = arrays_a["metrics"]
    sign_table = np.asarray(
        [sign_of(metric, PRIMARY_FEATURES) for metric in metrics], dtype=int
    )
    observed_a = _permutation_arrays_stats(arrays_a, sign_table)
    observed_b = _permutation_arrays_stats(arrays_b, sign_table)
    observed = {
        "coherence_rate_a": observed_a[0],
        "coherence_rate_b": observed_b[0],
        "coherence_rate_contrast": (
            observed_b[0] - observed_a[0]
            if observed_a[0] is not None and observed_b[0] is not None
            else None
        ),
        "against_supported_share_a": observed_a[1],
        "against_supported_share_b": observed_b[1],
        "against_supported_share_contrast": (
            observed_b[1] - observed_a[1]
            if observed_a[1] is not None and observed_b[1] is not None
            else None
        ),
    }
    rng = np.random.default_rng(seed)
    output: dict[str, Any] = {
        "available": True,
        "condition_a": condition_a,
        "condition_b": condition_b,
        "n_pairs_a": arrays_a["n_pairs"],
        "n_pairs_b": arrays_b["n_pairs"],
        "n_supported_a": arrays_a["n_supported"],
        "n_supported_b": arrays_b["n_supported"],
        "observed": observed,
        "permutations": int(permutations),
        "schemes": {},
    }
    for scheme in ("permute", "flip"):
        null_coherence: list[float] = []
        null_against: list[float] = []
        for _ in range(permutations):
            if scheme == "permute":
                signs = rng.permutation(sign_table)
            else:
                signs = sign_table * rng.choice([-1, 1], size=sign_table.size)
            a = _permutation_arrays_stats(arrays_a, signs)
            b = _permutation_arrays_stats(arrays_b, signs)
            if a[0] is not None and b[0] is not None:
                null_coherence.append(b[0] - a[0])
            if a[1] is not None and b[1] is not None:
                null_against.append(b[1] - a[1])
        output["schemes"][scheme] = {
            "coherence_rate_contrast": _p_values(
                null_coherence, observed["coherence_rate_contrast"]
            ),
            "against_supported_share_contrast": _p_values(
                null_against, observed["against_supported_share_contrast"]
            ),
        }
    return output


def sign_permutation_test(
    rows: Sequence[Mapping[str, Any]],
    *,
    permutations: int = 2000,
    seed: int = 12345,
) -> dict[str, Any]:
    """Nulo que conserva claims y decisiones y permuta la tabla de signos.

    Se hacen dos esquemas: ``permute`` (permuta los 12 signos verdaderos entre
    las features, conservando 10 positivos y 2 negativos) y ``flip`` (voltea
    cada signo con probabilidad 1/2). El primero es el primario; el segundo
    comprueba que el resultado no depende de conservar el número de negativos.
    """
    usable = [
        row
        for row in rows
        if row.get("side") in {"stress", "non-stress"}
        and row.get("true_sign")
        and row.get("metric") in PRIMARY_FEATURES
    ]
    if not usable:
        return {"available": False, "n_pairs": 0}
    metrics = sorted(PRIMARY_FEATURES)
    metric_to_index = {metric: index for index, metric in enumerate(metrics)}
    sign_table = np.asarray([sign_of(metric, PRIMARY_FEATURES) for metric in metrics], dtype=int)
    metric_index = np.asarray([metric_to_index[str(row["metric"])] for row in usable], dtype=int)
    declared = np.asarray([int(row["declared_sign"]) for row in usable], dtype=int)
    is_stress = np.asarray([row["side"] == "stress" for row in usable], dtype=bool)
    supported = np.asarray([bool(row.get("supported")) for row in usable], dtype=bool)

    observed = _permutation_stats(
        sign_vector=sign_table,
        metric_index=metric_index,
        declared=declared,
        is_stress=is_stress,
        supported=supported,
    )
    rng = np.random.default_rng(seed)
    results: dict[str, Any] = {
        "available": True,
        "n_pairs": len(usable),
        "n_supported": int(supported.sum()),
        "observed_coherence_rate": observed[0],
        "observed_against_supported_share": observed[1],
        "observed_coherence_denominator": observed[2],
        "permutations": int(permutations),
        "schemes": {},
    }
    for scheme in ("permute", "flip"):
        null_coherence: list[float] = []
        null_against: list[float] = []
        for _ in range(permutations):
            if scheme == "permute":
                signs = rng.permutation(sign_table)
            else:
                signs = sign_table * rng.choice([-1, 1], size=sign_table.size)
            coherence_rate, against_share, _decided, _n_supported, _against = _permutation_stats(
                sign_vector=signs,
                metric_index=metric_index,
                declared=declared,
                is_stress=is_stress,
                supported=supported,
            )
            if coherence_rate is not None:
                null_coherence.append(coherence_rate)
            if against_share is not None:
                null_against.append(against_share)
        results["schemes"][scheme] = {
            "coherence_rate": _p_values(null_coherence, observed[0]),
            "against_supported_share": _p_values(null_against, observed[1]),
        }
    return results


# ---------------------------------------------------------------------------
# Cotas de Manski de suficiencia
# ---------------------------------------------------------------------------


def sufficiency_bounds(report: Mapping[str, Any]) -> dict[str, Any]:
    """Cotas de Manski para el hueco ``cited − random``.

    El denominador es el número de ventanas **con objetivo** (publicadas,
    válidas y con decisión publicada no nula), no el de ventanas usables. Cada
    abstención de un brazo se cuenta una vez como fallo (cota inferior) y otra
    como acierto (cota superior); las salidas inválidas de una rama se cuentan
    como fallo en ambas. Si el intervalo del hueco no contiene el cero, el
    signo del efecto es robusto a la abstención asimétrica.
    """
    out: dict[str, Any] = {
        "model": report.get("model"),
        "conditions": {},
    }
    for condition, metrics in report.get("metrics", {}).items():
        n_published = int(metrics.get("n_published") or 0)
        n_invalid = int(metrics.get("n_published_invalid") or 0)
        n_abstain_published = int(metrics.get("n_published_abstain") or 0)
        n_missing = int(metrics.get("n_missing_branch") or 0)
        n_target = max(0, n_published - n_invalid - n_abstain_published - n_missing)
        cited = metrics.get("agreement_cited", {})
        random = metrics.get("agreement_random", {})
        hits_cited = int(cited.get("hits") or 0)
        hits_random = int(random.get("hits") or 0)
        abstain_cited = int(metrics.get("n_abstain_cited") or 0)
        abstain_random = int(metrics.get("n_abstain_random") or 0)
        if n_target <= 0:
            out["conditions"][condition] = {
                "n_published": n_published,
                "n_target": n_target,
                "available": False,
            }
            continue
        cited_lower = hits_cited / n_target
        cited_upper = (hits_cited + abstain_cited) / n_target
        random_lower = hits_random / n_target
        random_upper = (hits_random + abstain_random) / n_target
        gap_lower = cited_lower - random_upper
        gap_upper = cited_upper - random_lower
        point_gap = metrics.get("sufficiency_gap", {})
        out["conditions"][condition] = {
            "available": True,
            "n_published": n_published,
            "n_invalid": n_invalid,
            "n_published_abstain": n_abstain_published,
            "n_missing_branch": n_missing,
            "n_target": n_target,
            "n_usable_reported": metrics.get("n_usable"),
            "hits_cited": hits_cited,
            "hits_random": hits_random,
            "abstain_cited": abstain_cited,
            "abstain_random": abstain_random,
            "cited_lower": cited_lower,
            "cited_upper": cited_upper,
            "random_lower": random_lower,
            "random_upper": random_upper,
            "gap_lower": gap_lower,
            "gap_upper": gap_upper,
            "includes_zero": gap_lower <= 0.0 <= gap_upper,
            "robust_positive": gap_lower > 0.0,
            "robust_negative": gap_upper < 0.0,
            "point_gap": point_gap.get("value"),
            "point_gap_ci95": point_gap.get("bootstrap", {}).get("ci95"),
            "point_gap_includes_zero": point_gap.get("bootstrap", {}).get("includes_zero"),
        }
    return out


# ---------------------------------------------------------------------------
# Estabilidad por repetición
# ---------------------------------------------------------------------------


def repetition_stability(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Agrega C5 por repetición y mide la dispersión intrasujeto/intraventana."""
    by_rep: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        by_rep[int(row.get("repetition", 0) or 0)].append(row)
    reps = sorted(by_rep)
    per_rep = {
        str(rep): aggregate_rows(by_rep[rep]) for rep in reps
    }
    # Sujetos con todas las repeticiones.
    subject_values: dict[str, dict[int, float]] = defaultdict(dict)
    for rep in reps:
        for subject, block in _subject_metric(
            by_rep[rep], "C5_total_both", metric="against_supported_share"
        ).items():
            subject_values[subject][rep] = block["value"]
    complete_subjects = {
        subject: values
        for subject, values in subject_values.items()
        if len(values) == len(reps)
    }
    within_sd = []
    within_range = []
    for values in complete_subjects.values():
        sample = np.asarray([values[rep] for rep in reps], dtype=float)
        within_sd.append(float(sample.std(ddof=1)) if sample.size > 1 else float("nan"))
        within_range.append(float(sample.max() - sample.min()))
    # Ventanas con las tres repeticiones.
    window_values: dict[tuple[Any, ...], dict[int, int]] = defaultdict(dict)
    for rep in reps:
        grouped: dict[tuple[Any, ...], list[Mapping[str, Any]]] = defaultdict(list)
        for row in by_rep[rep]:
            # La clave de ventana de ``build_claim_rows`` incluye la repetición;
            # para medir estabilidad hay que quitarla y emparejar la misma
            # ventana entre repeticiones.
            key = (row.get("subject"), row.get("condition"), row.get("window_id"))
            grouped[key].append(row)
        for key, window_rows in grouped.items():
            window_values[key][rep] = sum(
                1 for row in window_rows if row.get("against_supported")
            )
    complete_windows = {
        key: values for key, values in window_values.items() if len(values) == len(reps)
    }
    any_against = sum(
        1 for values in complete_windows.values() if any(value > 0 for value in values.values())
    )
    all_against = sum(
        1 for values in complete_windows.values() if all(value > 0 for value in values.values())
    )
    return {
        "repetitions": reps,
        "per_repetition": per_rep,
        "n_subjects_complete": len(complete_subjects),
        "mean_within_subject_sd": _mean(within_sd),
        "max_within_subject_range": max(within_range) if within_range else None,
        "aggregate_against_min": min(
            (per_rep[str(rep)]["against_supported_share"] for rep in reps
             if per_rep[str(rep)]["against_supported_share"] is not None),
            default=None,
        ),
        "aggregate_against_max": max(
            (per_rep[str(rep)]["against_supported_share"] for rep in reps
             if per_rep[str(rep)]["against_supported_share"] is not None),
            default=None,
        ),
        "n_windows_complete": len(complete_windows),
        "share_windows_any_against": (
            any_against / len(complete_windows) if complete_windows else None
        ),
        "share_windows_all_against": (
            all_against / len(complete_windows) if complete_windows else None
        ),
        "per_subject": {
            subject: {str(rep): values.get(rep) for rep in reps}
            for subject, values in sorted(complete_subjects.items())
        },
    }


# ---------------------------------------------------------------------------
# Orquestación
# ---------------------------------------------------------------------------


def _arm_block(
    spec: Mapping[str, Any],
    labels: Mapping[str, str],
    *,
    conditions: Sequence[str],
    permutations: int,
    interaction: bool,
    seed: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    records = _load_arm_records(spec, labels, conditions)
    rows, meta = build_claim_rows(
        records,
        labels,
        arm_id=str(spec["id"]),
        model=str(spec["model"]),
        representation=str(spec["representation"]),
    )
    block: dict[str, Any] = {
        "id": spec["id"],
        "model": spec["model"],
        "representation": spec["representation"],
        "degradation_dir": str(spec["dir"]),
        "meta": meta,
        "conditions": {},
    }
    block["decision_claim_table"] = {}
    for condition in conditions:
        condition_rows = [row for row in rows if row.get("condition") == condition]
        block["conditions"][condition] = {
            subset: aggregate_rows(_subset_rows(condition_rows, subset))
            for subset in SUBSETS
        }
        block["decision_claim_table"][condition] = decision_claim_table(condition_rows)
    block["sign_permutation"] = {}
    for condition in conditions:
        if condition not in PERMUTATION_CONDITIONS:
            continue
        block["sign_permutation"][condition] = {}
        for subset in PERMUTATION_SUBSETS:
            condition_rows = _subset_rows(
                [row for row in rows if row.get("condition") == condition], subset
            )
            block["sign_permutation"][condition][subset] = sign_permutation_test(
                condition_rows, permutations=permutations, seed=seed
            )
    block["sign_permutation_contrast"] = {}
    for pair in (("C0_clean", "C4_total_eda"), ("C0_clean", "C5_total_both")):
        pair_key = f"{pair[0]}->{pair[1]}"
        block["sign_permutation_contrast"][pair_key] = {}
        for subset in PERMUTATION_SUBSETS:
            rows_a = _subset_rows(
                [row for row in rows if row.get("condition") == pair[0]], subset
            )
            rows_b = _subset_rows(
                [row for row in rows if row.get("condition") == pair[1]], subset
            )
            block["sign_permutation_contrast"][pair_key][subset] = (
                sign_permutation_contrast(
                    rows_a,
                    rows_b,
                    condition_a=pair[0],
                    condition_b=pair[1],
                    permutations=permutations,
                    seed=seed,
                )
            )
    return block, rows


def run(
    *,
    arms: Sequence[Mapping[str, Any]],
    labels: Mapping[str, str],
    conditions: Sequence[str],
    permutations: int,
    repetition_arms: Sequence[Mapping[str, Any]],
    sufficiency_reports: Mapping[str, Path],
    seed: int,
    interaction_models: Mapping[str, tuple[str, str]] | None = None,
    extension: str | None = None,
) -> dict[str, Any]:
    report: dict[str, Any] = {
        "kind": "h5_robustness/1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "description": (
            "Blindaje de H5: constructo del no-estres, contraste modelo x "
            "condicion e interaccion descriptiva, nulo de firma, cotas de "
            "suficiencia y estabilidad por repeticion."
        ),
        "scope": "extension" if extension else "primary",
        "extension": extension,
        "conditions": list(conditions),
        "permutations": int(permutations),
        "seed": int(seed),
        "arms": {},
        "interactions": {},
        "model_contrasts": {},
        "sufficiency_bounds": {},
        "repetition_stability": {},
        "confirmatory_table": [],
    }
    rows_by_arm: dict[str, list[dict[str, Any]]] = {}
    for spec in arms:
        block, rows = _arm_block(
            spec,
            labels,
            conditions=conditions,
            permutations=permutations,
            interaction=False,
            seed=seed,
        )
        report["arms"][block["id"]] = block
        rows_by_arm[block["id"]] = rows

    # Interacciones representación × condición dentro de cada modelo.
    model_arms = dict(
        interaction_models
        if interaction_models is not None
        else PRIMARY_MODEL_ARMS
    )
    for model, (num_id, text_id) in model_arms.items():
        if num_id not in rows_by_arm or text_id not in rows_by_arm:
            continue
        for metric in ("against_supported_share", "coherence_rate"):
            for subset in ("full", "stress_vs_baseline"):
                key = f"{model}|{metric}|{subset}"
                report["interactions"][key] = interaction_contrast(
                    rows_by_arm[num_id],
                    rows_by_arm[text_id],
                    model=model,
                    metric=metric,
                    subset=subset,
                    seed=seed,
                )

    # Interacciones modelo × condición dentro de cada representación.
    model_pairs = {
        "numeric": ("7b-num", "14b-num"),
        "text": ("7b-text", "14b-text"),
    }
    for representation, (left_id, right_id) in model_pairs.items():
        if left_id not in rows_by_arm or right_id not in rows_by_arm:
            continue
        for metric in ("against_supported_share", "coherence_rate"):
            for subset in ("full", "stress_vs_baseline"):
                key = f"{representation}|{metric}|{subset}"
                report["model_contrasts"][key] = model_contrast(
                    rows_by_arm[left_id],
                    rows_by_arm[right_id],
                    left_model="qwen2.5:7b",
                    right_model="qwen3:14b",
                    representation=representation,
                    metric=metric,
                    subset=subset,
                    seed=seed,
                )

    # Suficiencia: cotas de Manski.
    for model, path in sufficiency_reports.items():
        if path.is_file():
            report["sufficiency_bounds"][model] = sufficiency_bounds(
                json.loads(path.read_text(encoding="utf-8"))
            )
        else:
            report["sufficiency_bounds"][model] = {"available": False, "path": str(path)}

    # Estabilidad por repetición.
    for spec in repetition_arms:
        try:
            records = _load_arm_records(spec, labels, ("C5_total_both",))
        except FileNotFoundError:
            report["repetition_stability"][str(spec["id"])] = {
                "available": False,
                "degradation_dir": str(spec["dir"]),
            }
            continue
        rows, meta = build_claim_rows(
            records,
            labels,
            arm_id=str(spec["id"]),
            model=str(spec["model"]),
            representation=str(spec["representation"]),
        )
        report["repetition_stability"][str(spec["id"])] = {
            "available": True,
            "model": spec["model"],
            "representation": spec["representation"],
            "degradation_dir": str(spec["dir"]),
            "meta": meta,
            **repetition_stability(rows),
        }

    report["confirmatory_table"] = _confirmatory_table(report)
    return report


def _confirmatory_table(report: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Tabla explícita de qué es confirmatorio y qué es blindaje exploratorio."""
    return [
        {
            "analysis": (
                "RQ2 primaria: contraste modelo × condición en coherencia "
                "(14b−7b, C0→C5; numérico y textual)"
            ),
            "status": "confirmatoria",
            "source": (
                "docs/h5_robustez.md §3.2; docs/h5_relevancia.md §6.1; "
                "paper §3.2"
            ),
            "note": (
                "Familia de dos contrastes (uno por representación) con Holm; "
                "decisión de diseño 2026-12-25."
            ),
        },
        {
            "analysis": "Trayectoria por brazo (coherencia y contrarias C0→C5)",
            "status": "descriptiva",
            "source": "docs/h5_robustez.md §3.1; paper §4",
            "note": "Celdas por condición sin corrección como pruebas independientes.",
        },
        {
            "analysis": "Constructo: stress vs baseline (sin amusement)",
            "status": "exploratoria (blindaje)",
            "source": "este informe",
            "note": "Comprueba que el resultado no depende de amusement en no-estrés.",
        },
        {
            "analysis": "Interacción representación × condición",
            "status": "descriptiva",
            "source": "este informe",
            "note": (
                "Contraste intrasujeto textual−numérico con bootstrap, Wilcoxon "
                "y permutación de signos; no entra en Holm."
            ),
        },
        {
            "analysis": "Nulo de firma por permutación",
            "status": "exploratoria (blindaje)",
            "source": "este informe",
            "note": "Conserva claims y decisiones; aleatoriza la tabla de signos.",
        },
        {
            "analysis": "Cotas de Manski de suficiencia",
            "status": "exploratoria (blindaje)",
            "source": "este informe; datos de docs/h5_suficiencia.md §12",
            "note": "Acota la abstención asimétrica de cited/random.",
        },
        {
            "analysis": "Estabilidad por repetición (rep3, C5)",
            "status": "exploratoria (blindaje)",
            "source": "este informe",
            "note": "Mide dispersión entre repeticiones del mismo prompt.",
        },
    ]


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Blindaje de H5 sobre corpus ya generados: constructo, interacción, "
            "nulo de firma, cotas de suficiencia y repeticiones."
        )
    )
    parser.add_argument(
        "--output",
        default=None,
        help=(
            "JSON de salida. Por defecto h5_robustness.json en el análisis "
            "primario y h5_robustness_gemma2_27b.json en la extensión."
        ),
    )
    parser.add_argument(
        "--extension",
        choices=("gemma2:27b",),
        default=None,
        help=(
            "Análisis de la extensión de RQ2 a una segunda familia: solo "
            "gemma2:27b (numérico/textual) en C0/C4/C5."
        ),
    )
    parser.add_argument(
        "--permutations",
        type=int,
        default=2000,
        help="Permutaciones del nulo de firma (por celda).",
    )
    parser.add_argument("--seed", type=int, default=12345, help="Semilla reproducible.")
    parser.add_argument(
        "--skip-repetitions",
        action="store_true",
        help="No analizar los corpus rep3.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    labels = load_labels()
    if args.extension:
        arms = _extension_arms(args.extension)
        model_arms = {args.extension: EXTENSION_MODEL_ARMS[args.extension]}
        conditions = EXTENSION_CONDITIONS
        repetition_arms: Sequence[Mapping[str, Any]] = []
        sufficiency_reports: Mapping[str, Path] = {}
    else:
        arms = _default_arms()
        model_arms = None
        conditions = DEFAULT_CONDITIONS
        repetition_arms = (
            [] if args.skip_repetitions else _default_repetition_arms()
        )
        sufficiency_reports = SUFFICIENCY_REPORTS
    report = run(
        arms=arms,
        labels=labels,
        conditions=conditions,
        permutations=args.permutations,
        repetition_arms=repetition_arms,
        sufficiency_reports=sufficiency_reports,
        seed=args.seed,
        interaction_models=model_arms,
        extension=args.extension,
    )
    output = Path(args.output) if args.output else PHASE2 / (
        "h5_robustness_gemma2_27b.json" if args.extension else "h5_robustness.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )
    print(f"Escrito {output}")
    # Resumen mínimo en consola.
    for arm_id, arm in report["arms"].items():
        c0 = arm["conditions"].get("C0_clean", {}).get("full", {})
        c5 = arm["conditions"].get("C5_total_both", {}).get("full", {})
        print(
            f"{arm_id:>10}  C0 coh={c0.get('coherence_rate')}  "
            f"C5 coh={c5.get('coherence_rate')}  "
            f"C5 contra={c5.get('against_supported_share')}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
