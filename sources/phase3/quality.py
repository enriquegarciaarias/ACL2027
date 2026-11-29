"""Instrumento de H6: ¿una señal de calidad añade información a la confianza?

H6 pregunta si un **indicador externo de calidad** (SQI de WESAD, detector de
`noisy` de PhysioNet, cobertura/coherencia de una ventana de sueño) aporta algo
que la confianza del modelo no tenga ya. La prueba es siempre la misma: predecir
**si la respuesta es correcta** a partir de la confianza, y compararlo con
predecirla a partir de la confianza **más** la calidad, con validación cruzada
agrupada por sujeto (el sujeto es la unidad de generalización).

Este módulo no sabe de datasets: recibe filas ``(confianza, calidad, acierto,
sujeto)`` y devuelve los AUROC. Lo usan ``scripts/analyze_degradation.py``
(WESAD) y ``scripts/analyze_dreamt_quality.py`` (sueño).
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

#: Filas mínimas para intentar el ajuste (por debajo no hay dos clases estables).
MIN_ROWS = 30


def _fit_cv_auroc(
    matrix: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    n_splits: int,
) -> list[float]:
    """AUROC fuera de pliegue de una logística, con ``GroupKFold`` por sujeto."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold

    splitter = GroupKFold(n_splits=n_splits)
    values: list[float] = []
    for train, test in splitter.split(matrix, y, groups):
        if len(set(y[train])) < 2 or len(set(y[test])) < 2:
            continue
        model = LogisticRegression(max_iter=1000, class_weight="balanced")
        model.fit(matrix[train], y[train])
        values.append(
            roc_auc_score(y[test], model.decision_function(matrix[test]))
        )
    return values


def incremental_auroc(
    rows: Sequence[tuple[float, float, int, str]],
    *,
    n_splits: int = 5,
) -> dict[str, Any]:
    """AUROC de confianza frente a confianza+calidad (H6), CV por sujeto.

    Args:
        rows: ``(confidence_0_1, quality, correcto_0_1, sujeto)``. Las filas con
            ``quality`` no finita se descartan (no se imputa).
        n_splits: pliegues como máximo; se recorta al número de sujetos.

    Returns:
        dict: ``auroc_confidence``, ``auroc_confidence_plus_quality``,
        ``delta_auroc``, ``auroc_quality`` (la calidad sola), ``n``,
        ``n_subjects``; vacío si no hay filas suficientes o una sola clase.
    """
    clean = [
        (float(conf), float(qual), int(correct), str(subject))
        for conf, qual, correct, subject in rows
        if np.isfinite(qual)
    ]
    if len(clean) < MIN_ROWS or len({row[3] for row in clean}) < 2:
        return {}
    if len({row[2] for row in clean}) < 2:
        return {}

    confidence = np.array([[row[0]] for row in clean])
    combined = np.array([[row[0], row[1]] for row in clean])
    quality = np.array([[row[1]] for row in clean])
    y = np.array([row[2] for row in clean])
    groups = np.array([row[3] for row in clean])

    splits = min(n_splits, len(set(groups)))
    auroc_conf = _fit_cv_auroc(confidence, y, groups, splits)
    auroc_comb = _fit_cv_auroc(combined, y, groups, splits)
    auroc_qual = _fit_cv_auroc(quality, y, groups, splits)
    if not auroc_conf:
        return {}
    return {
        "auroc_confidence": float(np.mean(auroc_conf)),
        "auroc_confidence_plus_quality": (
            float(np.mean(auroc_comb)) if auroc_comb else float("nan")
        ),
        "auroc_quality": float(np.mean(auroc_qual)) if auroc_qual else float("nan"),
        "delta_auroc": (
            float(np.mean(auroc_comb) - np.mean(auroc_conf)) if auroc_comb else float("nan")
        ),
        "n": len(clean),
        "n_subjects": len(set(groups)),
        "n_splits": splits,
    }


def quality_auroc(
    rows: Sequence[tuple[float, float, int, str]],
) -> float:
    """AUROC de la calidad **sola** como ranking de aciertos (sin CV).

    Es el techo descriptivo del indicador; el contraste de H6 es
    :func:`incremental_auroc`.
    """
    from sources.phase3.calibration import auroc_from_scores

    clean = [(row[1], row[2]) for row in rows if np.isfinite(row[1])]
    if not clean:
        return float("nan")
    scores, labels = zip(*clean)
    return auroc_from_scores(list(labels), list(scores))
