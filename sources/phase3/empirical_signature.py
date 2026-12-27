"""Patrón empírico de signos derivado de ``C0`` (reformulación post-V1).

La firma preregistrada de H5 (``sources/phase3/signatures.py``) fija los signos
por literatura y mecanismo fisiológico. Este módulo construye la alternativa
**empírica** que se evalúa en ``docs/h5_firma_empirica.md``: para cada sujeto
de evaluación se derivan los signos únicamente con las ventanas limpias
(``C0_clean``) de los **sujetos de entrenamiento** y las etiquetas del endpoint
binario ``stress`` vs ``baseline``/``amusement`` (la variante primaria
``schmidt``; ``meditation`` queda fuera). Las decisiones del LLM no participan
en ningún paso.

La derivación es deliberadamente simple y reproducible: el signo de una feature
es el signo de la diferencia de medianas de ``z`` entre ventanas ``stress`` y
``non-stress`` en ``C0``. Si la diferencia es cero, la feature queda sin signo.
El módulo no altera ``signatures.py`` ni los informes publicados.
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from sources.phase3.signatures import NON_STRESS, STRESS

#: Etiquetas del endpoint binario primario (variante ``schmidt``).
STRESS_LABEL = "stress"
NON_STRESS_LABELS: frozenset[str] = frozenset({"baseline", "amusement"})

#: Condición limpia usada para derivar el patrón.
C0_CONDITION = "C0_clean"


def _median(values: Sequence[float]) -> float:
    return float(np.median(values)) if values else float("nan")


def _sign(value: float) -> int:
    if value != value or value == 0:  # NaN o empate
        return 0
    return 1 if value > 0 else -1


def derive_sign_table(
    rows_by_subject: Mapping[str, Mapping[str, Mapping[str, float | None]]],
    labels: Mapping[str, str],
    subjects: Iterable[str],
    features: Iterable[str],
    *,
    condition: str = C0_CONDITION,
) -> dict[str, Any]:
    """Deriva el signo empírico de cada feature con los sujetos indicados.

    Args:
        rows_by_subject: ``{sujeto: {window_id: {feature: z}}}`` de ``C0``.
        labels: etiqueta por ``window_id``.
        subjects: sujetos usados para derivar (en LOSO, los de entrenamiento).
        features: features que entran en la tabla.
        condition: condición documental (por defecto ``C0_clean``).

    Returns:
        Diccionario serializable con ``signs`` (``{feature: -1|0|+1}``),
        ``feature_rows`` con las medianas y la diferencia, y los recuentos de
        ventanas por lado.
    """
    names = sorted(set(features))
    observed: dict[str, dict[str, list[float]]] = {
        metric: {"stress": [], "non-stress": []} for metric in names
    }
    n_stress = 0
    n_non_stress = 0
    for subject in subjects:
        for window_id, row in rows_by_subject.get(subject, {}).items():
            label = labels.get(window_id)
            if label == STRESS_LABEL:
                side = "stress"
                n_stress += 1
            elif label in NON_STRESS_LABELS:
                side = "non-stress"
                n_non_stress += 1
            else:
                continue
            for metric in names:
                value = row.get(metric)
                if value is not None:
                    observed[metric][side].append(float(value))

    signs: dict[str, int] = {}
    rows: list[dict[str, Any]] = []
    for metric in names:
        z_stress = _median(observed[metric]["stress"])
        z_non_stress = _median(observed[metric]["non-stress"])
        difference = z_stress - z_non_stress
        sign = (
            0
            if np.isnan(z_stress) or np.isnan(z_non_stress)
            else _sign(difference)
        )
        signs[metric] = sign
        rows.append(
            {
                "metric": metric,
                "sign": sign,
                "z_stress": z_stress,
                "z_non_stress": z_non_stress,
                "difference": difference,
                "n_stress": len(observed[metric]["stress"]),
                "n_non_stress": len(observed[metric]["non-stress"]),
            }
        )

    return {
        "condition": condition,
        "features": names,
        "n_features": len(names),
        "n_stress_windows": int(n_stress),
        "n_non_stress_windows": int(n_non_stress),
        "signs": signs,
        "feature_rows": rows,
    }


def loso_sign_tables(
    rows_by_subject: Mapping[str, Mapping[str, Mapping[str, float | None]]],
    labels: Mapping[str, str],
    subjects: Iterable[str],
    features: Iterable[str],
    *,
    condition: str = C0_CONDITION,
) -> dict[str, Any]:
    """Tablas de signos por pliegue *leave-one-subject-out*.

    Para cada sujeto de evaluación ``j``, la tabla se calcula solo con los
    demás sujetos. Se devuelve además la tabla con todos los sujetos (solo para
    describir la estabilidad, nunca para evaluar respuestas del propio sujeto)
    y el recuento de pliegues que conservan el signo de la tabla completa.
    """
    ordered = list(dict.fromkeys(subjects))
    names = sorted(set(features))
    folds: dict[str, dict[str, Any]] = {}
    fold_signs: dict[str, dict[str, int]] = {}
    for held_out in ordered:
        training = [subject for subject in ordered if subject != held_out]
        result = derive_sign_table(
            rows_by_subject, labels, training, names, condition=condition
        )
        result["held_out"] = held_out
        result["training_subjects"] = training
        folds[held_out] = result
        fold_signs[held_out] = result["signs"]

    full = derive_sign_table(
        rows_by_subject, labels, ordered, names, condition=condition
    )
    stability: list[dict[str, Any]] = []
    for metric in names:
        full_sign = full["signs"].get(metric, 0)
        signs = [fold_signs[subject].get(metric, 0) for subject in ordered]
        same = sum(1 for sign in signs if sign == full_sign and full_sign != 0)
        nonzero = sum(1 for sign in signs if sign != 0)
        stability.append(
            {
                "metric": metric,
                "full_sign": full_sign,
                "fold_signs": signs,
                "n_same_as_full": same,
                "n_nonzero": nonzero,
                "n_folds": len(ordered),
                "stable": bool(ordered) and same == len(ordered),
            }
        )

    return {
        "features": names,
        "n_subjects": len(ordered),
        "full": full,
        "folds": folds,
        "stability": stability,
    }


def stable_features(loso_result: Mapping[str, Any]) -> frozenset[str]:
    """Features cuyo signo empírico es el mismo en todos los pliegues.

    ``loso_sign_tables`` marca ``stable`` cuando todos los pliegues conservan el
    signo de la tabla completa y este no es cero. El subconjunto resultante se
    usa solo como sensibilidad; el primario conserva el conjunto completo con
    el signo de cada pliegue.
    """
    return frozenset(
        str(row["metric"])
        for row in loso_result.get("stability", [])
        if row.get("stable")
    )


def coherence_signatures(signs: Mapping[str, int]) -> dict[str, dict[str, int]]:
    """Traduce una tabla de signos al formato de ``response_coherence``.

    ``response_coherence`` en modo multiclase espera ``{clase: {feature: signo}}``
    y compara ``signo × dirección`` con cero. Para las dos clases binarias el
    patrón es el mismo con signo opuesto: una feature que sube en estrés baja
    en no-estrés.
    """
    stress = {metric: int(sign) for metric, sign in signs.items()}
    non_stress = {metric: -int(sign) for metric, sign in signs.items()}
    return {STRESS: stress, NON_STRESS: non_stress}
