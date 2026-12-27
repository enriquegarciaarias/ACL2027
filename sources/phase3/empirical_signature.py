"""Patrón empírico de signos derivado de ``C0`` (reformulación post-V1).

La firma preregistrada de H5 (``sources/phase3/signatures.py``) fija los signos
por literatura y mecanismo fisiológico. Este módulo construye la alternativa
**empírica** que se evalúa en ``docs/h5_firma_empirica.md``: para cada sujeto
de evaluación se derivan los signos únicamente con las ventanas limpias
(``C0_clean``) de los **sujetos de entrenamiento** y las etiquetas del endpoint
binario ``stress`` vs ``baseline``/``amusement`` (la variante primaria
``schmidt``; ``meditation`` queda fuera). Las decisiones del LLM no participan
en ningún paso.

La derivación v1 es deliberadamente simple y reproducible: el signo de una
feature es el signo de la diferencia de medianas pooled de ``z`` entre ventanas
``stress`` y ``non-stress`` en ``C0``. El protocolo v2 añade efecto por sujeto
con peso igual, Wilcoxon signed-rank y BH-FDR, con selección y firma dentro de
cada pliegue LOSO; es el patrón primario congelado en
``docs/h5_firma_empirica.md``. El módulo no altera ``signatures.py`` ni los
informes publicados.
"""

from __future__ import annotations

import math
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
from scipy.stats import wilcoxon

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


# ---------------------------------------------------------------------------
# Protocolo v2: efecto robusto por sujeto, FDR y LOSO anidado
# ---------------------------------------------------------------------------


def bh_fdr(pvalues: Sequence[float]) -> list[float]:
    """Ajuste Benjamini-Hochberg (q-valores) preservando el orden de entrada."""
    values = np.asarray([float(value) for value in pvalues], dtype=float)
    if values.size == 0:
        return []
    values = np.clip(np.nan_to_num(values, nan=1.0), 0.0, 1.0)
    order = np.argsort(values)
    ranked = values[order] * values.size / (np.arange(values.size) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    qvalues = np.empty(values.size, dtype=float)
    qvalues[order] = np.clip(ranked, 0.0, 1.0)
    return [float(value) for value in qvalues]


def _finite(value: Any) -> bool:
    if value is None:
        return False
    try:
        return bool(np.isfinite(float(value)))
    except (TypeError, ValueError):
        return False


def per_subject_effects(
    rows_by_subject: Mapping[str, Mapping[str, Mapping[str, float | None]]],
    labels: Mapping[str, str],
    subjects: Iterable[str],
    features: Iterable[str],
) -> dict[str, Any]:
    """Diferencia de medianas ``stress - non-stress`` dentro de cada sujeto.

    Solo entran ventanas ``stress`` y las clases ``non-stress`` del endpoint
    binario primario (``baseline`` y ``amusement``); ``meditation`` queda fuera.
    Una feature con menos de una ventana por lado en un sujeto queda ``NaN``.
    """
    ordered = list(dict.fromkeys(subjects))
    names = sorted(set(features))
    effects: dict[str, dict[str, float]] = {}
    for subject in ordered:
        per_metric: dict[str, float] = {}
        for metric in names:
            stress_values: list[float] = []
            non_stress_values: list[float] = []
            for window_id, row in rows_by_subject.get(subject, {}).items():
                label = labels.get(window_id)
                value = row.get(metric)
                if not _finite(value):
                    continue
                if label == STRESS_LABEL:
                    stress_values.append(float(value))
                elif label in NON_STRESS_LABELS:
                    non_stress_values.append(float(value))
            if stress_values and non_stress_values:
                per_metric[metric] = float(
                    np.median(stress_values) - np.median(non_stress_values)
                )
            else:
                per_metric[metric] = float("nan")
        effects[subject] = per_metric
    return {"subjects": ordered, "features": names, "effects": effects}


def derive_subject_equal_table(
    rows_by_subject: Mapping[str, Mapping[str, Mapping[str, float | None]]],
    labels: Mapping[str, str],
    subjects: Iterable[str],
    features: Iterable[str],
    *,
    alpha: float = 0.05,
    min_availability_fraction: float = 0.5,
    apply_fdr: bool = True,
    condition: str = C0_CONDITION,
) -> dict[str, Any]:
    """Patrón empírico con sujetos igualmente ponderados y test pareado.

    Para cada feature se calcula el efecto por sujeto (diferencia de medianas
    de ``z``), se agrega con la mediana entre sujetos y se contrasta con un
    Wilcoxon signed-rank bilateral sobre esos efectos. Los q-valores son
    Benjamini-Hochberg sobre las features evaluadas. Una feature se selecciona
    si hay disponibilidad suficiente (al menos ``min_availability_fraction`` de
    los sujetos), el signo agregado no es cero y, si ``apply_fdr``, ``q <
    alpha``. El signo es el del efecto mediano agregado.
    """
    effects_block = per_subject_effects(
        rows_by_subject, labels, subjects, features
    )
    ordered = effects_block["subjects"]
    names = effects_block["features"]
    effects = effects_block["effects"]
    min_available = max(2, int(math.ceil(min_availability_fraction * len(ordered))))

    rows: list[dict[str, Any]] = []
    pvalues: list[float] = []
    for metric in names:
        values = np.asarray(
            [
                float(effects[subject][metric])
                for subject in ordered
                if _finite(effects[subject][metric])
            ],
            dtype=float,
        )
        if values.size >= 2 and not np.allclose(values, 0.0):
            try:
                p_value = float(wilcoxon(values).pvalue)
            except ValueError:
                p_value = 1.0
        else:
            p_value = 1.0
        aggregate = float(np.median(values)) if values.size else float("nan")
        sign = _sign(aggregate) if values.size else 0
        non_tied = values[values != 0]
        matched = int((non_tied * sign > 0).sum()) if sign else 0
        sign_consistency = (
            float(matched / non_tied.size) if non_tied.size and sign else 0.0
        )
        strict_matched = int((values * sign > 0).sum()) if sign else 0
        strict_consistency = (
            float(strict_matched / values.size) if values.size and sign else 0.0
        )
        pvalues.append(p_value)
        rows.append(
            {
                "metric": metric,
                "n_available": int(values.size),
                "median_effect": aggregate,
                "sign": int(sign),
                "sign_consistency": sign_consistency,
                "sign_consistency_strict": strict_consistency,
                "p_value": p_value,
                "effects": {
                    subject: float(effects[subject][metric]) for subject in ordered
                },
            }
        )

    qvalues = bh_fdr(pvalues)
    signs: dict[str, int] = {}
    for row, q_value in zip(rows, qvalues):
        row["q_value"] = float(q_value)
        row["selected"] = bool(
            row["n_available"] >= min_available
            and row["sign"] != 0
            and (not apply_fdr or row["q_value"] < alpha)
        )
        if row["selected"]:
            signs[str(row["metric"])] = int(row["sign"])

    return {
        "condition": condition,
        "features": names,
        "n_features": len(names),
        "n_subjects": len(ordered),
        "subjects": ordered,
        "alpha": float(alpha),
        "min_availability_fraction": float(min_availability_fraction),
        "min_available_subjects": int(min_available),
        "apply_fdr": bool(apply_fdr),
        "n_selected": len(signs),
        "signs": signs,
        "feature_rows": rows,
    }


def loso_subject_equal_patterns(
    rows_by_subject: Mapping[str, Mapping[str, Mapping[str, float | None]]],
    labels: Mapping[str, str],
    subjects: Iterable[str],
    features: Iterable[str],
    *,
    alpha: float = 0.05,
    min_availability_fraction: float = 0.5,
    apply_fdr: bool = True,
    condition: str = C0_CONDITION,
) -> dict[str, Any]:
    """Patrón v2 por LOSO: cada pliegue selecciona y firma con train solamente."""
    ordered = list(dict.fromkeys(subjects))
    names = sorted(set(features))
    folds: dict[str, dict[str, Any]] = {}
    for held_out in ordered:
        training = [subject for subject in ordered if subject != held_out]
        result = derive_subject_equal_table(
            rows_by_subject,
            labels,
            training,
            names,
            alpha=alpha,
            min_availability_fraction=min_availability_fraction,
            apply_fdr=apply_fdr,
            condition=condition,
        )
        result["held_out"] = held_out
        result["training_subjects"] = training
        folds[held_out] = result

    full = derive_subject_equal_table(
        rows_by_subject,
        labels,
        ordered,
        names,
        alpha=alpha,
        min_availability_fraction=min_availability_fraction,
        apply_fdr=apply_fdr,
        condition=condition,
    )

    frequency: list[dict[str, Any]] = []
    for metric in names:
        selected_in = [
            subject
            for subject in ordered
            if metric in folds[subject]["signs"]
        ]
        signs = [
            int(folds[subject]["signs"].get(metric, 0)) for subject in ordered
        ]
        full_sign = int(full["signs"].get(metric, 0))
        nonzero_signs = [sign for sign in signs if sign != 0]
        frequency.append(
            {
                "metric": metric,
                "full_sign": full_sign,
                "n_selected_folds": len(selected_in),
                "n_folds": len(ordered),
                "selected_in": selected_in,
                "fold_signs": signs,
                "sign_agreement_with_full": float(
                    sum(1 for sign in nonzero_signs if sign == full_sign)
                    / len(nonzero_signs)
                )
                if nonzero_signs and full_sign
                else 0.0,
                "selected_in_all_folds": bool(ordered and len(selected_in) == len(ordered)),
            }
        )

    return {
        "features": names,
        "n_subjects": len(ordered),
        "alpha": float(alpha),
        "min_availability_fraction": float(min_availability_fraction),
        "apply_fdr": bool(apply_fdr),
        "full": full,
        "folds": folds,
        "selection_frequency": frequency,
    }


def fold_sign_map(loso_result: Mapping[str, Any]) -> dict[str, dict[str, int]]:
    """Mapa ``{sujeto: {feature: signo}}`` con 0 para features no seleccionadas."""
    names = list(loso_result.get("features", []))
    return {
        subject: {
            metric: int(fold.get("signs", {}).get(metric, 0))
            for metric in names
        }
        for subject, fold in (loso_result.get("folds") or {}).items()
    }


def permutation_null_selection(
    rows_by_subject: Mapping[str, Mapping[str, Mapping[str, float | None]]],
    labels: Mapping[str, str],
    subjects: Iterable[str],
    features: Iterable[str],
    *,
    n_permutations: int = 200,
    alpha: float = 0.05,
    min_availability_fraction: float = 0.5,
    seed: int = 42,
) -> dict[str, Any]:
    """Nulo de selección permutando etiquetas dentro de cada sujeto.

    Conserva el número de ventanas por clase y sujeto y destruye la asociación
    feature-estrés. Devuelve el resumen del número de features seleccionadas.
    """
    ordered = list(dict.fromkeys(subjects))
    names = sorted(set(features))
    rng = np.random.default_rng(seed)
    eligible: dict[str, list[str]] = {}
    for subject in ordered:
        windows = [
            window_id
            for window_id in rows_by_subject.get(subject, {})
            if labels.get(window_id) == STRESS_LABEL
            or labels.get(window_id) in NON_STRESS_LABELS
        ]
        eligible[subject] = windows
    counts: list[int] = []
    for _ in range(int(n_permutations)):
        permuted = dict(labels)
        for subject in ordered:
            windows = eligible[subject]
            if len(windows) < 2:
                continue
            original = [labels.get(window_id) for window_id in windows]
            shuffled = list(original)
            rng.shuffle(shuffled)
            for window_id, label in zip(windows, shuffled):
                permuted[window_id] = str(label)
        result = derive_subject_equal_table(
            rows_by_subject,
            permuted,
            ordered,
            names,
            alpha=alpha,
            min_availability_fraction=min_availability_fraction,
            apply_fdr=True,
        )
        counts.append(int(result["n_selected"]))
    array = np.asarray(counts, dtype=float)
    return {
        "n_permutations": int(n_permutations),
        "seed": int(seed),
        "alpha": float(alpha),
        "selected_count_mean": float(array.mean()) if array.size else 0.0,
        "selected_count_median": float(np.median(array)) if array.size else 0.0,
        "selected_count_p95": float(np.percentile(array, 95)) if array.size else 0.0,
        "selected_count_max": int(array.max()) if array.size else 0,
        "selected_counts": counts,
    }
