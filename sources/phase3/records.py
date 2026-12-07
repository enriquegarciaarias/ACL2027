"""Métricas a nivel de registro para experimentos de Fase 2/3.

Funciones compartidas por los scripts de experimentación (``run_e12_pilot.py``,
``analyze_consistency.py``) para no duplicar el cálculo de accuracy, balanced
accuracy, AUROC, ECE, Brier y del subconjunto binario stress/baseline.

Un *registro* es un dict con al menos ``status``, ``decision`` y ``confidence``;
el emparejamiento con la etiqueta real se hace por identificador opaco de
ventana (``window_id_opaque``), nunca por el ID real.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Mapping, Sequence

import numpy as np

from sources.phase3.evaluator import (
    LABEL_ORDER,
    _compute_auroc_one_vs_rest,
    _compute_brier_score,
    _compute_ece,
)

#: Estados que no representan una respuesta usable. ``invalid_output`` es una
#: respuesta mal formada; ``timeout`` es la ausencia de respuesta. Ninguna de las
#: dos es una decisión: cuentan como error en ``acc*`` (denominador plano) pero
#: no inflan la accuracy sobre decididas.
UNUSABLE_STATUSES: frozenset[str] = frozenset({"invalid_output", "timeout"})


def _f1_from_counts(tp: int, fp: int, fn: int) -> float:
    """F1 de una clase a partir de sus conteos.

    ``tp``, ``fp`` y ``fn`` pueden incluir abstenciones/inválidas como ``fn``
    cuando la métrica se calcula con la abstención como error. Si no hay
    positivos verdaderos ni predichos, el denominador es cero y la clase vale
    0,0; el macro decide después si esa clase entra en el promedio.
    """
    denominator = 2 * tp + fp + fn
    return (2 * tp / denominator) if denominator else 0.0


def _class_f1_stats(
    rows: Sequence[Mapping[str, Any]],
    order: Sequence[str],
) -> dict[str, dict[str, float]]:
    """Precisión, recall y F1 por clase para un conjunto de filas.

    Una fila con verdad conocida y una predicción que no es su clase cuenta
    como ``fn`` para su clase. Si la predicción es una clase del espacio pero
    no la verdad, cuenta como ``fp`` para esa clase predicha. Las filas con
    verdad fuera de ``order`` se ignoran. Una salida inválida o un timeout
    nunca se interpreta como una clase predicha: solo suma un ``fn`` a la
    verdadera, igual que la abstención.
    """
    order_tuple = tuple(order)
    stats: dict[str, dict[str, float]] = {}
    for label in order_tuple:
        tp = fp = fn = support = 0
        for row in rows:
            truth = row["true_label"]
            if truth not in order_tuple:
                continue
            usable = row["status"] not in UNUSABLE_STATUSES
            predicted = row["predicted"] if usable else None
            if truth == label:
                support += 1
                if predicted == label:
                    tp += 1
                else:
                    fn += 1
            elif predicted == label:
                fp += 1
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        stats[label] = {
            "support": support,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": precision,
            "recall": recall,
            "f1": _f1_from_counts(tp, fp, fn),
        }
    return stats


def _macro_f1(
    per_class: Mapping[str, Mapping[str, float]],
    *,
    f1_key: str = "f1",
    support_key: str = "support",
) -> float:
    """Media macro de F1 sobre las clases con apoyo real.

    Las clases sin positivos verdaderos no se promedian: un ``0`` inventado
    bajaría el macro por una clase que la muestra no contiene. Si ninguna
    clase tiene apoyo, el resultado es ``nan``.
    """
    values = [
        float(entry[f1_key])
        for entry in per_class.values()
        if float(entry.get(support_key, 0.0)) > 0.0
    ]
    return float(np.mean(values)) if values else float("nan")


def evaluate_records(
    records: list[Mapping[str, Any]],
    label_by_opaque: Mapping[str, str],
    label_order: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Calcula métricas de clasificación sobre una lista de registros.

    Args:
        records: registros con ``status``, ``decision``, ``confidence`` y
            ``window_id_opaque``. Los registros sin etiqueta conocida se
            tratan como ``UNKNOWN`` (cuentan en el denominador de accuracy).
        label_by_opaque: mapping ``window_id_opaque -> etiqueta real``.
        label_order: orden de clases del espacio de decisión. Por defecto las
            cuatro clases afectivas de WESAD. La tarea de sueño pasa las suyas
            (``wake``/``n1``/``n2``/``rem``). El bloque ``binary``
            stress/baseline solo se calcula si ambas etiquetas están en el
            espacio.

    Returns:
        dict con recuentos, accuracy, balanced accuracy, abstención, AUROC por
        clase, ECE, Brier, matriz de confusión y métricas del subconjunto
        binario stress/baseline. Incluye además ``per_class`` con precisión,
        recall, F1 sobre decididas y F1 con la abstención como error, y los
        agregados ``macro_f1_decided`` / ``macro_f1_star``. Las etiquetas
        ``UNKNOWN`` se excluyen del macro y se cuentan en
        ``n_unknown_label``.
    """
    order: tuple[str, ...] = tuple(label_order) if label_order is not None else LABEL_ORDER
    rows = []
    for record in records:
        true_label = label_by_opaque.get(record.get("window_id_opaque", ""), "UNKNOWN")
        rows.append(
            {
                "true_label": true_label,
                "predicted": record.get("decision") or "",
                "confidence": record.get("confidence") or 0,
                "status": record.get("status") or "",
            }
        )
    valid = [r for r in rows if r["status"] not in UNUSABLE_STATUSES]
    abstain = [r for r in valid if r["predicted"] == "abstain"]
    decided = [r for r in valid if r["predicted"] != "abstain"]
    known = [r for r in rows if r["true_label"] in order]
    decided_known = [r for r in decided if r["true_label"] in order]
    per_class_star = _class_f1_stats(known, order)
    per_class_decided = _class_f1_stats(decided_known, order)
    per_class: dict[str, dict[str, float]] = {}
    for label in order:
        star = per_class_star[label]
        dec = per_class_decided[label]
        per_class[label] = {
            "support": star["support"],
            "support_decided": dec["support"],
            "tp": star["tp"],
            "fp": star["fp"],
            "fn": star["fn"],
            "precision": star["precision"],
            "recall": star["recall"],
            "f1_star": star["f1"],
            "f1_decided": dec["f1"],
        }
    macro_f1_star = _macro_f1(
        per_class, f1_key="f1_star", support_key="support"
    )
    macro_f1_decided = _macro_f1(
        per_class, f1_key="f1_decided", support_key="support_decided"
    )
    correct = sum(1 for r in decided if r["predicted"] == r["true_label"])
    accuracy = correct / len(decided) if decided else 0.0
    recalls = []
    for label in order:
        total = sum(1 for r in decided if r["true_label"] == label)
        hit = sum(
            1
            for r in decided
            if r["true_label"] == label and r["predicted"] == label
        )
        if total:
            recalls.append(hit / total)
    balanced = float(np.mean(recalls)) if recalls else 0.0
    y_true = [r["true_label"] for r in decided]
    y_probs = {
        c: [
            r["confidence"] / 100.0 if r["predicted"] == c else 0.0
            for r in decided
        ]
        for c in order
    }
    if decided:
        auroc = {
            c: _compute_auroc_one_vs_rest(y_true, y_probs, c) for c in order
        }
        ece = _compute_ece(
            y_true,
            [r["predicted"] for r in decided],
            [r["confidence"] / 100.0 for r in decided],
        )
        brier = _compute_brier_score(y_true, y_probs, order)
    else:
        auroc = {c: float("nan") for c in order}
        ece = float("nan")
        brier = float("nan")
    confusion = {
        tl: {
            pl: sum(
                1 for r in valid if r["true_label"] == tl and r["predicted"] == pl
            )
            for pl in list(order) + ["abstain"]
        }
        for tl in order
    }
    has_binary = {"stress", "baseline"} <= set(order)
    binary_rows = [
        r
        for r in decided
        if r["true_label"] in ("stress", "baseline")
        and r["predicted"] in ("stress", "baseline")
    ] if has_binary else []
    tp = sum(
        1
        for r in binary_rows
        if r["true_label"] == "stress" and r["predicted"] == "stress"
    )
    fn = sum(
        1
        for r in binary_rows
        if r["true_label"] == "stress" and r["predicted"] == "baseline"
    )
    tn = sum(
        1
        for r in binary_rows
        if r["true_label"] == "baseline" and r["predicted"] == "baseline"
    )
    fp = sum(
        1
        for r in binary_rows
        if r["true_label"] == "baseline" and r["predicted"] == "stress"
    )
    n_bin = len(binary_rows)
    binary = None if not has_binary else {
        "n": n_bin,
        "accuracy": (tp + tn) / n_bin if n_bin else 0.0,
        "precision_stress": tp / (tp + fp) if (tp + fp) else 0.0,
        "recall_stress": tp / (tp + fn) if (tp + fn) else 0.0,
        "balanced_accuracy": (
            (tp / (tp + fn) if (tp + fn) else 0.0)
            + (tn / (tn + fp) if (tn + fp) else 0.0)
        )
        / 2,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }
    return {
        "n": len(rows),
        "n_unknown_label": len(rows) - len(known),
        "n_valid": len(valid),
        "n_invalid": len(rows) - len(valid),
        "n_abstain": len(abstain),
        "n_decided": len(decided),
        "accuracy": accuracy,
        "balanced_accuracy": balanced,
        "macro_f1_decided": macro_f1_decided,
        "macro_f1_star": macro_f1_star,
        "per_class": per_class,
        "abstention_rate": len(abstain) / len(valid) if valid else 0.0,
        "auroc": auroc,
        "ece": ece,
        "brier": brier,
        "decisions": dict(Counter(r["predicted"] for r in valid)),
        "confusion": confusion,
        "binary": binary,
    }


def evaluate_binary_records(
    records: list[Mapping[str, Any]],
    label_by_opaque: Mapping[str, str],
    positive_label: str = "stress",
    negative_label: str = "non-stress",
    other_decisions_map: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Métricas del endpoint binario ``stress`` vs ``non-stress`` (P2).

    Convierte la etiqueta real de WESAD en binaria (``stress`` frente al resto:
    baseline, amusement, meditation) y evalúa las decisiones
    ``stress`` / ``non-stress`` / ``abstain``.

    La probabilidad de ``stress`` se deriva de la confianza del modelo:
    ``confidence/100`` si predijo ``stress`` y ``1 - confidence/100`` si predijo
    ``non-stress``. Así la confianza se usa como score ordenado para AUROC,
    Brier y ECE.

    Args:
        records: registros con ``status``, ``decision`` y ``confidence``.
        label_by_opaque: mapping ``window_id_opaque -> etiqueta real``.
        positive_label: etiqueta (real y predicha) de la clase positiva.
        negative_label: etiqueta de la clase negativa.
        other_decisions_map: mapeo opcional de decisiones fuera del conjunto
            binario a ``stress``/``non-stress`` (p. ej. para reinterpretar las
            respuestas del prompt de 4 clases: baseline, amusement y meditation
            → ``non-stress``). Si es ``None``, esas decisiones se ignoran.

    Returns:
        dict con recuentos, accuracy, balanced accuracy, precisión/recall/F1,
        cobertura, abstención, AUROC, Brier, ECE y matriz de confusión 2×3.
        ``f1_stress`` se mide sobre decididas (compatibilidad histórica);
        ``f1_stress_star``, ``f1_nonstress_star`` y ``f1_macro_star`` cuentan
        la abstención, las inválidas y los timeouts como error. Del mismo modo,
        ``recall_stress_star`` y ``recall_nonstress_star`` son los recalls por
        clase con la retirada como error —no la sensibilidad y la especificidad
        clínicas, que se miden sobre decididas— y su media es
        ``balanced_accuracy_star``, el ``bal*`` de H1 (recall macro).
    """

    def to_binary(true_label: str) -> str | None:
        if true_label == "UNKNOWN":
            return None
        return positive_label if true_label == positive_label else negative_label

    def normalize_prediction(predicted: str) -> str:
        if predicted in (positive_label, negative_label, "abstain"):
            return predicted
        if other_decisions_map and predicted in other_decisions_map:
            return other_decisions_map[predicted]
        return predicted

    rows = []
    n_unknown = 0
    for record in records:
        true_label = label_by_opaque.get(record.get("window_id_opaque", ""), "UNKNOWN")
        binary_label = to_binary(true_label)
        if binary_label is None:
            n_unknown += 1
            continue
        rows.append(
            {
                "true_label": binary_label,
                "predicted": normalize_prediction(record.get("decision") or ""),
                "confidence": float(record.get("confidence") or 0),
                "status": record.get("status") or "",
            }
        )

    valid = [r for r in rows if r["status"] not in UNUSABLE_STATUSES]
    abstain = [r for r in valid if r["predicted"] == "abstain"]
    decided = [
        r for r in valid if r["predicted"] in (positive_label, negative_label)
    ]
    binary_order = (positive_label, negative_label)
    per_class_star = _class_f1_stats(rows, binary_order)
    per_class_decided = _class_f1_stats(decided, binary_order)
    f1_macro_star = _macro_f1(
        per_class_star, f1_key="f1", support_key="support"
    )
    f1_macro_decided = _macro_f1(
        per_class_decided, f1_key="f1", support_key="support"
    )
    f1_stress_star = per_class_star[positive_label]["f1"]
    f1_nonstress_star = per_class_star[negative_label]["f1"]
    # Recalls por clase con la abstención, la salida inválida y el timeout como
    # FN de la clase verdadera. Su media es el ``bal*`` que H1 usa como métrica
    # primaria (recall macro); separarlas muestra si la pérdida es de la clase
    # positiva o de la negativa. No son la sensibilidad y la especificidad
    # clínicas, cuyo denominador son solo las decididas (``recall_stress`` y
    # ``specificity``).
    recall_stress_star = per_class_star[positive_label]["recall"]
    recall_nonstress_star = per_class_star[negative_label]["recall"]
    balanced_accuracy_star = (
        (recall_stress_star + recall_nonstress_star) / 2 if rows else 0.0
    )

    tp = sum(
        1
        for r in decided
        if r["true_label"] == positive_label and r["predicted"] == positive_label
    )
    fn = sum(
        1
        for r in decided
        if r["true_label"] == positive_label and r["predicted"] == negative_label
    )
    tn = sum(
        1
        for r in decided
        if r["true_label"] == negative_label and r["predicted"] == negative_label
    )
    fp = sum(
        1
        for r in decided
        if r["true_label"] == negative_label and r["predicted"] == positive_label
    )

    n = len(decided)
    accuracy = (tp + tn) / n if n else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    y_true = [r["true_label"] for r in decided]
    p_positive = [
        r["confidence"] / 100.0
        if r["predicted"] == positive_label
        else 1.0 - r["confidence"] / 100.0
        for r in decided
    ]
    auroc = _compute_auroc_one_vs_rest(
        y_true,
        {positive_label: p_positive, negative_label: [1.0 - p for p in p_positive]},
        positive_label,
    )
    brier = (
        sum(
            (p - (1.0 if t == positive_label else 0.0)) ** 2
            for p, t in zip(p_positive, y_true)
        )
        / n
        if n
        else float("nan")
    )
    ece = _compute_ece(
        y_true,
        [r["predicted"] for r in decided],
        [r["confidence"] / 100.0 for r in decided],
    )

    return {
        "n": len(rows),
        "n_unknown_label": n_unknown,
        "positive_label": positive_label,
        "negative_label": negative_label,
        "n_valid": len(valid),
        "n_invalid": len(rows) - len(valid),
        "n_abstain": len(abstain),
        "n_decided": n,
        "coverage": n / len(rows) if rows else 0.0,
        "abstention_rate": len(abstain) / len(valid) if valid else 0.0,
        "accuracy": accuracy,
        "balanced_accuracy": (recall + specificity) / 2 if n else 0.0,
        # ``bal*`` de H1: recall macro con la retirada como error.
        "balanced_accuracy_star": balanced_accuracy_star,
        "precision_stress": precision,
        "recall_stress": recall,
        "recall_stress_star": recall_stress_star,
        "specificity": specificity,
        "recall_nonstress_star": recall_nonstress_star,
        "f1_stress": f1,
        "f1_stress_star": f1_stress_star,
        "f1_nonstress_star": f1_nonstress_star,
        "f1_macro_decided": f1_macro_decided,
        "f1_macro_star": f1_macro_star,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "auroc_stress": auroc,
        "brier": brier,
        "ece": ece,
        "decisions": dict(Counter(r["predicted"] for r in valid)),
        "confusion": {
            true_label: {
                predicted: sum(
                    1
                    for r in valid
                    if r["true_label"] == true_label
                    and r["predicted"] == predicted
                )
                for predicted in (positive_label, negative_label, "abstain")
            }
            for true_label in (positive_label, negative_label)
        },
    }


def deduplicate_records(
    records: Sequence[Mapping[str, Any]],
) -> list[Mapping[str, Any]]:
    """Una respuesta por ``(sujeto, condición, ventana, repetición)``.

    Un corpus puede traer la misma pregunta dos veces si el barrido se relanzó
    en paralelo o se reanudó sin ver las respuestas ya escritas. Contarlas dos
    veces da a esas ventanas el doble de peso, y en un analizador que agrega por
    voto convierte un 1‑1 en un `abstain` que nadie emitió.

    Caso real (2026-11-18, corregido el 2026-11-29): el corpus textual del
    diseño primario de WESAD tiene **1.115 pares duplicados** en S13–S17, con el
    mismo prompt y la misma semilla; 1.108 de 1.115 coinciden también en la
    decisión. Se conserva la **primera** respuesta y se informa del resto.

    Args:
        records: registros con ``subject``, ``condition_id``, ``window_id`` y
            ``repetition`` (ausente = 0).

    Returns:
        list: registros sin duplicados, en el orden de la primera aparición.
    """
    unique: dict[tuple[Any, ...], Mapping[str, Any]] = {}
    conflicts = 0
    for record in records:
        key = (
            record.get("subject"),
            record.get("condition_id"),
            record.get("window_id"),
            int(record.get("repetition", 0) or 0),
        )
        previous = unique.get(key)
        if previous is not None:
            if previous.get("decision") != record.get("decision"):
                conflicts += 1
            continue
        unique[key] = record
    dropped = len(records) - len(unique)
    if dropped:
        print(
            f"Registros duplicados descartados: {dropped} "
            f"(misma clave con decisión distinta: {conflicts})"
        )
    return list(unique.values())
