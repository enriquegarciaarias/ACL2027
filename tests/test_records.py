"""Tests de las métricas a nivel de registro (Fase 2/3)."""

from __future__ import annotations

import pytest

from sources.phase3.records import evaluate_records

LABELS = {
    "op1": "baseline",
    "op2": "stress",
    "op3": "baseline",
    "op4": "stress",
}


def _record(opaque: str, decision: str | None, status: str = "valid_response", conf: int = 80):
    return {
        "window_id_opaque": opaque,
        "status": status,
        "decision": decision,
        "confidence": conf,
    }


def test_accuracy_excludes_abstentions():
    records = [
        _record("op1", "baseline"),
        _record("op2", "stress"),
        _record("op3", "abstain"),
        _record("op4", "abstain"),
    ]
    metrics = evaluate_records(records, LABELS)
    assert metrics["n_valid"] == 4
    assert metrics["n_abstain"] == 2
    assert metrics["n_decided"] == 2
    assert metrics["accuracy"] == 1.0
    assert metrics["abstention_rate"] == 0.5


def test_invalid_outputs_are_reported_separately():
    """``invalid_output`` y ``timeout`` no son respuestas usables.

    Convención única del proyecto: ninguno de los dos cuenta como decisión
    (``n_decided``), ambos suman en ``n_invalid`` y siguen en el denominador
    plano de ``acc*`` (``n``).
    """
    records = [
        _record("op1", "baseline"),
        _record("op2", "stress"),
        _record("op3", None, status="invalid_output"),
        _record("op4", None, status="timeout"),
    ]
    metrics = evaluate_records(records, LABELS)
    assert metrics["n"] == 4
    assert metrics["n_invalid"] == 2
    assert metrics["n_valid"] == 2
    assert metrics["n_decided"] == 2


def test_binary_subset_uses_only_stress_and_baseline():
    records = [
        _record("op1", "baseline"),
        _record("op2", "baseline"),
        _record("op3", "baseline"),
        _record("op4", "stress"),
    ]
    metrics = evaluate_records(records, LABELS)
    binary = metrics["binary"]
    assert binary["n"] == 4
    assert binary["tp"] == 1 and binary["fn"] == 1
    assert binary["tn"] == 2 and binary["fp"] == 0
    assert binary["recall_stress"] == 0.5


def test_unknown_label_counts_as_error():
    records = [_record("desconocido", "baseline")]
    metrics = evaluate_records(records, LABELS)
    assert metrics["n_decided"] == 1
    assert metrics["accuracy"] == 0.0
    assert metrics["n_unknown_label"] == 1
    assert metrics["macro_f1_star"] != metrics["macro_f1_star"]  # NaN


def test_macro_f1_star_counts_abstention_and_invalid_as_error():
    """``macro_f1_star`` usa todas las ventanas con verdad; ``_decided`` no."""
    records = [
        _record("op1", "stress"),
        _record("op2", "abstain"),
        _record("op3", "baseline"),
        _record("op4", None, status="invalid_output"),
    ]
    metrics = evaluate_records(records, LABELS)
    per_class = metrics["per_class"]
    # baseline: un acierto y un fallo por invalidación; stress: predicho una
    # vez (falso positivo) y abstenido; meditation: sin aciertos ni decisión.
    assert per_class["baseline"]["f1_star"] == pytest.approx(2 / 3)
    assert per_class["stress"]["f1_star"] == pytest.approx(0.0)
    assert per_class["meditation"]["support"] == 0
    # Solo baseline y stress tienen apoyo: las clases ausentes no se promedian.
    assert metrics["macro_f1_star"] == pytest.approx(1 / 3)
    # Sobre decididas solo quedan op1 (baseline→stress) y op3 (acierto);
    # stress no tiene apoyo decidido, así que el macro decidido es solo baseline.
    assert metrics["per_class"]["baseline"]["f1_decided"] == pytest.approx(2 / 3)
    assert metrics["per_class"]["stress"]["support_decided"] == 0
    assert metrics["macro_f1_decided"] == pytest.approx(2 / 3)


# ---------------------------------------------------------------------------
# Endpoint binario stress vs non-stress (P2)
# ---------------------------------------------------------------------------

from sources.phase3.records import evaluate_binary_records  # noqa: E402

BINARY_LABELS = {
    "w1": "stress",
    "w2": "baseline",
    "w3": "amusement",
    "w4": "meditation",
    "w5": "stress",
}


def _bin_record(opaque, decision, status="valid_response", conf=80):
    return {
        "window_id_opaque": opaque,
        "status": status,
        "decision": decision,
        "confidence": conf,
    }


def test_binary_metrics_map_other_classes_to_non_stress():
    records = [
        _bin_record("w1", "stress"),
        _bin_record("w2", "non-stress"),
        _bin_record("w3", "non-stress"),
        _bin_record("w4", "non-stress"),
        _bin_record("w5", "non-stress"),
    ]
    m = evaluate_binary_records(records, BINARY_LABELS)
    assert m["n"] == 5
    assert (m["tp"], m["fn"], m["tn"], m["fp"]) == (1, 1, 3, 0)
    assert m["accuracy"] == 0.8
    assert m["recall_stress"] == 0.5
    assert m["specificity"] == 1.0


def test_binary_metrics_count_abstentions_and_invalids():
    records = [
        _bin_record("w1", "stress"),
        _bin_record("w2", "abstain", status="valid_abstention"),
        _bin_record("w3", None, status="invalid_output"),
    ]
    m = evaluate_binary_records(records, BINARY_LABELS)
    assert m["n_valid"] == 2
    assert m["n_invalid"] == 1
    assert m["n_abstain"] == 1
    assert m["n_decided"] == 1
    assert m["coverage"] == 1 / 3
    # La abstención y la inválida son FN de la clase verdadera, no una
    # predicción: la sensibilidad se queda en 1 y la especificidad en 0.
    assert m["recall_stress_star"] == 1.0
    assert m["recall_nonstress_star"] == 0.0
    assert m["balanced_accuracy_star"] == 0.5


def test_binary_star_recalls_decompose_balanced_accuracy():
    """``bal*`` es exactamente la media de sensibilidad* y especificidad*."""
    records = [
        _bin_record("w1", "stress"),      # TP de stress
        _bin_record("w5", "non-stress"),  # FN de stress
        _bin_record("w2", "non-stress"),  # TN de non-stress
        _bin_record("w3", "abstain", status="valid_abstention"),  # FN de non-stress
        _bin_record("w4", "stress"),      # FP de non-stress
    ]
    m = evaluate_binary_records(records, BINARY_LABELS)
    assert m["recall_stress_star"] == pytest.approx(1 / 2)
    assert m["recall_nonstress_star"] == pytest.approx(1 / 3)
    assert m["balanced_accuracy_star"] == pytest.approx((1 / 2 + 1 / 3) / 2)
    # Sobre decididas el denominador es otro: no se mezclan las dos lecturas.
    assert m["balanced_accuracy"] == pytest.approx(0.5)
    assert m["balanced_accuracy_star"] != pytest.approx(m["balanced_accuracy"])


def test_binary_metrics_auroc_perfect_ranking():
    # stress predicho con confianza alta; no-stress con confianza alta en la
    # dirección opuesta => score de stress perfectamente ordenado.
    records = [
        _bin_record("w1", "stress", conf=90),
        _bin_record("w5", "stress", conf=80),
        _bin_record("w2", "non-stress", conf=90),
        _bin_record("w3", "non-stress", conf=80),
        _bin_record("w4", "non-stress", conf=70),
    ]
    m = evaluate_binary_records(records, BINARY_LABELS)
    assert m["auroc_stress"] == 1.0
    assert m["brier"] < 0.1


def test_binary_metrics_exclude_unknown_labels():
    records = [_bin_record("desconocido", "stress")]
    m = evaluate_binary_records(records, BINARY_LABELS)
    assert m["n"] == 0
    assert m["n_unknown_label"] == 1


def test_binary_macro_f1_star_counts_abstention_as_error():
    records = [
        _bin_record("w1", "stress"),
        _bin_record("w2", "abstain", status="valid_abstention"),
        _bin_record("w3", "non-stress"),
        _bin_record("w4", "stress"),
        _bin_record("w5", "non-stress"),
    ]
    m = evaluate_binary_records(records, BINARY_LABELS)
    # Positiva: TP=w1, FN=w5 y abstención de w2; FP=w4.
    assert m["f1_stress_star"] == pytest.approx(0.5)
    # Negativa: TP=w3; FN=w2 (abstiene) y w4 (predice stress); FP=w5.
    assert m["f1_nonstress_star"] == pytest.approx(0.4)
    assert m["f1_macro_star"] == pytest.approx(0.45)
    # Sobre decididas, w2 no entra: ambas clases quedan en 0,5.
    assert m["f1_stress"] == pytest.approx(0.5)
    assert m["f1_macro_decided"] == pytest.approx(0.5)


def test_binary_metrics_map_other_predictions():
    records = [
        _bin_record("w1", "stress"),
        _bin_record("w2", "baseline"),      # 4 clases reinterpretado
        _bin_record("w4", "meditation"),    # 4 clases reinterpretado
        _bin_record("w5", "amusement"),     # 4 clases reinterpretado
    ]
    mapped = {"baseline": "non-stress", "amusement": "non-stress", "meditation": "non-stress"}
    m = evaluate_binary_records(records, BINARY_LABELS, other_decisions_map=mapped)
    assert m["n_decided"] == 4
    assert m["tp"] == 1 and m["fn"] == 1
    assert m["tn"] == 2 and m["fp"] == 0
    assert m["n_abstain"] == 0
