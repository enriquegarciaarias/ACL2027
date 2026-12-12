"""Tests de la auditoría de referencia y paridad (``analyze_reference_adequacy``).

Cubren las piezas que pueden cambiar la lectura del cribado sin volver a
calcular la referencia real: el resumen por sujeto, la diferencia emparejada y
el ``bal*`` con abstención como error. No tocan el corpus.
"""

from __future__ import annotations

import pytest

from scripts.analyze_reference_adequacy import (
    _balanced_star_by_subject,
    paired_equivalence,
    per_subject_balanced,
    summarize_subjects,
)


def test_per_subject_balanced_media_de_los_dos_recalls():
    per_subject = {
        "S1": {"recall_stress": 1.0, "recall_nonstress": 0.5},
        "S2": {"recall_stress": 0.0, "recall_nonstress": 1.0},
    }
    assert per_subject_balanced(per_subject) == {"S1": 0.75, "S2": 0.5}


def test_per_subject_balanced_descarta_recalls_ausentes():
    per_subject = {
        "S1": {"recall_stress": 1.0},
        "S2": {"recall_stress": float("nan"), "recall_nonstress": 1.0},
    }
    assert per_subject_balanced(per_subject) == {}


def test_summarize_subjects_valores_conocidos():
    summary = summarize_subjects([0.5, 0.6, 0.7, 0.8], n_boot=200)
    assert summary["n_subjects"] == 4
    assert summary["mean"] == pytest.approx(0.65)
    assert summary["median"] == pytest.approx(0.65)
    assert summary["iqr"] == pytest.approx(0.15)
    assert summary["min"] == pytest.approx(0.5)
    assert summary["max"] == pytest.approx(0.8)
    assert summary["loo_mean_range"] == pytest.approx([0.6, 0.7])


def test_summarize_subjects_sin_sujetos():
    assert summarize_subjects([], n_boot=10) == {"n_subjects": 0}


def test_paired_equivalence_acepta_brecha_pequena():
    reference = {f"S{index}": 0.80 for index in range(12)}
    llm = {subject: value + 0.01 for subject, value in reference.items()}
    result = paired_equivalence(llm, reference, margin=0.05, n_boot=500)
    assert result["n_subjects"] == 12
    assert result["mean_diff"] == pytest.approx(0.01)
    assert result["equivalent"] is True


def test_paired_equivalence_rechaza_brecha_grande():
    reference = {f"S{index}": 0.80 for index in range(12)}
    llm = {subject: value + 0.20 for subject, value in reference.items()}
    result = paired_equivalence(llm, reference, margin=0.05, n_boot=500)
    assert result["mean_diff"] == pytest.approx(0.20)
    assert result["equivalent"] is False


def test_paired_equivalence_usa_solo_sujetos_comunes():
    reference = {"S1": 0.80, "S2": 0.80, "S3": 0.80}
    llm = {"S1": 0.81, "S2": 0.81, "S9": 0.90}
    result = paired_equivalence(llm, reference, margin=0.05, n_boot=200)
    assert result["n_subjects"] == 2
    assert result["mean_diff"] == pytest.approx(0.01)


def test_balanced_star_cuenta_abstencion_como_error():
    labels = {
        "w1": "stress",
        "w2": "stress",
        "w3": "baseline",
        "w4": "baseline",
    }
    records = [
        {"subject": "S1", "window_id": "w1", "decision": "stress"},
        {"subject": "S1", "window_id": "w2", "decision": "stress"},
        {"subject": "S1", "window_id": "w3", "decision": "non-stress"},
        {"subject": "S1", "window_id": "w4", "decision": "abstain"},
    ]
    result = _balanced_star_by_subject(records, labels)["S1"]
    assert result["recall_stress_star"] == pytest.approx(1.0)
    assert result["recall_nonstress_star"] == pytest.approx(0.5)
    assert result["balanced_star"] == pytest.approx(0.75)
    assert result["coverage"] == pytest.approx(0.75)


def test_balanced_star_cuenta_decision_invalida_como_error():
    labels = {"w1": "stress", "w2": "baseline"}
    records = [
        {"subject": "S1", "window_id": "w1", "decision": "invalid"},
        {"subject": "S1", "window_id": "w2", "decision": "non-stress"},
    ]
    result = _balanced_star_by_subject(records, labels)["S1"]
    assert result["recall_stress_star"] == pytest.approx(0.0)
    assert result["recall_nonstress_star"] == pytest.approx(1.0)
    assert result["balanced_star"] == pytest.approx(0.5)
    assert result["coverage"] == pytest.approx(0.5)
