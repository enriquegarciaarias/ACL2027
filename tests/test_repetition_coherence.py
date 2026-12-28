"""Tests del resumen de varianza entre repeticiones de coherencia."""

from __future__ import annotations

from scripts.analyze_repetition_coherence import (
    effective_decision,
    group_by_seed,
    modal_agreement,
    record_seed,
    summarize_values,
)


def test_summarize_values_media_sd_y_rango():
    result = summarize_values([0.70, 0.72, 0.71])
    assert result["n"] == 3
    assert abs(result["mean"] - 0.71) < 1e-12
    assert abs(result["sd"] - 0.0081649658) < 1e-9
    assert result["min"] == 0.70
    assert result["max"] == 0.72


def test_summarize_values_ignora_none_y_serie_vacia():
    partial = summarize_values([0.5, None, 0.7])
    assert partial["n"] == 2
    assert abs(partial["mean"] - 0.6) < 1e-12
    assert summarize_values([None, None]) == {
        "n": 0,
        "mean": None,
        "sd": None,
        "min": None,
        "max": None,
    }


def test_record_seed_y_group_by_seed_agrupa_por_semilla():
    assert record_seed({"seed": 43}) == 43
    assert record_seed({}) == 42
    grouped = group_by_seed(
        [
            {"seed": 42, "window_id": "w1"},
            {"seed": 43, "window_id": "w1"},
            {"seed": 44, "window_id": "w1"},
            {"window_id": "w2"},
        ]
    )
    assert sorted(grouped) == [42, 43, 44]
    assert [record["window_id"] for record in grouped[42]] == ["w1", "w2"]


def test_effective_decision_separa_abstencion_y_salida_invalida():
    assert effective_decision(
        {"status": "valid_response", "decision": "stress"}
    ) == "stress"
    assert effective_decision(
        {"status": "valid_abstention", "decision": "abstain"}
    ) == "abstain"
    assert effective_decision(
        {"status": "invalid_output", "decision": "stress"}
    ) == "invalid"
    assert effective_decision(
        {"status": "valid_response", "decision": "raro"}
    ) == "abstain"


def test_modal_agreement_unanimas_mixtas_y_abstencion():
    decisions = {
        42: {"w1": "stress", "w2": "stress", "w3": "abstain"},
        43: {"w1": "stress", "w2": "stress", "w3": "abstain"},
        44: {"w1": "stress", "w2": "non-stress", "w3": "abstain"},
    }
    result = modal_agreement(decisions)
    assert result["n_seeds"] == 3
    assert result["n_windows"] == 3
    assert abs(result["mean_modal_share"] - (1 + 2 / 3 + 1) / 3) < 1e-12
    assert abs(result["unanimous_fraction"] - 2 / 3) < 1e-12
    assert abs(result["unanimous_valid_fraction"] - 1 / 3) < 1e-12
    assert abs(result["unanimous_abstain_fraction"] - 1 / 3) < 1e-12
    assert abs(result["non_unanimous_fraction"] - 1 / 3) < 1e-12


def test_modal_agreement_sin_semillas_no_inventa_valores():
    empty = modal_agreement({})
    assert empty["n_seeds"] == 0
    assert empty["n_windows"] == 0
    assert empty["mean_modal_share"] is None
