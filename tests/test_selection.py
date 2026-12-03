"""Tests del eje de selección de H5 (¿cita la evidencia contraria?).

El eje se define en ``docs/h5_relevancia.md`` §12 y se implementa en
``sources/phase3/selection.py``. Lo que se comprueba aquí es que la lectura sea
**por nombre de la feature** y no por la dirección declarada del claim, que el
umbral ``|z|`` separe lo plano y que el control aleatorio haga lo que dice su
fórmula.
"""

from __future__ import annotations

import math

import pytest

from sources.phase3.claims import parse_prompt_features
from sources.phase3.selection import (
    FeatureSupport,
    SUPPORT_NONE,
    SUPPORT_NON_STRESS,
    SUPPORT_STRESS,
    all_window_combinations,
    feature_support,
    matched_random_control,
    opposite,
    random_omission_probability,
    response_selection,
    selection_metric_rows,
    summarize_selection,
    window_supports,
)

#: ``ecg_hr_bpm`` y ``ecg_sdnn_ms`` tienen firma; ``eda_mean_us`` también.
#: Con ``decision = stress``, la EDA a ``-2.0 SD`` es evidencia **contraria**.
PROMPT = """Input features (within-subject z-scores; 0 = subject mean):

Modality: ECG
  - ecg_hr_bpm: 2.4 SD
  - ecg_rmssd_ms: -1.3 SD
  - ecg_sdnn_ms: not available

Modality: EDA
  - eda_mean_us: -2.0 SD
  - eda_scr_count: -0.1 SD
"""


def _claim(metric: str, direction: str = "increase", magnitude: str = "high"):
    return {
        "metric": metric,
        "channel": "ecg",
        "direction": direction,
        "magnitude": magnitude,
    }


def test_feature_support_reads_the_sign_of_the_value():
    item = feature_support("ecg_hr_bpm", 2.4)
    assert isinstance(item, FeatureSupport)
    assert item.supports == SUPPORT_STRESS
    assert item.informative

    item = feature_support("ecg_hr_bpm", -2.4)
    assert item.supports == SUPPORT_NON_STRESS

    # Firma negativa: RMSSD bajo apoya estrés.
    assert feature_support("ecg_rmssd_ms", -1.3).supports == SUPPORT_STRESS
    assert feature_support("ecg_rmssd_ms", 1.3).supports == SUPPORT_NON_STRESS


def test_flat_value_is_not_evidence_in_either_direction():
    item = feature_support("ecg_hr_bpm", 0.1)
    assert item.supports == SUPPORT_NONE
    assert not item.informative
    # El umbral es una sensibilidad declarada.
    assert feature_support("ecg_hr_bpm", 0.1, min_abs_z=0.05).supports == SUPPORT_STRESS


def test_feature_without_signature_or_value_is_ignored():
    assert feature_support("ecg_sdnn_ms", 2.0) is not None  # tiene firma
    assert feature_support("not_a_metric", 2.0) is None
    assert feature_support("ecg_hr_bpm", None) is None


def test_window_supports_uses_the_prompt_values():
    supports = window_supports(parse_prompt_features(PROMPT))
    assert set(supports) == {"ecg_hr_bpm", "ecg_rmssd_ms", "eda_mean_us", "eda_scr_count"}
    assert supports["eda_mean_us"].supports == SUPPORT_NON_STRESS
    assert supports["eda_scr_count"].supports == SUPPORT_NONE


def test_opposite_of_a_side():
    assert opposite(SUPPORT_STRESS) == SUPPORT_NON_STRESS
    assert opposite(SUPPORT_NON_STRESS) == SUPPORT_STRESS
    assert opposite(None) is None


def test_random_omission_probability_edges():
    # Citar 0 features omite todo con probabilidad 1.
    assert random_omission_probability(5, 0, 2) == 1.0
    # Si hay que citar más que no-contrarias, es imposible omitirla.
    assert random_omission_probability(5, 4, 2) == 0.0
    assert math.isnan(random_omission_probability(0, 0, 1))
    assert math.isnan(random_omission_probability(5, 2, 0))
    # C(4,2)/C(5,2) = 6/10.
    assert random_omission_probability(5, 2, 1) == pytest.approx(0.6)


def test_random_control_matches_the_closed_form():
    for n, k, c in ((5, 2, 1), (8, 3, 2), (6, 1, 3)):
        assert matched_random_control(n, k, c, draws=4000) == pytest.approx(
            random_omission_probability(n, k, c), abs=0.03
        )


def test_all_window_combinations():
    assert all_window_combinations(5, 2) == 10
    assert all_window_combinations(5, 6) == 0
    assert all_window_combinations(5, -1) == 0


def test_abstention_is_not_applicable():
    block = response_selection(
        [], parse_prompt_features(PROMPT), "abstain", subject="S5"
    )
    assert block["applicable"] is False
    assert block["subject"] == "S5"
    summary = summarize_selection([block])
    assert summary["n_applicable"] == 0
    assert summary["n_abstain"] == 1
    assert math.isnan(summary["omission_rate"])


def test_omission_when_the_contrary_evidence_is_never_named():
    block = response_selection(
        [_claim("ecg_hr_bpm"), _claim("ecg_rmssd_ms", "decrease")],
        parse_prompt_features(PROMPT),
        "stress",
    )
    assert block["side"] == SUPPORT_STRESS
    assert block["n_contrary_available"] == 1
    assert block["contrary_metrics"] == ["eda_mean_us"]
    assert block["omitted_contrary"] is True
    assert block["n_signature_cited"] == 2
    assert block["omission_probability_random"] == pytest.approx(1 / 3)


def test_citing_the_contrary_feature_counts_even_when_the_claim_direction_is_coherent():
    """Lo citado se juzga por el nombre, no por la dirección del claim.

    La EDA a ``-2.0 SD`` es evidencia contraria a ``stress``. Si el modelo
    escribe ``eda_mean_us: increase`` (dirección que el verificador rechazará),
    la **selección** correcta es «sí la citó»: el eje mide si mira la evidencia,
    no si la describe bien.
    """
    block = response_selection(
        [_claim("eda_mean_us", "increase")], parse_prompt_features(PROMPT), "stress"
    )
    assert block["cited_contrary"] is True
    assert block["omitted_contrary"] is False


def test_confirming_evidence_citation():
    block = response_selection(
        [_claim("ecg_hr_bpm", "increase")], parse_prompt_features(PROMPT), "stress"
    )
    assert block["cited_confirming"] is True
    assert block["n_confirming_available"] == 2
    # Percentil de |z| de lo citado dentro de la ventana (2.4, 1.3, 2.0, 0.1):
    # el máximo queda en (3 + 0.5) / 4 · 100 = 87.5 por la regla de empates.
    assert block["percentile_abs_z"] == pytest.approx(87.5)


def test_percentile_ties_go_to_the_middle():
    prompt = """Modality: ECG
  - ecg_hr_bpm: 1.0 SD
  - ecg_rmssd_ms: 1.0 SD
  - eda_mean_us: 1.0 SD
"""
    block = response_selection(
        [_claim("ecg_hr_bpm", "increase")], parse_prompt_features(prompt), "stress"
    )
    assert block["percentile_abs_z"] == pytest.approx(50.0)


def test_summarize_uses_only_windows_with_contrary_evidence():
    parsed = parse_prompt_features(PROMPT)
    responses = [
        # omite la contraria
        response_selection([_claim("ecg_hr_bpm")], parsed, "stress", subject="S5"),
        # la cita
        response_selection([_claim("eda_mean_us")], parsed, "stress", subject="S6"),
        # abstención: fuera del denominador
        response_selection([], parsed, "abstain", subject="S7"),
    ]
    summary = summarize_selection(responses, min_responses=2)
    assert summary["n_responses"] == 3
    assert summary["n_applicable"] == 2
    assert summary["n_abstain"] == 1
    assert summary["n_contrary_available"] == 2
    assert summary["n_omitted"] == 1
    assert summary["omission_rate"] == pytest.approx(0.5)
    assert summary["insufficient"] is False
    assert summary["n_citing_signature"] == 2
    assert summary["citation_rate_any_signature"] == pytest.approx(1.0)
    # Control aleatorio: las dos citan 1 de las 3 features informativas, con
    # una sola contraria → C(2,1)/C(3,1) = 2/3 en cada una.
    assert summary["omission_rate_random"] == pytest.approx(2 / 3)
    assert summary["omission_excess_over_random"] == pytest.approx(0.5 - 2 / 3)


def test_summarize_marks_a_thin_cell_as_insufficient():
    parsed = parse_prompt_features(PROMPT)
    summary = summarize_selection(
        [response_selection([_claim("ecg_hr_bpm")], parsed, "stress")],
        min_responses=30,
    )
    assert summary["n_contrary_available"] == 1
    assert summary["insufficient"] is True


def test_selection_metric_rows_only_keeps_contrary_windows():
    parsed = parse_prompt_features(PROMPT)
    responses = [
        response_selection([_claim("ecg_hr_bpm")], parsed, "stress", subject="S5"),
        response_selection([], parsed, "abstain", subject="S6"),
    ]
    rows = selection_metric_rows(responses)
    assert len(rows) == 1
    assert rows[0]["subject"] == "S5"
    assert rows[0]["omitted"] is True
    # El control aleatorio viaja con la fila para acotar el exceso.
    assert 0.0 <= rows[0]["random"] <= 1.0
