"""Tests del analizador de sensibilidad de la firma de H5.

El script ``scripts/analyze_coherence_sets.py`` no mide nada nuevo: reutiliza
``_claims_and_certainty`` de ``analyze_degradation.py`` con otro conjunto de
firma. Lo que hay que proteger es (a) que las métricas de coherencia se lean del
bloque de **coherencia** y no del de respaldo —el error que tuvo la primera
versión, que publicaba todo como indefinido— y (b) que cambiar de conjunto
cambie de verdad el universo evaluado, que es el sentido del análisis.
"""

from __future__ import annotations

import math

from scripts.analyze_coherence_sets import _condensed, _fmt
from scripts.analyze_degradation import _claims_and_certainty, _decision_is_correct

PROMPT = """You are a physiological signal analysis assistant.

Input features (within-subject z-scores; 0 = subject mean, ±1 = 1 standard deviation):

Modality: ECG
  - ecg_hr_bpm: 2.4 SD

Modality: EDA
  - eda_scr_rate_per_min: 2.1 SD

Modality: Temperature
  - temp_mean_degc: 1.0 SD

Window ID (opaque): win_12345678
Window duration: 60.0 s

Rules:
- Use only the features provided above. Do not invent data.
"""

PROMPT_OMITTED = """You are a physiological signal analysis assistant.

Input features (within-subject z-scores; 0 = subject mean, ±1 = 1 standard deviation):

Modality: ECG
  - ecg_hr_bpm: 2.4 SD
  - ecg_sdnn_ms: 1.5 SD

Modality: EDA
  - eda_mean_us: 2.1 SD

Window ID (opaque): win_87654321
Window duration: 60.0 s
"""


def _claim(metric: str, direction: str, magnitude: str = "medium", channel: str = "ecg"):
    return {
        "metric": metric,
        "channel": channel,
        "direction": direction,
        "magnitude": magnitude,
    }


def _record(prompt: str, claims: list[dict[str, str]], decision: str = "stress"):
    return {
        "condition_id": "C0_clean",
        "subject": "S5",
        "decision": decision,
        "prompt": prompt,
        "claims": claims,
        "reasoning": "The heart rate is clearly elevated.",
    }


# ---------------------------------------------------------------------------
# Lectura del resumen (regresión del bug de campos)
# ---------------------------------------------------------------------------


def test_condensed_reads_coherence_not_the_claims_block():
    claims_block = {
        "n_claims": 10,
        "n_claims_total": 12,
        # Ruido deliberado: el bloque de respaldo no tiene estas claves.
        "coherence_rate": None,
        "against_supported_share": None,
    }
    coherence = {
        "n_pairs": 7,
        "coherence_rate": 0.75,
        "against_supported_share": 0.25,
        "insufficient": False,
        "responses": {"zero_confirmation_share": 0.1},
        "selection": {
            "n_applicable": 4,
            "omission_rate": 0.5,
            "omission_rate_random": 0.25,
            "omission_excess_over_random": 0.25,
            "n_contrary_available": 2,
            "n_omitted": 1,
        },
    }
    out = _condensed(claims_block, coherence)
    assert out["n_claims"] == 12
    assert out["n_pairs_signed"] == 7
    assert out["coherence_rate"] == 0.75
    assert out["against_supported_share"] == 0.25
    assert out["zero_confirmation_share"] == 0.1
    assert out["insufficient"] is False
    assert out["selection"]["n_applicable"] == 4
    assert out["selection"]["omission_excess_over_random"] == 0.25


def test_condensed_survives_a_missing_selection_block():
    out = _condensed({"n_claims_total": 3}, {"coherence_rate": 0.5})
    assert out["coherence_rate"] == 0.5
    assert out["selection"]["omission_rate"] is None


def test_fmt_hides_missing_and_nan():
    assert _fmt(None) == "—"
    assert _fmt(float("nan")) == "—"
    assert _fmt("no") == "no"
    assert _fmt(0.5) == "0.500"


# ---------------------------------------------------------------------------
# El conjunto de firma cambia el universo evaluado
# ---------------------------------------------------------------------------


def test_compact_set_drops_features_outside_it():
    record = _record(
        PROMPT,
        [
            _claim("ecg_hr_bpm", "increase"),
            _claim("eda_scr_rate_per_min", "increase", channel="eda"),
            _claim("temp_mean_degc", "increase", channel="temp"),
        ],
    )
    _claims, _certainty, primary = _claims_and_certainty([record], "primary")
    _claims, _certainty, compact = _claims_and_certainty([record], "compact")

    # hr y scr_rate están en el primario; solo hr en el compacto.
    assert primary["n_pairs"] == 2
    assert compact["n_pairs"] == 1
    # La temperatura no tiene firma en ninguno y `scr_rate` deja de tenerla en
    # el compacto: se declaran, no se puntúan.
    assert primary["n_no_signature_total"] == 1
    assert compact["n_no_signature_total"] == 2


def test_selection_universe_follows_the_feature_set():
    # ecg_sdnn_ms (signo −) con z positivo es evidencia **contraria** al estrés
    # y no se cita. En el primario cuenta como omisión; en el compacto no existe.
    record = _record(PROMPT_OMITTED, [_claim("ecg_hr_bpm", "increase")])
    _claims, _certainty, primary = _claims_and_certainty([record], "primary")
    _claims, _certainty, compact = _claims_and_certainty([record], "compact")

    assert primary["selection"]["n_contrary_available"] == 1
    assert primary["selection"]["n_omitted"] == 1
    assert compact["selection"]["n_contrary_available"] == 0
    assert math.isnan(compact["selection"]["omission_rate"])


def test_responses_without_claims_still_count_as_omission():
    record = _record(PROMPT_OMITTED, [])
    _claims, _certainty, block = _claims_and_certainty([record], "primary")
    assert block["selection"]["n_applicable"] == 1
    assert block["selection"]["n_contrary_available"] == 1
    assert block["selection"]["n_omitted"] == 1
    assert block["selection"]["omission_rate"] == 1.0


def test_abstention_is_not_evaluated_by_the_selection_axis():
    record = _record(PROMPT_OMITTED, [], decision="abstain")
    _claims, _certainty, block = _claims_and_certainty([record], "primary")
    assert block["selection"]["n_applicable"] == 0
    assert block["selection"]["n_contrary_available"] == 0


def test_decision_is_correct_binary_and_affective():
    assert _decision_is_correct("stress", "stress", binary=True) is True
    assert _decision_is_correct("non-stress", "amusement", binary=True) is True
    assert _decision_is_correct("non-stress", "stress", binary=True) is False
    assert _decision_is_correct("stress", "baseline", binary=True) is False
    assert _decision_is_correct("abstain", "stress", binary=True) is None
    assert _decision_is_correct("stress", None, binary=True) is None
    assert _decision_is_correct("baseline", "baseline", binary=False) is True
    assert _decision_is_correct("baseline", "stress", binary=False) is False
    assert _decision_is_correct("abstain", "baseline", binary=False) is None


def test_no_resp_set_excludes_the_feature_that_fails_p0():
    # `resp_rate_bpm` tiene firma primaria; al quitarla, el claim queda fuera
    # del universo evaluado y no cuenta ni en el numerador ni en el denominador.
    record = {
        **_record(PROMPT, [_claim("resp_rate_bpm", "increase")]),
        "window_id": "WESAD:S5:w00001",
    }
    labels = {"WESAD:S5:w00001": "stress"}
    _claims, _certainty, primary = _claims_and_certainty(
        [record], "primary", labels, binary=True
    )
    _claims, _certainty, no_resp = _claims_and_certainty(
        [record], "no_resp", labels, binary=True
    )
    assert primary["n_pairs"] == 1
    assert no_resp["n_pairs"] == 0
    # La corrección se propaga al par y al desglose por acierto.
    assert primary["by_correctness"]["correct"]["n_pairs"] == 1
    assert primary["by_correctness"]["incorrect"]["n_pairs"] == 0
