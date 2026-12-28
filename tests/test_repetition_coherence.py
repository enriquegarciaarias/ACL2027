"""Tests del resumen de varianza entre repeticiones de coherencia."""

from __future__ import annotations

from scripts.analyze_repetition_coherence import summarize_values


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
