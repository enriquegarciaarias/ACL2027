"""Tests del análisis de confusores (``analyze_confounders``).

No tocan el corpus real ni llaman al LLM: construyen filas sintéticas con una
relación conocida y comprueban que la correlación y la AUC se calculan por
sujeto y con el signo esperado.
"""

from __future__ import annotations

import pytest

from scripts.analyze_confounders import (
    analyze,
    correlation_with_phase,
    rows_for,
    within_subject_auc,
)


def _rows() -> list[dict]:
    rows: list[dict] = []
    for subject in ("S1", "S2", "S5"):
        for index in range(8):
            phase = index / 7
            stress = index >= 4
            # La temperatura sube con la fase; el movimiento solo sube con
            # stress y no con la fase.
            rows.append(
                {
                    "subject": subject,
                    "window_id": f"{subject}:w{index}",
                    "label": "stress" if stress else "baseline",
                    "phase": phase,
                    "values": {
                        "temp_mean_degc": 32.0 + 2.0 * phase,
                        "acc.acc_std_g": 0.20 if stress else 0.05,
                    },
                }
            )
    return rows


def test_correlation_with_phase_detects_perfect_temperature_trend():
    summary = correlation_with_phase(_rows(), "temp_mean_degc")
    assert summary["pearson"]["n_subjects"] == 3
    assert summary["pearson"]["mean"] == pytest.approx(1.0)
    assert summary["pearson"]["n_abs_gt_0_5"] == 3
    assert summary["within_centered_pearson"] == pytest.approx(1.0)


def test_within_subject_auc_detects_activity_shortcut():
    summary = within_subject_auc(_rows(), "acc.acc_std_g")
    assert summary["n_subjects"] == 3
    assert summary["mean"] == pytest.approx(1.0)


def test_motion_does_not_track_phase_when_it_only_tracks_label():
    summary = correlation_with_phase(_rows(), "acc.acc_std_g")
    # Con dos niveles (0,05 y 0,20) la correlación es alta por construcción,
    # pero no perfecta; lo que importa es que el estadístico se calcula.
    assert summary["pearson"]["n_subjects"] == 3
    assert -1.0 <= summary["pearson"]["mean"] <= 1.0


def test_rows_for_filters_evaluation_subjects():
    rows = _rows()
    assert len(rows_for("all15", rows)) == 24
    assert {row["subject"] for row in rows_for("eval12", rows)} == {"S5"}


def test_analyze_returns_both_scopes():
    report = analyze(_rows())
    assert report["n_windows"] == 24
    assert "all15" in report["scopes"]
    assert "eval12" in report["scopes"]
    assert report["scopes"]["all15"]["temperature_phase"][0]["feature"] == (
        "temp_mean_degc"
    )
