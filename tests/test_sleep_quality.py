"""Tests del indicador de calidad de sueño y del instrumento de H6.

`sleep_quality` puntúa **la evidencia**, no la respuesta: cobertura de las cuatro
modalidades de la rama *wearable*, plausibilidad de los valores y coherencia
entre features. `incremental_auroc` responde a H6 (¿añade algo a la confianza?)
con validación cruzada agrupada por sujeto.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from sources.phase3.quality import incremental_auroc, quality_auroc  # noqa: E402
from sources.phase3.sleep_quality import (  # noqa: E402
    coverage,
    plausibility,
    sleep_quality,
)

CLEAN = {
    "ecg_hr_bpm": 60.0,
    "ecg_rr_mean_ms": 1000.0,
    "eda_mean_us": 2.0,
    "eda_std_us": 0.05,
    "eda_tonic_mean_us": 1.98,
    "eda_phasic_std_us": 0.02,
    "eda_scr_count": 2.0,
    "eda_scr_rate_per_min": 2.0,
    "temp_mean_degc": 32.0,
    "temp_std_degc": 0.05,
    "temp_range_degc": 0.2,
    "acc_mean_g": 1.0,
    "acc_std_g": 0.02,
    "acc_p95_g": 1.05,
    "acc_energy_g2": 1.0004,
}


def test_clean_window_scores_one():
    q = sleep_quality(CLEAN)
    assert q["score"] == pytest.approx(1.0)
    assert q["coverage"] == 1.0
    assert q["range_violations"] == []
    assert q["coherence_failures"] == []


def test_absent_window_has_no_coverage_and_minimum_score():
    """`NC_absent`: todo `not available`; la ausencia es el dato de calidad."""
    q = sleep_quality({name: None for name in CLEAN})
    assert q["coverage"] == 0.0
    assert q["score"] == pytest.approx(0.6)      # 0,4·0 + 0,3·1 + 0,3·1
    assert sum(q["modalities"].values()) == 0


def test_degenerate_eda_is_implausible_but_covered():
    """EDA a cero: el canal está (cobertura 1) pero el valor es imposible."""
    values = dict(CLEAN, eda_mean_us=0.0, eda_tonic_mean_us=0.0)
    q = sleep_quality(values)
    assert q["coverage"] == 1.0
    assert "eda_mean_us" in q["range_violations"]
    assert "eda_tonic_mean_us" in q["range_violations"]
    assert q["plausibility"] < 1.0
    assert 0.6 < q["score"] < 1.0


def test_incoherent_hr_and_rr_fails_the_check():
    values = dict(CLEAN, ecg_hr_bpm=60.0, ecg_rr_mean_ms=500.0)
    q = sleep_quality(values)
    assert "ecg_hr_vs_rr" in q["coherence_failures"]
    assert q["coherence"] < 1.0


def test_coverage_counts_modalities_not_features():
    """Perder dos features de EDA no quita la modalidad; perderlas todas, sí."""
    assert coverage(dict(CLEAN, eda_scr_count=None))[0] == 1.0
    values = {k: v for k, v in CLEAN.items() if not k.startswith("eda_")}
    assert coverage(values)[0] == 0.75


def test_plausibility_ignores_missing_values():
    assert plausibility({"ecg_hr_bpm": None})[0] == 1.0


def test_parse_sleep_prompt_keeps_acceleration():
    """El vocabulario de claims de WESAD no incluye `acc_*`: aquí sí."""
    import analyze_dreamt_quality as adq

    prompt = (
        "Task: sleep.\n"
        "  - acc_energy_g2: -0.817 SD\n"
        "  - acc_mean_g: -0.821 SD\n"
        "  - ecg_hr_bpm: +0.300 SD\n"
        "  - eda_mean_us: not available\n"
        "  - resp_rate_bpm: +1.000 SD\n"      # no es de sueño: se ignora
    )
    values = adq.parse_sleep_prompt(prompt)

    assert values["acc_energy_g2"] == pytest.approx(-0.817)
    assert values["ecg_hr_bpm"] == pytest.approx(0.3)
    assert values["eda_mean_us"] is None
    assert "resp_rate_bpm" not in values


def _rows(n_per_subject, effect, conf_effect=False):
    """Confianza **no informativa** por defecto: el hueco que H6 quiere cubrir."""
    rows = []
    for subject in ("S1", "S2", "S3", "S4"):
        for index in range(n_per_subject):
            correct = int((index % 2) == 0)
            confidence = (0.85 if correct else 0.55) if conf_effect else 0.7
            quality = 0.5 + 0.4 * effect * (1 if correct else 0)
            rows.append((confidence, quality, correct, subject))
    return rows


def test_incremental_auroc_detects_a_quality_that_informs():
    block = incremental_auroc(_rows(20, effect=1.0))
    assert block["auroc_confidence_plus_quality"] > block["auroc_confidence"]
    assert block["delta_auroc"] > 0
    assert block["n_subjects"] == 4


def test_incremental_auroc_without_quality_variance_is_flat():
    rows = [(_r[0], 0.5, _r[2], _r[3]) for _r in _rows(20, effect=1.0)]
    block = incremental_auroc(rows)
    assert abs(block["delta_auroc"]) < 0.05


def test_incremental_auroc_needs_enough_rows_and_two_classes():
    assert incremental_auroc(_rows(2, effect=1.0)) == {}
    same = [(0.8, 0.9, 1, "S1") for _ in range(40)]
    assert incremental_auroc(same) == {}


def test_quality_auroc_alone():
    assert quality_auroc(_rows(20, effect=1.0)) == pytest.approx(1.0, abs=0.05)
