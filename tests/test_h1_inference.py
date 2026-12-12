"""Tests de la inferencia confirmatoria de H1 (``analyze_h1_inference``).

Cubren el ajuste de Holm, la permutación de signos, el resumen LOSO y la lectura
de los informes con ``per_subject``. No tocan el corpus ni llaman al LLM.
"""

from __future__ import annotations

import json

import pytest

from scripts.analyze_h1_inference import (
    analyze,
    exact_sign_flip_p,
    holm_adjust,
    loso_summary,
    minimum_detectable_effect,
)


def test_holm_adjust_known_family():
    adjusted = holm_adjust([0.001, 0.01, 0.04, 0.5])
    assert adjusted == pytest.approx([0.004, 0.03, 0.08, 0.5])


def test_exact_sign_flip_p_all_positive():
    # Con n=4, solo los dos signos extremos (todos + o todos −) alcanzan la
    # media observada de 0,25: p = 2/16.
    assert exact_sign_flip_p([0.1, 0.2, 0.3, 0.4]) == pytest.approx(2 / 16)


def test_loso_summary_detects_one_subject_dependence():
    summary = loso_summary([0.1, 0.1, 0.1, 1.0])
    assert summary["n"] == 4
    assert summary["all_positive"] is True
    assert summary["max_abs_change"] > 0.2
    assert summary["min"] < summary["max"]


def test_mde_is_positive_and_scales_with_sd():
    narrow = minimum_detectable_effect([0.10, 0.11, 0.12, 0.13])
    wide = minimum_detectable_effect([0.01, 0.11, 0.21, 0.31])
    assert narrow > 0
    assert wide > narrow


def test_analyze_reads_per_subject_and_holms_four_tests(tmp_path):
    subjects = ["S1", "S2", "S3", "S4"]
    values = {
        "C4_total_eda": [0.20, 0.24, 0.28, 0.32],
        "C5_total_both": [0.14, 0.18, 0.22, 0.26],
    }
    reports = {}
    for name, offset in (("7b", 0.0), ("14b", 0.05)):
        document = {
            "model": name,
            "class_excess": {"conditions": {}},
        }
        for condition, base in values.items():
            document["class_excess"]["conditions"][condition] = {
                "per_subject": {
                    subject: {
                        "balanced": base[index] + offset,
                        "recall_stress": 0.0,
                        "recall_nonstress": 0.0,
                    }
                    for index, subject in enumerate(subjects)
                }
            }
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(document), encoding="utf-8")
        reports[name] = path

    result = analyze(reports)
    assert len(result["rows"]) == 4
    assert all("p_holm" in row for row in result["rows"])
    assert all(0.0 <= row["p_holm"] <= 1.0 for row in result["rows"])
    assert result["rows"][0]["n"] == 4
    assert result["rows"][0]["mean"] == pytest.approx(0.26)
    assert result["rows"][0]["loso"]["all_positive"] is True
    assert all(row["p_holm"] <= 1.0 for row in result["rows"])
