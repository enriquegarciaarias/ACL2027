"""Tests del patrón empírico de signos derivado de C0."""

from __future__ import annotations

from sources.phase3.claims import claim_coherence
from sources.phase3.empirical_signature import (
    coherence_signatures,
    derive_sign_table,
    loso_sign_tables,
    stable_features,
)


def _rows_from_diffs(subjects: dict[str, tuple[float, float]]):
    rows: dict[str, dict[str, dict[str, float]]] = {}
    labels: dict[str, str] = {}
    for subject, (stress_value, baseline_value) in subjects.items():
        stress_id = f"WESAD:{subject}:stress"
        baseline_id = f"WESAD:{subject}:baseline"
        rows[subject] = {
            stress_id: {"ecg_hr_bpm": stress_value},
            baseline_id: {"ecg_hr_bpm": baseline_value},
        }
        labels[stress_id] = "stress"
        labels[baseline_id] = "baseline"
    return rows, labels


def test_derive_sign_table_uses_stress_vs_baseline_and_ignores_meditation():
    rows, labels = _rows_from_diffs(
        {
            "S5": (2.0, 0.0),
            "S6": (1.0, 1.0),
        }
    )
    # La meditación tiene un valor enorme y no debe entrar en el patrón binario.
    rows["S5"]["WESAD:S5:meditation"] = {"ecg_hr_bpm": 999.0}
    labels["WESAD:S5:meditation"] = "meditation"
    result = derive_sign_table(
        rows,
        labels,
        ["S5", "S6"],
        {"ecg_hr_bpm"},
    )
    assert result["signs"] == {"ecg_hr_bpm": 1}
    assert result["n_stress_windows"] == 2
    assert result["n_non_stress_windows"] == 2
    row = result["feature_rows"][0]
    assert row["difference"] == 1.0
    assert row["n_stress"] == 2
    assert row["n_non_stress"] == 2


def test_derive_sign_table_returns_zero_for_tie_or_missing():
    rows, labels = _rows_from_diffs({"S5": (1.0, 1.0)})
    tie = derive_sign_table(rows, labels, ["S5"], {"ecg_hr_bpm"})
    assert tie["signs"]["ecg_hr_bpm"] == 0

    rows_missing = {"S5": {"WESAD:S5:stress": {}, "WESAD:S5:baseline": {}}}
    missing = derive_sign_table(
        rows_missing,
        {"WESAD:S5:stress": "stress", "WESAD:S5:baseline": "baseline"},
        ["S5"],
        {"ecg_hr_bpm"},
    )
    assert missing["signs"]["ecg_hr_bpm"] == 0


def test_loso_fold_does_not_use_the_held_out_subject():
    rows, labels = _rows_from_diffs(
        {
            "S5": (1.0, 0.0),
            "S6": (1.0, 0.0),
            "S7": (-10.0, 0.0),
        }
    )
    result = loso_sign_tables(
        rows,
        labels,
        ["S5", "S6", "S7"],
        {"ecg_hr_bpm"},
    )
    # Con S5 y S6 de entrenamiento, S7 se evalúa con signo +1.
    assert result["folds"]["S7"]["signs"]["ecg_hr_bpm"] == 1
    # Al retirar S5, el entrenamiento incluye S6 (+) y S7 (−10): mediana −4,5.
    assert result["folds"]["S5"]["signs"]["ecg_hr_bpm"] == -1
    # La tabla completa usa a todos los sujetos; es solo descriptiva.
    assert result["full"]["signs"]["ecg_hr_bpm"] == 1
    assert result["stability"][0]["stable"] is False


def test_loso_changing_held_out_values_does_not_change_its_fold():
    rows, labels = _rows_from_diffs(
        {"S5": (1.0, 0.0), "S6": (1.0, 0.0), "S7": (-10.0, 0.0)}
    )
    first = loso_sign_tables(rows, labels, ["S5", "S6", "S7"], {"ecg_hr_bpm"})
    rows["S7"]["WESAD:S7:stress"]["ecg_hr_bpm"] = 1000.0
    second = loso_sign_tables(rows, labels, ["S5", "S6", "S7"], {"ecg_hr_bpm"})
    assert first["folds"]["S7"]["signs"] == second["folds"]["S7"]["signs"]
    assert first["folds"]["S7"]["training_subjects"] == ["S5", "S6"]


def test_stable_features_drops_signs_that_change_between_folds():
    rows, labels = _rows_from_diffs(
        {"S5": (1.0, 0.0), "S6": (1.0, 0.0), "S7": (-10.0, 0.0)}
    )
    result = loso_sign_tables(rows, labels, ["S5", "S6", "S7"], {"ecg_hr_bpm"})
    assert stable_features(result) == frozenset()

    stable_rows, stable_labels = _rows_from_diffs(
        {"S5": (1.0, 0.0), "S6": (1.0, 0.0), "S7": (2.0, 0.0)}
    )
    stable_result = loso_sign_tables(
        stable_rows, stable_labels, ["S5", "S6", "S7"], {"ecg_hr_bpm"}
    )
    assert stable_features(stable_result) == frozenset({"ecg_hr_bpm"})


def test_coherence_signatures_has_opposite_non_stress_signs():
    table = coherence_signatures({"eda_mean_us": 1, "ecg_rmssd_ms": -1})
    assert table["stress"] == {"eda_mean_us": 1, "ecg_rmssd_ms": -1}
    assert table["non-stress"] == {"eda_mean_us": -1, "ecg_rmssd_ms": 1}


def test_claim_coherence_can_use_empirical_signs():
    claim = {
        "metric": "eda_mean_us",
        "channel": "eda",
        "direction": "increase",
        "magnitude": "high",
    }
    signatures = coherence_signatures({"eda_mean_us": -1})
    coherence = claim_coherence(
        claim,
        "stress",
        features={"eda_mean_us"},
        signatures=signatures,
    )
    assert coherence.sign == -1
    assert coherence.category == "contrary"
