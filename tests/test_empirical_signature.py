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


from sources.phase3.empirical_signature import (
    bh_fdr,
    derive_subject_equal_table,
    fold_sign_map,
    loso_subject_equal_patterns,
    per_subject_effects,
    permutation_null_selection,
)


def test_bh_fdr_preserves_order_and_clips():
    assert bh_fdr([]) == []
    qvalues = bh_fdr([0.01, 0.04, 0.03])
    assert qvalues == [0.03, 0.04, 0.04]


def test_per_subject_effects_use_medians_and_ignore_meditation():
    rows = {
        "S5": {
            "WESAD:S5:stress": {"eda_mean_us": 10.0},
            "WESAD:S5:baseline": {"eda_mean_us": 1.0},
            "WESAD:S5:amusement": {"eda_mean_us": 3.0},
            "WESAD:S5:meditation": {"eda_mean_us": -999.0},
        },
        "S6": {
            "WESAD:S6:stress": {"eda_mean_us": 2.0},
            "WESAD:S6:baseline": {"eda_mean_us": 2.0},
        },
    }
    labels = {
        "WESAD:S5:stress": "stress",
        "WESAD:S5:baseline": "baseline",
        "WESAD:S5:amusement": "amusement",
        "WESAD:S5:meditation": "meditation",
        "WESAD:S6:stress": "stress",
        "WESAD:S6:baseline": "baseline",
    }
    block = per_subject_effects(rows, labels, ["S5", "S6"], ["eda_mean_us"])
    assert block["effects"]["S5"]["eda_mean_us"] == 8.0  # 10 - mediana(1, 3)
    assert block["effects"]["S6"]["eda_mean_us"] == 0.0


def test_derive_subject_equal_table_selects_only_consistent_feature():
    rows: dict[str, dict[str, dict[str, float]]] = {}
    labels: dict[str, str] = {}
    noise_values = [1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0]
    for index in range(8):
        subject = f"S{index + 5}"
        stress_id = f"WESAD:{subject}:stress"
        baseline_id = f"WESAD:{subject}:baseline"
        # Un sujeto con muchas ventanas no debe alterar el peso por sujeto.
        repeated = 20 if index == 0 else 1
        stress_windows = {
            f"{stress_id}:{j}": {
                "good": 1.0,
                "noise": noise_values[index],
            }
            for j in range(repeated)
        }
        baseline_windows = {
            f"{baseline_id}:{j}": {
                "good": 0.0,
                "noise": 0.0,
            }
            for j in range(repeated)
        }
        rows[subject] = {**stress_windows, **baseline_windows}
        for window_id in stress_windows:
            labels[window_id] = "stress"
        for window_id in baseline_windows:
            labels[window_id] = "baseline"

    result = derive_subject_equal_table(
        rows, labels, list(rows), ["good", "noise"]
    )
    assert result["signs"] == {"good": 1}
    by_metric = {row["metric"]: row for row in result["feature_rows"]}
    assert by_metric["good"]["median_effect"] == 1.0
    assert by_metric["good"]["sign_consistency"] == 1.0
    assert by_metric["noise"]["q_value"] > 0.05


def test_loso_subject_equal_patterns_ignores_held_out_values():
    rows: dict[str, dict[str, dict[str, float]]] = {}
    labels: dict[str, str] = {}
    for index in range(8):
        subject = f"S{index + 5}"
        stress_id = f"WESAD:{subject}:stress"
        baseline_id = f"WESAD:{subject}:baseline"
        value = 1.0 if index < 7 else -99.0
        rows[subject] = {
            stress_id: {"good": value},
            baseline_id: {"good": 0.0},
        }
        labels[stress_id] = "stress"
        labels[baseline_id] = "baseline"
    first = loso_subject_equal_patterns(
        rows, labels, list(rows), ["good"]
    )
    # S12 queda fuera y no altera su propio pliegue; con los otros 7 (+) se
    # selecciona y se firma +1.
    assert first["folds"]["S12"]["signs"] == {"good": 1}
    mapped = fold_sign_map(first)
    assert mapped["S12"]["good"] == 1
    assert first["full"]["signs"] == {}

    # Cambiar solo el sujeto retenido no puede cambiar el pliegue que lo evalúa.
    rows["S12"]["WESAD:S12:stress"]["good"] = 1000.0
    second = loso_subject_equal_patterns(
        rows, labels, list(rows), ["good"]
    )
    assert first["folds"]["S12"]["signs"] == second["folds"]["S12"]["signs"]


def test_permutation_null_selection_reports_selected_count_summary():
    rows, labels = _rows_from_diffs(
        {
            "S5": (1.0, 0.0),
            "S6": (1.0, 0.0),
            "S7": (1.0, 0.0),
            "S8": (1.0, 0.0),
        }
    )
    result = permutation_null_selection(
        rows, labels, ["S5", "S6", "S7", "S8"], {"ecg_hr_bpm"}, n_permutations=3
    )
    assert result["n_permutations"] == 3
    assert 0.0 <= result["selected_count_mean"] <= 1.0
    assert len(result["selected_counts"]) == 3
