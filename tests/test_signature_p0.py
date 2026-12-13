"""Tests del P0 sobre desarrollo/evaluación y del LOSO de la firma."""

from __future__ import annotations

from scripts.analyze_signature_p0 import loso_check, signature_check_values
from sources.phase3.signatures import ECG_ONLY_FEATURES, PRIMARY_FEATURES, STRESS_SIGNATURE


def _rows(subjects: list[str], *, flip: tuple[str, str] | None = None):
    """Dos ventanas por sujeto: una stress y una baseline, con signo perfecto."""
    rows: dict[str, dict[str, dict[str, float]]] = {}
    labels: dict[str, str] = {}
    for subject in subjects:
        stress_id = f"WESAD:{subject}:stress"
        baseline_id = f"WESAD:{subject}:baseline"
        stress = {
            metric: float(signature.sign)
            for metric, signature in STRESS_SIGNATURE.items()
        }
        baseline = {metric: 0.0 for metric in PRIMARY_FEATURES}
        if flip and subject == flip[0]:
            stress[flip[1]] = -stress[flip[1]]
        rows[subject] = {stress_id: stress, baseline_id: baseline}
        labels[stress_id] = "stress"
        labels[baseline_id] = "baseline"
    return rows, labels


def test_p0_full_signature_passes_with_perfect_rows():
    rows, labels = _rows(["S5", "S6"])
    result = signature_check_values(rows, labels, ["S5", "S6"])
    assert result["n_matching"] == 12
    assert result["threshold"] == 10
    assert result["passes"] is True
    assert all(row["matches"] is True for row in result["feature_rows"])


def test_p0_subset_has_no_preregistered_threshold():
    rows, labels = _rows(["S5", "S6"])
    result = signature_check_values(
        rows,
        labels,
        ["S5", "S6"],
        features=ECG_ONLY_FEATURES,
    )
    assert result["n_matching"] == 3
    assert result["threshold"] is None
    assert result["passes"] is None


def test_loso_reports_stability_and_all_pass():
    rows, labels = _rows(["S5", "S6", "S7"])
    result = loso_check(rows, labels, ["S5", "S6", "S7"])
    assert result["n_subjects"] == 3
    assert result["n_matching_min"] == 12
    assert result["n_matching_max"] == 12
    assert result["all_pass"] is True
    assert all(row["n_same_sign"] == 3 for row in result["feature_stability"])


def test_loso_detects_subjects_that_flip_a_sign():
    rows, labels = _rows(["S5", "S6", "S7", "S8"], flip=("S6", "eda_mean_us"))
    # Un segundo sujeto invierte la misma feature: con los cuatro, la mediana
    # queda en cero; al retirar uno de los invertidos recupera el signo.
    rows["S8"]["WESAD:S8:stress"]["eda_mean_us"] = -1.0
    result = loso_check(rows, labels, ["S5", "S6", "S7", "S8"])
    assert result["n_matching_min"] == 11
    assert result["n_matching_max"] == 12
    eda = next(
        row for row in result["feature_stability"] if row["metric"] == "eda_mean_us"
    )
    assert eda["stable"] is False
