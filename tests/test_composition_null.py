"""Tests del nulo de composición de la firma de H5."""

from __future__ import annotations

import math

import pytest

from scripts.analyze_composition_null import (
    _coherence_rate,
    composition_null,
    metric_counts_from_pairs,
    trajectory,
)
from sources.phase3.signatures import ECG_ONLY_FEATURES, NO_EDA_FEATURES, PRIMARY_FEATURES


def test_coherence_rate_and_trajectory():
    counts = {
        "C0_clean": {"ecg_hr_bpm": {"coherent": 3, "contrary": 1}},
        "C5_total_both": {"ecg_hr_bpm": {"coherent": 1, "contrary": 3}},
    }
    assert _coherence_rate(counts["C0_clean"], ["ecg_hr_bpm"]) == pytest.approx(0.75)
    block = trajectory(counts, ["ecg_hr_bpm"])
    assert block["rates"]["C0_clean"] == pytest.approx(0.75)
    assert block["rates"]["C5_total_both"] == pytest.approx(0.25)
    assert block["delta"] == pytest.approx(-0.5)


def test_metric_counts_from_pairs_ignores_neutral_and_missing_metric():
    pairs = [
        {"metric": "ecg_hr_bpm", "coherence": "coherent"},
        {"metric": "ecg_hr_bpm", "coherence": "contrary"},
        {"metric": "ecg_hr_bpm", "coherence": "neutral"},
        {"metric": "", "coherence": "coherent"},
    ]
    counts = metric_counts_from_pairs({"C0_clean": pairs})
    assert counts["C0_clean"]["ecg_hr_bpm"] == {"coherent": 1, "contrary": 1}


def test_composition_null_enumerates_subset_sizes():
    counts = {
        "C0_clean": {
            metric: {"coherent": 3, "contrary": 1} for metric in PRIMARY_FEATURES
        },
        "C5_total_both": {
            metric: {"coherent": 1, "contrary": 3} for metric in PRIMARY_FEATURES
        },
    }
    block = composition_null(
        counts,
        {"ecg_only": ECG_ONLY_FEATURES, "no_eda": NO_EDA_FEATURES},
    )
    assert block["ecg_only"]["size"] == 3
    assert block["ecg_only"]["null"]["n"] == math.comb(12, 3)
    assert block["no_eda"]["size"] == 4
    assert block["no_eda"]["null"]["n"] == math.comb(12, 4)
    # Todos los subconjuntos tienen la misma tasa en este caso sintético.
    assert block["ecg_only"]["observed"]["delta"] == pytest.approx(-0.5)
    assert block["ecg_only"]["null"]["p50"] == pytest.approx(-0.5)
