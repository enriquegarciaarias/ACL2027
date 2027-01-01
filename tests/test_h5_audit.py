"""Tests de la auditoría offline de H5 (``scripts/analyze_h5_audit.py``).

Cubren las piezas que pueden cambiar las conclusiones sin volver a llamar al
modelo: la coherencia por ventana, su AUROC, el estrato P3 y la composición de
la veracidad. No tocan el corpus real: usan respuestas sintéticas mínimas.
"""

from __future__ import annotations

import math

from scripts.analyze_h5_audit import (
    _z_bin,
    bootstrap_delta_auroc,
    build_parser,
    build_rows,
    score_block,
    stratified_sufficiency,
    summarize_repetitions,
    veracity_incremental_block,
    veracity_stats,
    window_veracity,
)

PROMPT = """You are a physiological signal analysis assistant.

Input features (within-subject z-scores; 0 = subject mean, ±1 = 1 standard deviation):

Modality: ECG
  - ecg_hr_bpm: 2.0 SD
  - ecg_rmssd_ms: -2.0 SD
Modality: EDA
  - eda_mean_us: -2.0 SD

Window ID (opaque): win_test
"""


def _record(
    *,
    decision: str = "stress",
    claims: list[dict] | None = None,
    confidence: int | None = 85,
    repetition: int = 0,
    condition: str = "C0_clean",
    status: str = "valid_response",
):
    return {
        "subject": "S1",
        "condition_id": condition,
        "window_id": "win_test",
        "decision": decision,
        "confidence": confidence,
        "repetition": repetition,
        "status": status,
        "split": "evaluation",
        "prompt": PROMPT,
        "claims": claims
        if claims is not None
        else [
            {
                "metric": "ecg_hr_bpm",
                "channel": "ecg",
                "direction": "increase",
                "magnitude": "high",
            }
        ],
    }


def test_z_bin_uses_standardized_magnitude():
    assert _z_bin(0.1, "SD") == "0-0.2"
    assert _z_bin(-0.4, "SD") == "0.2-0.5"
    assert _z_bin(0.8, "SD") == "0.5-1"
    assert _z_bin(-1.5, "SD") == "1-2"
    assert _z_bin(2.0, "SD") == ">=2"
    assert _z_bin(None, "SD") == "unavailable"
    assert _z_bin(0.1, "bpm") == "absolute"


def test_build_rows_scores_a_coherent_stress_response():
    windows, claims = build_rows(
        [_record()],
        {"win_test": "stress"},
        arm_id="test",
        model="m",
        representation="numeric",
    )
    assert len(windows) == 1
    assert len(claims) == 1
    row = windows[0]
    assert row["correct"] is True
    assert row["coherence_score"] == 1.0
    assert row["n_confirming"] == 1
    assert row["n_against"] == 0
    assert claims[0]["category"] == "supported"
    assert claims[0]["direction_ok"] is True
    assert claims[0]["z_bin"] == ">=2"


def test_build_rows_scores_a_contrary_claim():
    windows, _ = build_rows(
        [_record(decision="non-stress")],
        {"win_test": "stress"},
        arm_id="test",
        model="m",
        representation="numeric",
    )
    row = windows[0]
    assert row["correct"] is False
    assert row["coherence_score"] == 0.0
    assert row["n_against"] == 1
    block = score_block(
        [
            {
                "subject": "S1",
                "correct": False,
                "coherence_score": 0.0,
                "confidence": 0.85,
            }
        ],
        "coherence_score",
        n_boot=0,
    )
    assert block["n"] == 1


def test_score_block_perfect_separation():
    rows = [
        {"subject": "S1", "correct": True, "score": 0.9, "confidence": 0.9},
        {"subject": "S1", "correct": True, "score": 0.8, "confidence": 0.8},
        {"subject": "S2", "correct": False, "score": 0.1, "confidence": 0.1},
        {"subject": "S2", "correct": False, "score": 0.2, "confidence": 0.2},
    ]
    block = score_block(rows, "score", n_boot=20)
    assert block["n"] == 4
    assert block["auroc_correct"] == 1.0
    assert block["auroc_error"] == 0.0
    assert block["mean_correct"] > block["mean_wrong"]


def test_stratified_sufficiency_excludes_c0_and_true_stress():
    rows = [
        {
            "condition": "C4_total_eda",
            "full": "stress",
            "truth_label": "baseline",
            "cited": "stress",
            "random": "non-stress",
        },
        {
            "condition": "C4_total_eda",
            "full": "stress",
            "truth_label": "amusement",
            "cited": "stress",
            "random": "stress",
        },
        {
            "condition": "C4_total_eda",
            "full": "stress",
            "truth_label": "stress",
            "cited": "stress",
            "random": "non-stress",
        },
        {
            "condition": "C0_clean",
            "full": "stress",
            "truth_label": "baseline",
            "cited": "stress",
            "random": "non-stress",
        },
    ]
    block = stratified_sufficiency(rows, conditions=("C4_total_eda", "C5_total_both"))
    assert block["n"] == 2
    assert block["cited_stress"] == 2
    assert block["random_stress"] == 1
    assert block["cited_stress_rate"] == 1.0
    assert block["random_stress_rate"] == 0.5
    assert block["gap"] == 0.5


def test_stratified_sufficiency_empty_has_no_gap():
    block = stratified_sufficiency([], conditions=("C4_total_eda", "C5_total_both"))
    assert block["n"] == 0
    assert block["cited_stress_rate"] is None
    assert block["random_stress_rate"] is None
    assert block["gap"] is None


def test_veracity_stats_tracks_flat_band_and_channels():
    windows, claims = build_rows(
        [
            _record(
                claims=[
                    {
                        "metric": "ecg_hr_bpm",
                        "channel": "ecg",
                        "direction": "increase",
                        "magnitude": "high",
                    },
                    {
                        "metric": "eda_mean_us",
                        "channel": "eda",
                        "direction": "decrease",
                        "magnitude": "high",
                    },
                ]
            )
        ],
        {"win_test": "stress"},
        arm_id="test",
        model="m",
        representation="numeric",
    )
    assert windows
    stats = veracity_stats(claims)
    assert stats["n_claims"] == 2
    assert stats["supported"] == 2
    assert stats["veracity"] == 1.0
    assert stats["eda_n"] == 1
    assert stats["eda_veracity"] == 1.0
    assert stats["flat_band_n"] == 0


def test_repetition_majority_and_modal_share():
    records = [
        _record(decision="stress", repetition=0),
        _record(decision="stress", repetition=1),
        _record(decision="non-stress", repetition=2),
    ]
    windows, _ = build_rows(
        records,
        {"win_test": "stress"},
        arm_id="test",
        model="m",
        representation="numeric",
    )
    block = summarize_repetitions(windows, n_boot=20)
    assert block["by_condition"]["C0_clean"]["n_windows"] == 1
    assert block["by_condition"]["C0_clean"]["coherence"]["n"] == 1
    assert block["by_condition"]["C0_clean"]["confidence"]["n"] == 1
    assert block["by_condition"]["C0_clean"]["modal_share"]["n"] == 1
    row = block["windows"][0]
    assert row["majority_decision"] == "stress"
    assert row["majority_correct"] is True
    assert math.isclose(row["modal_share"], 2 / 3)
    assert row["n_distinct_decisions"] == 2


def _veracity_rows(n: int = 120) -> list[dict]:
    """Ventanas sintéticas: la coherencia (no la veracidad) predice el acierto."""
    rows = []
    for i in range(n):
        correct = i % 5 != 0
        rows.append(
            {
                "subject": "S1" if i < n // 2 else "S2",
                "condition": "C4_total_eda",
                "correct": correct,
                "coherence_score": 0.9 if correct else 0.1,
                "confidence": 0.5,
                "n_claims": 10,
                "n_supported": 5 + (i % 3),
            }
        )
    return rows


def test_window_veracity_handles_empty_claims():
    assert window_veracity({"n_claims": 4, "n_supported": 3}) == 0.75
    assert window_veracity({"n_claims": 0, "n_supported": 0}) is None
    assert window_veracity({}) is None


def test_veracity_incremental_needs_enough_rows():
    assert veracity_incremental_block([])["available"] is False
    small = _veracity_rows(8)
    assert veracity_incremental_block(small)["available"] is False


def test_veracity_incremental_detects_signal_beyond_veracity():
    block = veracity_incremental_block(_veracity_rows(), n_boot=30)
    assert block["available"] is True
    assert block["n"] == 120
    assert block["delta_auroc"] > 0.1
    assert (
        block["auroc_veracity_plus_coherence"] > block["auroc_veracity"]
    )
    boot = block["bootstrap_delta"]
    assert boot["available"] is True
    assert boot["n_boot"] > 0
    low, high = boot["ci95"]
    assert low <= high


def test_bootstrap_delta_needs_two_subjects():
    payload = [(0.5, 0.5, 1, "S1")] * 40
    block = bootstrap_delta_auroc(payload, n_boot=10)
    assert block["available"] is False

def test_cli_defaults_use_2000_resamples():
    args = build_parser().parse_args([])
    assert args.bootstrap == 2000
    assert args.delta_bootstrap == 2000
