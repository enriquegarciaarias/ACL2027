"""Tests de las métricas complementarias de coherencia (veracidad y emparejado)."""

from __future__ import annotations

from scripts.analyze_coherence_companion import (
    DREAMT_CHANNEL_MASKS,
    WESAD_CHANNEL_MASKS,
    _decided_accuracy,
    add_channel_conditioned,
    channel_conditioned_block,
    decision_side,
    filter_pairs_by_channels,
    joint_fraction,
    majority_supports,
    matched_ids,
    metric_channel,
    paired_coherence_veracity_bootstrap_ci,
    paired_window_joint_bootstrap_ci,
    summarize_condition,
    window_metric_bootstrap_ci,
)

PROMPT = """Input features (within-subject z-scores):

Modality: ECG
  - ecg_hr_bpm: 2.4 SD

Modality: EDA
  - eda_mean_us: -2.4 SD
"""


def _record(window_id, decision, claims, subject="S1"):
    return {
        "status": "valid_response",
        "window_id": window_id,
        "subject": subject,
        "decision": decision,
        "claims": claims,
        "prompt": PROMPT,
    }


def _claim(metric, direction, magnitude="high", channel="ecg"):
    return {
        "metric": metric,
        "channel": channel,
        "direction": direction,
        "magnitude": magnitude,
    }


def test_majority_supports_and_joint_fraction():
    assert majority_supports({"n_confirming": 2, "n_against": 1}) is True
    assert majority_supports({"n_confirming": 1, "n_against": 1}) is False
    assert majority_supports({"n_confirming": 1, "n_against": 2}) is False
    assert joint_fraction(4, 3) == 0.75
    assert joint_fraction(0, 0) != joint_fraction(0, 0)  # NaN


def test_matched_ids_and_decision_side():
    assert matched_ids({"w1", "w2"}, {"w2", "w3"}) == ["w2"]
    mapping = {"wake": "stress", "n1": "non-stress"}
    assert decision_side("wake", mapping) == "stress"
    assert decision_side("abstain", mapping) == "abstain"
    assert decision_side("stress", None) == "stress"


def test_decided_accuracy_excludes_abstention():
    records = [
        {"window_id": "w1", "decision": "stress"},
        {"window_id": "w2", "decision": "stress"},
        {"window_id": "w3", "decision": "abstain"},
        {"window_id": "w4", "decision": "non-stress"},
    ]
    truth = {
        "w1": "stress",
        "w2": "non-stress",
        "w3": "stress",
        "w4": "non-stress",
    }
    metrics = _decided_accuracy(
        records,
        truth,
        decided_values=frozenset({"stress", "non-stress"}),
    )
    assert metrics["n_decided"] == 3
    assert metrics["coverage"] == 0.75
    assert metrics["accuracy_decided"] == 2 / 3
    assert metrics["balanced_accuracy_decided"] == 0.75


def test_summarize_condition_veracity_contrarian_and_joint():
    records = [
        _record(
            "w1",
            "stress",
            [
                _claim("ecg_hr_bpm", "increase", channel="ecg"),
                _claim("eda_mean_us", "decrease", channel="eda"),
            ],
        ),
        _record(
            "w2",
            "non-stress",
            [_claim("eda_mean_us", "decrease", channel="eda")],
        ),
    ]
    block = summarize_condition(
        records,
        fold_signs={"S1": {"ecg_hr_bpm": 1, "eda_mean_us": 1}},
        features=frozenset({"ecg_hr_bpm", "eda_mean_us"}),
        decided_values=frozenset({"stress", "non-stress"}),
        truth_by_window={"w1": "stress", "w2": "non-stress"},
        subject_of=lambda record: str(record["subject"]),
    )
    assert block["n"] == 2
    assert block["n_decided"] == 2
    assert block["coverage"] == 1.0
    assert block["accuracy_decided"] == 1.0
    assert block["veracity"] == 1.0
    assert block["coherence_denominator"] == 3
    assert block["coherence_rate"] == 2 / 3
    assert block["against_supported_share"] == 1 / 3
    assert block["n_against_supported"] == 1
    assert block["n_against_supported_denominator"] == 3
    assert block["joint_index"] == 0.5
    assert block["n_joint"] == 1
    assert block["joint_index_ci95"]["lo"] is not None
    assert block["joint_index_by_class"]["stress"]["n"] == 1
    assert block["veracity_ci95"]["lo"] is not None
    assert block["against_supported_ci95"]["lo"] is not None


def test_metric_channel_and_channel_filter():
    assert metric_channel("ecg_hr_bpm") == "ecg"
    assert metric_channel("resp_rate_bpm") == "resp"
    assert metric_channel("acc_std_g") == "acc"
    assert metric_channel("unknown_feature") is None
    pairs = [
        {"metric": "ecg_hr_bpm", "coherence": "coherent"},
        {"metric": "eda_mean_us", "coherence": "contrary"},
    ]
    filtered = filter_pairs_by_channels(pairs, frozenset({"ecg"}))
    assert [pair["metric"] for pair in filtered] == ["ecg_hr_bpm"]


def test_channel_conditioned_excludes_dead_channel():
    records = [
        _record(
            "w1",
            "stress",
            [
                _claim("ecg_hr_bpm", "increase", channel="ecg"),
                _claim("eda_mean_us", "decrease", channel="eda"),
            ],
        ),
        _record(
            "w2",
            "non-stress",
            [
                _claim("ecg_hr_bpm", "decrease", channel="ecg"),
                _claim("eda_mean_us", "increase", channel="eda"),
            ],
        ),
    ]
    block = summarize_condition(
        records,
        fold_signs={"S1": {"ecg_hr_bpm": 1, "eda_mean_us": 1}},
        features=frozenset({"ecg_hr_bpm", "eda_mean_us"}),
        decided_values=frozenset({"stress", "non-stress"}),
        truth_by_window={"w1": "stress", "w2": "non-stress"},
        subject_of=lambda record: str(record["subject"]),
    )
    block["_decided_ids"] = ["w1", "w2"]
    assert block["coherence_rate"] == 0.5
    assert block["coherence_denominator"] == 4
    conditioned, filtered = channel_conditioned_block(
        block, frozenset({"ecg"})
    )
    assert conditioned["coherence_rate"] == 1.0
    assert conditioned["coherence_denominator"] == 2
    assert conditioned["joint_index"] == 1.0
    assert conditioned["n_joint"] == 2
    assert conditioned["bootstrap_ci95"]["lo"] == 1.0
    assert conditioned["coverage_ci95"]["lo"] == 1.0
    assert conditioned["joint_index_ci95"]["lo"] == 1.0
    assert conditioned["joint_index_balanced_ci95"]["lo"] == 1.0
    assert conditioned["accuracy_decided_ci95"]["lo"] == 1.0
    assert conditioned["balanced_accuracy_decided_ci95"]["lo"] == 1.0
    assert conditioned["n_against_supported_denominator"] == 1
    assert set(filtered["w1"][0]) >= {"metric", "coherence"}


def test_channel_masks_distinguish_strict_and_conservative():
    assert "eda" in WESAD_CHANNEL_MASKS["strict"]["C2_partial_eda"]
    assert "eda" not in WESAD_CHANNEL_MASKS["conservative"]["C2_partial_eda"]
    assert "eda" not in WESAD_CHANNEL_MASKS["strict"]["C4_total_eda"]
    assert WESAD_CHANNEL_MASKS["strict"]["C5_total_both"] == frozenset({"ecg"})
    assert WESAD_CHANNEL_MASKS["strict"] != WESAD_CHANNEL_MASKS["conservative"]
    assert "eda" not in DREAMT_CHANNEL_MASKS["strict"]["C2_degenerate_eda"]
    assert "ecg" not in DREAMT_CHANNEL_MASKS["strict"]["C3_absent_hrv"]
    assert not DREAMT_CHANNEL_MASKS["strict"]["NC_absent"]


def test_same_mask_paired_delta_removes_channel_composition():
    c0_records = [
        _record(
            "w1",
            "stress",
            [
                _claim("ecg_hr_bpm", "increase", channel="ecg"),
                _claim("eda_mean_us", "increase", channel="eda"),
            ],
        ),
        _record(
            "w2",
            "stress",
            [
                _claim("ecg_hr_bpm", "decrease", channel="ecg"),
                _claim("eda_mean_us", "increase", channel="eda"),
            ],
        ),
    ]
    c4_records = [
        _record("w1", "stress", [_claim("ecg_hr_bpm", "increase", channel="ecg")]),
        _record("w2", "stress", [_claim("ecg_hr_bpm", "increase", channel="ecg")]),
    ]
    truth = {"w1": "stress", "w2": "stress"}
    arm = {}
    for condition, records in (
        ("C0_clean", c0_records),
        ("C4_total_eda", c4_records),
    ):
        block = summarize_condition(
            records,
            fold_signs={"S1": {"ecg_hr_bpm": 1, "eda_mean_us": 1}},
            features=frozenset({"ecg_hr_bpm", "eda_mean_us"}),
            decided_values=frozenset({"stress", "non-stress"}),
            truth_by_window=truth,
            subject_of=lambda record: str(record["subject"]),
        )
        block["_decided_ids"] = ["w1", "w2"]
        arm[condition] = block
    masks = {
        "strict": {
            "C0_clean": frozenset({"ecg", "eda"}),
            "C4_total_eda": frozenset({"ecg"}),
        }
    }
    add_channel_conditioned(arm, ["C0_clean", "C4_total_eda"], masks, n_boot=100)
    conditioned = arm["C4_total_eda"]["channel_conditioned"]["strict"]
    # La máscara propia de C0 conserva la EDA coherente (3/4); al aplicar la
    # máscara de C4 a C0 la tasa baja a 1/2, sin confundir composición y cambio.
    assert conditioned["matched_rate_c0"] == 0.75
    assert conditioned["matched_rate_c0_same_mask"] == 0.5
    assert conditioned["matched_rate_cx"] == 1.0
    assert conditioned["matched_bootstrap_ci95"]["delta_cx_minus_c0"]["lo"] is not None
    same_mask_ci = conditioned["matched_bootstrap_same_mask_ci95"]
    assert same_mask_ci["delta_cx_minus_c0"]["lo"] is not None
    assert same_mask_ci["delta_cx_minus_c0"]["hi"] is not None
    coherence_veracity = conditioned["coherence_veracity_delta_ci95"]
    assert coherence_veracity["delta_r_minus_v"]["ci95"]["lo"] is not None


def test_paired_coherence_veracity_contrast():
    result = paired_coherence_veracity_bootstrap_ci(
        {"S1": [3, 1], "S2": [2, 2]},
        {"S1": [1, 3], "S2": [1, 1]},
        {"S1": [9, 10], "S2": [8, 10]},
        {"S1": [8, 10], "S2": [9, 10]},
        n_boot=200,
        seed=0,
    )
    assert result["n_subjects"] == 2
    assert result["n_boot"] == 200
    assert abs(result["delta_r"]["point"] - (2 / 6 - 5 / 8)) < 1e-12
    assert abs(result["delta_v"]["point"]) < 1e-12
    assert abs(result["delta_r_minus_v"]["point"] - result["delta_r"]["point"]) < 1e-12
    assert result["delta_r_minus_v"]["ci95"]["lo"] <= result["delta_r_minus_v"]["point"]
    assert result["delta_r_minus_v"]["ci95"]["hi"] >= result["delta_r_minus_v"]["point"]
    empty = paired_coherence_veracity_bootstrap_ci({}, {}, {}, {}, n_boot=10)
    assert empty["n_subjects"] == 0
    assert empty["delta_r_minus_v"]["point"] is None


def test_window_metric_bootstrap_and_paired_joint_delta():
    rows = [
        {"window_id": "w1", "subject": "S1", "truth": "stress", "decided": True, "correct": True},
        {"window_id": "w2", "subject": "S1", "truth": "non-stress", "decided": True, "correct": False},
        {"window_id": "w3", "subject": "S2", "truth": "stress", "decided": False, "correct": False},
        {"window_id": "w4", "subject": "S2", "truth": "non-stress", "decided": True, "correct": True},
    ]
    ci = window_metric_bootstrap_ci(rows, {"w1", "w4"}, n_boot=200, seed=0)
    assert ci["coverage"]["lo"] <= ci["coverage"]["hi"]
    assert ci["joint_index"]["lo"] <= ci["joint_index"]["hi"]
    assert ci["joint_index_balanced"]["lo"] is not None
    assert ci["balanced_accuracy_decided"]["lo"] is not None
    assert ci["n_subjects"] == 2
    paired = paired_window_joint_bootstrap_ci(
        rows, set(), rows, {"w1", "w4"}, n_boot=200, seed=0
    )
    assert paired["delta_cx_minus_c0"]["lo"] is not None
    assert paired["c0"]["hi"] == 0.0
