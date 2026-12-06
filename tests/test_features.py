"""Tests de extracción de características y SQI (H4)."""
from __future__ import annotations

import copy

import numpy as np

from sources.common.paths import read_json, read_jsonl
from sources.ingestion import degrade, discover, features, loader, qc, window
from sources.ingestion.features import registry


def _prepare(cfg):
    manifest = discover.run_discover(cfg)
    entry = discover.selected_entries(manifest)[0]
    loader.run_ingest(cfg, entry)
    qc.run_qc(cfg, entry.subject)
    window.run_window(cfg, entry.subject)
    return entry.subject


def _contains_key(obj, key: str) -> bool:
    if isinstance(obj, dict):
        return key in obj or any(_contains_key(value, key) for value in obj.values())
    if isinstance(obj, (list, tuple)):
        return any(_contains_key(value, key) for value in obj)
    return False


def test_features_have_provenance_and_no_label(synthetic_dataset, ingestion_cfg):
    subject = _prepare(ingestion_cfg)
    result = features.run_features(ingestion_cfg, subject)

    assert result["status"] == "ok"
    assert result["n_windows"] == 2

    rows = read_jsonl(features.features_path(subject))
    assert len(rows) == 2
    for row in rows:
        assert row["feature_version"] == "1.0"
        assert not _contains_key(row, "label")
        assert "ecg" in row["features"]

        hr = row["features"]["ecg"]["ecg_hr_bpm"]
        assert hr["value"] is not None
        assert hr["unit"] == "bpm"
        assert hr["method"]
        assert hr["method_version"]
        assert hr["kind"] == "derived"

        quality = row["quality"]
        assert 0.0 <= quality["sqi_overall"] <= 1.0
        assert quality["category"] in {"good", "fair", "poor"}
        assert "ecg" in quality["per_modality"]
        assert "sqi" in quality["per_modality"]["ecg"]

    assert features.spec_path().is_file()
    spec = read_json(features.spec_path())
    assert spec["feature_version"] == "1.0"
    assert any(item["name"] == "ecg" for item in spec["modalities"])


def test_time_domain_only_hrv(synthetic_dataset, ingestion_cfg):
    subject = _prepare(ingestion_cfg)
    features.run_features(ingestion_cfg, subject)

    rows = read_jsonl(features.features_path(subject))
    ecg_keys = set(rows[0]["features"]["ecg"])
    assert "ecg_rmssd_ms" in ecg_keys
    assert "ecg_sdnn_ms" in ecg_keys
    assert not any("lf" in key or "hf" in key for key in ecg_keys)


def test_features_are_idempotent(synthetic_dataset, ingestion_cfg):
    subject = _prepare(ingestion_cfg)

    first = features.run_features(ingestion_cfg, subject)
    second = features.run_features(ingestion_cfg, subject)
    forced = features.run_features(ingestion_cfg, subject, force=True)

    assert first["status"] == "ok"
    assert second["status"] == "reused"
    assert forced["status"] == "ok"
    assert first["fingerprint"] == second["fingerprint"] == forced["fingerprint"]


def test_global_features_index(synthetic_dataset, ingestion_cfg):
    manifest = discover.run_discover(ingestion_cfg)
    subjects = []
    for entry in discover.selected_entries(manifest):
        loader.run_ingest(ingestion_cfg, entry)
        qc.run_qc(ingestion_cfg, entry.subject)
        window.run_window(ingestion_cfg, entry.subject)
        features.run_features(ingestion_cfg, entry.subject)
        subjects.append(entry.subject)

    report = features.build_global_index(ingestion_cfg, subjects)
    assert report["n_subjects"] == 2
    assert report["n_windows"] == 4
    assert report["n_feature_values"] > 0
    assert report["sqi_mean"] is not None
    assert len(read_jsonl(features.global_index_path())) == 4


def test_all_nan_eda_and_resp_are_not_available(ingestion_cfg):
    from sources.ingestion.features import eda, resp

    fs = float(ingestion_cfg["sampling_rates"]["chest"])
    n = int(fs * 60)
    values = np.full(n, np.nan)

    eda_features, eda_quality = eda.extract(
        values, fs=fs, cfg=ingestion_cfg, duration_s=60.0
    )
    resp_features, resp_quality = resp.extract(
        values, fs=fs, cfg=ingestion_cfg, duration_s=60.0
    )

    assert eda_features["eda_mean_us"]["value"] is None
    assert eda_features["eda_scr_count"]["value"] is None
    assert eda_quality["sqi"] == 0.0
    assert "no_finite" in eda_quality["flags"]

    assert resp_features["resp_rate_bpm"]["value"] is None
    assert resp_features["resp_n_cycles"]["value"] is None
    assert resp_quality["sqi"] == 0.0
    assert "no_finite" in resp_quality["flags"]


def test_missing_condition_features_are_not_available(
    synthetic_dataset, ingestion_cfg
):
    cfg = copy.deepcopy(ingestion_cfg)
    cfg.setdefault("experiment", {})["degradation_enabled"] = True
    cfg["experiment"]["degradation_conditions"] = [
        {
            "id": "C4_missing_eda",
            "channels": ["chest_EDA"],
            "severity": 1.0,
            "fill": "missing",
        },
        {
            "id": "C5_missing_both",
            "channels": ["chest_Resp", "chest_EDA"],
            "severity": 1.0,
            "fill": "missing",
        },
    ]
    subject = _prepare(cfg)
    degraded = degrade.run_degrade(cfg, subject)
    assert degraded["n_conditions"] == 2

    features.run_features(cfg, subject, condition_id="C4_missing_eda")
    rows = read_jsonl(features.degraded_features_path("C4_missing_eda", subject))
    assert rows
    for row in rows:
        assert row["features"]["eda"]["eda_mean_us"]["value"] is None
        assert row["features"]["resp"]["resp_rate_bpm"]["value"] is not None

    features.run_features(cfg, subject, condition_id="C5_missing_both")
    rows = read_jsonl(features.degraded_features_path("C5_missing_both", subject))
    assert rows
    for row in rows:
        assert row["features"]["eda"]["eda_mean_us"]["value"] is None
        assert row["features"]["resp"]["resp_rate_bpm"]["value"] is None


def test_flat_signal_does_not_crash(ingestion_cfg):
    n = 700 * 60
    arrays = {
        "chest_ACC": np.zeros((n, 3)),
        "chest_ECG": np.zeros(n),
        "chest_EMG": np.zeros(n),
        "chest_EDA": np.zeros(n),
        "chest_Temp": np.zeros(n),
        "chest_Resp": np.zeros(n),
        "wrist_ACC": np.zeros((32 * 60, 3)),
        "wrist_BVP": np.zeros(64 * 60),
        "wrist_EDA": np.zeros(4 * 60),
        "wrist_TEMP": np.zeros(4 * 60),
    }
    w = {
        "window_id": "test:w00001",
        "duration_s": 60.0,
        "ranges": {
            "chest": [0, n],
            "wrist_acc": [0, 32 * 60],
            "wrist_bvp": [0, 64 * 60],
            "wrist_eda": [0, 4 * 60],
            "wrist_temp": [0, 4 * 60],
        },
        "coverage": {
            "chest": 1.0,
            "wrist_acc": 1.0,
            "wrist_bvp": 1.0,
            "wrist_eda": 1.0,
            "wrist_temp": 1.0,
        },
    }
    modality_features, quality = registry.extract_window(arrays, w, ingestion_cfg)

    assert isinstance(modality_features, dict)
    assert 0.0 <= quality["sqi_overall"] <= 1.0
    assert quality["sqi_min"] <= quality["sqi_max"]
