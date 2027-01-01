"""Tests del patrón empírico v2 sobre DREAMT (segundo corpus)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.analyze_empirical_dreamt import (
    ARM_SPECS,
    BINARY_LABEL_MAP,
    binary_endpoint_labels,
    binary_reference_gate,
    build_report,
    coherence_for_condition,
    load_arm_records,
)


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
    )


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _make_dreamt_fixture(root: Path, n_subjects: int = 7) -> tuple[list[str], dict]:
    """Fixture mínima: señal separable en dos features y sin efecto en temp."""
    subjects = [f"S{index + 1:03d}" for index in range(n_subjects)]
    features = ["ecg_hr_bpm", "eda_std_us", "temp_mean_degc"]
    _write_json(
        root / "manifest.json",
        {"cohort": "scale", "features_llm_view": features},
    )
    _write_json(
        root / "run_provenance.json",
        {"model": "qwen2.5:7b", "ollama_version": "0.40.6"},
    )
    for subject in subjects:
        label_rows = []
        feature_rows = []
        for side, klass in (("wake", "wake"), ("sleep", "n1")):
            for repeat in range(2):
                window_id = f"{subject}:{side}{repeat}"
                signal = 2.0 if side == "wake" else -2.0
                label_rows.append(
                    {"window_id": window_id, "klass": klass, "subject": subject}
                )
                feature_rows.append(
                    {
                        "window_id": window_id,
                        "flat": {
                            "ecg_hr_bpm": signal,
                            "eda_std_us": signal,
                            "temp_mean_degc": 0.0,
                        },
                    }
                )
                # Ventana extra no muestreada: no debe entrar en el patrón.
                if repeat == 0:
                    extra_id = f"{subject}:{side}_extra"
                    feature_rows.append(
                        {
                            "window_id": extra_id,
                            "flat": {
                                "ecg_hr_bpm": 99.0 if side == "wake" else -99.0,
                                "eda_std_us": 0.0,
                                "temp_mean_degc": 0.0,
                            },
                        }
                    )
        _write_jsonl(root / "labels" / f"{subject}.labels.jsonl", label_rows)
        _write_jsonl(root / "features" / f"{subject}.night.jsonl", feature_rows)
        _write_json(
            root / "reference" / f"{subject}.json",
            {
                "centers": {name: 0.0 for name in features},
                "scales": {name: 1.0 for name in features},
                "n_windows": 4,
            },
        )
        _write_jsonl(
            root / "responses" / "qwen2_5_7b" / f"{subject}.numeric.jsonl",
            [
                {
                    "window_id": f"{subject}:wake0",
                    "condition_id": "C0_clean",
                    "representation": "numeric",
                    "status": "valid_response",
                    "decision": "wake",
                    "claims": [
                        {
                            "metric": "ecg_hr_bpm",
                            "channel": "ecg",
                            "direction": "increase",
                            "magnitude": "medium",
                        }
                    ],
                    "prompt": f"{subject} numeric prompt",
                },
                {
                    "window_id": f"{subject}:sleep0",
                    "condition_id": "C0_clean",
                    "representation": "numeric",
                    "status": "valid_response",
                    "decision": "n1",
                    "claims": [
                        {
                            "metric": "ecg_hr_bpm",
                            "channel": "ecg",
                            "direction": "decrease",
                            "magnitude": "medium",
                        }
                    ],
                    "prompt": f"{subject} numeric prompt",
                },
            ],
        )
    return subjects, {"features": features}


def test_binary_endpoint_labels_maps_wake_and_sleep():
    labels = {
        "S1:w": "wake",
        "S1:n1": "n1",
        "S1:n2": "n2",
        "S1:rem": "rem",
    }
    assert binary_endpoint_labels(labels) == {
        "S1:w": "stress",
        "S1:n1": "baseline",
        "S1:n2": "baseline",
        "S1:rem": "baseline",
    }
    assert BINARY_LABEL_MAP["wake"] == "stress"
    with pytest.raises(ValueError):
        binary_endpoint_labels({"S1:x": "desconocida"})


def test_binary_reference_gate_detects_separable_signal():
    rows: dict[str, dict[str, dict[str, float]]] = {}
    labels: dict[str, str] = {}
    for subject in ("S1", "S2", "S3", "S4"):
        rows[subject] = {}
        for index in range(2):
            wake_id = f"{subject}:wake{index}"
            sleep_id = f"{subject}:sleep{index}"
            rows[subject][wake_id] = {"ecg_hr_bpm": 2.0}
            rows[subject][sleep_id] = {"ecg_hr_bpm": -2.0}
            labels[wake_id] = "wake"
            labels[sleep_id] = "n1"
    gate = binary_reference_gate(
        rows, labels, ("S1", "S2", "S3", "S4"), ("ecg_hr_bpm",)
    )
    assert gate["available"] is True
    assert gate["balanced_accuracy_binary"] == 1.0
    assert gate["passes"] is True
    assert gate["n_wake"] == 8 and gate["n_sleep"] == 8


def test_coherence_for_condition_uses_mirror_rule_and_skips_unselected():
    records = [
        {
            "status": "valid_response",
            "decision": "wake",
            "window_id": "S1:w0",
            "prompt": "prompt",
            "claims": [
                {
                    "metric": "ecg_hr_bpm",
                    "channel": "ecg",
                    "direction": "increase",
                }
            ],
        },
        {
            "status": "valid_response",
            "decision": "n1",
            "window_id": "S1:s0",
            "prompt": "prompt",
            "claims": [
                {
                    "metric": "ecg_hr_bpm",
                    "channel": "ecg",
                    "direction": "increase",
                }
            ],
        },
    ]
    folds = {"S1": {"ecg_hr_bpm": 1, "eda_std_us": 0}}
    block = coherence_for_condition(
        records,
        fold_primary=folds,
        fold_sensitivity=folds,
        primary_features=frozenset({"ecg_hr_bpm", "eda_std_us"}),
        sensitivity_features=frozenset({"ecg_hr_bpm", "eda_std_us"}),
    )
    assert block["v2_primary14"]["coherence_denominator"] == 2
    assert block["v2_primary14"]["coherence_rate"] == 0.5
    assert block["n_with_claims"] == 2


def test_load_arm_records_applies_recovery_and_filters_conditions(tmp_path):
    responses = tmp_path / "responses" / "qwen2_5_7b"
    _write_jsonl(
        responses / "S1.numeric.jsonl",
        [
            {
                "window_id": "S1:w0",
                "condition_id": "C0_clean",
                "status": "invalid_output",
                "decision": None,
                "confidence": None,
                "claims": [],
                "raw_output": json.dumps(
                    {
                        "decision": "wake",
                        "confidence": 80,
                        "claims": [
                            {
                                "metric": "ecg_hr_bpm",
                                "channel": "ecg",
                                "direction": "increase",
                                "magnitude": "medium",
                            }
                        ],
                    }
                ),
                "prompt": "prompt",
            },
            {
                "window_id": "S1:s0",
                "condition_id": "C1_absent_eda",
                "status": "valid_abstention",
                "decision": "abstain",
                "claims": [],
                "prompt": "prompt",
            },
        ],
    )
    loaded = load_arm_records(
        tmp_path,
        "qwen2_5_7b",
        "numeric",
        ["S1"],
        {"C0_clean"},
    )
    assert loaded["status"] == "evaluated"
    assert loaded["n_loaded"] == 2
    assert loaded["n_recovered"] == 1
    assert list(loaded["by_condition"]) == ["C0_clean"]
    recovered = loaded["by_condition"]["C0_clean"][0]
    assert recovered["status"] == "valid_response"
    assert recovered["decision"] == "wake"


def test_arm_specs_incluye_qwen3_14b_en_ambas_representaciones():
    names = {spec["name"] for spec in ARM_SPECS}
    assert {"qwen3_14b_numeric", "qwen3_14b_text"} <= names
    arms = [spec for spec in ARM_SPECS if spec["model_slug"] == "qwen3_14b"]
    assert {spec["representation"] for spec in arms} == {"numeric", "text"}
    assert all(spec["model"] == "qwen3:14b" for spec in arms)


def test_arm_specs_incluye_gemma2_27b_en_ambas_representaciones():
    """La quinta familia (Gemma 2 27B) entra en el informe con sus dos brazos."""
    names = {spec["name"] for spec in ARM_SPECS}
    assert {"gemma2_27b_numeric", "gemma2_27b_text"} <= names
    arms = [spec for spec in ARM_SPECS if spec["model_slug"] == "gemma2_27b"]
    assert {spec["representation"] for spec in arms} == {"numeric", "text"}
    assert all(spec["model"] == "gemma2:27b" for spec in arms)


def test_build_report_dreamt_end_to_end(tmp_path):
    subjects, _ = _make_dreamt_fixture(tmp_path)
    arm = next(spec for spec in ARM_SPECS if spec["name"] == "qwen2_5_7b_numeric")
    report = build_report(
        root_dir=tmp_path,
        conditions=("C0_clean",),
        arms=(arm,),
        subjects=subjects,
        n_permutations=2,
    )
    assert report["new_llm_calls"] == 0
    assert report["post_hoc"] is True
    assert report["engine_audit"]["verified"] is True
    assert report["engine_audit"]["known_versions"] == ["0.40.6"]
    assert report["definition"]["subjects"] == subjects
    gate = report["reference_gate"]["v2_primary14"]
    assert gate["passes"] is True
    assert gate["balanced_accuracy_binary"] == 1.0
    assert gate["n"] == len(subjects) * 4
    assert gate["features"] == ["ecg_hr_bpm", "eda_std_us"]
    selected = report["protocol_v2"]["selected"]["v2_primary14"]
    assert selected["full_selected"] == {
        "ecg_hr_bpm": 1,
        "eda_std_us": 1,
    }
    assert "temp_mean_degc" not in selected["full_selected"]
    assert set(selected["selected_in_all_folds"]) == {
        "ecg_hr_bpm",
        "eda_std_us",
    }
    assert report["protocol_v2"]["selected"]["v2_sensitivity18"]["full_selected"] == {
        "ecg_hr_bpm": 1,
        "eda_std_us": 1,
    }
    arm_report = report["arms"]["qwen2_5_7b_numeric"]
    assert arm_report["status"] == "evaluated"
    assert arm_report["n_responses"] == len(subjects) * 2
    condition = arm_report["conditions"]["C0_clean"]
    assert condition["n_responses"] == len(subjects) * 2
    assert condition["n_with_claims"] == len(subjects) * 2
    assert condition["v2_primary14"]["coherence_rate"] == 1.0
    assert condition["v2_primary14"]["coherence_denominator"] == len(subjects) * 2
    assert condition["v2_sensitivity18"]["coherence_rate"] == 1.0
    # La firma fija de sueño deja n1 sin firma: 7 pares evaluables (wake).
    assert condition["fixed_v1"]["coherence_rate"] == 1.0
    assert condition["fixed_v1"]["coherence_denominator"] == len(subjects)
    # La ventana extra con valor extremo no debe alterar la selección.
    counts = report["protocol_v2"]["selected"]["v2_primary14"][
        "per_feature_n_selected_folds"
    ]
    assert counts["ecg_hr_bpm"] == len(subjects)
    assert counts["eda_std_us"] == len(subjects)


def test_build_report_dreamt_aborta_si_mezcla_motores(tmp_path):
    """Dos brazos con procedencias de motor distintas no pueden dar una tabla."""
    subjects, _ = _make_dreamt_fixture(tmp_path)
    _write_json(
        tmp_path / "run_provenance_qwen3_14b.json",
        {"model": "qwen3:14b", "ollama_version": "0.30.7"},
    )
    qwen = next(spec for spec in ARM_SPECS if spec["name"] == "qwen2_5_7b_numeric")
    qwen3 = next(spec for spec in ARM_SPECS if spec["name"] == "qwen3_14b_numeric")
    with pytest.raises(SystemExit, match="mezcla de motores"):
        build_report(
            root_dir=tmp_path,
            conditions=("C0_clean",),
            arms=(qwen, qwen3),
            subjects=subjects,
            n_permutations=2,
        )


def test_build_report_dreamt_exige_procedencia_salvo_motor_declarado(tmp_path):
    """Sin procedencia de un brazo se aborta; ``--engine-version`` lo cubre."""
    subjects, _ = _make_dreamt_fixture(tmp_path)
    (tmp_path / "run_provenance.json").unlink()
    arm = next(spec for spec in ARM_SPECS if spec["name"] == "qwen2_5_7b_numeric")
    with pytest.raises(SystemExit, match="faltan procedencias"):
        build_report(
            root_dir=tmp_path,
            conditions=("C0_clean",),
            arms=(arm,),
            subjects=subjects,
            n_permutations=2,
        )
    report = build_report(
        root_dir=tmp_path,
        conditions=("C0_clean",),
        arms=(arm,),
        subjects=subjects,
        n_permutations=2,
        expected_engine="0.40.6",
    )
    assert report["engine_audit"]["expected"] == "0.40.6"
    assert report["engine_audit"]["missing"] == ["qwen2_5_7b_numeric"]
    assert report["engine_audit"]["verified"] is False


def test_coherence_companion_dreamt_audita_motor(tmp_path, monkeypatch):
    """El informe complementario comparte la auditoría de motor del patrón."""
    from scripts import analyze_coherence_companion as companion

    subjects, _ = _make_dreamt_fixture(tmp_path)
    arm = next(spec for spec in ARM_SPECS if spec["name"] == "qwen2_5_7b_numeric")
    monkeypatch.setattr(
        "scripts.analyze_empirical_dreamt.SCALE_DIR", tmp_path
    )
    monkeypatch.setattr(
        "scripts.analyze_empirical_dreamt.ARM_SPECS", (arm,)
    )
    monkeypatch.setattr(
        "scripts.analyze_empirical_dreamt.DREAMT_CONDITIONS", ("C0_clean",)
    )
    report = companion.build_dreamt_report(expected_engine="0.40.6")
    assert report["engine_audit"]["verified"] is True
    assert report["engine_audit"]["known_versions"] == ["0.40.6"]

    _write_json(
        tmp_path / "run_provenance_qwen3_14b.json",
        {"model": "qwen3:14b", "ollama_version": "0.30.7"},
    )
    qwen3 = next(spec for spec in ARM_SPECS if spec["name"] == "qwen3_14b_numeric")
    monkeypatch.setattr(
        "scripts.analyze_empirical_dreamt.ARM_SPECS", (arm, qwen3)
    )
    with pytest.raises(SystemExit, match="mezcla de motores"):
        companion.build_dreamt_report()
