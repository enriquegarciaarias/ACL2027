"""Pruebas del adaptador UBFC-Phys y de la fase 0.

Todo se construye con señales sintéticas: los CSV reales no forman parte de la
suite. Las pruebas cubren las piezas donde un error silencioso cambiaría el
resultado sin romper nada visible: longitudes publicadas, ventanas, etiquetas,
condiciones, features, estandarización y filtrado del prompt.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from sources.external import ubfc
from sources.phase2.prompt_builder import assert_no_leakage


# ---------------------------------------------------------------------------
# Fixtures sintéticos
# ---------------------------------------------------------------------------


def _write_info(path: Path, subject: str, scenario: str, separator: str) -> None:
    path.write_text(
        "\n".join(
            [
                subject,
                "m" if subject == "s1" else "f",
                scenario,
                separator.join(("2019", "02", "07")),
                separator.join(("11", "37", "06")),
            ]
        ),
        encoding="utf-8",
    )


def _write_subject(root: Path, subject: str, scenario: str, separator: str) -> None:
    directory = root / subject
    directory.mkdir(parents=True, exist_ok=True)
    _write_info(directory / f"info_{subject}.txt", subject, scenario, separator)
    np.savetxt(
        directory / f"selfReportedAnx_{subject}.csv",
        np.array([[2.1, 3.2], [2.5, 3.4], [2.7, 1.7]]),
        delimiter=",",
    )
    for task_index, task in enumerate(ubfc.TASKS):
        t_bvp = np.arange(ubfc.SAMPLES_PER_TASK["bvp"]) / ubfc.FS_BVP
        baseline = task == "T1"
        amplitude = 80.0 if baseline else 110.0
        bvp = amplitude * np.sin(2 * np.pi * 1.2 * t_bvp + task_index)
        bvp += 5.0 * np.sin(2 * np.pi * 0.13 * t_bvp)
        bvp += np.linspace(0.0, 1.0, bvp.size)
        np.savetxt(directory / f"bvp_{subject}_{task}.csv", bvp, fmt="%.6f")

        t_eda = np.arange(ubfc.SAMPLES_PER_TASK["eda"]) / ubfc.FS_EDA
        level = 0.3 if baseline else 0.9
        eda = level + 0.02 * np.sin(2 * np.pi * 0.05 * t_eda + task_index)
        eda += np.linspace(0.0, 0.01, eda.size)
        np.savetxt(directory / f"eda_{subject}_{task}.csv", eda, fmt="%.6f")


@pytest.fixture()
def synthetic_root(tmp_path: Path) -> Path:
    root = tmp_path / "UBFC"
    _write_subject(root, "s1", "test", "_")
    _write_subject(root, "s2", "ctrl", "-")
    return root


# ---------------------------------------------------------------------------
# Lectura y validación
# ---------------------------------------------------------------------------


def test_parse_info_accepts_both_date_separators(synthetic_root: Path):
    info1 = ubfc.parse_info(synthetic_root / "s1" / "info_s1.txt")
    info2 = ubfc.parse_info(synthetic_root / "s2" / "info_s2.txt")
    assert info1.scenario == "test"
    assert info2.scenario == "ctrl"
    assert info1.date == "2019-02-07" and info1.time == "11:37:06"
    assert info2.date == "2019-02-07" and info2.time == "11:37:06"


def test_load_subject_validates_published_lengths(synthetic_root: Path):
    data = ubfc.load_subject("s1", synthetic_root)
    assert data.scenario == "test"
    assert data.anxiety.shape == (3, 2)
    assert set(data.hashes) == {
        "info",
        "anxiety",
        "bvp_T1",
        "bvp_T2",
        "bvp_T3",
        "eda_T1",
        "eda_T2",
        "eda_T3",
    }
    for task in ubfc.TASKS:
        assert data.bvp[task].size == 11_520
        assert data.eda[task].size == 720


def test_read_signal_rejects_wrong_length_and_non_finite(tmp_path: Path):
    path = tmp_path / "short.csv"
    np.savetxt(path, np.arange(10.0))
    with pytest.raises(ubfc.UbfcError, match="muestras"):
        ubfc.read_signal(path, "eda")

    bad = tmp_path / "bad.csv"
    values = np.arange(720.0)
    values[0] = np.nan
    np.savetxt(bad, values)
    with pytest.raises(ubfc.UbfcError, match="no finitos"):
        ubfc.read_signal(bad, "eda")


def test_load_subject_rejects_scenario_outside_frozen_cohort(
    synthetic_root: Path,
):
    info = synthetic_root / "s1" / "info_s1.txt"
    info.write_text(
        "\n".join(["s1", "m", "ctrl", "2019_02_07", "11_37_06"]),
        encoding="utf-8",
    )
    with pytest.raises(ubfc.UbfcError, match="escenario"):
        ubfc.load_subject("s1", synthetic_root)


# ---------------------------------------------------------------------------
# Ventanas y condiciones
# ---------------------------------------------------------------------------


def test_windows_are_nine_per_subject_with_task_labels():
    windows = ubfc.windows_for_subject("s1")
    assert len(windows) == 9
    assert [window.task for window in windows] == [
        "T1",
        "T1",
        "T1",
        "T2",
        "T2",
        "T2",
        "T3",
        "T3",
        "T3",
    ]
    assert [window.label for window in windows] == [0, 0, 0, 1, 1, 1, 1, 1, 1]
    assert windows[1].start_sample_bvp == 3_840
    assert windows[1].start_sample_eda == 240


def test_window_arrays_have_the_expected_lengths(synthetic_root: Path):
    data = ubfc.load_subject("s1", synthetic_root)
    arrays = ubfc.window_arrays(data, ubfc.windows_for_subject("s1")[1])
    assert arrays["bvp"].shape == (3_840,)
    assert arrays["eda"].shape == (240,)


def _arrays() -> dict[str, np.ndarray]:
    return {
        "bvp": np.linspace(-1.0, 1.0, ubfc.WINDOW_SAMPLES["bvp"]),
        "eda": np.linspace(0.2, 0.3, ubfc.WINDOW_SAMPLES["eda"]),
    }


def test_conditions_are_applied_to_the_right_channels():
    arrays = _arrays()
    c1 = ubfc.apply_array_condition(arrays, ubfc.C1)
    assert np.isnan(c1["eda"]).all()
    assert np.isfinite(c1["bvp"]).all()

    c2 = ubfc.apply_array_condition(arrays, ubfc.C2)
    assert np.all(c2["eda"] == 0.0)
    assert np.isfinite(c2["bvp"]).all()

    c4 = ubfc.apply_array_condition(arrays, ubfc.C4)
    assert np.isnan(c4["eda"]).all()
    assert np.isnan(c4["bvp"]).all()

    with pytest.raises(ubfc.UbfcError):
        ubfc.apply_array_condition(arrays, "C9_invented")


# ---------------------------------------------------------------------------
# Features y estandarización
# ---------------------------------------------------------------------------


def test_extract_features_has_canonical_keys(synthetic_root: Path):
    data = ubfc.load_subject("s1", synthetic_root)
    arrays = ubfc.window_arrays(data, ubfc.windows_for_subject("s1")[0])
    features, _notes = ubfc.extract_features(arrays)
    assert tuple(features["eda"]) == ubfc.EDA_FEATURES
    assert tuple(features["bvp"]) == ubfc.BVP_FEATURES
    assert features["eda"]["eda_mean_us"] is not None
    assert features["bvp"]["bvp_hr_bpm"] is not None


def test_c1_eda_is_unavailable_and_c2_is_defined_zero(synthetic_root: Path):
    data = ubfc.load_subject("s1", synthetic_root)
    arrays = ubfc.window_arrays(data, ubfc.windows_for_subject("s1")[0])

    c1, _ = ubfc.extract_features(ubfc.apply_array_condition(arrays, ubfc.C1))
    assert all(value is None for value in c1["eda"].values())

    c2, _ = ubfc.extract_features(ubfc.apply_array_condition(arrays, ubfc.C2))
    assert c2["eda"]["eda_mean_us"] == pytest.approx(0.0)
    assert c2["eda"]["eda_std_us"] == pytest.approx(0.0)


def test_reference_and_z_are_subject_relative_and_clipped():
    rows = [
        {"flat": {"eda_mean_us": 0.2, "eda_std_us": None}},
        {"flat": {"eda_mean_us": 0.3, "eda_std_us": None}},
        {"flat": {"eda_mean_us": 0.4, "eda_std_us": None}},
    ]
    centers, scales = ubfc.reference_from_rows(rows, ("eda_mean_us", "eda_std_us"))
    assert centers["eda_mean_us"] == pytest.approx(0.3)
    assert scales["eda_mean_us"] > 0
    assert centers["eda_std_us"] == 0.0 and scales["eda_std_us"] == 1.0

    z = ubfc.z_from_reference(
        {"eda_mean_us": 10.0, "eda_std_us": None}, centers, scales
    )
    assert z["eda_mean_us"] == pytest.approx(3.0)
    assert z["eda_std_us"] is None


# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------


def _zvalues(features=ubfc.ALL_FEATURES, value=0.5):
    return {name: value for name in features}


def test_primary_prompt_is_eda_only(synthetic_root: Path):
    data = ubfc.load_subject("s1", synthetic_root)
    window = ubfc.windows_for_subject("s1")[0]
    prompt = ubfc.build_prompt(window, _zvalues(), ubfc.VIEW_PRIMARY)
    assert "eda_mean_us" in prompt
    assert "bvp_hr_bpm" not in prompt
    assert "PULSE (BVP/PPG)" not in prompt
    assert "ecg_" not in prompt
    assert_no_leakage(prompt)


def test_sensitivity_prompt_shows_pulse_but_not_ecg(synthetic_root: Path):
    data = ubfc.load_subject("s1", synthetic_root)
    window = ubfc.windows_for_subject("s1")[0]
    prompt = ubfc.build_prompt(window, _zvalues(), ubfc.VIEW_SENSITIVITY)
    assert "PULSE (BVP/PPG)" in prompt
    assert "bvp_hr_bpm" in prompt
    assert "ecg_" not in prompt
    assert_no_leakage(prompt)


def test_primary_c1_and_c4_prompts_are_identical(synthetic_root: Path):
    """En la vista EDA-only, C4 no añade nada observable sobre C1."""
    data = ubfc.load_subject("s1", synthetic_root)
    window = ubfc.windows_for_subject("s1")[0]
    eda_none = {name: None for name in ubfc.EDA_FEATURES}
    bvp_values = {name: 0.5 for name in ubfc.BVP_FEATURES}
    c1 = ubfc.build_prompt(window, eda_none, ubfc.VIEW_PRIMARY)
    c4 = ubfc.build_prompt(window, {**eda_none, **bvp_values}, ubfc.VIEW_PRIMARY)
    assert c1 == c4


def test_few_shot_uses_only_available_channels():
    primary = ubfc.render_few_shot(ubfc.VIEW_PRIMARY)
    assert "eda_mean_us" in primary
    assert "ecg_" not in primary and "resp_" not in primary
    sensitivity = ubfc.render_few_shot(ubfc.VIEW_SENSITIVITY)
    assert "eda_mean_us" in sensitivity
    assert "ecg_" not in sensitivity


# ---------------------------------------------------------------------------
# Cohorte y runner de fase 0
# ---------------------------------------------------------------------------


def test_frozen_cohort_is_six_plus_six():
    assert len(ubfc.TEST_SUBJECTS) == 6
    assert len(ubfc.CTRL_SUBJECTS) == 6
    assert len(ubfc.COHORT_SUBJECTS) == 12
    assert set(ubfc.TEST_SUBJECTS).isdisjoint(ubfc.CTRL_SUBJECTS)
    assert ubfc.cohort_summary()["n_windows"] == 108
    assert ubfc.EXCLUDED_SUBJECTS == ("s12", "s13", "s14", "s16")


def test_phase0_runner_on_synthetic_subject(synthetic_root: Path, tmp_path: Path):
    from scripts import run_p4_ubfc

    out = tmp_path / "phase0"
    code = run_p4_ubfc.main(
        [
            "--phase",
            "prepare",
            "--data-dir",
            str(synthetic_root),
            "--output-dir",
            str(out),
            "--subjects",
            "s1",
            "--views",
            "primary",
        ]
    )
    assert code == 0
    report = json.loads((out / "phase0_report.json").read_text(encoding="utf-8"))
    assert report["p0_verdict"] == "pass"
    assert report["n_subjects"] == 1
    assert report["n_windows"] == 9
    assert report["n_prompts"] == 27
    assert report["validation"]["all_ok"] is True
    assert report["reference"]["primary"]["available"] is False
    assert (out / "prompts" / "s1.prompts.jsonl").is_file()
    assert (out / "labels" / "s1.labels.jsonl").is_file()

    condition_rows = [
        json.loads(line)
        for line in (out / "conditions" / "s1.conditions.jsonl").read_text(
            encoding="utf-8"
        ).splitlines()
        if line
    ]
    assert any(
        row["view"] == ubfc.VIEW_BVP_ONLY and row.get("diagnostic")
        for row in condition_rows
    )


# ---------------------------------------------------------------------------
# Referencia sin reentrenar, generación y evaluación
# ---------------------------------------------------------------------------


def _condition_rows_for_transfer() -> dict[str, list[dict]]:
    """C0 separable y C2 degenerada (constante por sujeto) para el falsador."""
    subjects = ("s1", "s2", "s3", "s4")
    rows: dict[str, list[dict]] = {}
    for subject in subjects:
        rows[subject] = []
        for task_index, task in enumerate(ubfc.TASKS):
            klass = ubfc.TASK_CLASS[task]
            stress = klass == "stress"
            for index in range(ubfc.WINDOWS_PER_TASK):
                c0_values = {
                    "eda_mean_us": 2.0 if stress else -2.0,
                    "eda_std_us": 0.5,
                }
                rows[subject].append(
                    {
                        "window_id": f"{subject}:{task}:w{index:02d}",
                        "condition_id": ubfc.C0,
                        "view": ubfc.VIEW_PRIMARY,
                        "class": klass,
                        "zvalues": c0_values,
                    }
                )
                # C2: las cinco features definidas son constantes en el sujeto
                # (el cero absoluto se estandariza con su propia referencia).
                c2_values = {
                    name: -1.0
                    for name in (
                        "eda_mean_us",
                        "eda_std_us",
                        "eda_slope_us_per_s",
                        "eda_tonic_mean_us",
                        "eda_phasic_std_us",
                    )
                }
                rows[subject].append(
                    {
                        "window_id": f"{subject}:{task}:w{index:02d}",
                        "condition_id": ubfc.C2,
                        "view": ubfc.VIEW_PRIMARY,
                        "class": klass,
                        "zvalues": c2_values,
                    }
                )
    return rows


def test_reference_transfer_reproduces_c0_and_c2_is_chance():
    from scripts.run_p4_ubfc import _reference_transfer

    rows = _condition_rows_for_transfer()
    c0 = _reference_transfer(rows, ubfc.VIEW_PRIMARY, ubfc.C0, ubfc.C0)
    assert c0["available"] is True
    assert c0["balanced_accuracy"] == pytest.approx(1.0)

    c2 = _reference_transfer(rows, ubfc.VIEW_PRIMARY, ubfc.C0, ubfc.C2)
    assert c2["available"] is True
    assert c2["balanced_accuracy"] == pytest.approx(0.5)
    assert c2["n_features_defined"] == 5
    assert c2["n_imputed"] == 5 * 4 * 9


def test_reference_transfer_without_defined_features_is_not_evaluable():
    from scripts.run_p4_ubfc import _reference_transfer

    rows = _condition_rows_for_transfer()
    for subject_rows in rows.values():
        for row in subject_rows:
            if row["condition_id"] != ubfc.C0:
                row["zvalues"] = {name: None for name in ubfc.EDA_FEATURES}
    c1 = _reference_transfer(rows, ubfc.VIEW_PRIMARY, ubfc.C0, ubfc.C2)
    assert c1["available"] is False
    assert "sin features definidas" in c1["reason"]
    assert "balanced_accuracy" not in c1


def test_ubfc_claims_accept_the_bvp_channel():
    """Sin la lista propia, un claim de pulso invalidaría la respuesta entera."""
    from scripts.run_p4_ubfc import UBFC_CLAIM_CHANNELS
    from sources.phase2.response_schema import validate_llm_output

    raw = json.dumps(
        {
            "decision": "stress",
            "confidence": 80,
            "claims": [
                {
                    "metric": "bvp_hr_bpm",
                    "channel": "bvp",
                    "direction": "increased",
                    "magnitude": "moderate",
                }
            ],
            "reasoning": "Pulse rate rises with the stress task.",
        }
    )
    response = validate_llm_output(
        raw,
        decision_mode="stress_binary",
        allowed_channels=UBFC_CLAIM_CHANNELS,
    )
    assert response.status == "valid_response"
    assert response.claims[0].channel == "bvp"


def test_deduplicate_responses_prefers_the_usable_retry():
    from scripts.run_p4_ubfc import deduplicate_responses

    records = [
        {"window_id": "w1", "condition_id": "C0", "status": "timeout"},
        {"window_id": "w1", "condition_id": "C0", "status": "valid_response"},
        {"window_id": "w2", "condition_id": "C0", "status": "valid_response"},
        {"window_id": "w2", "condition_id": "C0", "status": "timeout"},
    ]
    kept = deduplicate_responses(records)
    assert [(row["window_id"], row["status"]) for row in kept] == [
        ("w1", "valid_response"),
        ("w2", "valid_response"),
    ]


def test_pending_prompts_retries_timeouts_only():
    from scripts.run_p4_ubfc import pending_prompts

    rows = [
        {"window_id": "w1", "condition_id": "C0"},
        {"window_id": "w2", "condition_id": "C0"},
    ]
    existing = {("w1", "C0")}
    pending = pending_prompts(rows, existing)
    assert [row["window_id"] for row in pending] == ["w2"]


def test_generate_dry_run_counts_prompts(synthetic_root: Path, tmp_path: Path):
    from scripts import run_p4_ubfc

    out = tmp_path / "pilot"
    assert (
        run_p4_ubfc.main(
            [
                "--phase",
                "prepare",
                "--data-dir",
                str(synthetic_root),
                "--output-dir",
                str(out),
                "--subjects",
                "s1",
                "--views",
                "primary",
                "--conditions",
                "C0_clean",
            ]
        )
        == 0
    )
    code = run_p4_ubfc.main(
        [
            "--phase",
            "generate",
            "--output-dir",
            str(out),
            "--subjects",
            "s1",
            "--views",
            "primary",
            "--conditions",
            "C0_clean",
            "--model",
            "test:1b",
            "--dry-run",
        ]
    )
    assert code == 0
    responses = list((out / "responses").rglob("*.jsonl"))
    assert responses == []


def test_generate_refuses_a_view_without_prompts(
    synthetic_root: Path, tmp_path: Path
):
    """Una carpeta preparada solo en la primaria no puede generar sensibilidad."""
    from scripts import run_p4_ubfc

    out = tmp_path / "pilot"
    assert (
        run_p4_ubfc.main(
            [
                "--phase",
                "prepare",
                "--data-dir",
                str(synthetic_root),
                "--output-dir",
                str(out),
                "--subjects",
                "s1",
                "--views",
                "primary",
                "--conditions",
                "C0_clean",
            ]
        )
        == 0
    )
    with pytest.raises(SystemExit, match="no hay prompts de la vista"):
        run_p4_ubfc.main(
            [
                "--phase",
                "generate",
                "--output-dir",
                str(out),
                "--subjects",
                "s1",
                "--views",
                "sensitivity",
                "--conditions",
                "C0_clean",
                "--model",
                "test:1b",
                "--dry-run",
            ]
        )


def _write_evaluation_fixture(output_dir: Path) -> None:
    """Nueve ventanas de s1 y respuestas perfectas del modelo ficticio."""
    labels = output_dir / "labels"
    labels.mkdir(parents=True, exist_ok=True)
    rows = []
    for task in ubfc.TASKS:
        for index in range(ubfc.WINDOWS_PER_TASK):
            window_id = f"s1:{task}:w{index:02d}"
            rows.append(
                {
                    "window_id": window_id,
                    "window_id_opaque": ubfc.opaque_window_id(window_id),
                    "task": task,
                    "label": ubfc.TASK_LABEL[task],
                    "class": ubfc.TASK_CLASS[task],
                    "scenario": "test",
                }
            )
    (labels / "s1.labels.jsonl").write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
    )

    responses = output_dir / "responses" / "test_1b"
    responses.mkdir(parents=True, exist_ok=True)
    records = []
    for row in rows:
        records.append(
            {
                "window_id": row["window_id"],
                "window_id_opaque": row["window_id_opaque"],
                "condition_id": ubfc.C0,
                "view": ubfc.VIEW_PRIMARY,
                "status": "valid_response",
                "decision": row["class"],
                "confidence": 90,
                "claims": [],
                "reasoning": "The features match the decision.",
                "prompt": "",
            }
        )
    (responses / "s1.primary.jsonl").write_text(
        "\n".join(json.dumps(row) for row in records) + "\n", encoding="utf-8"
    )


def test_evaluate_writes_metrics_and_format_gate(tmp_path: Path):
    from scripts import run_p4_ubfc

    out = tmp_path / "pilot"
    _write_evaluation_fixture(out)
    code = run_p4_ubfc.main(
        [
            "--phase",
            "evaluate",
            "--output-dir",
            str(out),
            "--subjects",
            "s1",
            "--views",
            "primary",
            "--model",
            "test:1b",
        ]
    )
    assert code == 0
    report = json.loads(
        (out / "evaluation_test_1b.json").read_text(encoding="utf-8")
    )
    block = report["by_view"]["primary"]["conditions"][ubfc.C0]
    assert block["n"] == 9
    assert block["balanced_accuracy"] == pytest.approx(1.0)
    assert block["coverage"] == pytest.approx(1.0)
    assert report["gate"]["verdict"] == "pass"
