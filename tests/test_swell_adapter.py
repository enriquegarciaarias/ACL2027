"""Pruebas sintéticas del adaptador SWELL-KW (sin descargar el corpus)."""

from __future__ import annotations

import struct
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from sources.external import swell
from sources.phase2.prompt_builder import assert_no_leakage


# ---------------------------------------------------------------------------
# Utilidades sintéticas
# ---------------------------------------------------------------------------


def _cstring_field(text: str, size: int) -> bytes:
    raw = bytearray(size)
    encoded = text.encode("latin1")
    raw[0] = len(encoded)
    raw[1 : 1 + len(encoded)] = encoded
    return bytes(raw)


def write_synthetic_poly5(
    path: Path,
    *,
    version: int = 204,
    fs: int = 4,
    channels: int = 8,
    n_blocks: int = 2,
    samples_per_block: int = 120,
    eda_value: float = 5.0,
    ecg_value: float = 1.0,
) -> Path:
    """Escribe un Poly5 mínimo v203/v204 con 8 canales y 60 s a 4 Hz."""
    fid_length = 32 if version == 204 else 31
    n_signals = channels * 2
    data_block_size = samples_per_block * channels * 4
    header = bytearray()
    header += b"P" * fid_length
    header += struct.pack("<h", version)
    header += _cstring_field("synthetic", 81)
    header += struct.pack("<hh", fs, fs)
    header += bytes([0])
    header += struct.pack("<h", n_signals)
    header += struct.pack("<i", samples_per_block * n_blocks)
    header += b"\x00" * 4
    header += struct.pack("<7h", 2012, 10, 2, 2, 13, 21, 26)
    header += struct.pack("<i", n_blocks)
    header += struct.pack("<HH", samples_per_block, data_block_size)
    header += struct.pack("<h", 0)
    header += b"\x00" * 64
    assert len(header) == (218 if version == 204 else 217)

    descriptors = bytearray()
    for index in range(n_signals):
        raw = bytearray(136)
        raw[:41] = _cstring_field("(Lo) A" if index % 2 == 0 else "(Hi) A", 41)
        raw[45:56] = _cstring_field("uS", 11)
        raw[56:72] = struct.pack("<ffff", 0.0, 1.0, 0.0, 1.0)
        descriptors += raw

    values = np.zeros((samples_per_block, channels), dtype="<f4")
    values[:, swell.RAW_EDA_CHANNEL] = eda_value
    values[:, swell.RAW_ECG_CHANNEL] = ecg_value
    block_bytes = bytes(86) + values.tobytes()
    path.write_bytes(bytes(header + descriptors) + block_bytes * n_blocks)
    return path


# ---------------------------------------------------------------------------
# Tablas F1/F2/overview
# ---------------------------------------------------------------------------


def _f1_fixture(tmp_path: Path) -> Path:
    path = tmp_path / "f1.csv"
    path.write_text(
        "PP,C,Condition,timestamp,HR,RMSSD,SCL,,,,,\n"
        "PP1,1,N,20121002T132300000,70,0.05,100,,,,,\n"
        "PP1,1,N,20121002T132,72,0.04,101,,,,,\n"
        "PP1,1,N,20121002T132500000,999,999,999,,,,,\n",
        encoding="utf-8-sig",
    )
    return path


def test_parse_f1_repairs_truncated_timestamp_and_missing(tmp_path: Path) -> None:
    rows = swell.parse_f1(path=_f1_fixture(tmp_path))
    assert len(rows) == 3
    assert [row.timestamp_repaired for row in rows] == [False, True, False]
    assert rows[1].timestamp == datetime(2012, 10, 2, 13, 24, 0)
    assert rows[0].rmssd_ms == pytest.approx(50.0)
    assert rows[2].hr is None and rows[2].rmssd_s is None and rows[2].scl is None
    assert rows[1].hr == pytest.approx(72.0)


def test_audit_tables_counts_and_label_mismatches(tmp_path: Path) -> None:
    rows = swell.parse_f1(path=_f1_fixture(tmp_path))
    overview = {
        ("PP1", 1): {"Condition": "N"},
        ("PP2", 1): {"Condition": "N"},
    }
    audit = swell.audit_tables(rows, overview)
    assert audit["n_rows"] == 3
    assert audit["n_timestamps_repaired"] == 1
    assert audit["condition_counts"]["N"] == 3
    assert audit["condition_usable"]["N"]["all_three"] == 2
    assert audit["label_mismatches"] == []


def test_parse_overview_and_f2(tmp_path: Path) -> None:
    overview = tmp_path / "overview.tab"
    overview.write_text(
        "PP\tBlock\tCondition\tSCL\n"
        "1\t1\tN\tok\n"
        "2\t2\tI\tok\n",
        encoding="utf-8-sig",
    )
    parsed = swell.parse_overview(path=overview)
    assert parsed[("PP1", 1)]["Condition"] == "N"
    assert parsed[("PP2", 2)]["Condition"] == "I"

    f2 = tmp_path / "f2.txt"
    f2.write_text(
        "PP\tC\ttimestamp\tHR\tRMSSD\tSCL\n"
        "PP1\t1\t20121002T132300000\t70\t0.05\t100\n"
        "PP1\t1\t20121002T132400000\tNaN\tNaN\t101\n",
        encoding="utf-8-sig",
    )
    rows = swell.parse_f2(path=f2)
    assert len(rows) == 2
    assert rows[1]["HR"] is None and rows[1]["SCL"] == pytest.approx(101.0)


# ---------------------------------------------------------------------------
# Selección de ventanas y metadatos
# ---------------------------------------------------------------------------


def test_select_windows_primary_and_scl_sensitivity() -> None:
    base = dict(subject="PP1", block=1, timestamp=datetime(2012, 10, 2, 13, 23))
    rows = [
        swell.MinuteRow(
            **base, condition="N", hr=70.0, rmssd_s=0.05, scl=100.0, source_row=2
        ),
        swell.MinuteRow(
            **{**base, "block": 2},
            condition="I",
            hr=75.0,
            rmssd_s=None,
            scl=110.0,
            source_row=3,
        ),
        swell.MinuteRow(
            **{**base, "block": 3},
            condition="T",
            hr=74.0,
            rmssd_s=0.04,
            scl=108.0,
            source_row=4,
        ),
        swell.MinuteRow(
            **{**base, "block": 0},
            condition="R",
            hr=70.0,
            rmssd_s=0.05,
            scl=120.0,
            source_row=5,
        ),
    ]
    primary = swell.select_windows(rows, ["PP1"], require_all_three=True)
    sensitivity = swell.select_windows(rows, ["PP1"], require_all_three=False)
    assert [window.condition for window in primary] == ["N", "T"]
    assert [window.condition for window in sensitivity] == ["N", "I", "T"]
    assert all(window.label == 0 for window in sensitivity if window.condition == "N")
    assert all(window.label == 1 for window in sensitivity if window.condition != "N")


def test_signature_subset_and_metadata() -> None:
    metadata = swell.cohort_metadata()
    assert metadata["n_subjects"] == 8
    assert metadata["n_signature_features"] == 11
    assert metadata["missing_signature_feature"] == "resp_rate_bpm"
    assert "resp_rate_bpm" not in swell.signature_features()
    assert "ecg_hr_bpm" in swell.signature_features()
    assert swell.signature_features() == tuple(sorted(swell.NO_RESP_FEATURES))
    assert set(swell.condition_names()) == {
        "C0_clean",
        "C1_absent_eda",
        "C2_degenerate_eda",
        "C4_absent_core",
    }
    assert metadata["expected_primary_windows"] == 703
    assert metadata["expected_scl_only_windows"] == 820


# ---------------------------------------------------------------------------
# Poly5 y segmentación
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("version", [203, 204])
def test_poly5_header_reader_and_segment(tmp_path: Path, version: int) -> None:
    path = write_synthetic_poly5(tmp_path / f"sample_{version}.S00", version=version)
    header = swell.parse_poly5_header(path)
    assert header.version == version
    assert header.fs == 4.0
    assert header.n_channels == 8
    assert header.n_blocks == 2
    assert header.samples_per_block == 120
    assert header.start_time == datetime(2012, 10, 2, 13, 21, 26)
    assert len(header.descriptors) == 16

    data = swell.read_poly5_channels(path)
    assert data.n_samples == 240
    assert data.duration_s == pytest.approx(60.0)
    assert data.values.shape == (240, 2)
    assert np.allclose(data.values[:, 0], 5.0)
    assert np.allclose(data.values[:, 1], 1.0)

    assert swell.raw_minute_index(datetime(2012, 10, 2, 13, 21, 56), header.start_time) == 0
    assert swell.raw_minute_index(datetime(2012, 10, 2, 13, 22, 26), header.start_time) == 1

    segment = swell.segment_for_window(data, 0)
    assert segment["eda"].shape == (240,)
    assert segment["ecg"].shape == (240,)
    assert np.allclose(segment["eda"], 5.0)
    with pytest.raises(swell.SwellError, match="fuera del rango"):
        swell.segment_for_window(data, 1)


def test_poly5_truncated_file_is_rejected(tmp_path: Path) -> None:
    path = write_synthetic_poly5(tmp_path / "short.S00")
    path.write_bytes(path.read_bytes()[:-10])
    with pytest.raises(swell.SwellError, match="truncado"):
        swell.parse_poly5_header(path)


# ---------------------------------------------------------------------------
# Condiciones, extracción y prompt
# ---------------------------------------------------------------------------


def test_apply_array_condition_and_empty_modality() -> None:
    arrays = {"ecg": np.array([1.0, 2.0]), "eda": np.array([3.0, 4.0])}
    c1 = swell.apply_array_condition(arrays, swell.C1)
    assert np.isnan(c1["eda"]).all()
    assert np.allclose(c1["ecg"], arrays["ecg"])
    c2 = swell.apply_array_condition(arrays, swell.C2)
    assert np.allclose(c2["eda"], 0.0)
    assert np.allclose(c2["ecg"], arrays["ecg"])
    c4 = swell.apply_array_condition(arrays, swell.C4)
    assert np.isnan(c4["eda"]).all() and np.isnan(c4["ecg"]).all()
    with pytest.raises(swell.SwellError, match="condición desconocida"):
        swell.apply_array_condition(arrays, "C9")

    features, notes = swell.extract_modality("eda", np.array([np.nan]))
    assert all(value is None for value in features.values())
    assert notes == {"reason": "no_finite"}


def test_build_prompt_has_allowed_features_and_no_leakage() -> None:
    window = swell.SwellWindow(
        subject="PP1",
        block=1,
        condition="N",
        timestamp=datetime(2012, 10, 2, 13, 23),
        source_row=2,
        hr=70.0,
        rmssd_s=0.05,
        scl=100.0,
    )
    zvalues = {name: 0.0 for name in swell.ALL_FEATURES}
    prompt = swell.build_prompt(window, zvalues)
    assert_no_leakage(prompt)
    assert "ecg_hr_bpm" in prompt
    assert "eda_mean_us" in prompt
    assert "resp_rate_bpm" not in prompt
    assert "PP1" not in prompt
    assert "C0_clean" not in prompt


# ---------------------------------------------------------------------------
# P0 de la firma
# ---------------------------------------------------------------------------


def test_signature_check_and_loso() -> None:
    rows_by_subject = {
        "PP1": {
            "w1": {"eda_mean_us": 2.0, "ecg_rmssd_ms": -1.5},
            "w2": {"eda_mean_us": 0.0, "ecg_rmssd_ms": 0.0},
        },
        "PP2": {
            "w3": {"eda_mean_us": 1.5, "ecg_rmssd_ms": -2.0},
            "w4": {"eda_mean_us": -0.2, "ecg_rmssd_ms": 0.3},
        },
    }
    labels = {
        "w1": "stress",
        "w2": "non-stress",
        "w3": "stress",
        "w4": "non-stress",
    }
    features = ("eda_mean_us", "ecg_rmssd_ms")
    from scripts.run_p5_swell import signature_check_values, signature_loso

    check = signature_check_values(
        rows_by_subject,
        labels,
        ["PP1", "PP2"],
        features=features,
        threshold=2,
    )
    assert check["n_matching"] == 2
    assert check["passes"] is True
    loso = signature_loso(
        rows_by_subject,
        labels,
        ["PP1", "PP2"],
        features=features,
        threshold=2,
    )
    assert loso["n_subjects"] == 2
    assert [row["n_matching"] for row in loso["rows"]] == [2, 2]
