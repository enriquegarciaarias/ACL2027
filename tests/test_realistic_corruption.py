"""Tests de E19 (corrupción realista) sin LLM ni ejecución de corpus."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

import scripts.run_realistic_corruption as e19
import sources.pipelines as pipelines
from sources.phase3.realistic_corruption import (
    CHANNEL_EDA,
    CHANNEL_RESP,
    CONDITION_BOTH_MIXED,
    CONDITION_EDA_DRIFT,
    CONDITION_EDA_LOSS,
    CONDITION_EDA_NOISE,
    NEW_CONDITIONS,
    add_noise,
    apply_drift,
    block_loss,
    corrupt_window,
    derive_seed,
    drift_signal,
    robust_scale,
)
from sources.phase3.signatures import NON_STRESS, STRESS


# ---------------------------------------------------------------------------
# Corrupción de señal cruda
# ---------------------------------------------------------------------------
def test_derive_seed_is_deterministic_and_sensitive_to_all_fields() -> None:
    base = derive_seed(20261215, "S5", "WESAD:S5:w00001", "chest_EDA", "R_EDA_noise", "noise")
    assert base == derive_seed(
        20261215, "S5", "WESAD:S5:w00001", "chest_EDA", "R_EDA_noise", "noise"
    )
    variants = [
        derive_seed(20261216, "S5", "WESAD:S5:w00001", "chest_EDA", "R_EDA_noise", "noise"),
        derive_seed(20261215, "S6", "WESAD:S5:w00001", "chest_EDA", "R_EDA_noise", "noise"),
        derive_seed(20261215, "S5", "WESAD:S5:w00002", "chest_EDA", "R_EDA_noise", "noise"),
        derive_seed(20261215, "S5", "WESAD:S5:w00001", "chest_Resp", "R_EDA_noise", "noise"),
        derive_seed(20261215, "S5", "WESAD:S5:w00001", "chest_EDA", "R_EDA_loss", "noise"),
        derive_seed(20261215, "S5", "WESAD:S5:w00001", "chest_EDA", "R_EDA_noise", "drift"),
    ]
    assert all(value != base for value in variants)
    assert 0 <= base < 2**64


def test_robust_scale_mad_std_fallback_and_nonfinite() -> None:
    assert robust_scale([0.0, 1.0, 2.0, 3.0, 4.0]) == pytest.approx(
        1.4826, rel=1e-12
    )
    assert robust_scale([5.0, 5.0, 5.0, 5.0]) == pytest.approx(1e-6)
    assert robust_scale([np.nan, np.inf, -np.inf]) == pytest.approx(1e-6)
    values = np.array([1.0, 2.0, 3.0, 100.0, np.nan])
    finite = values[np.isfinite(values)]
    median = np.median(finite)
    expected = 1.4826 * np.median(np.abs(finite - median))
    assert robust_scale(values) == pytest.approx(expected)


def test_add_noise_is_deterministic_bounded_and_does_not_mutate() -> None:
    rng = np.random.default_rng(7)
    signal = np.linspace(0.0, 1.0, 2000)
    original = signal.copy()
    noisy = add_noise(signal, 0.5, scale=2.0, rng=np.random.default_rng(99))
    assert np.array_equal(signal, original)
    assert noisy.shape == signal.shape
    diff = noisy - signal
    assert float(np.std(diff)) == pytest.approx(1.0, abs=0.08)
    assert abs(float(np.mean(diff))) < 0.08
    assert np.array_equal(
        noisy,
        add_noise(signal, 0.5, scale=2.0, rng=np.random.default_rng(99)),
    )
    assert np.allclose(
        add_noise(signal, 0.0, scale=2.0, rng=np.random.default_rng(99)),
        signal,
    )


def test_block_loss_interpolates_without_nan_and_respects_blocks() -> None:
    fs = 700.0
    n = 42000
    ramp = np.arange(n, dtype=float)
    # Sobre una rampa, la interpolación lineal reconstruye el tramo perdido.
    result_ramp = block_loss(
        ramp, 0.2, fs=fs, block_s=2.0, rng=np.random.default_rng(3)
    )
    assert np.isfinite(result_ramp).all()
    assert np.allclose(result_ramp, ramp, atol=1e-9)

    oscillating = np.sin(np.linspace(0.0, 30.0, n))
    original = oscillating.copy()
    result = block_loss(
        oscillating, 0.2, fs=fs, block_s=2.0, rng=np.random.default_rng(4)
    )
    assert np.array_equal(oscillating, original)
    assert np.isfinite(result).all()
    assert np.any(~np.isclose(result, oscillating))
    # No debe haber NaN aunque la fracción sea grande o la señal corta.
    short = np.sin(np.linspace(0.0, 2.0, 420))
    assert np.isfinite(
        block_loss(short, 0.4, fs=fs, block_s=2.0, rng=np.random.default_rng(5))
    ).all()


def test_block_loss_only_touches_selected_blocks() -> None:
    fs = 100.0
    n = 1000  # 5 bloques de 2 s (200 muestras)
    signal = np.arange(n, dtype=float) ** 2
    result = block_loss(
        signal, 0.4, fs=fs, block_s=2.0, rng=np.random.default_rng(11)
    )
    changed = ~np.isclose(result, signal)
    # Exactamente dos bloques de 200 muestras seleccionados (más posibles
    # coincidencias en bordes de interpolación, pero el soporte no excede 400).
    assert 0 < int(changed.sum()) <= 400
    assert np.isfinite(result).all()


def test_drift_amplitude_bound_order_and_no_mutation() -> None:
    fs = 700.0
    n = 42000
    scale = 2.0
    beta = 0.5
    drift = drift_signal(
        n, beta, scale=scale, rng=np.random.default_rng(12), fs=fs, duration_s=60.0
    )
    assert drift.shape == (n,)
    assert np.max(np.abs(drift)) <= beta * scale + 1e-9
    assert np.any(np.abs(drift) > 0)
    assert np.allclose(
        drift,
        drift_signal(
            n,
            beta,
            scale=scale,
            rng=np.random.default_rng(12),
            fs=fs,
            duration_s=60.0,
        ),
    )
    assert np.allclose(
        drift_signal(
            n, 0.0, scale=scale, rng=np.random.default_rng(12), fs=fs, duration_s=60.0
        ),
        np.zeros(n),
    )

    signal = np.linspace(0.0, 1.0, n)
    original = signal.copy()
    corrupted = corrupt_window(
        signal,
        channel=CHANNEL_RESP,
        subject="S5",
        window_id="WESAD:S5:w00001",
        condition=CONDITION_BOTH_MIXED,
        seed=20261215,
        scale=scale,
        fs=fs,
        duration_s=60.0,
        noise=0.25,
        loss=0.1,
        drift=0.5,
    )
    assert np.array_equal(signal, original)
    # Orden documentado: ruido -> pérdida -> deriva, cada mecanismo con su semilla.
    rng_noise = np.random.default_rng(
        derive_seed(
            20261215, "S5", "WESAD:S5:w00001", CHANNEL_RESP, CONDITION_BOTH_MIXED, "noise"
        )
    )
    noisy = add_noise(signal, 0.25, scale=scale, rng=rng_noise)
    rng_loss = np.random.default_rng(
        derive_seed(
            20261215, "S5", "WESAD:S5:w00001", CHANNEL_RESP, CONDITION_BOTH_MIXED, "loss"
        )
    )
    dropped = block_loss(noisy, 0.1, fs=fs, block_s=2.0, rng=rng_loss)
    rng_drift = np.random.default_rng(
        derive_seed(
            20261215, "S5", "WESAD:S5:w00001", CHANNEL_RESP, CONDITION_BOTH_MIXED, "drift"
        )
    )
    expected = apply_drift(
        dropped,
        0.5,
        scale=scale,
        rng=rng_drift,
        fs=fs,
        duration_s=60.0,
    )
    assert np.allclose(corrupted, expected)
    assert np.array_equal(
        corrupted,
        corrupt_window(
            signal,
            channel=CHANNEL_RESP,
            subject="S5",
            window_id="WESAD:S5:w00001",
            condition=CONDITION_BOTH_MIXED,
            seed=20261215,
            scale=scale,
            fs=fs,
            duration_s=60.0,
            noise=0.25,
            loss=0.1,
            drift=0.5,
        ),
    )


# ---------------------------------------------------------------------------
# Regla de calibración y manifiesto
# ---------------------------------------------------------------------------
def _candidate(
    balanced: float | None,
    *,
    finite: bool = True,
    nonconstant: bool = True,
    **params: float,
) -> dict:
    return {
        "balanced": balanced,
        "finite": finite,
        "features_not_constant": nonconstant,
        "parameters": params,
    }


def test_candidate_eligibility_requires_floor_and_validity() -> None:
    assert e19.candidate_eligible(_candidate(0.60))
    assert not e19.candidate_eligible(_candidate(0.59))
    assert not e19.candidate_eligible(_candidate(0.80, finite=False))
    assert not e19.candidate_eligible(_candidate(0.80, nonconstant=False))
    assert not e19.candidate_eligible(_candidate(None))
    # Una entrada sin ``parameters`` sigue siendo elegible si cumple lo demás.
    assert e19.candidate_eligible(
        {"balanced": 0.9, "finite": True, "features_not_constant": True}
    )


def test_select_beta_rules_and_stop() -> None:
    entries = [
        _candidate(0.70, beta=2.0),
        _candidate(0.80, beta=0.5),
        _candidate(0.90, beta=1.0, finite=False),
        _candidate(0.55, beta=0.25),
    ]
    selected = e19.select_beta(entries)
    assert selected is not None
    assert selected["parameters"]["beta"] == 0.5  # empate 0.70/0.80 → menor beta
    assert e19.select_beta([_candidate(0.59, beta=0.5)]) is None
    assert e19.select_beta([]) is None


def test_select_alpha_p_requires_all_three_and_tie_breaks() -> None:
    def pair(alpha: float, p: float, noise: float, loss: float, mixed: float, eligible: bool = True) -> dict:
        return {
            "alpha": alpha,
            "p": p,
            "conditions": {
                CONDITION_EDA_NOISE: _candidate(noise, finite=True, nonconstant=True)
                if eligible
                else _candidate(noise, finite=False),
                CONDITION_EDA_LOSS: _candidate(loss),
                CONDITION_BOTH_MIXED: _candidate(mixed),
            },
        }

    pairs = [
        pair(0.25, 0.1, 0.70, 0.70, 0.78),
        pair(0.5, 0.1, 0.70, 0.70, 0.74),
        pair(1.0, 0.1, 0.70, 0.70, 0.80),
        pair(0.25, 0.2, 0.70, 0.70, 0.75, eligible=False),
    ]
    selected = e19.select_alpha_p(pairs)
    assert selected is not None
    assert selected["alpha"] == 0.5 and selected["p"] == 0.1
    # Empate exacto en mixta y ruido/pérdida: menor alpha y después menor p.
    tied = [
        pair(0.5, 0.1, 0.70, 0.70, 0.75),
        pair(0.25, 0.2, 0.70, 0.70, 0.75),
        pair(0.25, 0.1, 0.70, 0.70, 0.75),
    ]
    selected_tied = e19.select_alpha_p(tied)
    assert selected_tied is not None
    assert selected_tied["alpha"] == 0.25 and selected_tied["p"] == 0.1
    # Si pérdida falla en todas, se detiene.
    bad_loss = [pair(0.25, 0.1, 0.75, 0.50, 0.75)]
    assert e19.select_alpha_p(bad_loss) is None


def test_select_primary_windows_filters_and_validates_counts() -> None:
    ids = []
    labels = {}
    subjects = list(e19.TEST_SUBJECTS)
    categories = [STRESS] * 127 + ["baseline"] * 228 + ["amusement"] * 69
    for idx, label in enumerate(categories):
        subject = subjects[idx % len(subjects)]
        wid = f"WESAD:{subject}:w{idx:05d}"
        ids.append(wid)
        labels[wid] = label
    # Ventanas que deben quedar fuera: meditación y sujeto de desarrollo.
    labels["WESAD:S5:wmed"] = "meditation"
    labels["WESAD:S2:wdev"] = STRESS
    selected = e19.select_primary_windows(labels)
    assert len(selected) == 424
    assert "WESAD:S5:wmed" not in selected
    assert "WESAD:S2:wdev" not in selected
    assert sum(labels[wid] == STRESS for wid in selected) == 127
    # Orden estable por sujeto de evaluación y window_id.
    assert selected == sorted(
        selected,
        key=lambda wid: (e19.TEST_SUBJECTS.index(wid.split(":")[1]), wid),
    )
    with pytest.raises(SystemExit):
        e19.select_primary_windows({"WESAD:S5:w1": STRESS})


def test_build_manifest_and_freeze_does_not_overwrite(tmp_path: Path) -> None:
    selected_ids = ["WESAD:S5:w00001", "WESAD:S6:w00001"]
    labels = {
        "WESAD:S5:w00001": STRESS,
        "WESAD:S6:w00001": "baseline",
    }
    manifest = e19.build_design_manifest(
        selected_ids=selected_ids,
        labels=labels,
        clean_metrics={"balanced": 0.894},
        cfg={"features": {"eda": {"min_scr_amplitude_us": 0.05}}},
        selected={"alpha": 0.5, "p": 0.2, "beta": 1.0},
        seed=20261215,
    )
    assert manifest["experiment"] == "realistic_corruption"
    assert manifest["selection"] == {"alpha": 0.5, "p": 0.2, "beta": 1.0}
    assert [c["id"] for c in manifest["conditions"]] == list(NEW_CONDITIONS)
    assert manifest["sample"]["n_windows"] == 2
    assert manifest["sample"]["window_ids_sha256"] == hashlib.sha256(
        json.dumps(selected_ids, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()

    target = tmp_path / "design_manifest.json"
    digest = e19.freeze_design_manifest(target, manifest)
    assert digest == hashlib.sha256(target.read_bytes()).hexdigest()
    before = target.read_bytes()
    with pytest.raises(SystemExit):
        e19.freeze_design_manifest(target, manifest)
    assert target.read_bytes() == before
    # --force permite reescribir explícitamente, pero no por accidente.
    manifest2 = dict(manifest)
    manifest2["selection"] = {"alpha": 1.0, "p": 0.1, "beta": 0.5}
    digest2 = e19.freeze_design_manifest(target, manifest2, force=True)
    assert digest2 != digest


def test_load_feature_config_is_read_only(tmp_path: Path) -> None:
    cfg_file = tmp_path / "config.json"
    payload = {
        "params": {
            "ingestion": {
                "features": {"eda": {"min_scr_amplitude_us": 0.07}}
            }
        }
    }
    cfg_file.write_text(json.dumps(payload), encoding="utf-8")
    before = cfg_file.read_bytes()
    cfg = e19.load_feature_config(cfg_file)
    assert cfg["features"]["eda"]["min_scr_amplitude_us"] == pytest.approx(0.07)
    assert cfg_file.read_bytes() == before
    # Cargar por defecto (config.json o config_example.json) tampoco escribe.
    default_path = e19.REPO_ROOT / "config.json"
    if default_path.is_file():
        default_before = default_path.read_bytes()
        e19.load_feature_config()
        assert default_path.read_bytes() == default_before


# ---------------------------------------------------------------------------
# Invariancia de prompt, H1 y lecturas
# ---------------------------------------------------------------------------
def test_prompt_template_invariance_only_changes_feature_values() -> None:
    published = (
        "You are a physiological signal analysis assistant.\n"
        "Rules:\n- Use the dominant pattern.\n"
        "Features: ecg_hr_bpm=+2.1 SD, eda_mean_us=+1.3 SD\n"
        "Decision: stress\n"
        "Window: opaque=abc123\n"
        "  - ecg_hr_bpm: +0.42 SD\n"
        "  - eda_mean_us: not available\n"
    )
    new_condition = published.replace("+0.42 SD", "-1.75 SD").replace(
        "not available", "+9.99 SD"
    )
    assert e19.normalize_feature_values(published) == e19.normalize_feature_values(
        new_condition
    )
    # El bloque few-shot y las reglas no se normalizan.
    changed_rules = published.replace("dominant pattern", "absolute threshold")
    assert e19.normalize_feature_values(changed_rules) != e19.normalize_feature_values(
        published
    )
    changed_fewshot = published.replace("+2.1 SD", "+0.1 SD")
    assert e19.normalize_feature_values(
        changed_fewshot
    ) != e19.normalize_feature_values(published)
    changed_window = published.replace("opaque=abc123", "opaque=zzz999")
    assert e19.normalize_feature_values(
        changed_window
    ) != e19.normalize_feature_values(published)


def test_h1_excess_statistic_and_reading() -> None:
    items = [
        {
            "subject": "S5",
            "truth_side": STRESS,
            "base_side": STRESS,
            "alt_side": STRESS,
            "ref_base_side": STRESS,
            "ref_alt_side": NON_STRESS,
        },
        {
            "subject": "S6",
            "truth_side": NON_STRESS,
            "base_side": NON_STRESS,
            "alt_side": NON_STRESS,
            "ref_base_side": NON_STRESS,
            "ref_alt_side": NON_STRESS,
        },
    ]
    assert e19._llm_loss_stat(items) == pytest.approx(0.0)
    assert e19._reference_loss_stat(items) == pytest.approx(0.5)
    assert e19._excess_stat(items) == pytest.approx(-0.5)
    assert e19.classify_h1_reading(
        {cond: 0.1 for cond in NEW_CONDITIONS}
    ) == "apoyo_direccion"
    assert e19.classify_h1_reading(
        {
            CONDITION_EDA_NOISE: 0.1,
            CONDITION_EDA_LOSS: 0.2,
            CONDITION_EDA_DRIFT: 0.3,
            CONDITION_BOTH_MIXED: 0.0,
        }
    ) == "limite_alcance"
    assert e19.classify_h1_reading(
        {
            CONDITION_EDA_NOISE: -0.1,
            CONDITION_EDA_LOSS: 0.2,
            CONDITION_EDA_DRIFT: 0.3,
            CONDITION_BOTH_MIXED: 0.1,
        }
    ) == "limite_alcance"
    assert e19.classify_h1_reading(
        {CONDITION_EDA_NOISE: 0.0, CONDITION_EDA_LOSS: None}
    ) == "indeterminado"


def test_pipeline_dispatch_phases_and_estimate() -> None:
    from types import SimpleNamespace

    assert "realistic_corruption" in pipelines.EXPERIMENTS
    base = {
        "model": "qwen2.5:7b",
        "max_windows": None,
        "representation": "numeric",
        "output_dir": "/tmp/e19",
        "think": False,
        "force": False,
    }
    argv = pipelines.build_generate_argv(
        "realistic_corruption", SimpleNamespace(phase="calibrate", **base)
    )
    assert argv is not None
    assert argv[:2] == ["--phase", "calibrate"]
    assert "--model" in argv and "qwen2.5:7b" in argv
    assert "--phase" in argv and "generate" not in argv
    parsed = e19.build_parser().parse_args(argv)
    assert parsed.phase == "calibrate"

    argv_gen = pipelines.build_generate_argv(
        "realistic_corruption", SimpleNamespace(phase=None, **base)
    )
    assert argv_gen is not None
    assert argv_gen[:2] == ["--phase", "generate"]
    assert e19.build_parser().parse_args(argv_gen).phase == "generate"

    eval_args = SimpleNamespace(
        model="qwen3:14b",
        repetitions=1,
        representation=None,
        output_dir="/tmp/e19",
        output=None,
    )
    argv_eval = pipelines.build_evaluate_argv("realistic_corruption", eval_args)
    assert argv_eval[:2] == ["--phase", "evaluate"]
    assert "--model" in argv_eval and "qwen3:14b" in argv_eval
    assert e19.build_parser().parse_args(argv_eval).phase == "evaluate"

    assert pipelines._estimate_calls(
        "realistic_corruption", [], SimpleNamespace(phase="calibrate")
    ) == 0
    assert pipelines._estimate_calls(
        "realistic_corruption", [], SimpleNamespace(phase="generate")
    ) == 1696
    assert pipelines._estimate_calls(
        "realistic_corruption", [], SimpleNamespace()
    ) == 1696
