"""Tests del blindaje de H5 (``scripts/analyze_h5_robustness.py``).

Cubren las piezas que deciden los resultados sin volver a llamar al modelo:
la construcción de filas claim × decisión, el filtro de constructo
(``stress`` vs ``baseline``), el contraste de interacción, el nulo de firma,
las cotas de Manski y la estabilidad por repetición.
"""

from __future__ import annotations

import math

import scripts.analyze_h5_robustness as h5_robustness
from scripts.analyze_h5_robustness import (
    EXTENSION_CONDITIONS,
    EXTENSION_MODEL_ARMS,
    _p_values,
    _subset_rows,
    aggregate_rows,
    build_claim_rows,
    decision_claim_table,
    interaction_contrast,
    repetition_stability,
    sign_permutation_contrast,
    sufficiency_bounds,
)

PROMPT = """You are a physiological signal analysis assistant.

Input features (within-subject z-scores; 0 = subject mean, ±1 = 1 standard deviation):

Modality: ECG
  - ecg_hr_bpm: 2.0 SD
  - ecg_sdnn_ms: -2.0 SD
Modality: EDA
  - eda_mean_us: 2.0 SD
Modality: Temperature
  - temp_mean_degc: 1.0 SD

Window ID (opaque): win_test
"""


def _claim(metric: str, direction: str, magnitude: str = "medium", channel: str = "ecg"):
    return {
        "metric": metric,
        "channel": channel,
        "direction": direction,
        "magnitude": magnitude,
    }


def _record(
    *,
    subject: str = "S1",
    condition: str = "C0_clean",
    window_id: str = "WESAD:S1:w00001",
    decision: str = "stress",
    claims: list[dict] | None = None,
    repetition: int = 0,
) -> dict:
    return {
        "subject": subject,
        "condition_id": condition,
        "window_id": window_id,
        "repetition": repetition,
        "decision": decision,
        "status": "valid_response",
        "prompt": PROMPT,
        "claims": claims
        if claims is not None
        else [
            _claim("ecg_hr_bpm", "increase"),
            _claim("ecg_sdnn_ms", "decrease"),
            _claim("eda_mean_us", "increase", channel="eda"),
            _claim("temp_mean_degc", "increase", channel="temp"),
        ],
    }


def _labels() -> dict[str, str]:
    return {
        "WESAD:S1:w00001": "stress",
        "WESAD:S1:w00002": "baseline",
        "WESAD:S1:w00003": "amusement",
    }


def _rows_for_arm(
    *,
    arm: str,
    representation: str,
    subjects: list[str],
    c5_against: bool,
    n_per_cell: int = 30,
) -> list[dict]:
    """Filas sintéticas con 30 claims por sujeto y condición."""
    rows: list[dict] = []
    for subject in subjects:
        for condition, decision in (("C0_clean", "stress"), ("C5_total_both", "non-stress")):
            for index in range(n_per_cell):
                against = c5_against and condition == "C5_total_both"
                rows.append(
                    {
                        "arm": arm,
                        "model": "synthetic",
                        "representation": representation,
                        "condition": condition,
                        "subject": subject,
                        "window_id": f"{subject}-{condition}",
                        "window_key": (subject, condition, f"{subject}-{condition}", 0),
                        "repetition": 0,
                        "truth_label": "stress" if decision == "stress" else "baseline",
                        "truth_side": "stress" if decision == "stress" else "non-stress",
                        "truth_subclass": "stress" if decision == "stress" else "baseline",
                        "decision": decision,
                        "side": "stress" if decision == "stress" else "non-stress",
                        "correct": True,
                        "metric": "ecg_hr_bpm",
                        "declared_sign": 1,
                        "true_sign": 1,
                        "coherence": "contrary" if against else "coherent",
                        "truth": "supported",
                        "supported": True,
                        "against_supported": against,
                        "index": index,
                    }
                )
    return rows


# ---------------------------------------------------------------------------
# Construcción y agregación
# ---------------------------------------------------------------------------


def test_build_claim_rows_skips_features_without_signature():
    rows, meta = build_claim_rows(
        [_record()],
        _labels(),
        arm_id="test",
        model="synthetic",
        representation="numeric",
    )
    assert meta["n_records"] == 1
    assert meta["n_claims_total"] == 4
    assert len(rows) == 3  # temp_* no tiene firma
    assert {row["metric"] for row in rows} == {
        "ecg_hr_bpm",
        "ecg_sdnn_ms",
        "eda_mean_us",
    }
    assert all(row["coherence"] == "coherent" for row in rows)
    assert all(row["truth"] == "supported" for row in rows)


def test_aggregate_rows_counts_against_supported_only_when_true():
    rows, _ = build_claim_rows(
        [
            _record(
                decision="non-stress",
                claims=[
                    _claim("ecg_hr_bpm", "increase"),  # verdadera y contraria
                    _claim("ecg_hr_bpm", "decrease"),  # verdadera y coherente
                ],
            )
        ],
        _labels(),
        arm_id="test",
        model="synthetic",
        representation="numeric",
    )
    block = aggregate_rows(rows)
    assert block["n_pairs"] == 2
    # El claim ``decrease`` es coherente con non-stress pero contradice el
    # valor mostrado (+2.0 SD): no entra en el denominador de ``supported``.
    assert block["n_supported"] == 1
    assert block["n_against_supported"] == 1
    assert block["against_supported_share"] == 1.0
    assert block["coherence_rate"] == 0.5
    assert block["truth_categories"] == {"supported": 1, "contradicted": 1}


def test_subset_stress_vs_baseline_excludes_amusement():
    rows = [
        {"truth_label": "stress"},
        {"truth_label": "baseline"},
        {"truth_label": "amusement"},
    ]
    assert len(_subset_rows(rows, "stress_vs_baseline")) == 2
    assert _subset_rows(rows, "nonstress_baseline")[0]["truth_label"] == "baseline"
    assert _subset_rows(rows, "nonstress_amusement")[0]["truth_label"] == "amusement"


def test_decision_claim_table_separates_decision_from_majority():
    rows = [
        # Ventana 1: decide stress y la mayoría de claims apoya.
        {
            "window_key": ("S1", "C5", "w1", 0),
            "side": "stress",
            "coherence": "coherent",
        },
        {
            "window_key": ("S1", "C5", "w1", 0),
            "side": "stress",
            "coherence": "coherent",
        },
        # Ventana 2: decide non-stress y la mayoría de claims va en contra.
        {
            "window_key": ("S1", "C5", "w2", 0),
            "side": "non-stress",
            "coherence": "contrary",
        },
        {
            "window_key": ("S1", "C5", "w2", 0),
            "side": "non-stress",
            "coherence": "contrary",
        },
    ]
    block = decision_claim_table(rows)
    assert block["n_responses"] == 2
    assert block["counts"]["stress"]["support"] == 1
    assert block["counts"]["non-stress"]["against"] == 1


# ---------------------------------------------------------------------------
# Interacción y LOSO
# ---------------------------------------------------------------------------


def test_interaction_contrast_detects_representation_specific_degradation():
    numeric = _rows_for_arm(
        arm="num", representation="numeric", subjects=["S1", "S2"], c5_against=False
    )
    text = _rows_for_arm(
        arm="text", representation="text", subjects=["S1", "S2"], c5_against=True
    )
    block = interaction_contrast(
        numeric,
        text,
        model="synthetic",
        metric="against_supported_share",
        subset="full",
    )
    assert block["n_subjects"] == 2
    assert block["numeric_delta_mean"] == 0.0
    assert block["text_delta_mean"] == 1.0
    assert block["mean"] == 1.0
    assert block["loso_min"] == 1.0
    assert block["loso_max"] == 1.0
    # La definición publicada es textual − numérico.
    assert block["definition"].startswith("(textual_C5")


def test_interaction_contrast_requires_enough_claims_per_subject():
    numeric = _rows_for_arm(
        arm="num",
        representation="numeric",
        subjects=["S1"],
        c5_against=False,
        n_per_cell=5,
    )
    text = _rows_for_arm(
        arm="text",
        representation="text",
        subjects=["S1"],
        c5_against=True,
        n_per_cell=5,
    )
    block = interaction_contrast(
        numeric,
        text,
        model="synthetic",
        metric="against_supported_share",
        subset="full",
    )
    assert block["n_subjects"] == 0
    assert block["n_excluded"] == 1


# ---------------------------------------------------------------------------
# Nulo de firma
# ---------------------------------------------------------------------------


def test_sign_permutation_contrast_preserves_observed_direction():
    rows_a = _rows_for_arm(
        arm="num",
        representation="numeric",
        subjects=["S1"],
        c5_against=False,
        n_per_cell=30,
    )
    rows_b = _rows_for_arm(
        arm="num",
        representation="numeric",
        subjects=["S1"],
        c5_against=True,
        n_per_cell=30,
    )
    # La tabla tiene 10 signos + y 2 −: al permutar, la métrica puede recibir
    # un signo negativo y el contraste se invierte. La consistencia de
    # dirección debe ser alta, no necesariamente 1.
    rows_a = [row for row in rows_a if row["condition"] == "C0_clean"]
    rows_b = [row for row in rows_b if row["condition"] == "C5_total_both"]
    block = sign_permutation_contrast(
        rows_a,
        rows_b,
        condition_a="C0_clean",
        condition_b="C5_total_both",
        permutations=200,
        seed=1,
    )
    assert block["available"] is True
    assert block["observed"]["against_supported_share_contrast"] == 1.0
    assert block["observed"]["coherence_rate_contrast"] == -1.0
    permute = block["schemes"]["permute"]["against_supported_share_contrast"]
    flip = block["schemes"]["flip"]["against_supported_share_contrast"]
    for stats in (permute, flip):
        assert 0.0 <= stats["p_two"] <= 1.0
        assert 0.0 <= stats["direction_consistency"] <= 1.0
    # Con una sola métrica, ``permute`` conserva 10 de 12 signos +; ``flip``
    # la voltea la mitad de las veces.
    assert permute["direction_consistency"] >= 0.7
    assert flip["direction_consistency"] >= 0.4


def test_p_values_report_direction_consistency():
    stats = _p_values([1.0, 2.0, 3.0], 2.5)
    assert stats["share_null_positive"] == 1.0
    assert stats["direction_consistency"] == 1.0
    assert 0.0 <= stats["p_two"] <= 1.0


# ---------------------------------------------------------------------------
# Cotas de Manski
# ---------------------------------------------------------------------------


def test_sufficiency_bounds_exclude_zero_when_abstention_cannot_explain_it():
    report = {
        "model": "synthetic",
        "metrics": {
            "C0_clean": {
                "n_published": 100,
                "n_published_invalid": 0,
                "n_published_abstain": 0,
                "n_missing_branch": 0,
                "n_abstain_cited": 0,
                "n_abstain_random": 10,
                "agreement_cited": {"hits": 90},
                "agreement_random": {"hits": 70},
                "sufficiency_gap": {"value": 0.1, "bootstrap": {"ci95": [0.01, 0.2]}},
            }
        },
    }
    block = sufficiency_bounds(report)["conditions"]["C0_clean"]
    assert block["n_target"] == 100
    assert math.isclose(block["gap_lower"], 0.1)
    assert math.isclose(block["gap_upper"], 0.2)
    assert block["includes_zero"] is False
    assert block["robust_positive"] is True


def test_sufficiency_bounds_include_zero_with_massive_random_abstention():
    report = {
        "model": "synthetic",
        "metrics": {
            "C5_total_both": {
                "n_published": 100,
                "n_published_invalid": 0,
                "n_published_abstain": 0,
                "n_missing_branch": 0,
                "n_abstain_cited": 0,
                "n_abstain_random": 80,
                "agreement_cited": {"hits": 60},
                "agreement_random": {"hits": 20},
                "sufficiency_gap": {"value": 0.4, "bootstrap": {"ci95": [0.0, 0.8]}},
            }
        },
    }
    block = sufficiency_bounds(report)["conditions"]["C5_total_both"]
    assert math.isclose(block["gap_lower"], -0.4)
    assert math.isclose(block["gap_upper"], 0.4)
    assert block["includes_zero"] is True
    assert block["robust_positive"] is False


# ---------------------------------------------------------------------------
# Repeticiones
# ---------------------------------------------------------------------------


def _rep_row(
    *,
    subject: str,
    window_id: str,
    repetition: int,
    against: bool,
) -> dict:
    return {
        "arm": "rep",
        "model": "synthetic",
        "representation": "text",
        "condition": "C5_total_both",
        "subject": subject,
        "window_id": window_id,
        "window_key": (subject, "C5_total_both", window_id, repetition),
        "repetition": repetition,
        "truth_label": "baseline",
        "truth_side": "non-stress",
        "truth_subclass": "baseline",
        "decision": "non-stress",
        "side": "non-stress",
        "correct": True,
        "metric": "ecg_hr_bpm",
        "declared_sign": 1,
        "true_sign": 1,
        "coherence": "contrary" if against else "coherent",
        "truth": "supported",
        "supported": True,
        "against_supported": against,
    }


def test_repetition_stability_matches_same_window_across_reps():
    rows = []
    # 30 claims por ventana y repetición para superar el mínimo de 30.
    for repetition in range(3):
        for _ in range(30):
            rows.append(
                _rep_row(subject="S1", window_id="w1", repetition=repetition, against=True)
            )
        # w2: contra solo en la repetición 0.
        for _ in range(30):
            rows.append(
                _rep_row(
                    subject="S1",
                    window_id="w2",
                    repetition=repetition,
                    against=repetition == 0,
                )
            )
    block = repetition_stability(rows)
    assert block["repetitions"] == [0, 1, 2]
    assert block["n_windows_complete"] == 2
    assert block["share_windows_any_against"] == 1.0
    assert block["share_windows_all_against"] == 0.5
    assert block["n_subjects_complete"] == 1
    assert not math.isnan(block["mean_within_subject_sd"])


# ---------------------------------------------------------------------------
# Extensión de RQ2 a una segunda familia (gemma2:27b)
# ---------------------------------------------------------------------------


def test_extension_arms_use_numeric_and_text_gemma_directories():
    arms = h5_robustness._extension_arms("gemma2:27b")
    assert [arm["id"] for arm in arms] == list(EXTENSION_MODEL_ARMS["gemma2:27b"])
    assert [arm["representation"] for arm in arms] == ["numeric", "text"]
    assert all(arm["model"] == "gemma2:27b" for arm in arms)
    assert arms[0]["dir"].name == "gemma2_27b"
    assert arms[1]["dir"].name == "gemma2_27b"
    assert arms[0]["dir"].parent.name == "degradation_binary_schmidt_notemp"
    assert arms[1]["dir"].parent.name == "degradation_text_binary_schmidt_notemp"


def test_confirmatory_table_isolates_two_model_contrasts():
    table = h5_robustness._confirmatory_table({})
    by_analysis = {row["analysis"]: row for row in table}
    primary = [
        row for row in table if row["status"] == "confirmatoria"
    ]
    assert len(primary) == 1
    assert "modelo × condición" in primary[0]["analysis"]
    assert "14b−7b" in primary[0]["analysis"]
    assert "dos contrastes" in primary[0]["note"].lower()

    interaction = by_analysis["Interacción representación × condición"]
    assert interaction["status"] == "descriptiva"
    arm_trajectory = by_analysis[
        "Trayectoria por brazo (coherencia y contrarias C0→C5)"
    ]
    assert arm_trajectory["status"] == "descriptiva"


def test_parse_args_extension_defaults_to_extension_output():
    args = h5_robustness._parse_args(["--extension", "gemma2:27b"])
    assert args.extension == "gemma2:27b"
    assert args.output is None
    # El main resuelve la ruta por defecto sin tocar el informe primario.
    args_primary = h5_robustness._parse_args([])
    assert args_primary.extension is None
    assert args_primary.output is None


def test_run_extension_wires_gemma_interactions_only(monkeypatch):
    claims = [_claim("ecg_hr_bpm", "increase") for _ in range(30)]
    labels = {"WESAD:S1:w0": "stress", "WESAD:S1:w5": "baseline"}

    def fake_load(spec, _labels, _conditions):
        # Cada brazo aporta C0 (stress, coherente) y C5 (non-stress, contrario).
        return [
            _record(
                subject="S1",
                condition="C0_clean",
                window_id="WESAD:S1:w0",
                decision="stress",
                claims=claims,
            ),
            _record(
                subject="S1",
                condition="C5_total_both",
                window_id="WESAD:S1:w5",
                decision="non-stress",
                claims=claims,
            ),
        ]

    monkeypatch.setattr(h5_robustness, "_load_arm_records", fake_load)
    report = h5_robustness.run(
        arms=h5_robustness._extension_arms("gemma2:27b"),
        labels=labels,
        conditions=EXTENSION_CONDITIONS,
        permutations=2,
        repetition_arms=[],
        sufficiency_reports={},
        seed=1,
        interaction_models={"gemma2:27b": EXTENSION_MODEL_ARMS["gemma2:27b"]},
        extension="gemma2:27b",
    )
    assert report["scope"] == "extension"
    assert report["extension"] == "gemma2:27b"
    assert set(report["arms"]) == set(EXTENSION_MODEL_ARMS["gemma2:27b"])
    assert "gemma2:27b|coherence_rate|full" in report["interactions"]
    assert "gemma2:27b|against_supported_share|full" in report["interactions"]
    assert not any(key.startswith("qwen") for key in report["interactions"])
