"""Tests del piloto claims-only (H5, E14).

Cubren las piezas que deciden el resultado y que no requieren LLM: la regla de
reconstrucción, el validador que tolera (y registra) una decisión no pedida, el
prompt que conserva el prefijo publicado, la fidelidad con ``undetermined`` como
error y el registro del experimento en el CLI.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import run_h5_claims_only as clm  # noqa: E402
from sources.phase2.prompt_builder import (  # noqa: E402
    RESPONSE_MARKER,
    build_claims_only_prompt,
    response_prefix,
)
from sources.phase2.response_schema import validate_claims_only_output  # noqa: E402
from sources.phase3.claims import reconstruct_decision  # noqa: E402
from sources.phase3.signatures import NON_STRESS, STRESS  # noqa: E402
from sources.pipelines import (  # noqa: E402
    EXPERIMENTS,
    build_evaluate_argv,
    build_generate_argv,
)

PUBLISHED_PROMPT = f"""You are a physiological signal analysis assistant.

Input features (within-subject z-scores; 0 = subject mean, ±1 = 1 standard deviation):

Modality: EDA
  - eda_mean_us: 1.0 SD

Window ID (opaque): win_deadbeef

{RESPONSE_MARKER}

{{
  "decision": "stress|non-stress|abstain",
  "confidence": 0,
  "claims": [],
  "reasoning": "..."
}}

Rules:
- Use only the features provided above.
- Use "stress" only when the pattern indicates an acute stress response.
"""


# ---------------------------------------------------------------------------
# Regla de reconstrucción
# ---------------------------------------------------------------------------
def test_reconstruct_increase_on_positive_signature_votes_stress():
    result = reconstruct_decision(
        [{"metric": "eda_mean_us", "direction": "increase"}]
    )
    assert result.side == STRESS
    assert (result.n_stress, result.n_nonstress, result.n_votes) == (1, 0, 1)
    assert result.status == STRESS


def test_reconstruct_decrease_on_positive_signature_votes_nonstress():
    result = reconstruct_decision(
        [{"metric": "ecg_hr_bpm", "direction": "decrease"}]
    )
    assert result.side == NON_STRESS
    assert result.status == NON_STRESS


def test_reconstruct_increase_on_negative_signature_votes_nonstress():
    # La firma de RMSSD es negativa bajo estrés: aumentar contradice.
    result = reconstruct_decision(
        [{"metric": "ecg_rmssd_ms", "direction": "increase"}]
    )
    assert result.side == NON_STRESS


def test_reconstruct_ignores_stable_and_features_without_signature():
    result = reconstruct_decision(
        [
            {"metric": "eda_mean_us", "direction": "stable"},
            {"metric": "temp_mean_degc", "direction": "increase"},
            {"metric": "not_a_feature", "direction": "increase"},
        ]
    )
    assert result.status == "undetermined"
    assert result.side is None
    assert result.n_votes == 0


def test_reconstruct_tie_resolves_nonstress():
    result = reconstruct_decision(
        [
            {"metric": "eda_mean_us", "direction": "increase"},      # stress
            {"metric": "ecg_hr_bpm", "direction": "decrease"},       # non-stress
        ]
    )
    assert (result.n_stress, result.n_nonstress) == (1, 1)
    assert result.side == NON_STRESS
    assert result.status == NON_STRESS


def test_reconstruct_normalizes_aliases():
    result = reconstruct_decision(
        [{"metric": "Heart Rate", "direction": "increase"}]
    )
    assert result.side == STRESS


def test_reconstruct_accepts_empty_and_none():
    for claims in ([], None):
        result = reconstruct_decision(claims or [])
        assert result.status == "undetermined"
        assert result.to_dict() == {
            "side": None,
            "n_stress": 0,
            "n_nonstress": 0,
            "n_votes": 0,
            "status": "undetermined",
        }


# ---------------------------------------------------------------------------
# Validador claims-only
# ---------------------------------------------------------------------------
def _claim(**overrides):
    base = {
        "metric": "eda_mean_us",
        "channel": "eda",
        "direction": "increase",
        "magnitude": "low",
    }
    base.update(overrides)
    return base


def test_validate_claims_only_accepts_only_claims():
    raw = json.dumps({"claims": [_claim()]})
    result = validate_claims_only_output(raw)
    assert result.status == "valid_response"
    assert len(result.claims) == 1
    assert result.extra_keys == []


def test_validate_claims_only_tolerates_and_records_decision():
    raw = json.dumps(
        {
            "claims": [_claim()],
            "decision": "stress",
            "confidence": 90,
            "reasoning": "porque sí",
        }
    )
    result = validate_claims_only_output(raw)
    assert result.status == "valid_response"
    assert result.extra_keys == ["confidence", "decision", "reasoning"]


def test_validate_claims_only_accepts_empty_claims():
    result = validate_claims_only_output(json.dumps({"claims": []}))
    assert result.status == "valid_response"
    assert result.claims == []


def test_validate_claims_only_requires_claims():
    result = validate_claims_only_output(json.dumps({"decision": "stress"}))
    assert result.status == "invalid_output"
    assert "claims" in (result.error_message or "")


def test_validate_claims_only_rejects_bad_direction():
    raw = json.dumps({"claims": [_claim(direction="sideways")]})
    result = validate_claims_only_output(raw)
    assert result.status == "invalid_output"
    assert "direction" in (result.error_message or "")


def test_validate_claims_only_extracts_embedded_json():
    raw = "Claro, aquí está:\n" + json.dumps({"claims": [_claim()]}) + "\nFin."
    result = validate_claims_only_output(raw)
    assert result.status == "valid_response"


def test_validate_claims_only_rejects_malformed_json():
    result = validate_claims_only_output("no es json")
    assert result.status == "invalid_output"
    assert result.claims == []


# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------
def test_claims_only_prompt_keeps_prefix_byte_identical():
    prompt = build_claims_only_prompt(PUBLISHED_PROMPT)
    assert response_prefix(prompt) == response_prefix(PUBLISHED_PROMPT)
    assert prompt.startswith(response_prefix(PUBLISHED_PROMPT))


def test_claims_only_prompt_asks_only_claims():
    prompt = build_claims_only_prompt(PUBLISHED_PROMPT)
    suffix = prompt[prompt.index(RESPONSE_MARKER) :]
    assert '"claims"' in suffix
    assert '"decision"' not in suffix
    assert "Do not output a decision" in suffix


def test_claims_only_prompt_requires_marker():
    with pytest.raises(ValueError):
        build_claims_only_prompt("prompt sin bloque de salida")


def test_response_prefix_returns_full_prompt_without_marker():
    assert response_prefix("solo texto") == "solo texto"


# ---------------------------------------------------------------------------
# Métricas
# ---------------------------------------------------------------------------
def _row(subject, window, side_pub, side_s, side_r=None, truth=None):
    return {
        "subject": subject,
        "window_id": window,
        "condition": "C0_clean",
        "truth": truth or side_pub,
        "side_pub": side_pub,
        "side_R": side_r if side_r is not None else side_pub,
        "side_S": side_s,
        "n_votes_R": 1,
        "n_votes_S": 1 if side_s else 0,
        "n_claims_R": 1,
        "n_claims_S": 1,
        "status_S": "valid_response",
        "extra_keys_S": [],
        "claims_S": [],
        "coherence_R": 1.0,
        "coherence_S": 1.0,
        "decided_R": 1,
        "decided_S": 1,
        "_coherence_R": {"coherent": 1},
        "_coherence_S": {"coherent": 1},
        "jaccard": 1.0,
    }


def test_fidelity_counts_undetermined_as_error():
    rows = [
        _row("S5", "w1", STRESS, STRESS),
        _row("S5", "w2", STRESS, None),
        _row("S6", "w3", NON_STRESS, NON_STRESS),
        _row("S6", "w4", NON_STRESS, None),
    ]
    block = clm._fidelity(rows, "side_S")
    assert block["recall_stress"] == pytest.approx(0.5)
    assert block["recall_nonstress"] == pytest.approx(0.5)
    assert block["bal_fid"] == pytest.approx(0.5)


def test_aggregate_coherence_rate_excludes_neutral():
    rows = [
        {
            "_coherence_R": {
                "coherent": 3,
                "contrary": 1,
                "neutral": 2,
                "no_signature": 0,
                "not_applicable": 0,
            }
        }
    ]
    block = clm._aggregate_coherence(rows, "R")
    assert block["rate"] == pytest.approx(3 / 4)
    assert block["denominator"] == 4


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def test_claims_only_is_a_registered_experiment():
    assert "claims_only" in EXPERIMENTS


def test_pipelines_build_claims_only_argv():
    class Args:
        model = "qwen2.5:7b"
        conditions = "C0_clean,C4_total_eda"
        subjects = "S5,S6"
        temperature = "exclude"
        max_windows = None
        think = False
        allowDev = False
        allow_engine_change = False
        allow_p0_failure = False
        repetitions = 1
        output = None
        representation = None

    generate = build_generate_argv("claims_only", Args())
    assert generate[:2] == ["--phase", "generate"]
    assert "--model" in generate and "qwen2.5:7b" in generate
    assert generate[generate.index("--conditions") + 1] == "C0_clean,C4_total_eda"

    evaluate = build_evaluate_argv("claims_only", Args())
    assert evaluate[:2] == ["--phase", "evaluate"]
    assert "--output-dir" not in evaluate  # sin --output no se inventa ruta

    Args.repetitions = 2
    with pytest.raises(SystemExit):
        build_evaluate_argv("claims_only", Args())


def test_estimate_calls_is_one_per_window_and_condition():
    assert clm.estimate_calls(424, 3) == 1272
    assert clm.estimate_calls(363, 1) == 363


def test_resolve_arm_infers_from_model():
    assert clm.resolve_arm(None, "qwen2.5:7b", None)[0] == "primary"
    assert clm.resolve_arm(None, "qwen3:14b", None)[0] == "secondary"
    assert clm.resolve_arm(None, "qwen2.5:7b", "C0_clean")[2] == ("C0_clean",)


def test_resolve_arm_requires_conditions_for_unknown_model():
    with pytest.raises(SystemExit):
        clm.resolve_arm(None, "otro:7b", None)


def test_eligible_requires_binary_published_decision():
    assert clm._eligible({"status": "valid_response", "decision": STRESS})
    assert not clm._eligible({"status": "valid_abstention", "decision": "abstain"})
    assert not clm._eligible({"status": "valid_response", "decision": "abstain"})
    assert not clm._eligible({"status": "invalid_output", "decision": STRESS})


# ---------------------------------------------------------------------------
# Informe sintético (sin LLM)
# ---------------------------------------------------------------------------
def _published_and_generated():
    published = []
    generated = {}
    labels = {}
    for subject in ("S5", "S6"):
        for index, side in enumerate((STRESS, STRESS, NON_STRESS, NON_STRESS)):
            window = f"{subject}:w{index}"
            direction = "increase" if side == STRESS else "decrease"
            claim = {
                "metric": "eda_mean_us",
                "channel": "eda",
                "direction": direction,
                "magnitude": "low",
            }
            published.append(
                {
                    "subject": subject,
                    "condition_id": "C0_clean",
                    "window_id": window,
                    "status": "valid_response",
                    "decision": side,
                    "claims": [claim],
                }
            )
            generated[(window, "C0_clean")] = {
                "status": "valid_response",
                "claims": [claim],
                "extra_keys": [],
            }
            labels[window] = "stress" if side == STRESS else "baseline"
    return published, generated, labels


def test_evaluate_records_reports_signal_and_gap():
    published, generated, labels = _published_and_generated()
    report = clm.evaluate_records(
        "qwen2.5:7b", ("C0_clean",), published, generated, labels
    )
    metrics = report["metrics"]["C0_clean"]
    assert metrics["fidelity"]["R"]["bal_fid"] == pytest.approx(1.0)
    assert metrics["fidelity"]["S"]["bal_fid"] == pytest.approx(1.0)
    assert metrics["gap_bal"]["value"] > 0.4
    assert metrics["coverage"]["invalid_or_empty_rate"] == 0.0
    assert "P1" in report["predictions"]
    assert "F5" in report["falsifiers"]


def test_evaluate_records_counts_invalid_as_coverage():
    published, generated, labels = _published_and_generated()
    window = published[0]["window_id"]
    generated[(window, "C0_clean")] = {
        "status": "invalid_output",
        "claims": [],
        "extra_keys": [],
    }
    metrics = clm.evaluate_condition(
        "C0_clean", published, generated, labels
    )
    assert metrics["n_invalid"] == 1
    assert metrics["coverage"]["invalid_or_empty_rate"] == pytest.approx(1 / 8)
    assert metrics["n_rows"] == 7


def test_evaluate_records_collapse_in_c4_activates_p3():
    published, generated, labels = _published_and_generated()
    # En C4 el modelo solo emite claims que reconstruyen non-stress: colapso.
    for record in list(published):
        record_c4 = dict(record, condition_id="C4_total_eda")
        published.append(record_c4)
        generated[(record["window_id"], "C4_total_eda")] = {
            "status": "valid_response",
            "claims": [
                {
                    "metric": "eda_mean_us",
                    "channel": "eda",
                    "direction": "decrease",
                    "magnitude": "low",
                }
            ],
            "extra_keys": [],
        }
    report = clm.evaluate_records(
        "qwen2.5:7b",
        ("C0_clean", "C4_total_eda"),
        published,
        generated,
        labels,
    )
    assert report["metrics"]["C4_total_eda"]["fidelity"]["S"]["bal_fid"] == pytest.approx(0.5)
    assert report["predictions"]["P3"]["status"] == "sostenida"
    assert report["predictions"]["P3"]["drop"] == pytest.approx(0.5)
    assert report["predictions"]["P3"]["bootstrap"]["available"] is True
