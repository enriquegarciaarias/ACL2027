"""Tests de la contraprueba de suficiencia de H5.

Cubren las piezas que deciden el resultado y que no requieren LLM: la
construcción determinista de los subconjuntos ``cited``/``random``, el filtrado
del payload, la estimación de llamadas, la agregación por condición (con la
abstención fuera del denominador) y el registro del experimento en el CLI.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import run_h5_sufficiency as suf  # noqa: E402
from sources.pipelines import (  # noqa: E402
    EXPERIMENTS,
    build_evaluate_argv,
    build_generate_argv,
)

PROMPT = """You are a physiological signal analysis assistant.

Input features (within-subject z-scores; 0 = subject mean, ±1 = 1 standard deviation):

Modality: ECG
  - ecg_hr_bpm: 0.5 SD
  - ecg_sdnn_ms: -0.5 SD
Modality: EDA
  - eda_mean_us: 1.0 SD
  - eda_scr_count: 0.3 SD

Window ID (opaque): win_deadbeef
"""


def _published(
    window_id: str = "w1",
    subject: str = "S5",
    condition: str = "C0_clean",
    decision: str = "stress",
    claims: list[dict] | None = None,
    status: str = "valid_response",
    prompt: str = PROMPT,
) -> dict:
    return {
        "subject": subject,
        "condition_id": condition,
        "window_id": window_id,
        "window_id_opaque": f"opaque_{window_id}",
        "duration_s": 60.0,
        "status": status,
        "decision": decision,
        "claims": claims if claims is not None else [
            {"metric": "ecg_hr_bpm"},
            {"metric": "eda_mean_us"},
        ],
        "prompt": prompt,
    }


def _generated(
    window_id: str,
    branch: str,
    decision: str,
    condition: str = "C0_clean",
    status: str = "valid_response",
    subject: str = "S5",
    reduced_control: bool = False,
) -> dict:
    return {
        "subject": subject,
        "condition_id": condition,
        "window_id": window_id,
        "branch": branch,
        "status": status,
        "decision": decision,
        "reduced_control": reduced_control,
    }


# ---------------------------------------------------------------------------
# Subconjuntos
# ---------------------------------------------------------------------------
def test_subset_seed_is_deterministic_and_condition_dependent():
    a = suf.subset_seed("S5", "win_1", "C0_clean")
    b = suf.subset_seed("S5", "win_1", "C0_clean")
    c = suf.subset_seed("S5", "win_1", "C4_total_eda")
    d = suf.subset_seed("S6", "win_1", "C0_clean")
    assert a == b
    assert a != c
    assert a != d


def test_prompt_features_reads_only_real_feature_lines():
    assert suf.prompt_features(PROMPT) == [
        "ecg_hr_bpm",
        "ecg_sdnn_ms",
        "eda_mean_us",
        "eda_scr_count",
    ]


def test_cited_in_prompt_normalizes_aliases_and_keeps_prompt_order():
    names = suf.prompt_features(PROMPT)
    claims = [
        {"metric": "eda_mean_us"},
        {"metric": "HR"},                      # alias de ecg_hr_bpm
        {"metric": "ecg_hr_bpm"},              # duplicado
        {"metric": "not_a_feature"},           # fuera del prompt
    ]
    assert suf.cited_in_prompt(claims, names) == ["ecg_hr_bpm", "eda_mean_us"]


def test_plan_subsets_random_is_same_size_without_replacement():
    record = _published()
    plan = suf.plan_subsets(record)
    assert plan["k"] == 2
    assert plan["cited"] == ["ecg_hr_bpm", "eda_mean_us"]
    assert plan["uncited"] == ["ecg_sdnn_ms", "eda_scr_count"]
    assert len(plan["random"]) == 2
    assert len(set(plan["random"])) == 2
    assert set(plan["random"]) <= set(plan["uncited"])
    assert not plan["reduced_control"]
    # Reproducible: el mismo registro da el mismo control.
    assert suf.plan_subsets(record)["random"] == plan["random"]


def test_plan_subsets_reduced_control_when_uncited_is_smaller():
    record = _published(
        claims=[{"metric": "ecg_hr_bpm"}, {"metric": "ecg_sdnn_ms"}, {"metric": "eda_mean_us"}]
    )
    plan = suf.plan_subsets(record)
    assert plan["k"] == 3
    assert plan["uncited"] == ["eda_scr_count"]
    assert plan["random"] == ["eda_scr_count"]
    assert plan["reduced_control"]


def test_plan_subsets_no_cited_features_defines_no_subset():
    record = _published(claims=[])
    plan = suf.plan_subsets(record)
    assert plan["no_cited_features"]
    assert plan["k"] == 0
    assert plan["random"] == []


def test_subset_payload_keeps_only_requested_features():
    values = {
        "ecg_hr_bpm": 1.0,
        "ecg_sdnn_ms": 0.0,
        "eda_mean_us": 2.0,
        "eda_scr_count": 1.0,
        "resp_rate_bpm": 0.5,
        "temp_mean_c": 0.0,
    }
    centers = {name: 0.0 for name in values}
    scales = {name: 1.0 for name in values}
    payload = suf.subset_payload(
        "w1", values, centers, scales, 60.0, ["ecg_hr_bpm", "eda_mean_us"]
    )
    assert set(payload["modalities"]) == {"ecg", "eda"}
    assert set(payload["modalities"]["ecg"]) == {"ecg_hr_bpm"}
    assert set(payload["modalities"]["eda"]) == {"eda_mean_us"}


def test_subset_payload_drops_temperature_when_excluded():
    values = {"ecg_hr_bpm": 1.0, "temp_mean_c": 2.0}
    payload = suf.subset_payload(
        "w1",
        values,
        {"ecg_hr_bpm": 0.0, "temp_mean_c": 0.0},
        {"ecg_hr_bpm": 1.0, "temp_mean_c": 1.0},
        60.0,
        ["ecg_hr_bpm", "temp_mean_c"],
        include_temperature=False,
    )
    assert set(payload["modalities"]) == {"ecg"}


# ---------------------------------------------------------------------------
# Brazos y estimación
# ---------------------------------------------------------------------------
def test_estimate_calls_is_two_per_window_and_condition():
    assert suf.estimate_calls(424, 3) == 2544
    assert suf.estimate_calls(424, 1) == 848


def test_resolve_arm_infers_secondary_from_model():
    arm, model, conditions = suf.resolve_arm(None, "qwen3:14b", None)
    assert arm == "secondary"
    assert model == "qwen3:14b"
    assert conditions == ("C0_clean", "C4_total_eda")


def test_resolve_arm_explicit_flags_override_defaults():
    arm, model, conditions = suf.resolve_arm(
        "primary", "qwen2.5:7b", "C0_clean"
    )
    assert arm == "primary"
    assert conditions == ("C0_clean",)


def test_resolve_arm_requires_conditions_for_unknown_model():
    with pytest.raises(SystemExit):
        suf.resolve_arm(None, "llama3.1:8b", None)


# ---------------------------------------------------------------------------
# Agregación
# ---------------------------------------------------------------------------
def test_evaluate_condition_excludes_abstention_from_denominator():
    published = [
        _published("w1", "S5", decision="stress"),
        _published("w2", "S6", decision="stress"),
        _published("w3", "S7", decision="non-stress"),
        _published("w4", "S5", decision="non-stress"),
    ]
    generated = {
        ("w1", "C0_clean", "cited"): _generated("w1", "cited", "stress"),
        ("w1", "C0_clean", "random"): _generated("w1", "random", "stress"),
        ("w2", "C0_clean", "cited"): _generated("w2", "cited", "stress", subject="S6"),
        ("w2", "C0_clean", "random"): _generated("w2", "random", "non-stress", subject="S6"),
        ("w3", "C0_clean", "cited"): _generated("w3", "cited", "non-stress", subject="S7"),
        ("w3", "C0_clean", "random"): _generated("w3", "random", "non-stress", subject="S7"),
        ("w4", "C0_clean", "cited"): _generated("w4", "cited", "abstain", status="valid_abstention"),
        ("w4", "C0_clean", "random"): _generated("w4", "random", "non-stress"),
    }
    labels = {"w1": "stress", "w2": "stress", "w3": "baseline", "w4": "baseline"}
    metrics = suf.evaluate_condition("C0_clean", published, generated, labels)

    assert metrics["n_published"] == 4
    assert metrics["n_usable"] == 3
    assert metrics["n_abstain_cited"] == 1
    assert metrics["agreement_cited"]["rate"] == pytest.approx(1.0)
    assert metrics["agreement_random"]["rate"] == pytest.approx(2 / 3)
    assert metrics["sufficiency_gap"]["value"] == pytest.approx(1 / 3)
    # El joint table solo usa las ventanas con ambas ramas decididas.
    assert sum(metrics["joint_table"].values()) == 3
    assert metrics["decision_distribution"]["cited"]["abstain"] == 1
    # La confianza se describe pero no entra en el veredicto (§5.4).
    assert metrics["confidence"]["in_verdict"] is False
    assert set(metrics["confidence"]) == {"cited", "random", "in_verdict"}


def test_evaluate_condition_counts_no_cited_and_missing_branch():
    published = [
        _published("w1", claims=[]),
        _published("w2"),
    ]
    generated = {("w2", "C0_clean", "cited"): _generated("w2", "cited", "stress")}
    metrics = suf.evaluate_condition(
        "C0_clean", published, generated, {"w1": "stress", "w2": "stress"}
    )
    assert metrics["n_no_cited_features"] == 1
    assert metrics["n_missing_branch"] == 1
    assert metrics["n_usable"] == 0


def test_share_reduced_control_divides_by_evaluated_windows():
    """Los controles reducidos que se abstienen no inflan el denominador."""
    published = [_published(f"w{i}", subject=f"S{i}") for i in range(1, 5)]
    generated = {}
    for i in range(1, 5):
        generated[(f"w{i}", "C0_clean", "cited")] = _generated(
            f"w{i}", "cited", "stress", subject=f"S{i}", reduced_control=True
        )
    # Solo w1 tiene las dos ramas decididas: usable = 1, evaluadas = 4.
    generated[("w1", "C0_clean", "random")] = _generated(
        "w1", "random", "stress", subject="S1"
    )
    for i in range(2, 5):
        generated[(f"w{i}", "C0_clean", "random")] = _generated(
            f"w{i}", "random", "abstain", status="valid_abstention", subject=f"S{i}"
        )
    labels = {f"w{i}": "stress" for i in range(1, 5)}
    metrics = suf.evaluate_condition("C0_clean", published, generated, labels)

    assert metrics["n_usable"] == 1
    # 4 ventanas evaluadas con control reducido / 4 evaluadas = 1,0; el bug
    # anterior daba 4 / 1 = 4,0.
    assert metrics["share_reduced_control"] == pytest.approx(1.0)


def test_p3_share_reads_error_stratum_in_c4():
    published = []
    generated = {}
    labels = {}
    for index in range(5):
        window = f"w{index}"
        published.append(
            _published(window, condition="C4_total_eda", decision="stress")
        )
        labels[window] = "baseline"
        generated[(window, "C4_total_eda", "cited")] = _generated(
            window, "cited", "stress" if index < 4 else "non-stress",
            condition="C4_total_eda",
        )
    p3 = suf._p3_share({}, generated, published, labels)
    assert p3["n"] == 5
    assert p3["hits"] == 4
    assert p3["share"] == pytest.approx(0.8)
    assert p3["supported"] is True
    # 5 < 30: la tasa se publica como insuficiente.
    assert p3["sufficient"] is False


def test_evaluate_records_reports_predictions_and_falsifiers():
    published = [
        _published("w1", "S5", decision="stress"),
        _published("w2", "S6", decision="stress"),
        _published("w3", "S7", decision="non-stress"),
    ]
    generated = {
        ("w1", "C0_clean", "cited"): _generated("w1", "cited", "stress"),
        ("w1", "C0_clean", "random"): _generated("w1", "random", "stress"),
        ("w2", "C0_clean", "cited"): _generated("w2", "cited", "stress", subject="S6"),
        ("w2", "C0_clean", "random"): _generated("w2", "random", "non-stress", subject="S6"),
        ("w3", "C0_clean", "cited"): _generated("w3", "cited", "non-stress", subject="S7"),
        ("w3", "C0_clean", "random"): _generated("w3", "random", "non-stress", subject="S7"),
    }
    labels = {"w1": "stress", "w2": "stress", "w3": "baseline"}
    report = suf.evaluate_records(
        "qwen2.5:7b", ["C0_clean"], published, generated, labels, arm="primary"
    )
    assert report["predictions"]["P1"]["status"] in ("sostenida", "no sostenida")
    assert report["predictions"]["P2"]["status"] == "no evaluable"
    assert set(report["falsifiers"]) == {"F1", "F2", "F3", "F4", "F5"}
    # Toda tabla declara su métrica en las notas.
    notes = " ".join(report["notes"])
    assert "denominador" in notes and "bootstrap" in notes


# ---------------------------------------------------------------------------
# Reanudación
# ---------------------------------------------------------------------------
def test_existing_branches_retries_timeouts(tmp_path):
    path = tmp_path / "S5.numeric.jsonl"
    rows = [
        {"window_id": "w1", "condition_id": "C0_clean", "branch": "cited", "status": "valid_response"},
        {"window_id": "w1", "condition_id": "C0_clean", "branch": "random", "status": "timeout"},
        {"window_id": "w2", "condition_id": "C0_clean", "branch": "cited", "status": "valid_abstention"},
    ]
    path.write_text("\n".join(__import__("json").dumps(row) for row in rows) + "\n")
    existing, n_retry = suf.existing_branches(path)
    assert existing == {
        ("w1", "C0_clean", "cited"),
        ("w2", "C0_clean", "cited"),
    }
    assert n_retry == 1


def test_unexpected_generated_conditions_detects_omitted_conditions():
    """Evaluar no debe ignorar en silencio condiciones ya generadas.

    Regresión del 2026-12-06: el informe del 14b se publicó con ``C0``+``C4``
    (defecto del brazo) mientras el corpus tenía ``C5``; la condición sobrante
    desapareció del JSON sin aviso y el eje parecía incompleto.
    """
    generated = {
        ("w1", "C0_clean", "cited"): {},
        ("w1", "C5_total_both", "random"): {},
    }
    assert suf.unexpected_generated_conditions(
        generated, ("C0_clean", "C4_total_eda")
    ) == ("C5_total_both",)
    assert suf.unexpected_generated_conditions(
        generated, ("C0_clean", "C5_total_both")
    ) == ()
    assert suf.unexpected_generated_conditions({}, ("C0_clean",)) == ()


CORPUS_READY = (
    REPO_ROOT / "results" / "output" / "WESAD" / "INGEST" / "features" / "S5.features.jsonl"
).is_file() and (
    REPO_ROOT
    / "results"
    / "output"
    / "WESAD"
    / "PHASE2"
    / "degradation_binary_schmidt_notemp"
    / "qwen2_5_7b"
    / "S5.responses.jsonl"
).is_file()


@pytest.mark.skipif(not CORPUS_READY, reason="artefactos de WESAD no presentes")
def test_subset_prompt_contains_exactly_the_subset():
    """Integración: el prompt real solo cambia la lista de features."""
    import json

    from sources.phase2.llm_config import build_experiment_config
    from sources.phase3.claims import parse_prompt_features

    record = None
    for line in (
        REPO_ROOT
        / "results"
        / "output"
        / "WESAD"
        / "PHASE2"
        / "degradation_binary_schmidt_notemp"
        / "qwen2_5_7b"
        / "S5.responses.jsonl"
    ).open(encoding="utf-8"):
        candidate = json.loads(line)
        if candidate["condition_id"] == "C0_clean" and candidate["status"] == "valid_response":
            record = candidate
            break
    assert record is not None

    config = build_experiment_config(
        model="qwen2.5:7b", temperature=0.3, seed=42, max_retries=3,
        cascade_enabled=False,
    )
    plan = suf.plan_subsets(record)
    assert plan["cited"]
    _, centers, scales = suf.subject_references("S5")
    values = suf.condition_values("S5", "C0_clean")[record["window_id"]]

    for subset in (plan["cited"], plan["random"]):
        payload = suf.subset_payload(
            record["window_id"], values, centers, scales, record["duration_s"], subset
        )
        prompt = suf.build_prompt(payload, record, config)
        assert set(parse_prompt_features(prompt)) == set(subset)
        # Fuera del bloque de features, el prompt es el publicado.
        assert prompt.split("Modality:")[0] == record["prompt"].split("Modality:")[0]


def test_p4_requires_same_direction_of_gap_in_both_arms():
    same = suf._p4_status(0.15, 0.04)
    assert same["status"] == "sostenida"
    opposite = suf._p4_status(0.15, -0.02)
    assert opposite["status"] == "no sostenida"
    assert suf._p4_status(None, 0.04)["status"] == "no evaluable"
    assert suf._p4_status(0.0, 0.04)["status"] == "no evaluable"
    assert suf._p4_status(float("nan"), 0.04)["status"] == "no evaluable"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def test_sufficiency_is_a_registered_experiment():
    assert "sufficiency" in EXPERIMENTS


def test_pipelines_build_sufficiency_argv():
    class Args:
        model = "qwen2.5:7b"
        conditions = "C0_clean,C4_total_eda"
        subjects = "S5,S6"
        temperature = "exclude"
        max_windows = None
        think = False
        allowDev = False
        allow_engine_change = False
        repetitions = 1
        output = None
        representation = None

    generate = build_generate_argv("sufficiency", Args())
    assert generate[:2] == ["--phase", "generate"]
    assert "--model" in generate and "qwen2.5:7b" in generate
    assert generate[generate.index("--conditions") + 1] == "C0_clean,C4_total_eda"

    evaluate = build_evaluate_argv("sufficiency", Args())
    assert evaluate[:2] == ["--phase", "evaluate"]
    # Regresión: sin ``--model`` el runner caía al brazo primario y el informe
    # del 14b reproducía el del 7b sin error (jobs 17392/17393, 2026-12-06).
    assert "--model" in evaluate and "qwen2.5:7b" in evaluate
    assert evaluate[evaluate.index("--conditions") + 1] == "C0_clean,C4_total_eda"


def test_pipelines_forward_secondary_model_on_evaluate():
    class Args:
        model = "qwen3:14b"
        conditions = None
        subjects = None
        temperature = None
        repetitions = 1
        output = None

    evaluate = build_evaluate_argv("sufficiency", Args())
    assert evaluate[evaluate.index("--model") + 1] == "qwen3:14b"


def test_pipelines_reject_repetitions_for_sufficiency():
    class Args:
        model = "qwen2.5:7b"
        conditions = ""
        subjects = ""
        temperature = None
        repetitions = 3
        output = None

    with pytest.raises(SystemExit):
        build_evaluate_argv("sufficiency", Args())
