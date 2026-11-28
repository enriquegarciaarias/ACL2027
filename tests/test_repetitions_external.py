"""Tests de las repeticiones de prompt en DREAMT y PhysioNet 2017.

Cubren las tres piezas que pueden fallar en silencio:

1. **Aislamiento del corpus**: con ``R > 1`` la salida va a ``*_rep{R}`` y el
   corpus de una pasada no se toca (sostiene las cifras publicadas).
2. **Reanudación por repetición**: la clave es ``(ventana/registro, condición,
   repetición)``; si no, una segunda ejecución no haría nada.
3. **Análisis**: la varianza de muestreo se mide con la estadística compartida
   y el vocabulario de etiquetas de cada tarea.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import analyze_repetitions_external as reps  # noqa: E402
import run_p3_physionet as pn  # noqa: E402
import run_p4_dreamt as dr  # noqa: E402
from sources.ingestion.represent import _opaque_window_id  # noqa: E402

_VALID_RHYTHM_OUTPUT = (
    '{"decision": "normal", "confidence": 80, '
    '"claims": [{"metric": "ecg_hr_bpm", "channel": "ecg", '
    '"direction": "stable", "magnitude": "low"}], '
    '"reasoning": "Heart rate is near the population median."}'
)


# ---------------------------------------------------------------------------
# Nombres de salida (aislamiento del corpus)
# ---------------------------------------------------------------------------
def test_physionet_file_tag_adds_repetition_suffix_only_when_needed():
    """``R = 1`` conserva el nombre histórico; ``R > 1`` va a ``_rep{R}``."""
    assert pn.output_file_tag("", "test", False, 1) == ""
    assert pn.output_file_tag("srv", "test", False, 1) == "srv"
    assert pn.output_file_tag("", "test", False, 3) == "rep3"
    assert pn.output_file_tag("srv", "test", False, 3) == "srv_rep3"
    assert pn.output_file_tag("", "dev", True, 3) == "dev_fs_rep3"


def test_dreamt_repetition_paths_are_isolated():
    assert dr.responses_directory(1) == "responses"
    assert dr.responses_directory(3) == "responses_rep3"
    assert dr.provenance_filename(1) == "run_provenance.json"
    assert dr.provenance_filename(3) == "run_provenance_rep3.json"
    assert dr.repetition_seeds(42, 3) == [42, 43, 44]


def test_repetition_seeds_rejects_zero():
    with pytest.raises(ValueError):
        dr.repetition_seeds(42, 0)


# ---------------------------------------------------------------------------
# PhysioNet: generación con repeticiones
# ---------------------------------------------------------------------------
def _one_record(name: str = "A00001"):
    values = {feature: 0.0 for feature in pn.CANONICAL_FEATURES}
    return pn.RhythmRecord(
        record_id=name, label="normal", fs=300.0, duration_s=30.0, values=values
    )


def _monkeypatch_llm(monkeypatch, calls: list[int]):
    monkeypatch.setattr(pn, "check_model_available", lambda _model: True)
    monkeypatch.setattr(
        pn,
        "ollama_run_provenance",
        lambda model: {"model": model, "ollama_version": "0.40.6"},
    )

    def fake_call(client, prompt, config, seed=None):
        calls.append(int(seed))
        return _VALID_RHYTHM_OUTPUT, {"model": "qwen2.5:7b"}

    monkeypatch.setattr(pn, "_call_ollama_chat", fake_call)


def test_physionet_writes_one_record_per_seed(tmp_path, monkeypatch):
    calls: list[int] = []
    _monkeypatch_llm(monkeypatch, calls)
    centers = {f: 0.0 for f in pn.CANONICAL_FEATURES}
    scales = {f: 1.0 for f in pn.CANONICAL_FEATURES}

    responses = pn.run_llm(
        [_one_record()],
        output_dir=tmp_path,
        centers=centers,
        scales=scales,
        model="qwen2.5:7b",
        temperature=0.0,
        seed=42,
        max_records=None,
        tag=pn.output_file_tag("", "test", False, 3),
        repetitions=3,
    )

    assert calls == [42, 43, 44]
    assert len(responses) == 3
    assert [row["repetition"] for row in responses] == [0, 1, 2]
    assert [row["seed"] for row in responses] == [42, 43, 44]
    assert all(row["model"] == "qwen2.5:7b" for row in responses)
    # El corpus de una pasada no se crea.
    assert (tmp_path / "physionet2017_rep3.responses.jsonl").is_file()
    assert not (tmp_path / "physionet2017.responses.jsonl").exists()
    provenance = json.loads(
        (tmp_path / "run_provenance_rep3.json").read_text(encoding="utf-8")
    )
    assert provenance["repetitions"] == 3
    assert provenance["seeds"] == [42, 43, 44]


def test_physionet_resumes_by_record_and_repetition(tmp_path, monkeypatch):
    """Con dos repeticiones hechas, solo se llama a la tercera."""
    path = tmp_path / "physionet2017_rep3.responses.jsonl"
    with path.open("w", encoding="utf-8") as fh:
        for rep in (0, 1):
            fh.write(
                json.dumps(
                    {
                        "record_id": "A00001",
                        "repetition": rep,
                        "status": "valid_response",
                        "decision": "normal",
                        "confidence": 80,
                    }
                )
                + "\n"
            )
    calls: list[int] = []
    _monkeypatch_llm(monkeypatch, calls)
    centers = {f: 0.0 for f in pn.CANONICAL_FEATURES}
    scales = {f: 1.0 for f in pn.CANONICAL_FEATURES}

    pn.run_llm(
        [_one_record()],
        output_dir=tmp_path,
        centers=centers,
        scales=scales,
        model="qwen2.5:7b",
        temperature=0.0,
        seed=42,
        max_records=None,
        tag="rep3",
        repetitions=3,
    )

    assert calls == [44]


# ---------------------------------------------------------------------------
# Analizador: PhysioNet
# ---------------------------------------------------------------------------
def _physionet_corpus(directory: Path, repetitions: int = 2) -> None:
    labels = {"A00001": "normal", "A00002": "af", "A00003": "noisy", "A00004": "normal"}
    with (directory / "physionet2017_rep2.labels.jsonl").open(
        "w", encoding="utf-8"
    ) as fh:
        for record_id, label in labels.items():
            fh.write(
                json.dumps(
                    {"record_id": record_id, "label": label, "duration_s": 30.0}
                )
                + "\n"
            )
    # A00001 y A00002 estables; A00003 siempre `normal` (una `noisy` mal);
    # A00004 cambia entre normal y af en la segunda repetición.
    decisions = {
        "A00001": ["normal", "normal"],
        "A00002": ["af", "af"],
        "A00003": ["normal", "normal"],
        "A00004": ["normal", "af"],
    }
    with (directory / "physionet2017_rep2.responses.jsonl").open(
        "w", encoding="utf-8"
    ) as fh:
        for record_id, rows in decisions.items():
            for rep, decision in enumerate(rows):
                fh.write(
                    json.dumps(
                        {
                            "record_id": record_id,
                            "repetition": rep,
                            "status": "valid_response",
                            "decision": decision,
                            "confidence": 80,
                        }
                    )
                    + "\n"
                )
    (directory / "run_provenance_rep2.json").write_text(
        json.dumps(
            {
                "model": "qwen2.5:7b",
                "ollama_version": "0.40.6",
                "model_digest": "abc",
            }
        ),
        encoding="utf-8",
    )


def test_physionet_analyzer_reports_stability_and_engine(tmp_path, capsys):
    _physionet_corpus(tmp_path)
    report = reps.analyze_physionet(tmp_path, "qwen2.5:7b", None, 2, 20, 12345)

    assert report["engine"]["ollama_version"] == "0.40.6"
    assert report["seeds"] == [12345, 12346]
    group = report["groups"]["numeric|C0_eval"]
    assert group["n_windows"] == 4
    assert group["n_repetitions"] == 2
    # Tres de cuatro ventanas son deterministas.
    assert group["stability"]["frac_deterministic"] == pytest.approx(0.75)
    assert group["stability"]["mean_modal_share"] == pytest.approx(0.875)
    assert group["convergence"][0]["k"] == 1
    assert group["convergence"][-1]["k"] == 2


def test_physionet_analyzer_rejects_a_single_pass(tmp_path):
    with pytest.raises(SystemExit):
        reps.main(
            [
                "--experiment",
                "physionet",
                "--dir",
                str(tmp_path),
                "--repetitions",
                "1",
            ]
        )


# ---------------------------------------------------------------------------
# Analizador: DREAMT
# ---------------------------------------------------------------------------
def test_dreamt_analyzer_groups_by_representation_and_condition(tmp_path):
    labels_dir = tmp_path / "labels"
    labels_dir.mkdir()
    windows = {
        "s1:w1": "wake",
        "s1:w2": "n1",
        "s1:w3": "n2",
        "s1:w4": "rem",
    }
    with (labels_dir / "S001.labels.jsonl").open("w", encoding="utf-8") as fh:
        for window_id, klass in windows.items():
            fh.write(
                json.dumps({"window_id": window_id, "klass": klass}) + "\n"
            )
    responses = tmp_path / "responses_rep2" / "qwen2_5_7b"
    responses.mkdir(parents=True)
    with (responses / "S001.numeric.jsonl").open("w", encoding="utf-8") as fh:
        for window_id, klass in windows.items():
            for condition in ("C0_clean", "C4_absent_core"):
                for rep in (0, 1):
                    fh.write(
                        json.dumps(
                            {
                                "window_id": window_id,
                                "window_id_opaque": _opaque_window_id(window_id),
                                "condition_id": condition,
                                "representation": "numeric",
                                "repetition": rep,
                                "status": "valid_response",
                                "decision": klass,
                                "confidence": 80,
                            }
                        )
                        + "\n"
                    )
    (tmp_path / "run_provenance_rep2.json").write_text(
        json.dumps({"model": "qwen2.5:7b", "ollama_version": "0.40.6"}),
        encoding="utf-8",
    )

    report = reps.analyze_dreamt(tmp_path, "qwen2.5:7b", 2, 20, 12345)

    assert set(report["groups"]) == {"numeric|C0_clean", "numeric|C4_absent_core"}
    for group in report["groups"].values():
        assert group["n_windows"] == 4
        assert group["stability"]["mean_modal_share"] == pytest.approx(1.0)
        assert group["single_run"]["accuracy"]["mean"] == pytest.approx(1.0)
        assert group["implied_k"]["implied_k"]["2pp"] == 1
    assert report["n_classes_labelled"] == 4


# ---------------------------------------------------------------------------
# Recuperación de inválidas y semillas reales
# ---------------------------------------------------------------------------
def _dreamt_corpus_with_invalids(directory, seeds=(42, 43)):
    """Dos ventanas: una válida en las dos réplicas y otra inválida en las dos.

    La inválida lleva ``raw_output`` con una decisión parseable (``abstain``),
    que es el caso real de `medgemma` (`invalid_output abstain (60)`).
    """
    labels_dir = directory / "labels"
    labels_dir.mkdir()
    with (labels_dir / "S001.labels.jsonl").open("w", encoding="utf-8") as fh:
        fh.write(json.dumps({"window_id": "s1:w1", "klass": "wake"}) + "\n")
        fh.write(json.dumps({"window_id": "s1:w2", "klass": "n2"}) + "\n")
    responses = directory / "responses_rep2" / "medgemma_4b"
    responses.mkdir(parents=True)
    raw_abstain = json.dumps(
        {"decision": "abstain", "confidence": 60, "claims": [], "reasoning": "x"}
    )
    with (responses / "S001.numeric.jsonl").open("w", encoding="utf-8") as fh:
        for rep in (0, 1):
            fh.write(
                json.dumps(
                    {
                        "window_id": "s1:w1",
                        "window_id_opaque": _opaque_window_id("s1:w1"),
                        "condition_id": "C3_absent_hrv",
                        "representation": "numeric",
                        "repetition": rep,
                        "status": "valid_response",
                        "decision": "wake",
                        "confidence": 80,
                    }
                )
                + "\n"
            )
            fh.write(
                json.dumps(
                    {
                        "window_id": "s1:w2",
                        "window_id_opaque": _opaque_window_id("s1:w2"),
                        "condition_id": "C3_absent_hrv",
                        "representation": "numeric",
                        "repetition": rep,
                        "status": "invalid_output",
                        "decision": None,
                        "confidence": 0,
                        "raw_output": raw_abstain,
                    }
                )
                + "\n"
            )
    (directory / "run_provenance_rep2_medgemma_4b.json").write_text(
        json.dumps(
            {
                "model": "medgemma:4b",
                "ollama_version": "0.40.6",
                "model_digest": "abc",
                "seeds": list(seeds),
            }
        ),
        encoding="utf-8",
    )


def test_dreamt_analyzer_recovers_format_invalids(tmp_path):
    """Sin recuperación, una inválida con decisión cuenta como «sin respuesta».

    Regresión del 2026-11-28: `medgemma` devolvió 743 inválidas en `C3`, la
    mayoría con ``decision: abstain`` recuperable. Analizarlas como huecos de
    formato habría publicado una abstención menor que la de la pasada única
    (evaluada con ``--recovery``).
    """
    _dreamt_corpus_with_invalids(tmp_path)

    raw = reps.analyze_dreamt(tmp_path, "medgemma:4b", 2, 20, 12345)
    recovered = reps.analyze_dreamt(
        tmp_path, "medgemma:4b", 2, 20, 12345, recovery=True
    )

    raw_group = raw["groups"]["numeric|C3_absent_hrv"]
    rec_group = recovered["groups"]["numeric|C3_absent_hrv"]
    assert raw["recovery"]["enabled"] is False
    assert raw_group["n_invalid"] == 2
    assert rec_group["n_invalid"] == 0
    assert recovered["recovery"]["recovered"] == 2
    # La ventana recuperada es una abstención, no un hueco.
    assert rec_group["single_run"]["abstention_rate"]["mean"] == pytest.approx(0.5)
    assert rec_group["single_run"]["unusable_share"]["mean"] == pytest.approx(0.0)
    assert raw_group["single_run"]["unusable_share"]["mean"] == pytest.approx(0.5)


def test_dreamt_analyzer_reports_the_generation_seeds(tmp_path):
    """Las semillas del informe son las del corpus (42+r), no las del bootstrap."""
    _dreamt_corpus_with_invalids(tmp_path, seeds=(42, 43))

    report = reps.analyze_dreamt(tmp_path, "medgemma:4b", 2, 20, 12345)

    assert report["seeds"] == [42, 43]


def _dreamt_base_corpus_with_recoverable(directory):
    """Corpus publicado (R=1) con una respuesta recuperable.

    ``w2`` llega como ``invalid_output`` con ``abstain`` en el texto crudo, que es
    el caso real de `medgemma`. Es la mitad que faltaba para que el estrato
    estricto pudiera distinguir decisión de formato: sin marcar la base,
    ``recovered`` solo existía en la repetición.
    """
    base = directory / "responses" / "medgemma_4b"
    base.mkdir(parents=True)
    raw_abstain = json.dumps(
        {"decision": "abstain", "confidence": 60, "claims": [], "reasoning": "x"}
    )
    with (base / "S001.numeric.jsonl").open("w", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                {
                    "window_id": "s1:w1",
                    "window_id_opaque": _opaque_window_id("s1:w1"),
                    "condition_id": "C3_absent_hrv",
                    "representation": "numeric",
                    "status": "valid_response",
                    "decision": "wake",
                    "confidence": 80,
                }
            )
            + "\n"
        )
        fh.write(
            json.dumps(
                {
                    "window_id": "s1:w2",
                    "window_id_opaque": _opaque_window_id("s1:w2"),
                    "condition_id": "C3_absent_hrv",
                    "representation": "numeric",
                    "status": "invalid_output",
                    "decision": None,
                    "confidence": 0,
                    "raw_output": raw_abstain,
                }
            )
            + "\n"
        )


def test_dreamt_base_index_marks_recovered_rows(tmp_path):
    """La base se recupera con el vocabulario de la tarea, igual que la repetición."""
    _dreamt_corpus_with_invalids(tmp_path)
    _dreamt_base_corpus_with_recoverable(tmp_path)

    raw = reps.dreamt_base_index(tmp_path, "medgemma:4b")
    recovered = reps.dreamt_base_index(
        tmp_path, "medgemma:4b", 1, 0, "sleep4"
    )

    raw_w2 = raw[("numeric", _opaque_window_id("s1:w2"), "C3_absent_hrv")]
    rec_w2 = recovered[("numeric", _opaque_window_id("s1:w2"), "C3_absent_hrv")]
    assert raw_w2["recovered"] is False
    assert raw_w2["status"] == "invalid_output"
    assert rec_w2["recovered"] is True
    assert rec_w2["decision"] == "abstain"
    assert rec_w2["status"] == "valid_abstention"


def test_dreamt_analyzer_recovers_the_base_before_contrasting(tmp_path):
    """Regresión del 2026-11-28: el estrato estricto publicaba el número inclusivo.

    La comparación se hacía con los registros **crudos**, antes de la
    recuperación, así que ningún par llevaba ``recovered``: el estrato
    «sin recuperación» era el conjunto completo y no separaba nada. Con la base
    marcada, los pares recuperados se excluyen del estrato y el informe lo dice.
    """
    _dreamt_corpus_with_invalids(tmp_path)
    _dreamt_base_corpus_with_recoverable(tmp_path)

    report = reps.analyze_dreamt(
        tmp_path, "medgemma:4b", 2, 20, 12345, recovery=True
    )
    base = report["base_comparison"]

    assert base["n_compared"] == 2
    # Las dos ventanas son usables cuando se recupera (w2 es una abstención).
    assert base["n_decision_compared"] == 2
    assert base["n_recovered_base"] == 1
    assert base["n_recovered_repetition"] == 1
    assert base["n_recovered_pairs"] == 1
    assert base["strict_stratum_informative"] is True
    # El estrato estricto deja fuera el par recuperado: solo queda w1.
    assert base["n_decision_compared_strict"] == 1
    assert base["share_same_decision_strict"] == pytest.approx(1.0)

    raw_report = reps.analyze_dreamt(tmp_path, "medgemma:4b", 2, 20, 12345)
    raw_base = raw_report["base_comparison"]
    assert raw_base["n_decision_compared"] == 1
    assert raw_base["n_recovered_pairs"] == 0
    assert raw_base["strict_stratum_informative"] is False
    assert raw_base["n_decision_compared_strict"] == 1


# ---------------------------------------------------------------------------
# Presentación: un 0.0 legítimo no es «indefinido»
# ---------------------------------------------------------------------------
def test_format_metric_keeps_zero_and_marks_undefined():
    from sources.phase3.repetition_stats import format_metric

    assert format_metric(0.0, 7) == "  0.000"
    assert format_metric(0.1154) == "0.115"
    assert format_metric(None, 5) == "    —"
    assert format_metric(float("nan"), 5) == "    —"


def test_print_report_shows_zero_coverage_instead_of_nan(capsys):
    """Un brazo que se abstiene al 100 % tiene cobertura 0, no indefinida.

    Regresión del 2026-11-28: el idioma ``valor or nan`` imprimía ``nan`` para
    ``cov1`` cuando valía exactamente 0 (texto `C1` de DREAMT), ocultando el
    número que sostiene la conclusión.
    """
    report = {
        "experiment": "dreamt",
        "model": "qwen2.5:7b",
        "repetitions": 3,
        "seeds": [42, 43, 44],
        "dir": "/tmp/x",
        "engine": {"ollama_version": "0.40.6", "model_digest": "abc"},
        "n_classes_labelled": 4,
        "draws": 10,
        "groups": {
            "text|C1_absent_eda": {
                "n_windows": 480,
                "n_invalid": 0,
                "stability": {"mean_modal_share": 1.0},
                "single_run": {
                    "accuracy": {"mean": 0.0, "sd": 0.0},
                    "coverage": {"mean": 0.0},
                    "unusable_share": {"mean": 0.0},
                },
                "implied_k": {"implied_k": {"2pp": 1}},
            }
        },
    }

    reps.print_report(report)

    row = [line for line in capsys.readouterr().out.splitlines() if line.startswith("text|")][0]
    cells = row.split()
    assert cells[0] == "text|C1_absent_eda"
    assert cells[1] == "480"
    assert cells[2] == "1.000"  # acuerdo modal
    assert cells[3] == "—"      # accuracy sin registros decididos
    assert cells[5] == "0.000"  # cobertura: 0, no nan
    assert cells[6] == "0.000"  # inválidas: tampoco hay, todo son abstenciones
    assert cells[7] == "0"      # registros inválidos


# ---------------------------------------------------------------------------
# Procedencia por modelo (el corpus es por modelo; la procedencia también)
# ---------------------------------------------------------------------------
def test_dreamt_provenance_name_includes_the_model():
    """Dos modelos en la misma cohorte no comparten fichero de procedencia.

    Regresión del 2026-11-28 (job 16719): el guard abortaba ``medgemma:4b``
    porque ``run_provenance_rep3.json`` decía ``qwen2.5:7b``. La procedencia
    compartida impedía correr un segundo modelo en la cohorte y, si hubiera
    pasado, habría borrado el registro del primero.
    """
    assert dr.provenance_filename(3, "qwen2.5:7b") == "run_provenance_rep3_qwen2_5_7b.json"
    assert dr.provenance_filename(3, "medgemma:4b") == "run_provenance_rep3_medgemma_4b.json"
    assert dr.provenance_filename(1, "medgemma:4b") == "run_provenance_medgemma_4b.json"
    # Sin modelo: nombre histórico, para leer corpus anteriores.
    assert dr.provenance_filename(3) == "run_provenance_rep3.json"


def test_guard_corpus_engine_ignores_another_models_provenance(tmp_path):
    from sources.common.provenance import guard_corpus_engine

    legacy = tmp_path / "run_provenance_rep3.json"
    legacy.write_text(
        json.dumps({"model": "qwen2.5:7b", "model_digest": "aaa", "ollama_version": "0.40.6"}),
        encoding="utf-8",
    )
    current = {
        "model": "medgemma:4b",
        "model_digest": "bbb",
        "ollama_version": "0.40.6",
    }

    conflicts = guard_corpus_engine(tmp_path / "run_provenance_rep3_medgemma_4b.json", legacy, current)

    assert conflicts == []


def test_guard_corpus_engine_aborts_on_a_change_within_the_same_model(tmp_path):
    from sources.common.provenance import guard_corpus_engine

    legacy = tmp_path / "run_provenance_rep3.json"
    legacy.write_text(
        json.dumps({"model": "qwen2.5:7b", "model_digest": "aaa", "ollama_version": "0.30.7"}),
        encoding="utf-8",
    )
    current = {
        "model": "qwen2.5:7b",
        "model_digest": "bbb",
        "ollama_version": "0.40.6",
    }

    with pytest.raises(SystemExit):
        guard_corpus_engine(tmp_path / "run_provenance_rep3_qwen2_5_7b.json", legacy, current)


def test_dreamt_provenance_path_prefers_the_models_own_file(tmp_path):
    (tmp_path / "run_provenance_rep3.json").write_text(
        json.dumps({"model": "qwen2.5:7b", "ollama_version": "0.40.6"}), encoding="utf-8"
    )
    (tmp_path / "run_provenance_rep3_medgemma_4b.json").write_text(
        json.dumps({"model": "medgemma:4b", "ollama_version": "0.40.6"}), encoding="utf-8"
    )

    medgemma = reps.dreamt_provenance_path(tmp_path, 3, "medgemma:4b")
    qwen = reps.dreamt_provenance_path(tmp_path, 3, "qwen2.5:7b")

    assert medgemma.name == "run_provenance_rep3_medgemma_4b.json"
    # ``qwen`` no tiene fichero propio: se lee la procedencia antigua, que sí es suya.
    assert qwen.name == "run_provenance_rep3.json"


def test_dreamt_provenance_path_ignores_a_foreign_legacy_file(tmp_path):
    """Sin fichero propio, la procedencia antigua solo vale si es del mismo modelo."""
    (tmp_path / "run_provenance_rep3.json").write_text(
        json.dumps({"model": "qwen2.5:7b", "ollama_version": "0.40.6"}), encoding="utf-8"
    )

    path = reps.dreamt_provenance_path(tmp_path, 3, "medgemma:4b")

    assert path.name == "run_provenance_rep3_medgemma_4b.json"
    assert not path.exists()


# ---------------------------------------------------------------------------
# Denominadores: una respuesta inválida no es una ventana que no existe
# ---------------------------------------------------------------------------
def test_metrics_for_counts_invalid_windows_in_the_denominator():
    """Cobertura sobre **todas** las ventanas del grupo, no sobre las usables.

    Regresión del 2026-11-28: con 51,6 % de inválidas (`medgemma:4b`, `C3`), un
    denominador de ventanas usables habría inflado la cobertura frente a la
    abstención publicada (0,565 sobre las 480 ventanas).
    """
    labels = {"w1": "wake", "w2": "wake", "w3": "n2", "w4": "n2"}
    voted = [
        {"window_id_opaque": "w1", "true_label": "wake", "predicted": "wake",
         "decision": "wake", "confidence": 80},
        {"window_id_opaque": "w2", "true_label": "wake", "predicted": "abstain",
         "decision": "abstain", "confidence": 60},
    ]

    # ``voted`` trae dos ventanas usables; el grupo tiene cuatro.
    metrics = reps.metrics_for(
        voted, labels, ("wake", "n1", "n2", "rem"), total_windows=4
    )

    assert metrics["coverage"] == pytest.approx(0.25)
    assert metrics["abstention_rate"] == pytest.approx(0.25)
    assert metrics["unusable_share"] == pytest.approx(0.5)
    assert metrics["coverage"] + metrics["abstention_rate"] + metrics["unusable_share"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Desglose de la inestabilidad: de qué tipo es, no solo cuánta
# ---------------------------------------------------------------------------
def _rep(status, decision=None, confidence=80):
    return {"status": status, "decision": decision, "confidence": confidence}


def test_window_outcome_separates_the_kinds_of_instability():
    from sources.phase3.repetition_stats import window_outcome

    assert window_outcome([_rep("valid_response", "n2")] * 3, 3) == "decidida_estable"
    assert window_outcome([_rep("valid_abstention", "abstain")] * 3, 3) == "abstencion_estable"
    assert (
        window_outcome(
            [_rep("valid_response", "n2"), _rep("valid_response", "rem"), _rep("valid_response", "n2")], 3
        )
        == "etiqueta_inestable"
    )
    assert (
        window_outcome(
            [_rep("valid_response", "n2"), _rep("valid_abstention", "abstain"), _rep("valid_response", "n2")], 3
        )
        == "decide_abstiene"
    )
    assert (
        window_outcome(
            [_rep("valid_response", "n2"), _rep("invalid_output"), _rep("valid_response", "n2")], 3
        )
        == "formato"
    )
    assert window_outcome([_rep("invalid_output")] * 3, 3) == "sin_uso"


def test_outcome_breakdown_counts_an_invalid_as_an_outcome():
    """Una ventana con 1 válida y 2 inválidas no es «determinista»: puntúa 1/3."""
    from sources.phase3.repetition_stats import outcome_breakdown

    windows = {
        "w1": [_rep("valid_response", "n2")] * 3,
        "w2": [_rep("valid_response", "n2"), _rep("invalid_output"), _rep("invalid_output")],
        "w3": [_rep("invalid_output")] * 3,
    }

    breakdown = outcome_breakdown(windows, 3)

    assert breakdown["counts"]["decidida_estable"] == 1
    assert breakdown["counts"]["formato"] == 1
    assert breakdown["counts"]["sin_uso"] == 1
    for category in ("decidida_estable", "formato", "sin_uso"):
        assert breakdown["shares"][category] == pytest.approx(1 / 3)
    assert breakdown["shares"]["etiqueta_inestable"] == 0.0
    # w1: 3/3 n2 -> 1,0 · w2: 1 válida + 2 inválidas -> la inválida es mayoría (2/3)
    # · w3: 3/3 inválidas -> 1,0 (determinista, aunque sea determinista en fallar)
    assert breakdown["mean_modal_share_full"] == pytest.approx((1.0 + 2 / 3 + 1.0) / 3)


def test_compare_with_base_flags_changed_records(tmp_path):
    """La repetición 0 comparte semilla con el corpus publicado: debe reproducirlo."""
    base = {
        ("numeric", "w1", "C3_absent_hrv"): {
            "status": "valid_response", "decision": "n2", "prompt_sha256": None
        },
        ("numeric", "w2", "C3_absent_hrv"): {
            "status": "valid_response", "decision": "wake", "prompt_sha256": None
        },
    }
    records = [
        {"representation": "numeric", "window_id_opaque": "w1",
         "condition_id": "C3_absent_hrv", "repetition": 0,
         "status": "valid_response", "decision": "n2"},
        {"representation": "numeric", "window_id_opaque": "w2",
         "condition_id": "C3_absent_hrv", "repetition": 0,
         "status": "invalid_output", "decision": None},
        # Otra repetición no entra en la comparación.
        {"representation": "numeric", "window_id_opaque": "w2",
         "condition_id": "C3_absent_hrv", "repetition": 1,
         "status": "valid_response", "decision": "wake"},
    ]

    comparison = reps.compare_with_base(records, base, repetition=0)

    assert comparison["n_compared"] == 2
    assert comparison["n_same_status"] == 1
    # La única comparación de decisión con las dos respuestas usables coincide.
    assert comparison["n_decision_compared"] == 1
    assert comparison["n_same_decision"] == 1
    assert comparison["share_same_status"] == pytest.approx(0.5)
    assert comparison["examples"][0]["window_id_opaque"] == "w2"


def test_base_index_keeps_numeric_and_text_rows_apart(tmp_path):
    """Regresión: el fichero textual no debe sobrescribir al numérico.

    DREAMT guarda las dos vistas en ficheros distintos (``S008.numeric.jsonl`` y
    ``S008.text.jsonl``) con el **mismo** ``window_id_opaque`` y la misma
    condición. Con una clave sin representación, el índice se quedaba con la
    última leída (texto) y el contraste de la rep 0 comparaba la vista numérica
    contra la textual: publicaba ~35 % de coincidencia en un corpus que debería
    reproducirse registro a registro.
    """
    base_dir = tmp_path / "responses" / (reps.model_slug("medgemma:4b") or "")
    base_dir.mkdir(parents=True)
    for representation, decision in (("numeric", "n2"), ("text", "wake")):
        rows = [
            {
                "representation": representation,
                "window_id_opaque": "w1",
                "condition_id": "C3_absent_hrv",
                "status": "valid_response",
                "decision": decision,
            }
        ]
        path = base_dir / f"S008.{representation}.jsonl"
        path.write_text(
            "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
        )

    index = reps.dreamt_base_index(tmp_path, "medgemma:4b")

    assert index[("numeric", "w1", "C3_absent_hrv")]["decision"] == "n2"
    assert index[("text", "w1", "C3_absent_hrv")]["decision"] == "wake"


def test_prompt_fingerprint_ignores_missing_prompt():
    """PhysioNet y los corpus antiguos pueden no guardar el prompt."""
    assert reps.prompt_fingerprint(None) is None
    assert reps.prompt_fingerprint("") is None
    assert reps.prompt_fingerprint({"text": "x"}) is None
    assert reps.prompt_fingerprint("hola") == reps.prompt_fingerprint("hola")
    assert reps.prompt_fingerprint("hola") != reps.prompt_fingerprint("hola.")


def test_compare_with_base_reports_prompt_identity():
    """La huella del prompt distingue «cambió la entrada» de «cambió el motor»."""
    prompt = "Classify this window."
    base = {
        ("numeric", "w1", "C3_absent_hrv"): {
            "status": "valid_response",
            "decision": "n2",
            "prompt_sha256": reps.prompt_fingerprint(prompt),
        }
    }
    same = reps.compare_with_base(
        [{"representation": "numeric", "window_id_opaque": "w1",
          "condition_id": "C3_absent_hrv", "repetition": 0,
          "status": "valid_response", "decision": "n2", "prompt": prompt}],
        base,
    )
    other = reps.compare_with_base(
        [{"representation": "numeric", "window_id_opaque": "w1",
          "condition_id": "C3_absent_hrv", "repetition": 0,
          "status": "valid_response", "decision": "n2",
          "prompt": prompt + " v2"}],
        base,
    )

    assert same["share_same_prompt"] == pytest.approx(1.0)
    assert same["verdict"]["code"] == "reproduced"
    assert other["share_same_prompt"] == pytest.approx(0.0)
    # Con el prompt cambiado el contraste no mide el motor.
    assert other["verdict"]["code"] == "prompt_changed"


def test_matching_invalids_do_not_count_as_an_agreeing_decision():
    """Dos respuestas inválidas comparten hueco, no decisión.

    Contarlas como acuerdo inflaba la coincidencia en los brazos con muchos
    fallos de formato (``medgemma``/``C3``: 51,6 % de inválidas).
    """
    base = {
        ("numeric", "w1", "C3_absent_hrv"): {
            "status": "invalid_output", "decision": None, "prompt_sha256": None
        }
    }
    comparison = reps.compare_with_base(
        [{"representation": "numeric", "window_id_opaque": "w1",
          "condition_id": "C3_absent_hrv", "repetition": 0,
          "status": "invalid_output", "decision": None}],
        base,
    )

    assert comparison["share_same_status"] == pytest.approx(1.0)
    assert comparison["n_decision_compared"] == 0
    assert comparison["share_same_decision"] is None
    assert comparison["share_same_decision_incl_invalid"] == pytest.approx(1.0)


def test_repetition_pair_agreement_compares_two_seeds():
    """Control intra-corpus: mismo prompt, semillas distintas."""
    records = [
        {"representation": "numeric", "window_id_opaque": "w1",
         "condition_id": "C3", "repetition": 0,
         "status": "valid_response", "decision": "n2"},
        {"representation": "numeric", "window_id_opaque": "w1",
         "condition_id": "C3", "repetition": 1,
         "status": "valid_response", "decision": "n2"},
        {"representation": "numeric", "window_id_opaque": "w2",
         "condition_id": "C3", "repetition": 0,
         "status": "valid_response", "decision": "n2"},
        {"representation": "numeric", "window_id_opaque": "w2",
         "condition_id": "C3", "repetition": 1,
         "status": "valid_response", "decision": "wake"},
    ]

    agreement = reps.repetition_pair_agreement(records, 0, 1)

    assert agreement["available"] is True
    assert agreement["n_compared"] == 2
    assert agreement["share_same_status"] == pytest.approx(1.0)
    assert agreement["share_same_output"] == pytest.approx(0.5)
    assert agreement["share_same_decision"] == pytest.approx(0.5)
    assert reps.repetition_pair_agreement(records, 0, 9) == {
        "available": False, "left": 0, "right": 9
    }


def test_verdict_separates_systematic_change_from_sampling_noise():
    stable = {
        "available": True,
        "share_same_output": 0.98,
        "share_same_decision": 0.99,
    }
    format_noise = {
        "available": True,
        "share_same_output": 0.55,
        "share_same_decision": 0.99,
    }
    noisy = {
        "available": True,
        "share_same_output": 0.40,
        "share_same_decision": 0.60,
    }
    payload = {
        "share_same_prompt": 1.0,
        "share_same_output": 0.70,
        "share_same_decision": 0.66,
    }

    assert reps.reproducibility_verdict(
        {**payload, "cross_repetition": stable}
    )["code"] == "systematic"
    assert reps.reproducibility_verdict(
        {**payload, "cross_repetition": format_noise}
    )["code"] == "format_volatile"
    assert reps.reproducibility_verdict(
        {**payload, "cross_repetition": noisy}
    )["code"] == "unstable"
    # Un corpus reproducido no necesita control: sale antes.
    assert reps.reproducibility_verdict(
        {"share_same_prompt": 1.0, "share_same_output": 0.99}
    )["code"] == "reproduced"
    # Sin segunda repetición no se inventa la causa.
    assert reps.reproducibility_verdict(
        {**payload, "cross_repetition": {"available": False}}
    )["code"] == "unknown"


def test_provenance_diff_lists_config_and_engine_changes():
    base = {
        "ollama_version": "0.40.6",
        "model_digest": "aaa",
        "config": {"temperature": 0.3, "num_ctx": 8192},
    }
    repetition = {
        "ollama_version": "0.40.6",
        "model_digest": "bbb",
        "config": {"temperature": 0.3, "num_ctx": 32768},
    }

    diff = reps.provenance_diff(base, repetition)

    assert diff["available"] is True
    assert diff["identical"] is False
    assert diff["config"] == {"num_ctx": [8192, 32768]}
    assert diff["engine"] == {"model_digest": ["aaa", "bbb"]}
    assert reps.provenance_diff(base, base)["identical"] is True
    unavailable = reps.provenance_diff(None, repetition, paths={"base": "no/existe.json"})
    assert unavailable["available"] is False
    assert "base" in unavailable["reason"]
    assert unavailable["paths"] == {"base": "no/existe.json"}


def test_compare_with_base_without_base_corpus_is_declared_not_guessed():
    assert reps.compare_with_base([], None) == {"available": False}


def _strict_arm(n_clean: int = 12, recovered_discordant: bool = True):
    """Corpus mínimo con pares limpios y uno que necesita recuperación.

    Reproduce la forma de B3: el formato falla al azar, así que la mayoría de los
    pares usables vienen de la recuperación tolerante.
    """
    condition = "C3_absent_hrv"
    base: dict = {}
    records: list[dict] = []
    for index in range(n_clean):
        key = ("numeric", f"w{index}", condition)
        base[key] = {
            "status": "valid_response",
            "decision": "n2",
            "prompt_sha256": None,
            "recovered": False,
        }
        records.append(
            {
                "representation": "numeric",
                "window_id_opaque": f"w{index}",
                "condition_id": condition,
                "repetition": 0,
                "status": "valid_response",
                "decision": "n2",
                "recovered": False,
            }
        )
    # El par que discrepa: la respuesta de la repetición 0 se recuperó de un
    # formato inválido y por eso la decisión leída no es la del corpus publicado.
    key = ("numeric", "w_rec", condition)
    base[key] = {
        "status": "valid_response",
        "decision": "n2",
        "prompt_sha256": None,
        "recovered": False,
    }
    for repetition in (0, 1):
        records.append(
            {
                "representation": "numeric",
                "window_id_opaque": "w_rec",
                "condition_id": condition,
                "repetition": repetition,
                "status": "valid_response" if recovered_discordant else "invalid_output",
                "decision": "wake" if recovered_discordant else None,
                "recovered": recovered_discordant,
            }
        )
    # El control intra-corpus necesita que el formato varíe entre semillas.
    for index in range(0, n_clean, 2):
        records.append(
            {
                "representation": "numeric",
                "window_id_opaque": f"w{index}",
                "condition_id": condition,
                "repetition": 1,
                "status": "invalid_output",
                "decision": None,
                "recovered": False,
            }
        )
    for index in range(1, n_clean, 2):
        records.append(
            {
                "representation": "numeric",
                "window_id_opaque": f"w{index}",
                "condition_id": condition,
                "repetition": 1,
                "status": "valid_response",
                "decision": "n2",
                "recovered": False,
            }
        )
    return records, base


def test_compare_with_base_separates_recovered_pairs():
    """Un desacuerdo que pasa por la recuperación no es un cambio de decisión.

    En `medgemma`/`C3` el 51,6 % de las respuestas son inválidas de formato: si
    todos los desacuerdos entre corporas caen en pares recuperados y los pares
    limpios coinciden, lo que no se reproduce es el recorte del JSON, no la
    decisión. El estrato estricto es lo que permite afirmarlo.
    """
    records, base = _strict_arm()

    comparison = reps.compare_with_base(records, base, repetition=0)

    assert comparison["n_decision_compared"] == 13
    assert comparison["n_discordant"] == 1
    assert comparison["n_discordant_with_recovery"] == 1
    assert comparison["n_decision_compared_strict"] == 12
    assert comparison["share_same_decision_strict"] == pytest.approx(1.0)
    assert comparison["share_same_decision"] == pytest.approx(12 / 13)
    assert comparison["verdict"]["code"] == "format_parsing"


def test_strict_stratum_does_not_excuse_a_clean_disagreement():
    """Si el desacuerdo es limpio, el estrato estricto lo delata: no se excusa."""
    records, base = _strict_arm()
    for row in records:
        if row["window_id_opaque"] == "w3" and row["repetition"] == 0:
            row["decision"] = "wake"

    comparison = reps.compare_with_base(records, base, repetition=0)

    assert comparison["n_discordant"] == 2
    assert comparison["n_discordant_with_recovery"] == 1
    assert comparison["n_discordant_clean"] == 1
    # Las dos respuestas del par invertido son `valid_response`: es un cambio de
    # etiqueta, no de la frontera decidir/abstenerse.
    assert comparison["n_discordant_label"] == 1
    assert comparison["share_same_decision_strict"] == pytest.approx(11 / 12)
    assert comparison["verdict"]["code"] != "format_parsing"


def test_strict_verdict_requires_enough_clean_pairs():
    """Con pocos pares limpios no se concluye reproducibilidad (guarda de n)."""
    records, base = _strict_arm(n_clean=4)

    comparison = reps.compare_with_base(records, base, repetition=0)

    assert comparison["n_decision_compared_strict"] == 4
    assert comparison["share_same_decision_strict"] == pytest.approx(1.0)
    assert comparison["verdict"]["code"] != "format_parsing"


def test_format_volatile_verdict_declares_clean_disagreement():
    """El formato volátil no puede sugerir que la decisión se reproduce.

    Regresión de B3 (job 16731): con el estrato estricto ya informativo, 21 de
    181 pares limpios deciden distinto entre jobs. El mensaje de
    ``format_volatile`` decía solo «la decisión es estable cuando hay respuesta
    usable», que es cierto **dentro** del corpus y falso entre jobs.
    """
    stable = {
        "available": True,
        "share_same_output": 0.669,
        "share_same_decision": 1.0,
    }
    comparison = {
        "share_same_prompt": 1.0,
        "share_same_output": 0.662,
        "share_same_decision": 0.870,
        "share_same_decision_strict": 0.884,
        "n_decision_compared_strict": 181,
        "n_discordant": 35,
        "n_discordant_with_recovery": 14,
        "n_discordant_clean": 21,
        "cross_repetition": stable,
    }

    verdict = reps.reproducibility_verdict(comparison)

    assert verdict["code"] == "format_volatile"
    assert "21/181" in verdict["message"]
    assert "pares limpios" in verdict["message"]
    # Sin cambios de etiqueta el mensaje no insinúa que la etiqueta cambie.
    assert "cambian la etiqueta" not in verdict["message"]

    # Con cambios de etiqueta entre los desacuerdos limpios, el mensaje los
    # separa de la oscilación decidir/abstenerse.
    comparison["n_discordant_label"] = 7
    assert "7 de ellos cambian la etiqueta" in reps.reproducibility_verdict(comparison)[
        "message"
    ]

    # Con pocos pares limpios la guarda de n impide concluir nada nuevo: el
    # mensaje se queda en la lectura de formato.
    comparison.update(
        {
            "share_same_decision_strict": 0.6,
            "n_decision_compared_strict": 5,
        }
    )
    assert "no es atribuible al parseo" not in reps.reproducibility_verdict(comparison)[
        "message"
    ]


def test_a_format_failure_is_not_decision_instability():
    """Regresión de B3: 53 ventanas sin respuesta no hunden el acuerdo.

    ``mean_modal_share`` se promedia solo sobre las ventanas que respondieron. Con
    la versión anterior (ventana vacía = acuerdo 0,0), un brazo determinista con
    11 % de ventanas nunca respondidas publicaba 0,890 y se habría leído como
    varianza de muestreo.
    """
    from sources.phase3.repetition_stats import summarize_stability, window_stability

    windows = {
        "w1": [_rep("valid_response", "n2")] * 3,
        "w2": [_rep("valid_response", "abstain"), _rep("valid_response", "abstain")],
        "w3": [_rep("invalid_output")] * 3,
    }
    stability = summarize_stability(
        [window_stability(records) for records in windows.values()]
    )

    assert stability["n_unanswered"] == 1
    assert stability["mean_modal_share"] == pytest.approx(1.0)
    assert stability["mean_modal_share_all_windows"] == pytest.approx(2 / 3)


def test_base_index_can_read_another_repetition_corpus(tmp_path):
    """``--base-rep R`` contrasta dos jobs: la base puede ser otro corpus.

    El corpus publicado de `medgemma`/`scale` perdió su procedencia (un job de
    otro modelo sobrescribió el `run_provenance.json` compartido), así que la
    única forma de saber si dos **jobs** con el mismo prompt y la misma semilla
    coinciden es usar como base el corpus de repeticiones de otra tanda.
    """
    slug = reps.model_slug("medgemma:4b") or ""
    for folder, decision in (("responses", "n2"), ("responses_rep3", "wake")):
        target = tmp_path / folder / slug
        target.mkdir(parents=True)
        rows = [
            {
                "representation": "numeric",
                "window_id_opaque": "w1",
                "condition_id": "C3_absent_hrv",
                "status": "valid_response",
                "decision": decision,
            }
        ]
        path = target / "S008.numeric.jsonl"
        path.write_text(
            "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
        )

    published = reps.dreamt_base_index(tmp_path, "medgemma:4b")
    other = reps.dreamt_base_index(tmp_path, "medgemma:4b", 3)

    assert published[("numeric", "w1", "C3_absent_hrv")]["decision"] == "n2"
    assert other[("numeric", "w1", "C3_absent_hrv")]["decision"] == "wake"
    # Sin el corpus pedido no se inventa una base: el informe dirá no disponible.
    assert reps.dreamt_base_index(tmp_path, "medgemma:4b", 7) is None


def test_base_index_from_a_repetition_corpus_keeps_repetition_0(tmp_path):
    """Regresión: la última fila leída no debe ganarle a la rep 0.

    Un corpus de ``R = 3`` tiene tres filas por ``(vista, ventana, condición)``.
    La primera versión de ``--base-rep`` no filtraba por repetición, así que el
    índice se quedaba con la última leída (rep 2, semilla 44) y el contraste de
    la rep 0 medía **jobs + semillas** a la vez: el número publicado (0,900 sobre
    10 pares) no separaba las dos causas que el control debía separar.
    """
    slug = reps.model_slug("medgemma:4b") or ""
    target = tmp_path / "responses_rep3" / slug
    target.mkdir(parents=True)
    rows = []
    for repetition, decision in enumerate(("wake", "n1", "n2")):
        rows.append(
            {
                "representation": "numeric",
                "window_id_opaque": "w1",
                "condition_id": "C3_absent_hrv",
                "status": "valid_response",
                "decision": decision,
                "repetition": repetition,
            }
        )
    (target / "S008.numeric.jsonl").write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
    )

    base = reps.dreamt_base_index(tmp_path, "medgemma:4b", 3)

    # La rep 0 comparte semilla con el corpus publicado: es la única que puede
    # reproducirlo y, por tanto, la que sirve de base.
    assert base[("numeric", "w1", "C3_absent_hrv")]["decision"] == "wake"
    assert reps.dreamt_base_index(tmp_path, "medgemma:4b", 3, 2)[
        ("numeric", "w1", "C3_absent_hrv")
    ]["decision"] == "n2"


def test_report_declares_which_base_repetition_was_contrasted():
    """``base_rep`` dice qué corpus; ``base_repetition``, qué repetición.

    Sin esta clave el informe de un ``--base-rep 3`` no permite saber si la base
    fue la rep 0 (misma semilla que el corpus publicado) o la última escrita.
    """
    report = reps._report(
        experiment="dreamt",
        output_dir="x",
        records=[],
        labels={},
        label_order=("wake",),
        repetitions=2,
        draws=10,
        seed=1,
        provenance=None,
        base_rep=3,
    )

    assert report["base_rep"] == 3
    assert report["base_repetition"] == reps.BASE_REPETITION == 0


def test_base_rep_cannot_equal_repetitions(tmp_path):
    """Contrastar un corpus consigo mismo no mide nada: se rechaza explícito."""
    with pytest.raises(SystemExit) as excinfo:
        reps.main(
            [
                "--experiment",
                "dreamt",
                "--dir",
                str(tmp_path),
                "--model",
                "medgemma:4b",
                "--repetitions",
                "3",
                "--base-rep",
                "3",
            ]
        )
    assert "no puede ser igual a --repetitions" in str(excinfo.value)
