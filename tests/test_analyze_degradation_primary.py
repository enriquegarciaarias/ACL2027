"""Tests del análisis de degradación en el diseño primario (variante y temperatura).

El corpus primario es binario ``schmidt`` **sin** temperatura: 424 ventanas por
condición. Evaluarlo con la variante ``all`` (que incluye ``meditation``) o con
la referencia features-only que sí ve temperatura mezclaría dos diseños.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import analyze_degradation as ad  # noqa: E402


def _record(window_id: str, decision: str, confidence: int = 80, **extra):
    return {
        "window_id": window_id,
        "window_id_opaque": f"win_{window_id}",
        "condition_id": "C0_clean",
        "subject": "S5",
        "decision": decision,
        "confidence": confidence,
        "status": "valid_response",
        "claims": [],
        "reasoning": "",
        "prompt": "",
        **extra,
    }


def test_infer_variant_defaults_to_all_for_legacy_corpus():
    """Los corpus sin procedencia de variante eran ``all`` (4 clases mapeadas)."""
    assert ad.infer_variant([{"window_id": "w1"}]) == "all"
    assert ad.infer_variant([]) == "all"


def test_infer_variant_reads_provenance():
    records = [{"nonstress_variant": "schmidt"}, {"nonstress_variant": "baseline"}]
    assert ad.infer_variant(records) == "schmidt"


def test_infer_variant_ignores_unknown_values():
    assert ad.infer_variant([{"nonstress_variant": "inventada"}]) == "all"


def test_infer_include_temperature():
    assert ad.infer_include_temperature([{}]) is True
    assert ad.infer_include_temperature([{"include_temperature": False}]) is False
    assert ad.infer_include_temperature([{"include_temperature": True}]) is True


def test_filter_primary_variant_drops_meditation():
    records = [{"window_id": "w1"}, {"window_id": "w2"}, {"window_id": "w3"}]
    labels = {"w1": "stress", "w2": "baseline", "w3": "meditation"}

    kept = ad.filter_primary_variant(records, labels, "schmidt")

    assert [r["window_id"] for r in kept] == ["w1", "w2"]


def test_filter_primary_variant_all_keeps_every_class():
    records = [{"window_id": "w1"}, {"window_id": "w2"}, {"window_id": "w3"}]
    labels = {"w1": "stress", "w2": "baseline", "w3": "meditation"}

    kept = ad.filter_primary_variant(records, labels, "all")

    assert len(kept) == 3


def test_filter_primary_variant_baseline_only_keeps_baseline_and_stress():
    records = [{"window_id": "w1"}, {"window_id": "w2"}, {"window_id": "w3"}]
    labels = {"w1": "stress", "w2": "baseline", "w3": "amusement"}

    kept = ad.filter_primary_variant(records, labels, "baseline")

    assert [r["window_id"] for r in kept] == ["w1", "w2"]


def test_analyze_group_binary_reports_accuracy_including_abstention():
    """Con 2 abstenciones de 6 ventanas: acc 1.000 sobre decididas, 0.667 con acc*."""
    records = [
        _record("w1", "stress"),
        _record("w2", "stress"),
        _record("w3", "non-stress"),
        _record("w4", "non-stress"),
        _record("w5", "abstain"),
        _record("w6", "abstain"),
    ]
    labels = {
        "w1": "stress",
        "w2": "stress",
        "w3": "baseline",
        "w4": "amusement",
        "w5": "stress",
        "w6": "baseline",
    }

    block = ad.analyze_group_binary(records, labels)

    assert block["n"] == 6
    assert block["n_abstain"] == 2
    assert block["accuracy"] == pytest.approx(1.0)
    assert block["accuracy_incl_abstain"] == pytest.approx(4 / 6)
    assert block["coverage"] == pytest.approx(4 / 6)
    assert block["balanced_accuracy"] == pytest.approx(1.0)
    # Con la abstención como error: 2/3 en el recall de estrés y 2/3 en el de
    # no-estrés; su media es el recall macro (``bal*``).
    assert block["recall_stress_star"] == pytest.approx(2 / 3)
    assert block["recall_nonstress_star"] == pytest.approx(2 / 3)
    assert block["balanced_accuracy_star"] == pytest.approx(2 / 3)


def test_class_excess_by_subject_decomposes_balanced_accuracy():
    """El exceso de ``bal*`` es la media de los excesos de los dos recalls."""
    by_condition = {"C0_clean": [], "C4_total_eda": []}
    labels = {}
    for subject in ("S1", "S2"):
        for index, truth in enumerate(("stress", "stress", "baseline", "baseline")):
            window_id = f"{subject}_w{index}"
            labels[window_id] = truth
            for condition, decision in (
                ("C0_clean", "stress" if truth == "stress" else "non-stress"),
                # S1 responde siempre estrés (pierde especificidad); S2
                # responde siempre no-estrés (pierde sensibilidad).
                ("C4_total_eda", "stress" if subject == "S1" else "non-stress"),
            ):
                by_condition[condition].append(
                    _record(
                        window_id,
                        decision,
                        subject=subject,
                        condition_id=condition,
                    )
                )
    reference = {
        condition: {
            "per_subject_binary": {
                subject: {"recall_stress": 1.0, "recall_nonstress": 1.0}
                for subject in ("S1", "S2")
            }
        }
        for condition in ("C0_clean", "C4_total_eda")
    }

    block = ad.class_excess_by_subject(
        by_condition,
        labels,
        ["S1", "S2"],
        reference,
        ["C0_clean", "C4_total_eda"],
    )

    condition = block["conditions"]["C4_total_eda"]
    assert condition["n_subjects"] == 2
    assert condition["recall_stress"]["excess"] == pytest.approx(0.5)
    assert condition["recall_nonstress"]["excess"] == pytest.approx(0.5)
    assert condition["balanced"]["excess"] == pytest.approx(0.5)
    assert condition["balanced"]["lo"] <= condition["balanced"]["excess"]
    assert condition["balanced"]["excess"] <= condition["balanced"]["hi"]
    assert condition["per_subject"]["S1"]["balanced"] == pytest.approx(0.5)
    assert condition["per_subject"]["S2"]["balanced"] == pytest.approx(0.5)
    assert set(condition["per_subject"]["S1"]) == {
        "recall_stress",
        "recall_nonstress",
        "balanced",
    }


def test_overconfidence_uses_the_decided_denominator():
    """La sobreconfianza de H2a compara confianza y acierto sobre las **mismas** ventanas.

    Con 4 decididas correctas a confianza 90 y 2 abstenciones a confianza 20, la
    confianza media global sería 66,7, pero la de las decididas es 90. La
    sobreconfianza debe ser ``0,90 − 1,00 = −0,10``, no ``0,667 − 1,00 = −0,333``:
    mezclar abstenciones —que declaran confianza baja— haría parecer menos
    sobreconfiado al modelo justo donde se retira.
    """
    records = [
        _record("w1", "stress", confidence=90),
        _record("w2", "stress", confidence=90),
        _record("w3", "non-stress", confidence=90),
        _record("w4", "non-stress", confidence=90),
        _record("w5", "abstain", confidence=20, status="valid_abstention"),
        _record("w6", "abstain", confidence=20, status="valid_abstention"),
    ]
    labels = {
        "w1": "stress",
        "w2": "stress",
        "w3": "baseline",
        "w4": "amusement",
        "w5": "stress",
        "w6": "baseline",
    }

    block = ad.analyze_group_binary(records, labels)

    assert block["accuracy"] == pytest.approx(1.0)
    assert block["confidence_mean"] == pytest.approx((90 * 4 + 20 * 2) / 6)
    assert block["confidence_mean_decided"] == pytest.approx(90.0)
    assert block["n_confidence_decided"] == 4
    assert block["overconfidence"] == pytest.approx(-0.10)
    # La lectura mezclada (que sí incluye abstenciones) habría dado −0,333.
    assert block["overconfidence"] != pytest.approx(66.6667 / 100 - 1.0)


def test_incremental_quality_auroc_understands_binary_decisions():
    """H6 debe evaluar ``stress`` y ``non-stress``, no solo ``stress``."""
    records = []
    labels = {}
    for index in range(40):
        correct = index % 2 == 0
        truth = "stress" if index % 4 == 0 else "baseline"
        predicted_stress = (truth == "stress") == correct
        decision = "stress" if predicted_stress else "non-stress"
        window_id = f"w{index}"
        records.append(
            _record(
                window_id,
                decision,
                confidence=90 if correct else 55,
                subject=f"S{5 + index % 6}",
            )
        )
        labels[window_id] = truth
    quality = {record["window_id"]: 0.9 for record in records}

    block = ad.incremental_quality_auroc(
        records, labels, quality, decision_mode="binary"
    )

    assert block, "el bloque no puede quedar vacío en modo binario"
    assert 0.0 <= block["auroc_confidence"] <= 1.0


def test_h3_comparison_reports_coverage_and_invalid():
    """El contraste H3 debe mostrar cobertura e inválidas de ambos brazos.

    Sin ellas, una diferencia de accuracy entre representaciones puede ser solo
    un subconjunto distinto de ventanas: el brazo textual produce inválidas al
    copiar "not available" en los claims (155 en el 7b, concentradas en C4).

    Con `--recovery` el brazo de comparación no conserva ninguna inválida
    (`n_invalid` = 0), así que la columna informativa es **recuperadas**; el
    contador de inválidas se mantiene en el JSON.
    """
    from pathlib import Path

    source = Path("scripts/analyze_degradation.py").read_text(encoding="utf-8")
    assert '"coverage": base.get("coverage")' in source
    assert '"coverage": other.get("coverage")' in source
    assert '"n_invalid": other.get("n_invalid")' in source
    assert '"n_recovered": int(recovered_by_condition.get(condition, 0))' in source
    assert "'cob_num':>8s" in source and "'rec_txt':>8s" in source


# ---------------------------------------------------------------------------
# Duplicados y filtro del brazo de comparación (incidente del 2026-11-29)
# ---------------------------------------------------------------------------
def test_load_records_descuenta_duplicados(tmp_path, capsys):
    """La misma pregunta dos veces no puede pesar el doble en la métrica."""
    import json

    record = _record("WESAD:S5:w00001", "stress")
    path = tmp_path / "S5.responses.jsonl"
    path.write_text(
        json.dumps(record) + "\n" + json.dumps(record) + "\n", encoding="utf-8"
    )

    records = ad.load_records(tmp_path, {"C0_clean"}, split="")

    assert len(records) == 1
    assert "Registros duplicados descartados: 1" in capsys.readouterr().out


def test_deduplicate_records_keeps_the_first_and_counts_conflicts(capsys):
    first = _record("WESAD:S5:w00001", "stress")
    second = _record("WESAD:S5:w00001", "non-stress")

    kept = ad.deduplicate_records([first, second])

    assert kept == [first]
    assert "decisión distinta: 1" in capsys.readouterr().out


def test_deduplicate_records_respeta_las_repeticiones():
    """Con R>1, la misma ventana con otra repetición es otro dato, no un duplicado."""
    rows = [
        _record("WESAD:S5:w00001", "stress", repetition=0),
        _record("WESAD:S5:w00001", "non-stress", repetition=1),
    ]

    assert len(ad.deduplicate_records(rows)) == 2


def test_prepare_comparison_records_filters_the_variant(tmp_path):
    """El brazo de comparación debe usar las mismas ventanas que el base.

    Sin este filtro la tabla de H3 comparaba 424 ventanas numéricas con 567
    textuales (``meditation`` incluida) y el textual caía de 0,326 a 0,252.
    """
    import json

    labels = {
        "WESAD:S5:w00001": "stress",
        "WESAD:S5:w00002": "baseline",
        "WESAD:S5:w00003": "meditation",
    }
    path = tmp_path / "S5.responses.jsonl"
    with path.open("w", encoding="utf-8") as fh:
        for window, decision in (
            ("WESAD:S5:w00001", "stress"),
            ("WESAD:S5:w00002", "non-stress"),
            ("WESAD:S5:w00003", "stress"),
        ):
            fh.write(json.dumps(_record(window, decision)) + "\n")

    binary = ad.prepare_comparison_records(
        tmp_path,
        {"C0_clean"},
        "",
        binary=True,
        labels=labels,
        variant="schmidt",
        recovery=False,
    )
    affective = ad.prepare_comparison_records(
        tmp_path,
        {"C0_clean"},
        "",
        binary=False,
        labels=labels,
        variant="schmidt",
        recovery=False,
    )

    assert [r["window_id"] for r in binary] == ["WESAD:S5:w00001", "WESAD:S5:w00002"]
    assert len(affective) == 3


def test_report_is_written_after_the_h3_comparison():
    """El JSON debe incluir el contraste H3.

    El volcado estaba antes del bloque de comparación, así que el informe
    publicado salía sin `comparison`: las cifras de H3 solo existían en la
    consola y no se podían auditar (corregido el 2026-11-29).
    """
    from pathlib import Path

    source = Path("scripts/analyze_degradation.py").read_text(encoding="utf-8")
    comparison_block = source.index('report["comparison"] = {')
    dump = source.index("json.dump(report, fh")
    assert comparison_block < dump


def test_reference_uses_leave_one_subject_out(monkeypatch):
    """La referencia de H1 debe usar LOSO, no cinco pliegues.

    El 2026-12-02 se cambió ``GroupKFold(5)`` por ``LeaveOneGroupOut``: con 12
    sujetos, el pliegue por sujeto es la estimación conservadora y la unidad de
    generalización. El test espía el splitter para que la regresión no vuelva a
    pasar desapercibida.
    """
    import numpy as np
    import sklearn.model_selection as skms

    import sources.phase3.degradation as degradation

    real_loso = skms.LeaveOneGroupOut

    class SpyLOSO:
        instantiations = 0

        def __init__(self):
            SpyLOSO.instantiations += 1
            self._inner = real_loso()

        def split(self, X, y, groups):
            return self._inner.split(X, y, groups)

    matrix = np.array(
        [
            [0.0, 0.0],
            [1.0, 1.0],
            [0.1, 0.1],
            [0.9, 0.9],
            [0.2, 0.2],
            [0.8, 0.8],
        ]
    )
    groups = ["S1", "S1", "S2", "S2", "S3", "S3"]
    window_ids = ["w1", "w2", "w3", "w4", "w5", "w6"]
    labels = {
        "w1": "stress",
        "w2": "baseline",
        "w3": "stress",
        "w4": "baseline",
        "w5": "stress",
        "w6": "baseline",
    }

    monkeypatch.setattr(skms, "LeaveOneGroupOut", SpyLOSO)
    monkeypatch.setattr(
        degradation,
        "load_features",
        lambda *args, **kwargs: {"w1": {"f1": 0.0, "f2": 0.0}},
    )
    monkeypatch.setattr(
        degradation,
        "condition_matrix",
        lambda *args, **kwargs: (matrix, groups, window_ids),
    )

    result = ad.reference_by_condition(
        ["C0_clean"],
        ["S1", "S2", "S3"],
        labels,
        include_temperature=False,
        variant="schmidt",
    )

    assert SpyLOSO.instantiations == 1
    assert result["C0_clean"]["n"] == 6
    assert np.isfinite(result["C0_clean"]["balanced_accuracy_binary"])
    per_subject = result["C0_clean"]["per_subject_binary"]
    assert set(per_subject) == {"S1", "S2", "S3"}
    for metrics in per_subject.values():
        assert 0.0 <= metrics["recall_stress"] <= 1.0
        assert 0.0 <= metrics["recall_nonstress"] <= 1.0
