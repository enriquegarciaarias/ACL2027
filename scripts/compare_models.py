#!/usr/bin/env python
"""Comparación de modelos LLM sobre los mismos artefactos experimentales.

Lee las respuestas de cada modelo (aisladas en su subdirectorio) y produce una
tabla comparable por condición, con **IC bootstrap agrupado por sujeto** para la
diferencia de accuracy respecto al primer modelo.

Modos:

- ``degradation`` (por defecto): barrido C0–C5, directorios
  ``degradation/{modelo}/`` y ``degradation_text/{modelo}/``.
- ``phase2``: respuestas de ``PHASE2`` (``llm_responses/{modelo}/``), incluidas
  las condiciones negativas ``NC_*``.

Las ejecuciones anteriores al aislamiento por modelo (sin subdirectorio) se
leen de la carpeta histórica con un aviso.

Uso:
    python scripts/compare_models.py --models qwen2.5:7b,qwen3:14b
    python scripts/compare_models.py --models qwen2.5:7b,qwen3:14b \\
        --representation text --conditions C0_clean,C4_total_eda
    python scripts/compare_models.py --models qwen2.5:7b,qwen3:14b --mode phase2
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from sources.common.provenance import utc_now  # noqa: E402
from sources.phase2.llm_config import model_slug  # noqa: E402

DEFAULT_CONDITIONS = ("C0_clean", "C1_partial_resp", "C2_partial_eda",
                      "C4_total_eda", "C5_total_both")
DEFAULT_OUTPUT = REPO_ROOT / "results" / "output" / "WESAD" / "PHASE2" / (
    "model_comparison.json"
)


def _model_dir(base: Path, model: str, quiet: bool = False) -> Path:
    """Subdirectorio del modelo, con caída a la carpeta histórica."""
    candidate = base / model_slug(model)
    if candidate.is_dir():
        return candidate
    if base.is_dir() and any(base.glob("*.responses.jsonl")):
        if not quiet:
            print(
                f"[AVISO] No existe {candidate}; se usa la carpeta histórica {base}."
            )
        return base
    raise SystemExit(
        f"No hay respuestas para {model} en {candidate}. "
        f"Ejecuta primero el experimento con --model {model}."
    )


def _base_dir(
    mode: str, representation: str, decision_mode: str = "affective"
) -> Path:
    """Directorio raíz de los datos del modo pedido."""
    if mode == "degradation":
        name = "degradation" if representation == "numeric" else "degradation_text"
        if decision_mode == "binary":
            name += "_binary"
    else:
        name = "llm_responses"
    return REPO_ROOT / "results" / "output" / "WESAD" / "PHASE2" / name


def _degradation_dir(
    model: str,
    representation: str,
    decision_mode: str,
    nonstress_variant: str | None = None,
    temperature_mode: str | None = None,
) -> Path:
    """Directorio de un barrido, resuelto con la misma regla que el análisis.

    Acepta ``degradation_binary_schmidt_notemp`` (primario) y cae al histórico
    ``degradation_binary`` (``all`` con temperatura) si no existe, igual que
    ``analyze_degradation.py``.
    """
    from sources.phase3.degradation import resolve_degradation_dir

    try:
        return resolve_degradation_dir(
            REPO_ROOT / "results" / "output" / "WESAD" / "PHASE2",
            model=model,
            representation=representation,
            decision_mode=decision_mode,
            nonstress_variant=nonstress_variant,
            temperature_mode=temperature_mode,
        )
    except FileNotFoundError as exc:
        raise SystemExit(str(exc)) from None


def check_distinct_models(
    models: Sequence[str],
    mode: str,
    representation: str,
    decision_mode: str = "affective",
    nonstress_variant: str | None = None,
    temperature_mode: str | None = None,
) -> None:
    """Falla si dos modelos apuntan al mismo directorio de datos.

    Es la red de seguridad para el caso del job 2703 (2026-11-13): el nombre
    ``qwen3:14b`` llegó truncado como ``qwen3`` y ambos modelos cayeron en la
    carpeta histórica, así que se comparaba un corpus consigo mismo.
    """
    seen: dict[Path, str] = {}
    for model in models:
        if mode == "degradation":
            directory = _degradation_dir(
                model, representation, decision_mode, nonstress_variant, temperature_mode
            )
        else:
            directory = _model_dir(_base_dir(mode, representation, decision_mode), model, quiet=True)
        if directory in seen:
            raise SystemExit(
                f"Los modelos '{seen[directory]}' y '{model}' apuntan al mismo "
                f"directorio ({directory}). Suele ser un nombre truncado o mal "
                "copiado en --models: revisa la lista."
            )
        seen[directory] = model


def _models_found(records: Iterable[Mapping[str, Any]]) -> set[str]:
    found = {
        record.get("model") or (record.get("ollama_meta") or {}).get("model")
        for record in records
    }
    found.discard(None)
    return {str(m) for m in found}


# ---------------------------------------------------------------------------
# Carga por modo
# ---------------------------------------------------------------------------
def load_degradation(
    model: str,
    representation: str,
    conditions: set[str],
    decision_mode: str = "affective",
    nonstress_variant: str | None = None,
    temperature_mode: str | None = None,
) -> tuple[list[dict[str, Any]], Any, dict[str, Any]]:
    """Registros del barrido de degradación y la función de métricas.

    En modo binario se filtra a las clases de la variante declarada (``schmidt``
    descarta ``meditation``) para comparar sobre el mismo conjunto que el resto
    del diseño primario.
    """
    from analyze_degradation import (
        analyze_group,
        analyze_group_binary,
        filter_primary_variant,
        infer_include_temperature,
        infer_variant,
        load_labels,
        load_records,
    )

    directory = _degradation_dir(
        model, representation, decision_mode, nonstress_variant, temperature_mode
    )
    labels = load_labels()
    records = load_records(directory, conditions, split="evaluation")
    from sources.phase3.recovery import apply_recovery

    # La tarea se deduce del corpus si no se indicó (evita analizar respuestas
    # binarias con el evaluador de 4 clases y viceversa).
    if decision_mode:
        binary = decision_mode == "binary"
    else:
        from sources.phase3.binary_hierarchy import provenance as _provenance

        binary = _provenance(records).get("decision_mode") == "stress_binary"
    records, _ = apply_recovery(
        records, decision_mode="stress_binary" if binary else "affective"
    )
    evaluator = analyze_group_binary if binary else analyze_group
    info: dict[str, Any] = {
        "directory": str(directory),
        "decision_mode": "binary" if binary else "affective",
        "nonstress_variant": None,
        "include_temperature": None,
        "n_dropped_variant": 0,
    }
    if binary:
        variant = nonstress_variant or infer_variant(records)
        include_temperature = (
            temperature_mode == "include"
            if temperature_mode
            else infer_include_temperature(records)
        )
        kept = filter_primary_variant(records, labels, variant)
        info.update(
            {
                "nonstress_variant": variant,
                "include_temperature": include_temperature,
                "n_dropped_variant": len(records) - len(kept),
            }
        )
        records = kept
    return records, (lambda rows: evaluator(rows, labels)), info


def load_phase2(
    model: str,
    conditions: set[str],
) -> tuple[list[dict[str, Any]], Any]:
    """Registros de PHASE2 (IDs opacos resueltos) y la función de métricas."""
    from analyze_degradation import analyze_group, load_labels
    from sources.phase3.evaluator import _opaque_window_id, load_responses

    base = REPO_ROOT / "results" / "output" / "WESAD" / "PHASE2" / "llm_responses"
    directory = _model_dir(base, model)
    labels = load_labels()
    opaque_to_window = {_opaque_window_id(w): w for w in labels}

    records: list[dict[str, Any]] = []
    for path in sorted(directory.glob("*.responses.jsonl")):
        for response in load_responses(path):
            if response.get("condition_id") not in conditions:
                continue
            if response.get("split") not in (None, "evaluation"):
                continue
            window_id = opaque_to_window.get(response.get("window_id_opaque", ""))
            if window_id is None:
                continue
            records.append({**response, "window_id": window_id})
    return records, (lambda rows: analyze_group(rows, labels))


# ---------------------------------------------------------------------------
# Métricas y bootstrap
# ---------------------------------------------------------------------------
#: Estados que no representan una respuesta usable del modelo. Una respuesta
#: inválida o un timeout cuenta como error en ``acc*`` (denominador ``total``),
#: pero **no** es una decisión y no debe inflar la accuracy sobre decididas.
_UNUSABLE_STATUSES: frozenset[str] = frozenset({"invalid_output", "timeout"})

#: Decisiones canónicas del endpoint binario.
_BINARY_DECISIONS: frozenset[str] = frozenset({"stress", "non-stress"})


def _truth_pred(
    record: Mapping[str, Any], binary: bool = False
) -> tuple[str, str, bool] | None:
    """(verdad, predicción, decidida) del registro ya normalizado.

    ``decidida`` es ``False`` si no hay respuesta usable (estado
    ``invalid_output`` o ``timeout``) o si la decisión no pertenece al
    vocabulario de la tarea. Es la misma regla que aplica la tabla de
    ``analyze_degradation`` (``n_decided``), para que los deltas pareados no
    mezclen convenciones.
    """
    truth = record.get("_truth")
    if truth is None:
        return None
    status = str(record.get("status") or "")
    decision = record.get("decision")
    usable = status not in _UNUSABLE_STATUSES and decision is not None
    predicted = "" if decision is None else str(decision)
    decided = (
        usable
        and predicted != "abstain"
        and (not binary or predicted in _BINARY_DECISIONS)
    )
    return str(truth), predicted, decided


def per_subject_counts(
    records: Sequence[Mapping[str, Any]],
    binary: bool = False,
) -> dict[str, dict[str, int]]:
    """Recuentos por sujeto para el bootstrap agrupado.

    Por sujeto: ``hits``/``decided`` (accuracy sobre decididas), ``total`` (todas
    las ventanas con verdad, incluidas abstenciones, inválidas y timeouts, para
    ``acc*``), y ``pos``/``pos_tp`` y ``neg``/``neg_tn`` (clases reales ``stress``
    y ``non-stress``, para balanced accuracy). En tareas de 4 clases ``_truth``
    es la etiqueta real y ``pos``/``neg`` quedan a 0: solo se usa accuracy.

    Convención (única, compartida con la tabla): una respuesta inválida o un
    timeout **no** cuenta como decidida. Antes, una ``invalid_output`` con
    decisión se contaba como decidida y su denominador encogía, lo que hacía
    coincidir la accuracy sobre decididas con ``acc*`` (defecto observado en
    ``qwen2.5:14b`` del factorial familia × tamaño).
    """
    counts: dict[str, dict[str, int]] = {}

    def entry_for(subject: str) -> dict[str, int]:
        return counts.setdefault(
            subject,
            {
                "hits": 0,
                "decided": 0,
                "total": 0,
                "pos": 0,
                "pos_dec": 0,
                "pos_tp": 0,
                "neg": 0,
                "neg_dec": 0,
                "neg_tn": 0,
            },
        )

    for record in records:
        pair = _truth_pred(record, binary)
        if pair is None:
            continue
        truth, predicted, decided = pair
        entry = entry_for(str(record.get("subject")))
        entry["total"] += 1
        if truth == "stress":
            entry["pos"] += 1
        elif truth == "non-stress":
            entry["neg"] += 1
        if not decided:
            continue
        entry["decided"] += 1
        correct = int(predicted == truth)
        entry["hits"] += correct
        if truth == "stress":
            entry["pos_dec"] += 1
            entry["pos_tp"] += correct
        elif truth == "non-stress":
            entry["neg_dec"] += 1
            entry["neg_tn"] += correct
    return counts


#: Métricas con delta pareada que reporta el comparador.
PAIRED_METRICS: tuple[str, ...] = (
    "accuracy",
    "accuracy_incl_abstain",
    "balanced_accuracy",
    "balanced_accuracy_incl_abstain",
    "f1_macro_star",
)


def metric_value(
    counts: Mapping[str, Mapping[str, Any]], sample: Sequence[str], metric: str
) -> float:
    """Valor pooled de una métrica sobre una muestra de sujetos.

    ``accuracy`` divide por decididas; ``accuracy_incl_abstain`` por todas las
    ventanas con verdad; ``balanced_accuracy`` es la media de recall y
    especificidad **sobre las decididas** (coincide con la columna ``bal`` de la
    tabla) y ``balanced_accuracy_incl_abstain`` cuenta la abstención como fallo
    (la versión comparable entre modelos con coberturas distintas).
    ``f1_macro_star`` es el F1 macro binario con la abstención como error.
    Las métricas binarias devuelven ``nan`` en tareas de 4 clases.
    """
    if metric in ("balanced_accuracy", "balanced_accuracy_incl_abstain"):
        decided = metric == "balanced_accuracy"
        pos = sum(counts[s]["pos_dec" if decided else "pos"] for s in sample)
        pos_hits = sum(counts[s]["pos_tp"] for s in sample)
        neg = sum(counts[s]["neg_dec" if decided else "neg"] for s in sample)
        neg_hits = sum(counts[s]["neg_tn"] for s in sample)
        if not pos or not neg:
            return float("nan")
        return 0.5 * (pos_hits / pos + neg_hits / neg)
    if metric == "f1_macro_star":
        from sources.phase3.records import _f1_from_counts

        pos = sum(counts[s]["pos"] for s in sample)
        pos_dec = sum(counts[s]["pos_dec"] for s in sample)
        pos_tp = sum(counts[s]["pos_tp"] for s in sample)
        neg = sum(counts[s]["neg"] for s in sample)
        neg_dec = sum(counts[s]["neg_dec"] for s in sample)
        neg_tn = sum(counts[s]["neg_tn"] for s in sample)
        if not pos or not neg:
            return float("nan")
        f1_positive = _f1_from_counts(
            tp=pos_tp,
            fp=neg_dec - neg_tn,
            fn=pos - pos_tp,
        )
        f1_negative = _f1_from_counts(
            tp=neg_tn,
            fp=pos_dec - pos_tp,
            fn=neg - neg_tn,
        )
        return 0.5 * (f1_positive + f1_negative)
    hits = sum(counts[s]["hits"] for s in sample)
    if metric == "accuracy":
        total = sum(counts[s]["decided"] for s in sample)
    elif metric == "accuracy_incl_abstain":
        total = sum(counts[s]["total"] for s in sample)
    else:
        raise ValueError(f"métrica desconocida: {metric!r}")
    return hits / total if total else float("nan")


def paired_bootstrap_metric(
    counts_a: Mapping[str, Mapping[str, Any]],
    counts_b: Mapping[str, Mapping[str, Any]],
    metric: str = "accuracy",
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Diferencia (B − A) de una métrica con bootstrap agrupado por sujeto.

    Se remuestrean **sujetos** con reemplazo y se recalcula la métrica pooled de
    cada modelo sobre la misma muestra (diseño pareado).
    """
    subjects = sorted(set(counts_a) & set(counts_b))
    if not subjects:
        return {
            "delta": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "n_subjects": 0,
        }
    delta = metric_value(counts_b, subjects, metric) - metric_value(
        counts_a, subjects, metric
    )
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(n_boot):
        sample = [subjects[i] for i in rng.integers(0, len(subjects), len(subjects))]
        value = metric_value(counts_b, sample, metric) - metric_value(
            counts_a, sample, metric
        )
        if not np.isnan(value):
            samples.append(value)
    if not samples:
        return {
            "delta": delta,
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "n_subjects": len(subjects),
        }
    low, high = np.percentile(samples, [2.5, 97.5])
    return {
        "delta": float(delta),
        "ci_low": float(low),
        "ci_high": float(high),
        "n_subjects": len(subjects),
    }


def paired_bootstrap_delta(
    counts_a: Mapping[str, Mapping[str, Any]],
    counts_b: Mapping[str, Mapping[str, Any]],
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Diferencia de accuracy sobre decididas (B − A), bootstrap por sujeto."""
    return paired_bootstrap_metric(counts_a, counts_b, "accuracy", n_boot, seed)


def paired_bootstrap_all_metrics(
    counts_a: Mapping[str, Mapping[str, Any]],
    counts_b: Mapping[str, Mapping[str, Any]],
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Deltas pareadas de las tres métricas de ``PAIRED_METRICS``.

    Se omiten las que no se pueden calcular (balanced en tareas de 4 clases).
    """
    out: dict[str, dict[str, float]] = {}
    for metric in PAIRED_METRICS:
        stats = paired_bootstrap_metric(counts_a, counts_b, metric, n_boot, seed)
        if not np.isnan(stats["delta"]):
            out[metric] = stats
    return out


def summarize(metrics: Mapping[str, Any]) -> dict[str, Any]:
    """Extrae las métricas comparables de un bloque de métricas."""
    claims = metrics.get("claims") or {}
    certainty = metrics.get("certainty") or {}
    n_claims = claims.get("n_claims", claims.get("n_claims_total", 0)) or 0

    def _rate(key: str) -> float:
        value = claims.get(key)
        if value is None or (isinstance(value, float) and np.isnan(value)):
            return 0.0
        return float(value)

    evaluable = round(n_claims * (1.0 - _rate("unsupported_rate")))
    return {
        "n": metrics.get("n", 0),
        "n_valid": metrics.get("n_valid", metrics.get("n_decided", 0)),
        "n_invalid": metrics.get("n_invalid", 0),
        "n_decided": metrics.get("n_decided", 0),
        "abstention_rate": metrics.get("abstention_rate", float("nan")),
        "coverage": metrics.get("coverage", float("nan")),
        "accuracy": metrics.get("accuracy", float("nan")),
        # Abstención como error: la única cifra que no premia retirarse.
        "accuracy_incl_abstain": metrics.get(
            "accuracy_incl_abstain", metrics.get("accuracy", float("nan"))
        ),
        "balanced_accuracy": metrics.get("balanced_accuracy", float("nan")),
        "f1_macro_star": metrics.get("f1_macro_star", float("nan")),
        "ece": metrics.get("ece", float("nan")),
        "claims_n": n_claims,
        "claims_evaluable": evaluable,
        "claims_supported": claims.get("supported_rate", float("nan")),
        "claims_contradicted": claims.get("contradicted_rate", float("nan")),
        "claims_unsupported_rate": _rate("unsupported_rate"),
        "certainty_index": certainty.get("certainty_index_mean", float("nan")),
        "confidence_mean": metrics.get("confidence_mean", float("nan")),
    }


def binary_truth(label: str | None) -> str | None:
    """Etiqueta real en el espacio binario (``stress`` / ``non-stress``).

    Sin esta conversión, el bloque de riesgo–cobertura comparaba decisiones
    binarias con etiquetas de 4 clases y solo podía acertar los ``stress``.
    """
    if not label:
        return None
    return "stress" if label == "stress" else "non-stress"


def _decided_pairs(
    rows: Iterable[Mapping[str, Any]], binary: bool = False
) -> tuple[list[tuple[float, float]], int]:
    """Pares (confianza, acierto) de las ventanas decididas, y total de ventanas.

    Las abstenciones, las respuestas inválidas y los timeouts se excluyen del
    par pero **sí** cuentan en ``n_total``: la cobertura se mide sobre todas las
    ventanas con verdad. En binario solo cuentan como decisión ``stress`` y
    ``non-stress`` (misma regla que la tabla).
    """
    pairs: list[tuple[float, float]] = []
    n_total = 0
    for row in rows:
        truth = row.get("_truth")
        if truth is None:
            continue
        n_total += 1
        status = str(row.get("status") or "")
        if status in _UNUSABLE_STATUSES:
            continue
        decision = row.get("decision")
        if not decision or decision == "abstain":
            continue
        if binary and str(decision) not in _BINARY_DECISIONS:
            continue
        pairs.append(
            (
                float(row.get("confidence") or 0.0),
                1.0 if str(decision) == str(truth) else 0.0,
            )
        )
    return pairs, n_total


def accuracy_at_coverage(
    pairs: Sequence[tuple[float, float]], coverage: float, n_total: int
) -> tuple[float, int]:
    """Accuracy de las ``k`` decididas más confiadas (``k = cobertura × N``).

    Responde a "¿quién acierta más **con la misma cobertura**?" sin que la
    abstención premie o castigue artificialmente a un modelo.

    Returns:
        ``(accuracy, n_evaluadas)``; ``(nan, 0)`` si no hay nada que evaluar.
    """
    k = int(round(max(0.0, min(1.0, coverage)) * n_total))
    if k <= 0 or not pairs:
        return float("nan"), 0
    ordered = sorted(pairs, key=lambda item: -item[0])[:k]
    return sum(hit for _, hit in ordered) / len(ordered), len(ordered)


def risk_coverage_by_condition(
    rows_by_model: Mapping[str, list[dict[str, Any]]],
    coverage_by_model: Mapping[str, float],
    binary: bool = False,
) -> dict[str, dict[str, Any]]:
    """Accuracy a la cobertura mínima común de cada condición."""
    target = min(
        (cov for cov in coverage_by_model.values() if cov == cov), default=float("nan")
    )
    out: dict[str, Any] = {"target_coverage": target, "models": {}}
    for model, rows in rows_by_model.items():
        pairs, n_total = _decided_pairs(rows, binary=binary)
        accuracy, n_eval = accuracy_at_coverage(pairs, target, n_total)
        out["models"][model] = {
            "accuracy": accuracy,
            "n_evaluated": n_eval,
            "n_total": n_total,
        }
    return out


def compare(
    models: Sequence[str],
    mode: str,
    representation: str,
    conditions: Sequence[str],
    decision_mode: str = "affective",
    nonstress_variant: str | None = None,
    temperature_mode: str | None = None,
) -> dict[str, Any]:
    """Ejecuta la comparación y devuelve el informe."""
    from analyze_degradation import load_labels

    labels = load_labels()
    condition_set = set(conditions)
    tables: dict[str, list[dict[str, Any]]] = {c: [] for c in conditions}
    counts: dict[tuple[str, str], dict[str, tuple[int, int]]] = {}
    models_in_data: dict[str, list[str]] = {}
    corpus_info: dict[str, dict[str, Any]] = {}
    rows_by_condition: dict[str, dict[str, list[dict[str, Any]]]] = {
        c: {} for c in conditions
    }

    for model in models:
        if mode == "phase2":
            records, evaluator = load_phase2(model, condition_set)
            corpus_info[model] = {"directory": "llm_responses", "decision_mode": "affective"}
        else:
            records, evaluator, info = load_degradation(
                model,
                representation,
                condition_set,
                decision_mode,
                nonstress_variant,
                temperature_mode,
            )
            corpus_info[model] = info
            if not decision_mode:
                decision_mode = info.get("decision_mode") or "affective"

        found = sorted(_models_found(records))
        models_in_data[model] = found
        if found and model not in found:
            raise SystemExit(
                f"Los datos de {model} contienen modelos {found}. "
                "Revisa los directorios: puede ser una carpeta histórica compartida."
            )

        for condition in conditions:
            rows = [r for r in records if r.get("condition_id") == condition]
            labels = load_labels()
            for row in rows:
                truth = labels.get(row.get("window_id"))
                row["_truth"] = (
                    binary_truth(truth) if decision_mode == "binary" else truth
                )
            if not rows:
                continue
            entry = {"model": model, **summarize(evaluator(rows))}
            tables[condition].append(entry)
            counts[(model, condition)] = per_subject_counts(
                rows, binary=(decision_mode == "binary")
            )
            rows_by_condition[condition][model] = rows

    deltas: dict[str, dict[str, Any]] = {}
    baseline = models[0]
    for condition in conditions:
        if not tables[condition]:
            continue
        deltas[condition] = {}
        for model in models[1:]:
            key_a = (baseline, condition)
            key_b = (model, condition)
            if key_a not in counts or key_b not in counts:
                continue
            deltas[condition][f"{model} - {baseline}"] = (
                paired_bootstrap_all_metrics(counts[key_a], counts[key_b])
            )

    # Accuracy a cobertura comparable: la comparación justa cuando un modelo se
    # abstiene mucho más que el otro.
    risk_coverage: dict[str, dict[str, Any]] = {}
    for condition in conditions:
        entries = [entry for entry in tables.get(condition, []) if entry.get("n")]
        if len(entries) < 2:
            continue
        coverage_by_model = {
            entry["model"]: float(
                entry["coverage"]
                if entry.get("coverage") is not None
                else 1.0 - float(entry.get("abstention_rate") or 0.0)
            )
            for entry in entries
        }
        risk_coverage[condition] = risk_coverage_by_condition(
            rows_by_condition.get(condition, {}),
            coverage_by_model,
            binary=(decision_mode == "binary"),
        )

    return {
        "generated_at": utc_now(),
        "mode": mode,
        "representation": representation if mode != "phase2" else "llm_views",
        "decision_mode": decision_mode or "affective",
        "nonstress_variant": (
            nonstress_variant
            or next(
                (
                    info.get("nonstress_variant")
                    for info in corpus_info.values()
                    if info.get("nonstress_variant")
                ),
                None,
            )
        ),
        "include_temperature": next(
            (
                info.get("include_temperature")
                for info in corpus_info.values()
                if info.get("include_temperature") is not None
            ),
            None,
        ),
        "corpus": corpus_info,
        "baseline_model": baseline,
        "models": list(models),
        "models_in_data": models_in_data,
        "conditions": list(conditions),
        "tables": tables,
        "deltas": deltas,
        "risk_coverage": risk_coverage,
    }


def print_report(report: Mapping[str, Any]) -> None:
    """Tabla legible por consola."""
    print(
        f"\n=== Comparación de modelos ({report['mode']}, "
        f"{report['representation']}, tarea={report.get('decision_mode', 'affective')}) ==="
    )
    print(f"Modelos: {', '.join(report['models'])}")
    if report.get("nonstress_variant") or report.get("include_temperature") is not None:
        print(
            f"Corpus: variante={report.get('nonstress_variant')} | "
            f"temperatura={'sí' if report.get('include_temperature') else 'no'}"
        )
    for model, found in report["models_in_data"].items():
        print(f"  {model}: datos de {found}")
    print(
        f"\n{'condición':16s} {'modelo':16s} {'n':>5s} {'cov':>6s} {'dec':>5s} {'abst':>6s} "
        f"{'acc':>6s} {'acc*':>6s} {'bal':>6s} {'F1*':>6s} {'ECE':>6s} {'sup':>6s} "
        f"{'contra':>7s} {'certeza':>8s}"
    )
    for condition in report["conditions"]:
        for entry in report["tables"].get(condition, []):
            if entry.get("claims_evaluable"):
                support = f"{entry['claims_supported']:6.3f}"
                contra = f"{entry['claims_contradicted']:7.3f}"
            else:
                support, contra = "   n/a", "    n/a"
            # ``n_decided`` es lo correcto; el cálculo por abstención incluía
            # las respuestas inválidas como si se hubieran decidido.
            decided = entry.get("n_decided")
            if decided is None:
                decided = int(entry.get("n_valid", entry["n"])) - int(
                    entry.get("n_abstain", 0)
                )
            f1_star = entry.get("f1_macro_star", float("nan"))
            f1_text = f"{f1_star:6.3f}" if np.isfinite(f1_star) else "     —"
            print(
                f"{condition:16s} {entry['model']:16s} {entry['n']:5d} "
                f"{entry.get('coverage', float('nan')):6.3f} "
                f"{decided:5d} "
                f"{entry['abstention_rate']:6.3f} {entry['accuracy']:6.3f} "
                f"{entry.get('accuracy_incl_abstain', entry['accuracy']):6.3f} "
                f"{entry['balanced_accuracy']:6.3f} {f1_text} "
                f"{entry['ece']:6.3f} "
                f"{support} {contra} "
                f"{entry['certainty_index']:8.2f}  ({entry['claims_n']} claims)"
            )
        print()

    print(
        "  acc, bal y ECE se calculan solo sobre las DECIDIDAS; acc* y F1* "
        "cuentan la abstención como error y 'cov' es la cobertura.\n"
        "  Con abstención alta (mirar 'cov' y 'dec') esas cifras no son "
        "comparables: un modelo que se abstiene en el 99 % puede mostrar\n"
        "  acc 1.000 sobre una sola ventana."
    )

    if report["deltas"]:
        print("\nDiferencias pareadas (bootstrap por sujeto, IC 95 %):")
        print(
            f"  {'condición':16s} {'comparación':30s} {'métrica':22s} "
            f"{'delta':>7s} [IC]"
        )
        for condition, entries in report["deltas"].items():
            for label, metrics in entries.items():
                for metric, stats in metrics.items():
                    name = {
                        "accuracy": "accuracy (decididas)",
                        "accuracy_incl_abstain": "accuracy (abst.=error)",
                        "balanced_accuracy": "balanced (decididas)",
                        "balanced_accuracy_incl_abstain": "balanced (abst.=error)",
                        "f1_macro_star": "F1* (abst.=error)",
                    }.get(metric, metric)
                    print(
                        f"  {condition:16s} {label:30s} {name:22s} "
                        f"{stats['delta']:+.3f} "
                        f"[{stats['ci_low']:+.3f}; {stats['ci_high']:+.3f}] "
                        f"({stats['n_subjects']} sujetos)"
                    )
        print(
            "  La accuracy sobre decididas premia abstenerse cuando la abstención "
            "se concentra en una clase:\n"
            "  mirar siempre balanced, accuracy y F1* con la abstención como error. "
            "El bootstrap remuestrea sujetos, no ventanas."
        )

    risk = report.get("risk_coverage") or {}
    if risk:
        print("\nAccuracy a cobertura comparable (la mínima común de cada condición):")
        print(
            f"{'condición':16s} {'cob':>6s} "
            + " ".join(f"{m[:12]:>14s}" for m in report["models"])
        )
        for condition, block in risk.items():
            cells = []
            for model in report["models"]:
                info = block["models"].get(model) or {}
                cells.append(
                    f"{info.get('accuracy', float('nan')):6.3f}"
                    f"({info.get('n_evaluated', 0):3d})".rjust(14)
                )
            print(f"{condition:16s} {block['target_coverage']:6.3f} " + " ".join(cells))
        print(
            "  (n) = ventanas evaluadas tras recortar a esa cobertura. Iguala el "
            "número de respuestas y elimina la ventaja de abstenerse."
        )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models",
        required=True,
        help="Lista de modelos separada por comas; el primero es la referencia.",
    )
    parser.add_argument(
        "--mode",
        choices=["degradation", "phase2"],
        default="degradation",
    )
    parser.add_argument(
        "--representation",
        choices=["numeric", "text"],
        default="numeric",
        help="Brazo de representación (solo modo degradation).",
    )
    parser.add_argument(
        "--decision-mode",
        choices=["", "affective", "binary"],
        default="",
        help="Tarea del barrido: 4 clases o binario stress/non-stress. "
        "Vacío = se deduce de la procedencia del corpus.",
    )
    parser.add_argument("--conditions", default=",".join(DEFAULT_CONDITIONS))
    parser.add_argument(
        "--nonstress-variant",
        default="",
        choices=["", "schmidt", "baseline", "no_amusement", "all"],
        help="Variante binaria del corpus (vacío = la que declare la procedencia).",
    )
    parser.add_argument(
        "--temperature",
        default="",
        choices=["", "include", "exclude"],
        help="Directorio con/sin temperatura (vacío = el primario disponible).",
    )
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    args = parser.parse_args(argv)

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    if len(models) < 2:
        raise SystemExit("Se necesitan al menos dos modelos para comparar.")
    variant = args.nonstress_variant or None
    temperature = args.temperature or None
    check_distinct_models(
        models,
        args.mode,
        args.representation,
        args.decision_mode,
        variant,
        temperature,
    )
    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]

    report = compare(
        models,
        args.mode,
        args.representation,
        conditions,
        args.decision_mode,
        variant,
        temperature,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print_report(report)
    print(f"\nInforme: {output}")


if __name__ == "__main__":
    main()
