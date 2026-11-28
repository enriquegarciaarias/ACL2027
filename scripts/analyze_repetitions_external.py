#!/usr/bin/env python
"""Análisis de repeticiones de prompt para DREAMT y PhysioNet 2017.

Responde a la misma pregunta que ``analyze_repetitions.py`` (WESAD) pero con
otro vocabulario de etiquetas: si se envía **el mismo prompt** ``R`` veces
cambiando solo la semilla, ¿cuánto cambia la respuesta y cuánto hace falta para
que la métrica agregada sea estable?

La estadística es la misma (``sources.phase3.repetition_stats``); lo que cambia
es de dónde se leen las respuestas, las etiquetas y la tarea:

- ``dreamt``: ``responses_rep{R}/{modelo}/{sujeto}.{vista}.jsonl`` con
  condiciones ``C0``…``NC_absent`` y clases ``wake``/``n1``/``n2``/``rem``.
- ``physionet``: ``physionet2017[_tag]_rep{R}.responses.jsonl`` con una sola
  condición y clases ``normal``/``af``/``other-rhythm``/``noisy``.

Uso:
    python scripts/analyze_repetitions_external.py --experiment dreamt \\
        --cohort scale --model qwen2.5:7b --repetitions 3
    python scripts/analyze_repetitions_external.py --experiment physionet \\
        --tag srv --repetitions 3
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
# Los nombres de fichero de cada corrida viven en su runner (una sola fuente):
# se importan para que el analizador no pueda leer un corpus distinto.
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from sources.common.paths import atomic_write_json
from sources.common.provenance import (
    legacy_repetition_provenance_name,
    read_provenance,
    repetition_provenance_name,
    utc_now,
)
from sources.phase2.llm_config import model_slug
from sources.phase3.records import evaluate_records
from sources.phase3.recovery import apply_recovery
from sources.phase3.repetition_stats import (
    OUTCOME_CATEGORIES,
    outcome_breakdown,
    DEFAULT_TARGETS,
    USABLE_STATUSES,
    aggregate_window,
    extrapolate,
    format_metric,
    summarize_stability,
    window_stability,
)
from sources.phase3.repetition_stats import convergence as _convergence
from sources.phase3.repetition_stats import distribution as _distribution

DREAMT_OUTPUT = REPO_ROOT / "results" / "output" / "DREAMT" / "PHASE2"
PHYSIONET_OUTPUT = REPO_ROOT / "results" / "output" / "PHYSIONET2017" / "P3"
PHYSIONET_CONDITION = "C0_eval"
# Repetición del corpus de base que se contrasta: la 0 comparte semilla con el
# corpus publicado, así que es la única que puede reproducirlo.
BASE_REPETITION = 0
# Pares limpios mínimos para concluir algo sobre el estrato estricto: por debajo,
# la tasa que se publica es un artefacto de muestra pequeña.
MIN_CLEAN_PAIRS = 10


# ---------------------------------------------------------------------------
# Carga de registros y etiquetas
# ---------------------------------------------------------------------------
def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Lee un JSONL ignorando líneas vacías o truncadas (corrida interrumpida)."""
    rows: list[dict[str, Any]] = []
    if not path.is_file():
        return rows
    for line in path.open(encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def dreamt_paths(output_dir: Path, model: str, repetitions: int) -> list[Path]:
    """Ficheros de respuesta del corpus de repeticiones de DREAMT."""
    folder = "responses" if repetitions <= 1 else f"responses_rep{repetitions}"
    return sorted((output_dir / folder / model_slug(model)).glob("*.jsonl"))


def dreamt_labels(output_dir: Path) -> dict[str, str]:
    """``window_id_opaque → clase`` desde ``labels/{sujeto}.labels.jsonl``."""
    from sources.ingestion.represent import _opaque_window_id

    labels: dict[str, str] = {}
    for path in sorted((output_dir / "labels").glob("*.labels.jsonl")):
        for row in read_jsonl(path):
            window_id = row.get("window_id")
            klass = row.get("klass")
            if window_id and klass:
                labels[_opaque_window_id(window_id)] = str(klass)
    return labels


def physionet_file_tag(tag: str | None, repetitions: int) -> str:
    """Sufijo de la corrida, calculado por el **runner** (una sola fuente)."""
    from run_p3_physionet import output_file_tag

    return output_file_tag(tag or "", "test", False, repetitions)


def physionet_paths(
    output_dir: Path,
    tag: str | None,
    repetitions: int,
) -> tuple[Path, Path]:
    """``(respuestas, etiquetas)`` del corpus de PhysioNet.

    El sufijo replica el del runner (``output_file_tag``): ``_rep{R}`` solo
    aparece cuando ``R > 1``, para no confundir el corpus de una pasada con el
    de repeticiones.
    """
    file_tag = physionet_file_tag(tag, repetitions)
    suffix = f"_{file_tag}" if file_tag else ""
    return (
        output_dir / f"physionet2017{suffix}.responses.jsonl",
        output_dir / f"physionet2017{suffix}.labels.jsonl",
    )


def physionet_provenance_path(
    output_dir: Path,
    tag: str | None,
    repetitions: int,
) -> Path:
    """``run_provenance[_sufijo].json`` de la corrida analizada."""
    file_tag = physionet_file_tag(tag, repetitions)
    return output_dir / f"run_provenance{('_' + file_tag) if file_tag else ''}.json"


def physionet_labels(path: Path) -> dict[str, str]:
    """``record_id → clase`` desde el fichero de etiquetas."""
    return {
        str(row["record_id"]): str(row["label"])
        for row in read_jsonl(path)
        if row.get("record_id") and row.get("label")
    }


def normalize_records(
    records: Sequence[Mapping[str, Any]],
    condition: str | None = None,
) -> list[dict[str, Any]]:
    """Homogeneiza los campos que comparten los dos runners.

    - ``window_id_opaque``: PhysioNet no lo escribe; su identificador de registro
      es público y estable, así que se usa tal cual.
    - ``condition_id``: PhysioNet tiene una sola condición.
    - ``representation``: PhysioNet tiene una sola vista.
    """
    normalized: list[dict[str, Any]] = []
    for row in records:
        item = dict(row)
        item.setdefault("window_id_opaque", item.get("record_id", ""))
        item.setdefault("condition_id", condition or PHYSIONET_CONDITION)
        item.setdefault("representation", "numeric")
        item["repetition"] = int(item.get("repetition", 0) or 0)
        normalized.append(item)
    return normalized


# ---------------------------------------------------------------------------
# Métricas
# ---------------------------------------------------------------------------
def metrics_for(
    voted: Sequence[Mapping[str, Any]],
    labels: Mapping[str, str],
    label_order: Sequence[str],
    total_windows: int | None = None,
) -> dict[str, float]:
    """Accuracy, balanced, cobertura y ECE de una lista de registros votados.

    ``total_windows`` fija el denominador de cobertura y abstención: **todas** las
    ventanas del grupo, no solo las que tienen alguna respuesta usable. Con el
    denominador de ``voted`` una ventana con las tres repeticiones inválidas
    desaparecía del cálculo y la cobertura salía inflada — el error que la tabla
    de `escala_dreamt.md` §7 ya había corregido fijando denominadores (2026-11-27),
    y que en un brazo con 51,6 % de inválidas como `medgemma`/`C3` cambiaría la
    lectura por completo.

    Se devuelve además ``unusable_share`` = ventanas que no se decidieron ni se
    abstuvieron (formato inválido), de modo que cobertura + abstención + inutilizable
    = 1.
    """
    metrics = evaluate_records(list(voted), labels, label_order=label_order)
    total = int(total_windows) if total_windows else (metrics["n"] or 1)
    coverage = float(metrics["n_decided"]) / total
    abstention = float(metrics["n_abstain"]) / total
    return {
        "accuracy": float(metrics["accuracy"]),
        "balanced_accuracy": float(metrics["balanced_accuracy"]),
        "coverage": coverage,
        "abstention_rate": abstention,
        "unusable_share": max(0.0, 1.0 - coverage - abstention),
        "ece": float(metrics["ece"]),
    }


def analyze_group(
    windows: Mapping[str, Sequence[Mapping[str, Any]]],
    labels: Mapping[str, str],
    label_order: Sequence[str],
    repetitions: int,
    rng: np.random.Generator,
    draws: int,
) -> dict[str, Any]:
    """Estadísticos de varianza de muestreo de un grupo (tarea × condición)."""
    reps = list(range(repetitions))
    stabilities = [window_stability(records) for records in windows.values()]
    stability = summarize_stability(stabilities)
    outcomes = outcome_breakdown(windows, repetitions)

    # Una pasada por repetición: variabilidad del experimento completo.
    per_rep: dict[str, list[float]] = defaultdict(list)
    for rep in reps:
        voted = [
            aggregated
            for records in windows.values()
            if (aggregated := aggregate_window(records, [rep])) is not None
        ]
        if not voted:
            continue
        # Denominador = todas las ventanas del grupo: una respuesta inválida no
        # es una decisión, y contarla como «no existente» inflaría la cobertura.
        metrics = metrics_for(
            voted, labels, label_order, total_windows=len(windows)
        )
        for key, value in metrics.items():
            per_rep[key].append(value)

    convergence = _convergence(
        windows,
        lambda voted, _labels: metrics_for(voted, labels, label_order),
        reps,
        rng,
        max_combos=max(draws, 1),
    )
    single = {key: _distribution(values) for key, values in per_rep.items()}
    sd_accuracy = single.get("accuracy", {}).get("sd")
    implied = extrapolate(
        float(sd_accuracy) if sd_accuracy is not None else float("nan")
    )

    # Confianza: una pasada vs promedio de repeticiones (resolución).
    conf_single = [
        float(record["confidence"])
        for entries in windows.values()
        for record in entries
        if record.get("status") in USABLE_STATUSES
        and record.get("confidence") is not None
    ]
    conf_aggregated = [
        float(aggregated["confidence"])
        for records in windows.values()
        if (aggregated := aggregate_window(records, reps)) is not None
    ]
    usable = [
        record
        for entries in windows.values()
        for record in entries
        if record.get("status") in USABLE_STATUSES
    ]
    agreement = {
        "n_windows": len(windows),
        "n_records": sum(len(entries) for entries in windows.values()),
        "n_usable": len(usable),
        "n_invalid": sum(len(entries) for entries in windows.values()) - len(usable),
        "n_abstain_records": sum(
            1 for record in usable if record.get("decision") == "abstain"
        ),
        "n_repetitions": repetitions,
    }
    return {
        **agreement,
        "stability": stability,
        "outcomes": outcomes,
        "single_run": single,
        "implied_k": implied,
        "convergence": convergence,
        "confidence": {
            "single": {
                **_distribution(conf_single),
                "n_distinct": len(set(conf_single)),
            },
            "aggregated": {
                **_distribution(conf_aggregated),
                "n_distinct": len(set(round(v, 2) for v in conf_aggregated)),
            },
        },
    }


# ---------------------------------------------------------------------------
# Informe
# ---------------------------------------------------------------------------
def analyze_dreamt(
    output_dir: Path,
    model: str,
    repetitions: int,
    draws: int,
    seed: int,
    recovery: bool = False,
    base_rep: int = 1,
) -> dict[str, Any]:
    """Análisis de repeticiones del corpus de sueño.

    ``base_rep`` elige el corpus de referencia del control de la repetición 0:
    ``1`` (por defecto) es el publicado de una pasada; ``R > 1`` permite
    contrastar **dos jobs** con la misma semilla cuando la procedencia del
    corpus publicado ya no está disponible.
    """
    from run_p4_dreamt import CLASS_ORDER

    paths = dreamt_paths(output_dir, model, repetitions)
    if not paths:
        raise SystemExit(
            f"[REP-EXT] No hay respuestas en {output_dir} "
            f"(responses_rep{repetitions}/{model_slug(model)}). "
            "Lanza antes: GENERATE --experiment dreamt --repetitions R."
        )
    labels = dreamt_labels(output_dir)
    recovery_mode = "sleep4" if recovery else None
    records = _recover_rows(
        normalize_records([row for path in paths for row in read_jsonl(path)]),
        recovery_mode,
    )
    recovered_count = sum(1 for row in records if row.get("recovered"))
    repetition_provenance_path = dreamt_provenance_path(
        output_dir, repetitions, model
    )
    base_provenance_path = dreamt_provenance_path(output_dir, base_rep, model)
    repetition_provenance = read_provenance(repetition_provenance_path)
    base_provenance = read_provenance(base_provenance_path)
    base = compare_with_base(
        records,
        dreamt_base_index(
            output_dir, model, base_rep, BASE_REPETITION, recovery_mode
        ),
        base_provenance=base_provenance,
        repetition_provenance=repetition_provenance,
        provenance_paths={
            "base": str(base_provenance_path),
            "repetition": str(repetition_provenance_path),
        },
    )
    return _report(
        experiment="dreamt",
        output_dir=output_dir,
        records=records,
        labels=labels,
        label_order=CLASS_ORDER,
        repetitions=repetitions,
        draws=draws,
        seed=seed,
        provenance=repetition_provenance,
        recovery_mode=recovery_mode,
        recovery_count=recovered_count,
        base_comparison=base,
        base_rep=base_rep,
    )


def dreamt_provenance_path(
    output_dir: Path, repetitions: int, model: str | None
) -> Path:
    """Procedencia del corpus de DREAMT analizado (por modelo, con caída).

    La procedencia es por modelo desde 2026-11-28; los corpus anteriores
    escribieron un fichero compartido por cohorte. Se acepta ese fichero como
    respaldo **solo si su ``model`` coincide** con el que se analiza: si no,
    describe otro corpus y publicar su motor sería un dato falso.
    """
    candidates = [output_dir / repetition_provenance_name(repetitions, model_slug(model) if model else None)]
    legacy = output_dir / legacy_repetition_provenance_name(repetitions)
    if legacy not in candidates:
        candidates.append(legacy)
    for path in candidates:
        stored = read_provenance(path)
        if stored is None:
            continue
        stored_model = stored.get("model")
        if model and stored_model and str(stored_model) != str(model):
            continue
        return path
    return candidates[0]


def analyze_physionet(
    output_dir: Path,
    model: str | None,
    tag: str | None,
    repetitions: int,
    draws: int,
    seed: int,
    recovery: bool = False,
) -> dict[str, Any]:
    """Análisis de repeticiones del corpus de ritmo en ECG."""
    from run_p3_physionet import RHYTHM_CLASSES

    responses_path, labels_path = physionet_paths(output_dir, tag, repetitions)
    if not responses_path.is_file():
        raise SystemExit(
            f"[REP-EXT] No existe {responses_path}. Lanza antes: "
            "GENERATE --experiment physionet --repetitions R."
        )
    records = _recover_rows(
        normalize_records(read_jsonl(responses_path)),
        "rhythm4" if recovery else None,
    )
    recovered_count = sum(1 for row in records if row.get("recovered"))
    repetition_provenance_path = physionet_provenance_path(
        output_dir, tag, repetitions
    )
    base_provenance_path = physionet_provenance_path(output_dir, tag, 1)
    repetition_provenance = read_provenance(repetition_provenance_path)
    base_provenance = read_provenance(base_provenance_path)
    base = compare_with_base(
        records,
        physionet_base_index(
            output_dir, tag, "rhythm4" if recovery else None
        ),
        base_provenance=base_provenance,
        repetition_provenance=repetition_provenance,
        provenance_paths={
            "base": str(base_provenance_path),
            "repetition": str(repetition_provenance_path),
        },
    )
    labels = physionet_labels(labels_path) if labels_path.is_file() else {}
    return _report(
        experiment="physionet",
        output_dir=output_dir,
        records=records,
        labels=labels,
        label_order=RHYTHM_CLASSES,
        repetitions=repetitions,
        draws=draws,
        seed=seed,
        provenance=repetition_provenance,
        model=model,
        recovery_mode="rhythm4" if recovery else None,
        recovery_count=recovered_count,
        base_comparison=base,
    )


BaseKey = tuple[str, str, str]
"""``(representación, ventana, condición)``: la unidad de comparación."""

BaseEntry = dict[str, Any]
"""Estado, decisión, huella del prompt y marca de recuperación del registro."""


def prompt_fingerprint(prompt: Any) -> str | None:
    """SHA-256 del prompt tal como se envió (``None`` si el registro no lo guarda).

    Es el test que separa «el motor no reproduce» de «el prompt cambió»: si las
    dos corpora guardan el mismo prompt, la entrada es la misma y cualquier
    diferencia de respuesta es del motor o de sus parámetros; si no coincide, el
    contraste no mide el motor y las cifras no son comparables.
    """
    if not isinstance(prompt, str) or not prompt:
        return None
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def _base_entry(row: Mapping[str, Any]) -> BaseEntry:
    """Resumen comparable de un registro publicado.

    ``recovered`` distingue una decisión **leída tal cual** del JSON de una
    respuesta que necesitó la recuperación tolerante. En el contraste entre
    corporas esa diferencia importa: la recuperación depende del texto crudo,
    así que un desacuerdo entre dos jobs puede venir del recorte del formato y
    no de la decisión.
    """
    status = row.get("status")
    decision = row.get("decision")
    return {
        "status": None if status is None else str(status),
        "decision": None if decision is None else str(decision),
        "prompt_sha256": prompt_fingerprint(row.get("prompt")),
        "recovered": bool(row.get("recovered")),
    }


def _recover_rows(
    rows: Sequence[Mapping[str, Any]], recovery_mode: str | None
) -> list[dict[str, Any]]:
    """Aplica la recuperación tolerante a las filas de un corpus base.

    Sin esto el estrato estricto no distingue **nada**: la repetición lleva
    ``recovered=True`` y la base no, así que un par cuya base se recuperó se
    contaba como limpio y el estrato estricto publicaba exactamente el mismo
    número que el inclusivo. La recuperación es idempotente (solo toca
    ``invalid_output``/``timeout``), pero se aplica una sola vez por corpus.
    """
    copies = [dict(row) for row in rows]
    if not recovery_mode:
        return copies
    recovered, _ = apply_recovery(copies, decision_mode=recovery_mode)
    return recovered


def dreamt_base_index(
    output_dir: Path,
    model: str,
    repetitions: int = 1,
    repetition: int = 0,
    recovery_mode: str | None = None,
) -> dict[BaseKey, BaseEntry] | None:
    """``(representación, ventana, condición) → (estado, decisión, prompt)``.

    La representación **es parte de la clave**: el corpus de DREAMT guarda las
    vistas numérica y textual en ficheros distintos (``S008.numeric.jsonl`` y
    ``S008.text.jsonl``) pero con el mismo ``window_id_opaque`` y la misma
    condición. Sin ella, el último fichero leído en orden alfabético (``text``)
    sobrescribía al primero (``numeric``) y el contraste de la repetición 0
    comparaba una vista numérica con una textual: daba ~35 % de coincidencia en
    un corpus que debería reproducirse registro a registro.

    ``repetitions`` elige **qué corpus** sirve de base: ``1`` es el publicado
    (una pasada) y ``R > 1`` es el de repeticiones ``R``. Sirve para la pregunta
    que el corpus publicado no puede responder cuando su procedencia se perdió:
    ¿dos **jobs** distintos, con el mismo prompt y la misma semilla, producen la
    misma respuesta?

    ``repetition`` elige **qué repetición** de ese corpus es la base. Un corpus
    de ``R > 1`` tiene R filas por clave y sin filtrar la última leída (la
    semilla más alta) sobrescribía a la rep 0: el contraste de la rep 0 habría
    mezclado *jobs* y *semillas* en el mismo número, que es justo lo que el
    control debe separar.

    ``recovery_mode`` aplica la recuperación **también a la base**, con el mismo
    vocabulario de la tarea. Es imprescindible para el estrato estricto: si la
    base no se marca, los pares cuyas dos mitades se recuperaron se cuentan como
    limpios.
    """
    folder = "responses" if repetitions <= 1 else f"responses_rep{repetitions}"
    base_dir = output_dir / folder / (model_slug(model) or "")
    if not base_dir.is_dir():
        return None
    rows = [
        row
        for path in sorted(base_dir.glob("*.jsonl"))
        for row in read_jsonl(path)
        if int(row.get("repetition") or 0) == int(repetition)
    ]
    index: dict[BaseKey, BaseEntry] = {}
    for row in _recover_rows(rows, recovery_mode):
        key = (
            str(row.get("representation") or "numeric"),
            str(row.get("window_id_opaque") or row.get("window_id") or ""),
            str(row.get("condition_id") or ""),
        )
        index[key] = _base_entry(row)
    return index


def physionet_base_index(
    output_dir: Path,
    tag: str | None,
    recovery_mode: str | None = None,
) -> dict[BaseKey, BaseEntry] | None:
    """Igual que :func:`dreamt_base_index` para el corpus de una pasada.

    Se filtra por ``BASE_REPETITION`` aunque el fichero base sea de una pasada
    (sus filas no llevan ``repetition`` y cuentan como 0): si alguien apunta aquí
    un corpus con repeticiones, la última fila no debe ganarle a la primera.
    """
    path = physionet_paths(output_dir, tag, 1)[0]
    if not path.is_file():
        return None
    rows = [
        row
        for row in read_jsonl(path)
        if int(row.get("repetition") or 0) == int(BASE_REPETITION)
    ]
    index: dict[BaseKey, BaseEntry] = {}
    for row in _recover_rows(rows, recovery_mode):
        index[
            (
                str(row.get("representation") or "numeric"),
                str(row.get("record_id") or ""),
                str(row.get("condition_id") or PHYSIONET_CONDITION),
            )
        ] = _base_entry(row)
    return index


def _decision_comparison(
    left_status: str | None,
    left_decision: str | None,
    right_status: str | None,
    right_decision: str | None,
) -> tuple[bool, bool]:
    """``(coincide_incluyendo_inválidas, comparable_y_coincide)``.

    Una decisión solo se compara cuando **las dos** respuestas son usables: dos
    inválidas comparten el hueco, no una decisión, y contarlas como acuerdo infla
    la coincidencia justo en los brazos con más fallos de formato (``medgemma`` en
    `C3` falla la mitad de las veces).
    """
    same_raw = str(left_decision) == str(right_decision)
    usable = (
        left_status in USABLE_STATUSES and right_status in USABLE_STATUSES
    )
    return same_raw, usable


def compare_with_base(
    records: Sequence[Mapping[str, Any]],
    base_index: Mapping[BaseKey, BaseEntry] | None,
    repetition: int = 0,
    cross_with: int = 1,
    base_provenance: Mapping[str, Any] | None = None,
    repetition_provenance: Mapping[str, Any] | None = None,
    provenance_paths: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Contrasta una repetición concreta con el corpus de una pasada.

    La repetición 0 usa la **misma semilla** que el corpus publicado, así que
    debería reproducirlo registro a registro. Si no lo hace, algo del arnés
    cambió (motor, prompt, parámetros) y las cifras de la pasada única y las de
    repeticiones no son comparables.

    Se publican cuatro contrastes, porque cada uno descarta una causa distinta:

    - ``share_same_prompt``: ¿el prompt es byte a byte el mismo? Si no, el
      contraste no mide el motor.
    - ``share_same_status``: ¿coincide el estado (válida / inválida / abstención)?
    - ``share_same_output``: ¿coinciden estado **y** decisión registro a registro?
    - ``share_same_decision``: **solo** sobre registros usables en las dos
      corporas; ``share_same_decision_incl_invalid`` conserva la lectura antigua.
    - ``share_same_decision_strict``: solo sobre pares usables **sin
      recuperación** en ninguno de los dos lados. Separa «la decisión cambió» de
      «el formato se recortó de otra manera y la recuperación leyó otra cosa»:
      cuando la tasa de inválidas es alta (``medgemma`` en `C3`), la mayoría de
      los pares usables vienen de la recuperación. Para que el estrato sea
      informativo, **las dos corporas deben leerse con recuperación**: si la base
      no se marca, el estrato coincide con el inclusivo y
      ``strict_stratum_informative`` queda en ``False``.
    - ``cross_repetition``: acuerdo entre dos repeticiones del **mismo** corpus
      (semillas distintas). Es el control que separa «el motor no es
      determinista» de «las dos corporas no son la misma entrada»: si dentro del
      corpus la decisión es estable y entre corporas no, el cambio es sistemático.

    ``verdict`` resume esa lectura en un código y una frase.
    """
    if not base_index:
        return {"available": False}
    same_status = same_decision_raw = same_decision_usable = compared = 0
    same_output = decision_compared = prompt_compared = same_prompt = 0
    same_decision_strict = strict_compared = 0
    discordant = discordant_recovered = discordant_clean = discordant_label = 0
    recovered_base = recovered_repetition = recovered_pairs = 0
    examples: list[dict[str, Any]] = []
    for row in records:
        if int(row.get("repetition", 0) or 0) != int(repetition):
            continue
        key = (
            str(row.get("representation") or "numeric"),
            str(row.get("window_id_opaque") or row.get("record_id") or ""),
            str(row.get("condition_id") or ""),
        )
        base = base_index.get(key)
        if base is None:
            continue
        compared += 1
        status = None if row.get("status") is None else str(row.get("status"))
        decision = None if row.get("decision") is None else str(row.get("decision"))
        base_status = base.get("status")
        base_decision = base.get("decision")
        left_recovered = bool(row.get("recovered"))
        right_recovered = bool(base.get("recovered"))
        if left_recovered:
            recovered_repetition += 1
        if right_recovered:
            recovered_base += 1
        if status == base_status:
            same_status += 1
        if (status, decision) == (base_status, base_decision):
            same_output += 1
        same_raw, usable = _decision_comparison(
            status, decision, base_status, base_decision
        )
        if same_raw:
            same_decision_raw += 1
        if usable:
            decision_compared += 1
            if same_raw:
                same_decision_usable += 1
            else:
                discordant += 1
                if left_recovered or right_recovered:
                    discordant_recovered += 1
                else:
                    discordant_clean += 1
                    # Un desacuerdo limpio en el que las dos respuestas son
                    # `valid_response` es un cambio de **etiqueta**; el resto son
                    # ventanas que un job decide y el otro abstiene. Se separan
                    # para no leer «la etiqueta cambia» donde cambia la frontera
                    # decidir/abstenerse.
                    if (
                        status == "valid_response"
                        and base_status == "valid_response"
                    ):
                        discordant_label += 1
            if left_recovered or right_recovered:
                recovered_pairs += 1
            if not left_recovered and not right_recovered:
                strict_compared += 1
                if same_raw:
                    same_decision_strict += 1
        fingerprint = prompt_fingerprint(row.get("prompt"))
        base_fingerprint = base.get("prompt_sha256")
        prompt_same: bool | None = None
        if fingerprint and base_fingerprint:
            prompt_compared += 1
            prompt_same = fingerprint == base_fingerprint
            if prompt_same:
                same_prompt += 1
        if (status, decision) != (base_status, base_decision) and len(examples) < 3:
            examples.append(
                {
                    "representation": key[0],
                    "window_id_opaque": key[1],
                    "condition_id": key[2],
                    "base": {"status": base_status, "decision": base_decision},
                    "repetition": {"status": status, "decision": decision},
                    "prompt_identical": prompt_same,
                }
            )
    cross = repetition_pair_agreement(records, repetition, cross_with)
    comparison = {
        "available": True,
        "repetition": int(repetition),
        "n_compared": compared,
        "n_same_status": same_status,
        "n_same_output": same_output,
        "n_same_decision": same_decision_usable,
        "n_same_decision_incl_invalid": same_decision_raw,
        "n_decision_compared": decision_compared,
        "n_same_decision_strict": same_decision_strict,
        "n_decision_compared_strict": strict_compared,
        "n_discordant": discordant,
        "n_discordant_with_recovery": discordant_recovered,
        "n_discordant_clean": discordant_clean,
        "n_discordant_label": discordant_label,
        "n_recovered_base": recovered_base,
        "n_recovered_repetition": recovered_repetition,
        "n_recovered_pairs": recovered_pairs,
        "strict_stratum_informative": recovered_pairs > 0,
        "n_prompt_compared": prompt_compared,
        "n_same_prompt": same_prompt,
        "share_same_status": same_status / compared if compared else None,
        "share_same_output": same_output / compared if compared else None,
        "share_same_decision": (
            same_decision_usable / decision_compared if decision_compared else None
        ),
        "share_same_decision_strict": (
            same_decision_strict / strict_compared if strict_compared else None
        ),
        "share_same_decision_incl_invalid": (
            same_decision_raw / compared if compared else None
        ),
        "share_same_prompt": (
            same_prompt / prompt_compared if prompt_compared else None
        ),
        "cross_repetition": cross,
        "provenance": provenance_diff(
            base_provenance, repetition_provenance, provenance_paths
        ),
        "examples": examples,
    }
    comparison["verdict"] = reproducibility_verdict(comparison)
    return comparison


def repetition_pair_agreement(
    records: Sequence[Mapping[str, Any]],
    left: int = 0,
    right: int = 1,
) -> dict[str, Any]:
    """Acuerdo entre dos repeticiones del mismo corpus (semillas distintas).

    Es el control que separa dos causas que el contraste con el corpus publicado
    confunde: si dos semillas del **mismo** corpus no coinciden, la pasada única
    es una muestra y no hay nada que reproducir; si coinciden entre sí y no con
    el corpus publicado, lo que cambió está fuera de la muestra.

    Se publican tres acuerdos porque fallan en sitios distintos:
    ``share_same_status`` (¿hay respuesta usable?), ``share_same_output``
    (estado + decisión) y ``share_same_decision`` (solo cuando las dos respuestas
    son usables).
    """
    left_index: dict[BaseKey, Mapping[str, Any]] = {}
    right_index: dict[BaseKey, Mapping[str, Any]] = {}
    for row in records:
        key = (
            str(row.get("representation") or "numeric"),
            str(row.get("window_id_opaque") or row.get("record_id") or ""),
            str(row.get("condition_id") or ""),
        )
        repetition = int(row.get("repetition", 0) or 0)
        if repetition == int(left):
            left_index[key] = row
        elif repetition == int(right):
            right_index[key] = row
    if not left_index or not right_index:
        return {"available": False, "left": int(left), "right": int(right)}
    compared = same_status = same_output = 0
    same_decision = decision_compared = 0
    for key, row in left_index.items():
        other = right_index.get(key)
        if other is None:
            continue
        compared += 1
        status = None if row.get("status") is None else str(row.get("status"))
        decision = None if row.get("decision") is None else str(row.get("decision"))
        other_status = None if other.get("status") is None else str(other.get("status"))
        other_decision = (
            None if other.get("decision") is None else str(other.get("decision"))
        )
        if status == other_status:
            same_status += 1
        if (status, decision) == (other_status, other_decision):
            same_output += 1
        same_raw, usable = _decision_comparison(
            status, decision, other_status, other_decision
        )
        if usable:
            decision_compared += 1
            if same_raw:
                same_decision += 1
    return {
        "available": True,
        "left": int(left),
        "right": int(right),
        "n_compared": compared,
        "n_decision_compared": decision_compared,
        "share_same_status": same_status / compared if compared else None,
        "share_same_output": same_output / compared if compared else None,
        "share_same_decision": (
            same_decision / decision_compared if decision_compared else None
        ),
    }


def provenance_diff(
    base: Mapping[str, Any] | None,
    repetition: Mapping[str, Any] | None,
    paths: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Diferencias de motor y de configuración entre las dos procedencias.

    Si el prompt es idéntico y el motor cambió, la discrepancia se explica antes
    de culpar al muestreo. Se compara la configuración experimental completa
    (modelo, temperatura, semilla base, ``num_ctx``, ``max_tokens``…) y la
    identidad del motor (versión de Ollama y digest del modelo).

    Cuando falta una de las dos procedencias **se dice cuál**: en DREAMT el
    fichero del corpus base puede haber sido sobrescrito por otro modelo y el
    contraste se quedaría sin explicación visible (pasó con `medgemma`/`scale`,
    cuyo `run_provenance.json` fue reescrito por un job de `qwen2.5:7b`).
    """
    payload: dict[str, Any] = {"available": bool(base and repetition)}
    if paths:
        payload["paths"] = dict(paths)
    if not payload["available"]:
        missing = [
            name
            for name, path in (paths or {}).items()
            if not Path(path).is_file()
        ]
        payload["reason"] = (
            "falta la procedencia: " + ", ".join(sorted(missing))
            if missing
            else "falta la procedencia de una de las dos corporas"
        )
        return payload
    left = dict(base or {})
    right = dict(repetition or {})
    engine = {
        key: [left.get(key), right.get(key)]
        for key in ("ollama_version", "model", "model_digest")
        if left.get(key) != right.get(key)
    }
    left_config = left.get("config") or {}
    right_config = right.get("config") or {}
    config = {
        key: [left_config.get(key), right_config.get(key)]
        for key in sorted(set(left_config) | set(right_config))
        if left_config.get(key) != right_config.get(key)
    }
    payload.update(
        {
            "engine": engine,
            "config": config,
            "n_engine": len(engine),
            "n_config": len(config),
            "identical": not engine and not config,
        }
    )
    return payload


def reproducibility_verdict(comparison: Mapping[str, Any]) -> dict[str, str]:
    """Lectura automática del contraste rep0 ↔ corpus publicado.

    Cinco lecturas, en el orden en que hay que descartarlas:

    - ``prompt_changed``: las dos corporas no vieron el mismo texto; el contraste
      no mide el motor y las cifras no son comparables.
    - ``reproduced``: estado + decisión coinciden registro a registro.
    - ``systematic``: dentro del corpus dos semillas coinciden (también en el
      formato) y con el corpus publicado no. Lo que cambió está fuera de la
      muestra: motor, nodo o parámetros de generación.
    - ``format_parsing``: los desacuerdos entre corporas aparecen **solo** en
      pares donde una de las dos respuestas necesitó la recuperación tolerante, y
      sobre los pares limpios la decisión coincide. La decisión reproduce; lo que
      cambia es el recorte del formato y, con él, lo que la recuperación lee.
      Exige al menos 10 pares limpios para no concluirlo de la nada.
    - ``format_volatile``: la decisión es estable cuando hay respuesta usable,
      pero *haberla* es aleatorio. La pasada única no es reproducible en formato;
      el brazo se lee con cobertura, no con una sola accuracy. Si el estrato
      limpio conserva desacuerdos propios, el mensaje los declara: el formato
      volátil no absorbe un cambio de decisión entre jobs.
    - ``unstable``: la decisión también cambia entre semillas del mismo corpus: la
      pasada única es una muestra, no una medición reproducible.
    """
    prompt_share = comparison.get("share_same_prompt")
    if prompt_share is not None and prompt_share < 0.999:
        return {
            "code": "prompt_changed",
            "message": (
                "el prompt no es idéntico entre las dos corporas: el contraste "
                "no mide el motor"
            ),
        }
    same_output = comparison.get("share_same_output")
    if same_output is not None and same_output >= 0.95:
        return {
            "code": "reproduced",
            "message": "la repetición 0 reproduce el corpus publicado",
        }
    cross = comparison.get("cross_repetition") or {}
    if not cross.get("available"):
        return {
            "code": "unknown",
            "message": "sin segunda repetición del mismo corpus no hay control",
        }
    cross_output = cross.get("share_same_output")
    cross_decision = cross.get("share_same_decision")
    if cross_output is not None and cross_output >= 0.95:
        return {
            "code": "systematic",
            "message": (
                "estable dentro del corpus (semillas distintas) e inestable "
                "entre corporas: cambio sistemático del entorno, no muestreo"
            ),
        }
    strict_share = comparison.get("share_same_decision_strict")
    strict_n = int(comparison.get("n_decision_compared_strict") or 0)
    discordant = int(comparison.get("n_discordant") or 0)
    discordant_recovered = int(comparison.get("n_discordant_with_recovery") or 0)
    if (
        strict_share is not None
        and strict_share >= 0.999
        and strict_n >= MIN_CLEAN_PAIRS
        and discordant > 0
        and discordant_recovered == discordant
    ):
        return {
            "code": "format_parsing",
            "message": (
                "la decisión reproduce sobre los pares limpios "
                f"({strict_n}): todos los desacuerdos vienen de respuestas que "
                "necesitaron recuperación, así que el residuo es del formato y "
                "de su lectura, no de la decisión"
            ),
        }
    if (
        cross_decision is not None
        and cross_decision >= 0.95
        and (cross_output is None or cross_output < 0.95)
    ):
        message = (
            "la decisión es estable cuando hay respuesta usable, pero la "
            "respuesta usable es aleatoria: el corpus no es reproducible en "
            "formato (leer con cobertura)"
        )
        # El formato volátil no exime de leer el estrato limpio: si la decisión
        # también difiere entre jobs sin que la recuperación intervenga, el
        # residuo no es de parseo y el mensaje no puede sugerir lo contrario.
        discordant_clean = int(comparison.get("n_discordant_clean") or 0)
        if (
            strict_n >= MIN_CLEAN_PAIRS
            and strict_share is not None
            and strict_share < 0.98
            and discordant_clean > 0
        ):
            message += (
                f"; además, la decisión difiere en {discordant_clean}/{strict_n} "
                "pares limpios entre jobs, que no es atribuible al parseo"
            )
            label_discordant = int(comparison.get("n_discordant_label") or 0)
            if label_discordant:
                message += (
                    f" ({label_discordant} de ellos cambian la etiqueta; el resto "
                    "oscilan entre decidir y abstenerse)"
                )
        return {"code": "format_volatile", "message": message}
    return {
        "code": "unstable",
        "message": (
            "la decisión también cambia entre semillas del mismo corpus: la "
            "pasada única es una muestra, no una medición reproducible"
        ),
    }


def _report(
    *,
    experiment: str,
    output_dir: Path,
    records: Sequence[Mapping[str, Any]],
    labels: Mapping[str, str],
    label_order: Sequence[str],
    repetitions: int,
    draws: int,
    seed: int,
    provenance: Mapping[str, Any] | None,
    model: str | None = None,
    recovery_mode: str | None = None,
    recovery_count: int | None = None,
    base_comparison: Mapping[str, Any] | None = None,
    base_rep: int = 1,
) -> dict[str, Any]:
    """Agrupa por ``(representación, condición)`` y calcula la varianza.

    ``recovery_mode`` aplica la recuperación tolerante del proyecto (decisión y
    confianza de las respuestas con claims mal formados) antes de agrupar. Es
    imprescindible para comparar con una pasada única evaluada con
    ``--recovery``: en `medgemma` la mayoría de las inválidas sí llevan decisión
    (a menudo ``abstain``), y sin recuperarlas se contarían como «sin
    respuesta» en lugar de como abstención.

    ``recovery_count`` evita recuperar dos veces: los analizadores aplican la
    recuperación **antes** del contraste con el corpus base (si no, el estrato
    estricto no vería las marcas ``recovered`` y publicaría el mismo número que
    el inclusivo) y pasan aquí el recuento ya obtenido.
    """
    if recovery_count is None:
        recovered = 0
        if recovery_mode:
            records, recovered = apply_recovery(
                [dict(row) for row in records], decision_mode=recovery_mode
            )
    else:
        recovered = int(recovery_count)
    grouped: dict[str, dict[str, list[Mapping[str, Any]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for record in records:
        key = f"{record.get('representation')}|{record.get('condition_id')}"
        grouped[key][str(record.get("window_id_opaque"))].append(record)

    rng = np.random.default_rng(seed)
    groups: dict[str, Any] = {}
    for key in sorted(grouped):
        groups[key] = analyze_group(
            grouped[key], labels, label_order, repetitions, rng, draws
        )

    return {
        "task": "repetitions_external",
        "experiment": experiment,
        "version": "1.0",
        "model": model or (provenance or {}).get("model"),
        "engine": {
            "ollama_version": (provenance or {}).get("ollama_version"),
            "model_digest": (provenance or {}).get("model_digest"),
        },
        "dir": str(output_dir),
        "repetitions": repetitions,
        # Semillas reales del corpus (las fijó el runner, ``--seed + r``); las de
        # este analizador solo mueven el bootstrap.
        "seeds": (provenance or {}).get("seeds")
        or [int(seed) + r for r in range(repetitions)],
        "draws": draws,
        "recovery": {
            "enabled": bool(recovery_mode),
            "decision_mode": recovery_mode,
            "recovered": recovered,
        },
        "base_comparison": dict(base_comparison or {"available": False}),
        "base_rep": int(base_rep),
        # De un corpus de R repeticiones se usa siempre la 0 (la de la semilla
        # del corpus publicado); ``base_rep`` dice *qué corpus*, esto dice *qué
        # repetición*, para que el informe diga contra qué se contrastó.
        "base_repetition": int(BASE_REPETITION),
        "targets": list(DEFAULT_TARGETS),
        "classes": list(label_order),
        "generated_at": utc_now(),
        "n_classes_labelled": len(set(labels.values())),
        "groups": groups,
    }


def print_report(report: Mapping[str, Any]) -> None:
    """Resumen legible: acuerdo modal, error de una pasada y ``k`` implícito."""
    engine = report.get("engine") or {}
    print(
        f"[REP-EXT] {report['experiment']} · modelo {report.get('model')} · "
        f"R={report['repetitions']} · semillas {report['seeds']}"
    )
    print(
        f"[REP-EXT] motor: Ollama {engine.get('ollama_version')} · "
        f"digest {engine.get('model_digest')} · {report['dir']}"
    )
    print(
        f"[REP-EXT] {report['n_classes_labelled']} clases etiquetadas · "
        f"{report['draws']} remuestreos"
    )
    recovery = report.get("recovery") or {}
    print(
        "[REP-EXT] recuperación: "
        + (
            f"activa ({recovery.get('decision_mode')}), "
            f"{recovery.get('recovered')} inválidas recuperadas"
            if recovery.get("enabled")
            else "desactivada (las inválidas no cuentan como decisión)"
        )
    )
    header = (
        f"{'grupo':<28}{'n':>5}{'acuerdo':>9}{'acc1':>8}{'sd1':>7}"
        f"{'cov1':>7}{'invál':>7}{'inv':>6}{'k(2pp)':>8}"
    )
    print(header)
    print("-" * len(header))
    for key, group in report["groups"].items():
        single = group["single_run"]
        accuracy = single.get("accuracy", {})
        coverage = single.get("coverage", {}).get("mean")
        implied = group.get("implied_k", {}).get("implied_k", {})
        # Sin ventanas decididas la accuracy no está definida: ``evaluate_records``
        # devuelve 0.0 por comodidad numérica, pero publicar ese 0.0 como
        # «accuracy 0 %» describiría un clasificador que falla cuando en realidad
        # no clasificó nada.
        decided = coverage if coverage else None
        unusable = single.get("unusable_share", {}).get("mean")
        print(
            f"{key:<28}{group['n_windows']:>5}"
            f"{format_metric(group['stability'].get('mean_modal_share'), 9)}"
            f"{format_metric(accuracy.get('mean') if decided else None, 8)}"
            f"{format_metric(accuracy.get('sd') if decided else None, 7)}"
            f"{format_metric(coverage, 7)}"
            f"{format_metric(unusable, 7)}"
            f"{group['n_invalid']:>6}"
            f"{implied.get('2pp') or 0:>8}"
        )
    for key, group in report["groups"].items():
        outcomes = group.get("outcomes") or {}
        shares = outcomes.get("shares") or {}
        if not shares:
            continue
        parts = " · ".join(
            f"{name} {shares.get(name, 0.0):.3f}" for name in OUTCOME_CATEGORIES
        )
        print(
            f"[REP-EXT] desglose ({key}): {parts} · "
            f"acuerdo exacto {outcomes.get('mean_modal_share_full', 0.0):.3f}"
        )
    base = report.get("base_comparison") or {}
    base_rep = int(report.get("base_rep", 1) or 1)
    base_label = "corpus publicado" if base_rep <= 1 else f"corpus de rep{base_rep}"
    if base.get("available"):
        print(
            f"[REP-EXT] rep{base['repetition']} vs {base_label}: "
            f"{base['n_compared']} comparables · prompt idéntico "
            f"{format_metric(base.get('share_same_prompt'), 6)} "
            f"({base.get('n_prompt_compared')}) · mismo estado "
            f"{format_metric(base.get('share_same_status'), 6)} · mismo "
            f"estado+decisión {format_metric(base.get('share_same_output'), 6)} · "
            f"misma decisión (usables) "
            f"{format_metric(base.get('share_same_decision'), 6)} "
            f"({base.get('n_decision_compared')})"
        )
        strict_n = base.get("n_decision_compared_strict")
        if strict_n is not None:
            print(
                "[REP-EXT] pares sin recuperación: "
                f"{format_metric(base.get('share_same_decision_strict'), 6)} "
                f"({strict_n} de {base.get('n_decision_compared')}) · "
                f"recuperadas base {base.get('n_recovered_base')} · "
                f"repetición {base.get('n_recovered_repetition')} · "
                "desacuerdos que tocan una respuesta recuperada "
                f"{base.get('n_discordant_with_recovery')}/{base.get('n_discordant')}"
            )
            if not base.get("strict_stratum_informative"):
                print(
                    "[REP-EXT] aviso: el estrato estricto coincide con el "
                    "conjunto completo (ningún par usable viene de una "
                    "respuesta recuperada): no separa decisión de formato"
                )
        cross = base.get("cross_repetition") or {}
        if cross.get("available"):
            print(
                f"[REP-EXT] control intra-corpus (rep{cross['left']} vs "
                f"rep{cross['right']}, semillas distintas): "
                f"{cross['n_compared']} comparables · mismo estado "
                f"{format_metric(cross.get('share_same_status'), 6)} · mismo "
                f"estado+decisión {format_metric(cross.get('share_same_output'), 6)} "
                f"· misma decisión (usables) "
                f"{format_metric(cross.get('share_same_decision'), 6)} "
                f"({cross.get('n_decision_compared')})"
            )
        provenance = base.get("provenance") or {}
        if provenance.get("available"):
            if provenance.get("identical"):
                print("[REP-EXT] procedencia: motor y configuración idénticos")
            else:
                parts = [
                    f"{key}: {value[0]} → {value[1]}"
                    for key, value in (provenance.get("config") or {}).items()
                ] + [
                    f"{key}: {value[0]} → {value[1]}"
                    for key, value in (provenance.get("engine") or {}).items()
                ]
                print("[REP-EXT] procedencia: " + " · ".join(parts))
        else:
            print(
                "[REP-EXT] procedencia: no disponible — "
                f"{provenance.get('reason', 'sin procedencia del corpus base')}"
            )
        verdict = base.get("verdict") or {}
        if verdict.get("code"):
            print(f"[REP-EXT] veredicto [{verdict['code']}]: {verdict['message']}")
    else:
        print(
            f"[REP-EXT] rep0 vs {base_label}: sin corpus base en el "
            "directorio (no se puede comprobar la reproducibilidad)"
        )
    print(
        "[REP-EXT] 'acuerdo' = proporción modal media entre las ventanas que "
        "respondieron (una ventana sin ninguna repetición usable no tiene acuerdo: "
        "se cuenta en 'sin_uso' del desglose, no como acuerdo 0); "
        "'acc1'/'sd1' = accuracy y su desviación con una sola pasada; "
        "'cov1' = fracción decidida y 'invál' = fracción sin decisión ni "
        "abstención, ambas sobre **todas** las ventanas del grupo "
        "(cov1 + abstención + invál = 1); 'inv' = registros inválidos; "
        "'—' = sin registros decididos (no hay accuracy que promediar); "
        "'k(2pp)' = repeticiones que pediría la ley sd/sqrt(k) para ±2 puntos; "
        "'desglose' = reparto de ventanas por categoría y 'acuerdo exacto' = "
        "acuerdo modal contando la inválida como resultado (una ventana con 1 "
        "válida y 2 inválidas puntúa 1/3, no 1,0)."
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=("dreamt", "physionet"), required=True)
    parser.add_argument("--dir", default=None, help="directorio del corpus")
    parser.add_argument("--model", default=None, help="modelo de Ollama")
    parser.add_argument(
        "--cohort", choices=("pilot", "scale"), default="scale", help="(DREAMT)"
    )
    parser.add_argument("--tag", default=None, help="(PhysioNet) sufijo de la corrida")
    parser.add_argument("--repetitions", type=int, default=1)
    parser.add_argument(
        "--base-rep",
        type=int,
        default=1,
        help=(
            "(DREAMT) corpus de referencia del control de la rep 0: 1 = "
            "publicado de una pasada, R>1 = corpus de repeticiones R (contrasta "
            "dos jobs con la misma semilla)"
        ),
    )
    parser.add_argument("--draws", type=int, default=400)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--output", default=None)
    parser.add_argument(
        "--recovery",
        action="store_true",
        help=(
            "recupera decisión y confianza de las inválidas de formato (misma "
            "recuperación que la evaluación de una pasada)"
        ),
    )
    args = parser.parse_args(argv)

    if args.repetitions < 2:
        raise SystemExit(
            "[REP-EXT] --repetitions debe ser >= 2: con una pasada no hay "
            "varianza de muestreo que medir."
        )
    if args.base_rep < 1:
        raise SystemExit(
            "[REP-EXT] --base-rep debe ser >= 1 (1 = corpus publicado)."
        )
    if args.base_rep == args.repetitions:
        raise SystemExit(
            "[REP-EXT] --base-rep no puede ser igual a --repetitions: el "
            "contraste de la rep 0 se compara consigo mismo."
        )

    if args.experiment == "dreamt":
        output_dir = Path(args.dir) if args.dir else DREAMT_OUTPUT / args.cohort
        if not args.model:
            raise SystemExit("[REP-EXT] DREAMT exige --model.")
        report = analyze_dreamt(
            output_dir,
            args.model,
            args.repetitions,
            args.draws,
            args.seed,
            recovery=bool(args.recovery),
            base_rep=args.base_rep,
        )
        default_output = output_dir / (
            f"repetitions_rep{args.repetitions}_{model_slug(args.model)}"
            + (f"_vs_rep{args.base_rep}" if args.base_rep > 1 else "")
            + ".json"
        )
    else:
        output_dir = Path(args.dir) if args.dir else PHYSIONET_OUTPUT
        report = analyze_physionet(
            output_dir,
            args.model,
            args.tag,
            args.repetitions,
            args.draws,
            args.seed,
            recovery=bool(args.recovery),
        )
        stem = f"_{args.tag}" if args.tag else ""
        default_output = output_dir / (
            f"repetitions{stem}_rep{args.repetitions}.json"
        )

    output = Path(args.output) if args.output else default_output
    atomic_write_json(output, report)
    print_report(report)
    print(f"[REP-EXT] informe: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
