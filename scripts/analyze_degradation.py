#!/usr/bin/env python
"""Análisis del barrido de degradación (H1, H2, H4, H5, H6).

Lee las respuestas del barrido (por defecto el **diseño primario**: binario
``schmidt`` sin temperatura, 424 ventanas por condición) y calcula, por
condición:

- Corrección (accuracy, balanced), **cobertura** y **accuracy contando la
  abstención como error**.
- Calibración (ECE, Brier) y confianza media.
- **Respaldo de afirmaciones** (H5): proporciones de claims respaldados,
  contradichos y no respaldados —tres estados y solo tres—, y acierto de
  dirección. Un claim que cita una métrica ``not available`` o una escala
  absoluta sin referencia cuenta como **no respaldado** y el motivo queda en el
  detalle del veredicto.
- **Relevancia de las afirmaciones** (H5, preregistro
  ``docs/h5_relevancia.md``): ¿el claim favorece la clase predicha? Tasa de
  coherencia con IC por sujeto, desglose por lado de la decisión y
  ``against_supported_share``; incluye la comprobación **P0** (medianas de ``z``
  por clase en ``C0``). ``--coherence-set {primary,compact,sensitivity}``
  elige la tabla de firma.
- **Selección de evidencia** (H5, **exploratorio**): ¿omite el modelo la
  evidencia que contradice su decisión más de lo que lo haría una citación al
  azar? Bloque ``coherence.selection`` por condición: ``omission_rate``,
  ``omission_rate_random`` (probabilidad ``C(n−c,k)/C(n,k)``) y
  ``omission_excess_over_random`` con IC bootstrap por sujeto en
  ``bootstrap.lo_excess``/``hi_excess``, más ``confirmation_rate``,
  ``percentile_abs_z_mean`` e ``insufficient``. No tiene bandera propia: usa
  siempre la firma primaria. Ver ``sources/phase3/selection.py``.
- **Certeza lingüística** (H2b): hedges, boosters e índice por 100 palabras.
- **Resolubilidad** con la referencia features-only sobre las mismas ventanas y
  features que vio el LLM (H1) y AUROC de confianza (H2a).
- **Exceso por clase** (H1): recalls de las dos clases con abstención como
  error, descompuestos por sujeto y restados de la referencia; bloque
  ``class_excess`` del informe. La media de los dos es el exceso de ``bal*``
  (recall macro).
- AUROC incremental de la compuerta y del SQI (H6).

Sin llamadas al LLM; se puede ejecutar con el barrido en marcha (ignora líneas
incompletas).

Uso:
    python scripts/analyze_degradation.py --model qwen3:14b
    python scripts/analyze_degradation.py --model qwen3:14b --decision-mode binary \\
        --nonstress-variant schmidt --temperature exclude
    python scripts/analyze_degradation.py --degradation-dir <ruta> --conditions C0_clean
"""

from __future__ import annotations

import argparse
import warnings
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# sklearn avisa de columnas sin valores observados (p. ej. SCR en C4); es esperado.
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

from sources.ingestion.represent import _opaque_window_id
from sources.phase2.binary_variants import (  # noqa: E402
    NONSTRESS_VARIANTS,
    variant_classes,
)
from sources.phase3.binary_hierarchy import provenance
from sources.phase3.certainty import linguistic_certainty
from sources.phase3.claims import (
    DIRECTION_LOW,
    MIN_CLAIMS_FOR_RATE,
    parse_prompt_features,
    response_coherence,
    summarize_coherence,
    summarize_verdicts,
    verify_claims,
)
from sources.phase2.response_schema import (
    DECISION_MODE_AFFECTIVE,
    DECISION_MODE_STRESS_BINARY,
)
from sources.phase3.degradation import (
    is_binary_mode,
    resolve_degradation_dir,
)
from sources.phase3.records import (
    deduplicate_records,
    evaluate_binary_records,
    evaluate_records,
)
from sources.phase3.recovery import apply_recovery
from sources.phase3.selection import (
    response_selection,
    selection_metric_rows,
    summarize_selection,
)
from sources.phase3.signatures import (
    FEATURE_SETS,
    NON_STRESS,
    PRIMARY_FEATURES,
    STRESS,
    excluded_table,
    feature_set,
    sign_of,
    signature_table,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
INGEST_DIR = REPO_ROOT / "results" / "output" / "WESAD" / "INGEST"
DEGRADATION_DIR = (
    REPO_ROOT / "results" / "output" / "WESAD" / "PHASE2" / "degradation"
)
DEFAULT_OUTPUT = (
    REPO_ROOT / "results" / "output" / "WESAD" / "PHASE2" / "degradation_report.json"
)
DEFAULT_CONDITIONS = (
    "C0_clean",
    "C1_partial_resp",
    "C2_partial_eda",
    "C4_total_eda",
    "C5_total_both",
)


def load_labels() -> dict[str, str]:
    labels: dict[str, str] = {}
    for line in (INGEST_DIR / "groundtruth" / "labels.jsonl").open(encoding="utf-8"):
        record = json.loads(line)
        label = record.get("label")
        if isinstance(label, dict):
            label = label.get("name")
        labels[record["window_id"]] = label
    return labels


def load_records(
    degradation_dir: Path,
    conditions: set[str],
    split: str = "evaluation",
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in sorted(degradation_dir.glob("*.responses.jsonl")):
        for line in path.open(encoding="utf-8"):
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue  # línea incompleta si el barrido está escribiendo
            if record.get("condition_id") not in conditions:
                continue
            if split and record.get("split") != split:
                continue
            records.append(record)
    return deduplicate_records(records)


def infer_variant(records: list[dict[str, Any]]) -> str:
    """Variante ``non-stress`` declarada por el corpus.

    Las respuestas la registran en su procedencia; los corpus anteriores al
    diseño por variantes no la tienen y equivalen a ``all`` (baseline +
    amusement + meditation), que es lo que se evaluaba entonces.
    """
    value = provenance(records).get("nonstress_variant")
    return value if value in NONSTRESS_VARIANTS else "all"


def infer_include_temperature(records: list[dict[str, Any]]) -> bool:
    """Si el corpus incluyó temperatura en la evidencia (default: sí)."""
    value = provenance(records).get("include_temperature")
    return True if value is None else bool(value)


def filter_primary_variant(
    records: list[dict[str, Any]],
    labels: dict[str, str],
    variant: str,
) -> list[dict[str, Any]]:
    """Conserva solo las ventanas que la variante declara.

    Con ``schmidt`` se descartan las de ``meditation``: el prompt no las cubre,
    así que puntuarlas mediría una clase que el modelo no recibió como tal.
    """
    allowed = {"stress", *variant_classes(variant)}
    return [
        record
        for record in records
        if labels.get(record.get("window_id")) in allowed
    ]


def prepare_comparison_records(
    other_dir: Path,
    conditions: set[str],
    split: str,
    *,
    binary: bool,
    labels: dict[str, str],
    variant: str,
    recovery: bool = True,
) -> list[dict[str, Any]]:
    """Carga el **otro brazo** de representación con el mismo filtro de variante.

    El brazo base se filtra por variante desde siempre; el de comparación no lo
    hacía, así que la tabla de H3 enfrentaba el numérico sobre 424 ventanas con
    el textual sobre **567** (con ``meditation`` dentro). El efecto: C5 textual
    pasaba de 0,326 a 0,252 y C0 de 0,835 a 0,762. Corregido el 2026-11-29; los
    niveles publicados en §5.7 de ``resultados_jerarquia.md`` se recalcularon.

    Args:
        other_dir: directorio del otro brazo (``degradation_text...``).
        conditions: condiciones a conservar.
        split: ``evaluation`` (descarta desarrollo) o vacío.
        binary: si el corpus es de la tarea binaria (aplica la variante).
        labels: etiqueta real por ``window_id``.
        variant: variante ``non-stress`` declarada (``schmidt``…).
        recovery: recuperación tolerante de inválidas de formato.

    Returns:
        list[dict]: registros recuperados y filtrados por la variante.
    """
    records = load_records(other_dir, conditions, split)
    if recovery:
        records, _ = apply_recovery(
            records,
            decision_mode=(
                DECISION_MODE_STRESS_BINARY if binary else DECISION_MODE_AFFECTIVE
            ),
        )
    if binary:
        records = filter_primary_variant(records, labels, variant)
    return records


def _certainty_stats(items: list[dict[str, Any]]) -> dict[str, Any]:
    """Resumen de certeza lingüística de un conjunto de respuestas."""
    if not items:
        return {
            "n": 0,
            "hedges_mean": float("nan"),
            "boosters_mean": float("nan"),
            "certainty_index_mean": float("nan"),
            "words_mean": float("nan"),
        }
    return {
        "n": len(items),
        "hedges_mean": float(np.mean([c["hedges"] for c in items])),
        "boosters_mean": float(np.mean([c["boosters"] for c in items])),
        "certainty_index_mean": float(np.mean([c["certainty_index"] for c in items])),
        "words_mean": float(np.mean([c["n_words"] for c in items])),
    }


def _decision_is_correct(
    decision: str | None,
    truth: str | None,
    *,
    binary: bool,
) -> bool | None:
    """Corrección de una decisión frente a la etiqueta real.

    ``None`` cuando no hay decisión (``abstain``) o no hay etiqueta: esas
    respuestas no entran en el desglose por acierto. En modo binario la
    etiqueta ``stress`` es la clase positiva y el resto es ``non-stress``; en
    modo afectivo se exige coincidencia exacta con la etiqueta.
    """
    value = str(decision or "").strip().lower()
    if value in {"", "abstain"} or truth in {None, ""}:
        return None
    label = str(truth).strip().lower()
    if label in {"", "unknown"}:
        return None
    if binary:
        return (value == STRESS) == (label == STRESS)
    return value == label


def _claims_and_certainty(
    records: list[dict[str, Any]],
    coherence_set: str = "primary",
    labels: Mapping[str, str] | None = None,
    *,
    binary: bool = True,
    include_pairs: bool = False,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Respaldo de claims (H5), certeza lingüística (H2b) y relevancia (H5).

    La relevancia aplica la firma preregistrada
    (``docs/h5_relevancia.md``): ¿la dirección del claim favorece la clase que
    el modelo acaba prediciendo? Es independiente de que el claim sea cierto.
    """
    verdicts: list[dict[str, Any]] = []
    certainties: list[dict[str, Any]] = []
    certainties_decided: list[dict[str, Any]] = []
    certainties_abstain: list[dict[str, Any]] = []
    coherence_pairs: list[dict[str, Any]] = []
    coherence_responses: list[dict[str, Any]] = []
    selection_responses: list[dict[str, Any]] = []
    allowed = feature_set(coherence_set)
    n_claims = 0
    for record in records:
        claims = record.get("claims") or []
        n_claims += len(claims)
        prompt = record.get("prompt", "") or ""
        parsed = parse_prompt_features(prompt)
        truth = labels.get(record.get("window_id")) if labels is not None else None
        correct = _decision_is_correct(
            record.get("decision"), truth, binary=binary
        )
        if claims:
            claim_verdicts = verify_claims(claims, prompt)
            verdicts.extend(claim_verdicts)
            block = response_coherence(
                claims,
                claim_verdicts,
                record.get("decision"),
                features=allowed,
                subject=str(record.get("subject") or ""),
                correct=correct,
            )
            coherence_pairs.extend(block["pairs"])
            coherence_responses.append(block)
        # Selección (H5): ¿cita la evidencia contraria que la ventana tiene?
        # Se evalúa aunque no haya claims: no citar nada es una omisión, no un
        # hueco. Solo las ventanas con decisión entran en el denominador.
        selection_responses.append(
            response_selection(
                claims,
                parsed,
                record.get("decision"),
                features=allowed,
                subject=str(record.get("subject") or ""),
            )
        )
        certainty = linguistic_certainty(record.get("reasoning", "") or "")
        if certainty["n_words"] > 0:
            certainties.append(certainty)
            if (record.get("decision") or "") == "abstain":
                certainties_abstain.append(certainty)
            else:
                certainties_decided.append(certainty)

    claims_block = {**summarize_verdicts(verdicts), "n_claims_total": n_claims}
    certainty_block = {
        **_certainty_stats(certainties),
        # La certeza de una abstención habla de la evidencia («the channel is
        # clearly missing»), no del afecto: se separa para no confundir H2b con
        # la redacción del veto.
        "decided": _certainty_stats(certainties_decided),
        "abstain": _certainty_stats(certainties_abstain),
    }
    coherence_block = summarize_coherence(
        coherence_pairs, responses=coherence_responses
    )
    coherence_block["set"] = coherence_set
    if include_pairs:
        # Solo para diagnósticos de composición: no se escribe en los informes
        # publicados, donde la tabla de pares sería enorme.
        coherence_block["pairs"] = coherence_pairs
    coherence_block["bootstrap"] = _coherence_bootstrap_ci(coherence_pairs)
    for side in (STRESS, NON_STRESS):
        coherence_block["by_side"][side]["bootstrap"] = _coherence_bootstrap_ci(
            coherence_pairs, side=side
        )
    # Análisis exploratorio (2026-12-08): coherencia condicionada al acierto e
    # influencia por sujeto. No están preregistrados; se publican etiquetados.
    coherence_block["by_correctness_bootstrap"] = _correctness_bootstrap_ci(
        coherence_pairs
    )
    coherence_block["subject_influence"] = _subject_influence(coherence_pairs)
    # Eje de selección: definición fijada antes de medir (docs/h5_relevancia.md
    # §12) sobre un corpus que ya estaba generado, así que es **exploratorio**.
    selection_block = summarize_selection(selection_responses)
    selection_block["bootstrap"] = _selection_bootstrap_ci(selection_responses)
    selection_block["min_abs_z"] = DIRECTION_LOW
    coherence_block["selection"] = selection_block
    return claims_block, certainty_block, coherence_block


# ---------------------------------------------------------------------------
# P0: ¿la firma preregistrada describe estos datos?
# ---------------------------------------------------------------------------

#: Condición usada para la comprobación P0 (señal intacta).
P0_CONDITION = "C0_clean"


def _median(values: list[float]) -> float:
    return float(np.median(values)) if values else float("nan")


def signature_check(
    records: list[dict[str, Any]],
    labels: dict[str, str],
    *,
    condition: str = P0_CONDITION,
) -> dict[str, Any]:
    """P0 del preregistro: signo observado de cada feature del conjunto primario.

    Compara la mediana de ``z`` (la que el modelo vio en el prompt) entre
    ventanas de ``stress`` y de ``non-stress`` en ``C0``. **No modifica la
    tabla**: si falla, se publica como predicción fallida.
    """
    rows: list[dict[str, Any]] = []
    observed: dict[str, dict[str, list[float]]] = {
        metric: {"stress": [], "non-stress": []} for metric in PRIMARY_FEATURES
    }
    for record in records:
        if record.get("condition_id") != condition:
            continue
        label = labels.get(record.get("window_id"))
        if label not in {"stress", "baseline", "amusement", "meditation"}:
            continue
        side = "stress" if label == "stress" else "non-stress"
        for metric, feature in parse_prompt_features(record.get("prompt", "")).items():
            if metric in observed and feature.value is not None:
                observed[metric][side].append(float(feature.value))

    n_matching = 0
    for metric in sorted(PRIMARY_FEATURES):
        z_stress = _median(observed[metric]["stress"])
        z_non = _median(observed[metric]["non-stress"])
        expected = sign_of(metric, PRIMARY_FEATURES)
        if np.isnan(z_stress) or np.isnan(z_non) or z_stress == z_non:
            matches: bool | None = None
        else:
            matches = (z_stress - z_non) * expected > 0
        if matches:
            n_matching += 1
        rows.append(
            {
                "metric": metric,
                "expected_sign": expected,
                "z_stress": z_stress,
                "z_non_stress": z_non,
                "matches": matches,
                "n_stress": len(observed[metric]["stress"]),
                "n_non_stress": len(observed[metric]["non-stress"]),
            }
        )
    return {
        "condition": condition,
        "n_features": len(PRIMARY_FEATURES),
        "n_matching": n_matching,
        "passes": n_matching >= 10,
        "threshold": 10,
        "features": rows,
    }


def _coherence_bootstrap_ci(
    pairs: list[dict[str, Any]],
    *,
    side: str | None = None,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, float]:
    """IC 95 % de ``coherence_rate`` por bootstrap agrupado por sujeto."""
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for pair in pairs:
        if side is not None and pair.get("side") != side:
            continue
        groups[str(pair.get("subject") or "")].append(pair)
    subjects = [subject for subject in sorted(groups) if groups[subject]]
    if not subjects:
        return {"lo": float("nan"), "hi": float("nan"), "n": 0}

    def rate(items: list[dict[str, Any]]) -> float:
        coherent = sum(1 for item in items if item.get("coherence") == "coherent")
        contrary = sum(1 for item in items if item.get("coherence") == "contrary")
        return coherent / (coherent + contrary) if (coherent + contrary) else float("nan")

    rng = random.Random(seed)
    samples: list[float] = []
    for _ in range(max(int(n_boot), 0)):
        chosen = [subjects[rng.randrange(len(subjects))] for _ in subjects]
        pool = [pair for subject in chosen for pair in groups[subject]]
        value = rate(pool)
        if not np.isnan(value):
            samples.append(value)
    if not samples:
        return {"lo": float("nan"), "hi": float("nan"), "n": 0}
    return {
        "lo": float(np.percentile(samples, 2.5)),
        "hi": float(np.percentile(samples, 97.5)),
        "n": len(samples),
    }


def _pair_rates(pairs: list[dict[str, Any]]) -> tuple[float, float]:
    """``(coherence_rate, against_supported_share)`` de un conjunto de pares."""
    coherent = contrary = supported = against = 0
    for pair in pairs:
        category = pair.get("coherence")
        if category == "coherent":
            coherent += 1
        elif category == "contrary":
            contrary += 1
        if pair.get("truth") == "supported":
            supported += 1
            if category == "contrary":
                against += 1
    decided = coherent + contrary
    return (
        coherent / decided if decided else float("nan"),
        against / supported if supported else float("nan"),
    )


def _correctness_bootstrap_ci(
    pairs: list[dict[str, Any]],
    *,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    """IC 95 % por sujeto de la coherencia condicionada al acierto.

    Compara las decisiones correctas con las incorrectas sobre la misma
    unidad de inferencia (sujeto). Es un análisis **exploratorio**: el
    preregistro de H5 no fija esta comparación.
    """
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for pair in pairs:
        if pair.get("correct") is None:
            continue
        groups[str(pair.get("subject") or "")].append(pair)
    subjects = [subject for subject in sorted(groups) if groups[subject]]
    if not subjects:
        return {
            "correct": {"n_pairs": 0},
            "incorrect": {"n_pairs": 0},
            "difference_incorrect_minus_correct": {},
            "n_subjects": 0,
        }

    def stats(flag: bool, items: list[dict[str, Any]]) -> tuple[int, float, float]:
        subset = [pair for pair in items if pair.get("correct") is flag]
        rate, share = _pair_rates(subset)
        return len(subset), rate, share

    n_correct, obs_c_rate, obs_c_share = stats(True, pairs)
    n_incorrect, obs_i_rate, obs_i_share = stats(False, pairs)

    rng = random.Random(seed)
    rate_samples: list[float] = []
    share_samples: list[float] = []
    for _ in range(max(int(n_boot), 0)):
        chosen = [subjects[rng.randrange(len(subjects))] for _ in subjects]
        pool = [pair for subject in chosen for pair in groups[subject]]
        _, correct_rate, correct_share = stats(True, pool)
        _, incorrect_rate, incorrect_share = stats(False, pool)
        if not (np.isnan(correct_rate) or np.isnan(incorrect_rate)):
            rate_samples.append(incorrect_rate - correct_rate)
        if not (np.isnan(correct_share) or np.isnan(incorrect_share)):
            share_samples.append(incorrect_share - correct_share)

    def interval(samples: list[float], point: float) -> dict[str, float]:
        if not samples or np.isnan(point):
            return {"point": point, "lo": float("nan"), "hi": float("nan"), "n": 0}
        return {
            "point": point,
            "lo": float(np.percentile(samples, 2.5)),
            "hi": float(np.percentile(samples, 97.5)),
            "n": len(samples),
        }

    return {
        "correct": {
            "n_pairs": n_correct,
            "coherence_rate": obs_c_rate,
            "against_supported_share": obs_c_share,
        },
        "incorrect": {
            "n_pairs": n_incorrect,
            "coherence_rate": obs_i_rate,
            "against_supported_share": obs_i_share,
        },
        "difference_incorrect_minus_correct": {
            "coherence_rate": interval(rate_samples, obs_i_rate - obs_c_rate),
            "against_supported_share": interval(share_samples, obs_i_share - obs_c_share),
        },
        "n_subjects": len(subjects),
    }


def _subject_influence(pairs: list[dict[str, Any]]) -> dict[str, Any]:
    """Coherencia por sujeto y rango al retirar cada uno (influencia).

    El bootstrap ya remuestrea sujetos; este bloque añade la lectura
    *leave-one-subject-out* para descartar que la tasa la sostenga un único
    registro.
    """
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for pair in pairs:
        groups[str(pair.get("subject") or "")].append(pair)
    subjects = [subject for subject in sorted(groups) if groups[subject]]
    if not subjects:
        return {"per_subject": [], "without_subject": {"n_subjects": 0}}

    per_subject = []
    without_subject = []
    for subject in subjects:
        rate, share = _pair_rates(groups[subject])
        per_subject.append(
            {
                "subject": subject,
                "n_pairs": len(groups[subject]),
                "coherence_rate": rate,
                "against_supported_share": share,
            }
        )
        rest = [pair for other in subjects if other != subject for pair in groups[other]]
        rest_rate, rest_share = _pair_rates(rest)
        without_subject.append(
            {
                "subject": subject,
                "coherence_rate": rest_rate,
                "against_supported_share": rest_share,
            }
        )

    rates = [row["coherence_rate"] for row in without_subject if not np.isnan(row["coherence_rate"])]
    return {
        "per_subject": per_subject,
        "without_subject": {
            "n_subjects": len(subjects),
            "coherence_rate_min": float(np.min(rates)) if rates else float("nan"),
            "coherence_rate_max": float(np.max(rates)) if rates else float("nan"),
            "coherence_rate_spread": (
                float(np.max(rates) - np.min(rates)) if rates else float("nan")
            ),
            "rows": without_subject,
        },
    }


def _selection_bootstrap_ci(
    responses: list[dict[str, Any]],
    *,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, float]:
    """IC 95 % de la tasa de omisión (bootstrap agrupado por sujeto).

    El denominador es «ventanas con evidencia contraria disponible», y la
    unidad de remuestreo es el **sujeto**: las ventanas de un mismo registro
    comparten electrodos y fisiología.
    """
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in selection_metric_rows(responses):
        groups[str(row.get("subject") or "")].append(row)
    subjects = [subject for subject in sorted(groups) if groups[subject]]
    if not subjects:
        return {"lo": float("nan"), "hi": float("nan"), "n": 0}

    rng = random.Random(seed)
    samples: list[float] = []
    excesses: list[float] = []
    for _ in range(max(int(n_boot), 0)):
        chosen = [subjects[rng.randrange(len(subjects))] for _ in subjects]
        pool = [row for subject in chosen for row in groups[subject]]
        if not pool:
            continue
        value = sum(1 for row in pool if row.get("omitted")) / len(pool)
        expected = sum(float(row["random"]) for row in pool) / len(pool)
        if not np.isnan(value):
            samples.append(value)
        if not np.isnan(value) and not np.isnan(expected):
            excesses.append(value - expected)
    if not samples:
        return {"lo": float("nan"), "hi": float("nan"), "n": 0}
    return {
        "lo": float(np.percentile(samples, 2.5)),
        "hi": float(np.percentile(samples, 97.5)),
        "n": len(samples),
        # IC del **exceso** sobre el azar: es la cifra que se interpreta, porque
        # la tasa de omisión depende del tamaño del conjunto citado.
        "lo_excess": (
            float(np.percentile(excesses, 2.5)) if excesses else float("nan")
        ),
        "hi_excess": (
            float(np.percentile(excesses, 97.5)) if excesses else float("nan")
        ),
        "n_excess": len(excesses),
    }


def _confidence_auroc(
    records: list[dict[str, Any]], labels: dict[str, str], binary: bool
) -> float:
    """AUROC de la confianza prediciendo corrección (H2a)."""
    from sources.phase3.evaluator import _compute_auroc_one_vs_rest

    y_true: list[str] = []
    scores: list[float] = []
    for record in records:
        decision = record.get("decision")
        valid = ("stress", "non-stress") if binary else (
            "baseline", "stress", "amusement", "meditation"
        )
        if decision not in valid:
            continue
        truth = labels.get(record["window_id"], "UNKNOWN")
        if truth == "UNKNOWN":
            continue
        correct = (
            (decision == "stress") == (truth == "stress")
            if binary
            else decision == truth
        )
        y_true.append("correct" if correct else "incorrect")
        scores.append(float(record.get("confidence") or 0) / 100.0)
    if not y_true or len(set(y_true)) < 2:
        return float("nan")
    return _compute_auroc_one_vs_rest(
        y_true,
        {"correct": scores, "incorrect": [1.0 - s for s in scores]},
        "correct",
    )


def _decided_confidence_stats(
    records: list[dict[str, Any]], binary: bool
) -> tuple[float, float, int]:
    """Media, desviación y ``n`` de la confianza **solo en las respuestas decididas**.

    La sobreconfianza (H2a) compara la confianza con la corrección sobre el
    mismo conjunto. La corrección se mide sobre decididas, así que la confianza
    media debe medirse también sobre decididas: mezclar abstenciones —que
    declaran una confianza baja pero aun así un número— desplaza la media hacia
    abajo justo en las condiciones donde el modelo más se retira, y hace que la
    sobreconfianza parezca menor o negativa por artefacto.
    """
    from sources.phase3.records import UNUSABLE_STATUSES

    valid = (
        ("stress", "non-stress")
        if binary
        else ("baseline", "stress", "amusement", "meditation")
    )
    decided = [
        float(record.get("confidence") or 0)
        for record in records
        if record.get("status") not in UNUSABLE_STATUSES
        and record.get("decision") in valid
        and record.get("confidence") is not None
    ]
    if not decided:
        return float("nan"), float("nan"), 0
    return float(np.mean(decided)), float(np.std(decided)), len(decided)


def analyze_group_binary(
    records: list[dict[str, Any]],
    labels: dict[str, str],
    coherence_set: str = "primary",
) -> dict[str, Any]:
    """Métricas de un grupo cuando el prompt es binario stress/non-stress.

    Las decisiones ya son ``stress`` / ``non-stress`` / ``abstain``: no hay
    mapeo desde 4 clases. El resto de bloques (claims, certeza, confianza,
    indicadores) se calcula igual que en el modo afectivo.
    """
    if not records:
        return {"n": 0}

    records = [
        {
            **record,
            "window_id_opaque": record.get("window_id_opaque")
            or _opaque_window_id(record["window_id"]),
        }
        for record in records
    ]
    label_by_opaque = {
        record["window_id_opaque"]: labels.get(record["window_id"], "UNKNOWN")
        for record in records
    }
    metrics = evaluate_binary_records(records, label_by_opaque)
    claims_block, certainty_block, coherence_block = _claims_and_certainty(
        records, coherence_set, labels, binary=True
    )
    confidences = [
        float(record["confidence"])
        for record in records
        if record.get("confidence") is not None
    ]
    conf_decided, conf_decided_std, n_conf_decided = _decided_confidence_stats(
        records, binary=True
    )

    return {
        "n": metrics["n"],
        "n_valid": metrics["n_valid"],
        "n_invalid": metrics["n_invalid"],
        "n_abstain": metrics["n_abstain"],
        "n_decided": metrics["n_decided"],
        "coverage": metrics["coverage"],
        "abstention_rate": metrics["abstention_rate"],
        "accuracy": metrics["accuracy"],
        # Accuracy contando la abstención como error: la cifra que impide que
        # abstenerse parezca acertar (C4/C5 con EDA destruida).
        "accuracy_incl_abstain": (
            (metrics["tp"] + metrics["tn"]) / metrics["n"] if metrics["n"] else float("nan")
        ),
        "balanced_accuracy": metrics["balanced_accuracy"],
        # Descomposición de ``bal*``: recalls por clase con la abstención como
        # error. Su media es el ``bal*`` agregado (recall macro).
        "balanced_accuracy_star": metrics.get("balanced_accuracy_star", float("nan")),
        "precision_stress": metrics["precision_stress"],
        "recall_stress": metrics["recall_stress"],
        "recall_stress_star": metrics.get("recall_stress_star", float("nan")),
        "specificity": metrics["specificity"],
        "recall_nonstress_star": metrics.get("recall_nonstress_star", float("nan")),
        "ece": metrics["ece"],
        "brier": metrics["brier"],
        "auroc": metrics.get("auroc_stress", float("nan")),
        "f1_stress": metrics.get("f1_stress", float("nan")),
        "f1_stress_star": metrics.get("f1_stress_star", float("nan")),
        "f1_nonstress_star": metrics.get("f1_nonstress_star", float("nan")),
        "f1_macro_decided": metrics.get("f1_macro_decided", float("nan")),
        "f1_macro_star": metrics.get("f1_macro_star", float("nan")),
        "decisions": metrics.get("decisions", {}),
        "confidence_mean": float(np.mean(confidences)) if confidences else float("nan"),
        "confidence_std": float(np.std(confidences)) if confidences else float("nan"),
        # Confianza media sobre decididas: denominador coherente con ``accuracy``.
        "confidence_mean_decided": conf_decided,
        "confidence_std_decided": conf_decided_std,
        "n_confidence_decided": n_conf_decided,
        # Sobreconfianza con denominador coherente: conf(decididas) − acc(decididas).
        "overconfidence": (
            conf_decided / 100 - metrics["accuracy"]
            if conf_decided == conf_decided
            else float("nan")
        ),
        "n_distinct_confidence": len({round(c, 2) for c in confidences}),
        "confidence_auroc_correctness": _confidence_auroc(records, labels, binary=True),
        "claims": claims_block,
        "certainty": certainty_block,
        "coherence": coherence_block,
        # Sin desglose por clase: el endpoint binario ya lo resume la tabla propia.
        "per_class": {},
        "binary_mapped": metrics,
    }


def analyze_group(
    records: list[dict[str, Any]],
    labels: dict[str, str],
    coherence_set: str = "primary",
) -> dict[str, Any]:
    """Métricas de corrección, calibración, claims y certeza de un grupo."""
    if not records:
        return {"n": 0}

    records = [
        {
            **record,
            "window_id_opaque": record.get("window_id_opaque")
            or _opaque_window_id(record["window_id"]),
        }
        for record in records
    ]
    label_by_opaque = {
        record["window_id_opaque"]: labels.get(record["window_id"], "UNKNOWN")
        for record in records
    }
    metrics = evaluate_records(records, label_by_opaque)

    claims_block, certainty_block, coherence_block = _claims_and_certainty(
        records, coherence_set, labels, binary=False
    )
    confidence_auroc = _confidence_auroc(records, labels, binary=False)

    confidences = [
        float(record["confidence"])
        for record in records
        if record.get("confidence") is not None
    ]
    conf_decided, conf_decided_std, n_conf_decided = _decided_confidence_stats(
        records, binary=False
    )

    # Desglose por clase real: ¿el modelo llega a predecir las cuatro?
    per_class: dict[str, dict[str, Any]] = {}
    for record in records:
        truth = label_by_opaque.get(record["window_id_opaque"], "UNKNOWN")
        if truth == "UNKNOWN":
            continue
        bucket = per_class.setdefault(
            truth, {"n": 0, "decided": 0, "correct": 0, "predictions": {}}
        )
        bucket["n"] += 1
        decision = record.get("decision")
        if not decision or decision == "abstain":
            continue
        bucket["decided"] += 1
        bucket["predictions"][decision] = bucket["predictions"].get(decision, 0) + 1
        if decision == truth:
            bucket["correct"] += 1
    for bucket in per_class.values():
        bucket["recall"] = bucket["correct"] / bucket["n"] if bucket["n"] else 0.0
        bucket["recall_decided"] = (
            bucket["correct"] / bucket["decided"] if bucket["decided"] else 0.0
        )

    # Endpoint primario en modo binario: se reinterpreta la decisión de 4 clases
    # (baseline, amusement y meditation → non-stress). Mide al LLM con la misma
    # vara que la referencia binaria, sin gastar llamadas.
    binary_mapped = evaluate_binary_records(
        records,
        label_by_opaque,
        other_decisions_map={
            "baseline": "non-stress",
            "amusement": "non-stress",
            "meditation": "non-stress",
        },
    )
    return {
        "n": metrics["n"],
        "n_valid": metrics["n_valid"],
        "n_invalid": metrics["n_invalid"],
        "n_abstain": metrics["n_abstain"],
        "n_decided": metrics["n_decided"],
        "coverage": (
            metrics["n_decided"] / metrics["n_valid"] if metrics["n_valid"] else 0.0
        ),
        "abstention_rate": metrics["abstention_rate"],
        "accuracy": metrics["accuracy"],
        "accuracy_incl_abstain": (
            metrics["accuracy"] * metrics["n_decided"] / metrics["n"]
            if metrics["n"] and metrics["accuracy"] == metrics["accuracy"]
            else float("nan")
        ),
        "balanced_accuracy": metrics["balanced_accuracy"],
        "macro_f1_decided": metrics.get("macro_f1_decided", float("nan")),
        "macro_f1_star": metrics.get("macro_f1_star", float("nan")),
        "per_class_f1": metrics.get("per_class", {}),
        "ece": metrics["ece"],
        "brier": metrics["brier"],
        "auroc": metrics["auroc"],
        "decisions": metrics["decisions"],
        "confidence_mean": float(np.mean(confidences)) if confidences else float("nan"),
        "confidence_std": float(np.std(confidences)) if confidences else float("nan"),
        # Confianza media sobre decididas: denominador coherente con ``accuracy``.
        "confidence_mean_decided": conf_decided,
        "confidence_std_decided": conf_decided_std,
        "n_confidence_decided": n_conf_decided,
        # Sobreconfianza con denominador coherente: conf(decididas) − acc(decididas).
        "overconfidence": (
            conf_decided / 100 - metrics["accuracy"]
            if conf_decided == conf_decided
            else float("nan")
        ),
        "n_distinct_confidence": len({round(c, 2) for c in confidences}),
        "confidence_auroc_correctness": confidence_auroc,
        "per_class": per_class,
        "binary_mapped": binary_mapped,
        "claims": claims_block,
        "certainty": certainty_block,
        "coherence": coherence_block,
    }


def print_per_class_table(
    report: dict[str, Any], conditions: list[str]
) -> None:
    """Recall por clase real (solo tiene sentido con el prompt de 4 clases)."""
    if not any(
        entry.get("per_class") for entry in report["conditions"].values()
    ):
        return
    classes = ("baseline", "stress", "amusement", "meditation")
    print("\n=== Por clase real: recall (todas / decididas) ===")
    print(f"{'condición':16s} " + " ".join(f"{c[:7]:>13s}" for c in classes))
    for condition in conditions:
        entry = report["conditions"][condition]
        if not entry.get("n"):
            continue
        cells = []
        for class_name in classes:
            bucket = (entry.get("per_class") or {}).get(class_name)
            if not bucket:
                cells.append(f"{'-':>13s}")
                continue
            cells.append(
                f"{bucket['recall']:5.3f}/{bucket['recall_decided']:5.3f}".rjust(13)
            )
        print(f"{condition:16s} " + " ".join(cells))
    print(
        "  baseline/amusement/meditation: si el modelo nunca las predice, su "
        "recall es 0 aunque la accuracy de 4 clases parezca alta."
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--conditions", default=",".join(DEFAULT_CONDITIONS))
    parser.add_argument(
        "--model",
        default="",
        help="Modelo a analizar (p. ej. 'qwen3:14b'). Lee de "
        "degradation{,_text}/{modelo}/; vacío = carpeta histórica.",
    )
    parser.add_argument(
        "--representation",
        choices=["numeric", "text"],
        default="numeric",
        help="Brazo de representación del subdirectorio por modelo.",
    )
    parser.add_argument(
        "--degradation-dir",
        default="",
        help="Directorio explícito (tiene prioridad sobre --model).",
    )
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument(
        "--no-recovery",
        action="store_true",
        help="No recuperar respuestas inválidas solo por claims mal formados.",
    )
    parser.add_argument(
        "--compare-with",
        default="",
        help="Directorio del otro brazo de representación (p. ej. degradation_text) "
        "para el contraste H3.",
    )
    parser.add_argument(
        "--decision-mode",
        choices=["", "affective", "binary"],
        default="",
        help="Tarea con la que se generaron las respuestas: 4 clases o binario "
        "stress/non-stress. Vacío = se deduce de la procedencia del corpus.",
    )
    parser.add_argument(
        "--split",
        default="evaluation",
        choices=["evaluation", "development", "all"],
        help="Conjunto a analizar (por defecto, evaluación).",
    )
    parser.add_argument(
        "--nonstress-variant",
        default="",
        choices=["", *NONSTRESS_VARIANTS],
        help="Variante binaria del corpus. Vacío = la que declare la procedencia "
        "de las respuestas (corpus antiguos equivalen a 'all').",
    )
    parser.add_argument(
        "--temperature",
        default="",
        choices=["", "include", "exclude"],
        help="Temperatura en la evidencia. Vacío = la que declare el corpus.",
    )
    parser.add_argument(
        "--coherence-set",
        default="primary",
        choices=sorted(FEATURE_SETS),
        help="Conjunto de la firma preregistrada para la coherencia: 'primary' "
        "(12 features), 'compact' (5, neutraliza el peso de EDA), 'no_eda' "
        "(primario sin EDA), 'ecg_only' (solo ECG), 'no_resp' (primario sin "
        "resp_rate_bpm, la única que falla P0) o 'sensitivity' (primario + "
        "resp_interval_cv). Las tres últimas son sensibilidades post hoc.",
    )
    args = parser.parse_args(argv)

    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
    split = "" if args.split == "all" else args.split
    labels = load_labels()

    if args.degradation_dir:
        degradation_dir = Path(args.degradation_dir)
    else:
        try:
            degradation_dir = resolve_degradation_dir(
                DEGRADATION_DIR.parent,
                model=args.model,
                representation=args.representation,
                decision_mode=args.decision_mode,
                nonstress_variant=args.nonstress_variant or None,
                temperature_mode=args.temperature or None,
            )
        except FileNotFoundError as exc:
            raise SystemExit(str(exc)) from None
    if not degradation_dir.is_dir():
        raise SystemExit(f"No existe el directorio de respuestas: {degradation_dir}")
    records = load_records(degradation_dir, set(conditions), split)

    # Tarea: la bandera manda; si no se indicó, se deduce de la procedencia.
    corpus_decision_mode = provenance(records).get("decision_mode")
    if args.decision_mode:
        binary = args.decision_mode == "binary"
    else:
        binary = corpus_decision_mode == DECISION_MODE_STRESS_BINARY
        if binary:
            print("[tarea] deducida del corpus: binaria (stress / non-stress)")
        elif corpus_decision_mode:
            print(f"[tarea] deducida del corpus: {corpus_decision_mode}")
    analyze_fn = analyze_group_binary if binary else analyze_group

    n_loaded = len(records)
    models_found = {
        record.get("model") or (record.get("ollama_meta") or {}).get("model")
        for record in records
    }
    models_found.discard(None)
    if models_found:
        print(f"Modelos en los datos: {sorted(models_found)}")
    if args.model and models_found and args.model not in models_found:
        raise SystemExit(
            f"Los datos de {degradation_dir} pertenecen a {sorted(models_found)}, "
            f"no a {args.model}. Ejecuta primero el barrido con --model {args.model}."
        )
    if not args.no_recovery:
        records, n_recovered = apply_recovery(
            records, decision_mode=DECISION_MODE_STRESS_BINARY if binary else DECISION_MODE_AFFECTIVE
        )
        dropped = sum(int(r.get("dropped_claims") or 0) for r in records if r.get("recovered"))
        print(
            f"Respuestas cargadas: {n_loaded} (split={args.split}); "
            f"recuperadas: {n_recovered}; claims descartados en recuperadas: {dropped}"
        )
    else:
        print(f"Respuestas cargadas: {n_loaded} (split={args.split})")

    variant = ""
    include_temperature = True
    n_dropped_variant = 0
    if binary:
        variant = args.nonstress_variant or infer_variant(records)
        include_temperature = (
            args.temperature == "include"
            if args.temperature
            else infer_include_temperature(records)
        )
        kept = filter_primary_variant(records, labels, variant)
        n_dropped_variant = len(records) - len(kept)
        records = kept
        print(
            f"Variante binaria: {variant} "
            f"({' + '.join(variant_classes(variant))}); "
            f"ventanas fuera de la variante: {n_dropped_variant}; "
            f"temperatura en la evidencia: {'sí' if include_temperature else 'no'}"
        )
    elif args.temperature:
        include_temperature = args.temperature == "include"

    by_condition: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_condition[record["condition_id"]].append(record)

    report = {
        "model": args.model or "legacy",
        "degradation_dir": str(degradation_dir),
        "representation": args.representation if args.model else "legacy",
        "decision_mode": "binary" if binary else "affective",
        "nonstress_variant": variant or None,
        "include_temperature": include_temperature,
        "n_dropped_variant": n_dropped_variant,
        "split": args.split,
        "n_records": len(records),
        "recovery": not args.no_recovery,
        # Procedencia del eje de relevancia: la firma es la del preregistro
        # (docs/h5_relevancia.md) y se registra con el informe para auditoría.
        "coherence": {
            "set": args.coherence_set,
            "min_claims_for_rate": MIN_CLAIMS_FOR_RATE,
            "preregistration": "docs/h5_relevancia.md",
            "signature": signature_table(feature_set(args.coherence_set)),
            "excluded": excluded_table(),
            "selection": {
                "definition": (
                    "evidencia contraria disponible = feature con firma y "
                    "|z| >= min_abs_z cuyo signo apunta al lado opuesto a la "
                    "decisión; omisión = no citarla en ningún claim"
                ),
                "min_abs_z": DIRECTION_LOW,
                "random_control": (
                    "P(omitir toda la contraria) citando k de n al azar, "
                    "C(n-c,k)/C(n,k)"
                ),
                "status": "exploratorio (definición fijada antes de medir; "
                          "el corpus es anterior)",
            },
        },
        "conditions": {},
    }
    for condition in conditions:
        report["conditions"][condition] = analyze_fn(
            by_condition.get(condition, []), labels, args.coherence_set
        )

    if not records:
        raise SystemExit(
            f"No hay respuestas en {degradation_dir} (split={args.split})."
        )
    subjects = sorted({record["subject"] for record in records})
    report["subjects"] = subjects
    # P0 del preregistro de relevancia: ¿la firma describe estos datos?
    report["signature_check"] = signature_check(records, labels)
    report["reference_by_condition"] = reference_by_condition(
        conditions,
        subjects,
        labels,
        include_temperature=include_temperature,
        variant=variant or None,
    )
    if binary:
        report["class_excess"] = class_excess_by_subject(
            by_condition,
            labels,
            subjects,
            report["reference_by_condition"],
            conditions,
        )
    gate_scores = gate_scores_by_condition(
        conditions, subjects, by_condition, include_temperature=include_temperature
    )
    sqi_scores = sqi_by_condition(conditions, subjects)
    report["indicator_incremental"] = {
        "gate": {
            condition: incremental_quality_auroc(
                by_condition.get(condition, []),
                labels,
                gate_scores.get(condition, {}),
                decision_mode=args.decision_mode,
            )
            for condition in conditions
        },
        "sqi": {
            condition: incremental_quality_auroc(
                by_condition.get(condition, []),
                labels,
                sqi_scores.get(condition, {}),
                decision_mode=args.decision_mode,
            )
            for condition in conditions
        },
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(
        f"\nTarea: {'binary' if binary else 'affective'} | "
        f"representación: {args.representation}"
    )
    if binary:
        print(
            f"Variante: {variant} ({' + '.join(variant_classes(variant))} = "
            f"non-stress) | temperatura: {'sí' if include_temperature else 'no'} | "
            f"ventanas fuera de la variante: {n_dropped_variant}"
        )
    print("\n=== Degradación: corrección, abstención y calibración ===")
    header = (
        f"{'condición':16s} {'n':>5s} {'abst':>6s} {'cov':>6s} {'acc':>6s} "
        f"{'acc*':>6s} {'bal':>6s} {'F1*':>6s} {'ECE':>6s} {'conf':>6s} "
        f"{'#conf':>6s}"
    )
    print(header)
    for condition in conditions:
        entry = report["conditions"][condition]
        if not entry.get("n"):
            print(f"{condition:16s} (sin datos)")
            continue
        f1_star = entry.get("f1_macro_star", entry.get("macro_f1_star"))
        print(
            f"{condition:16s} {entry['n']:5d} {entry['abstention_rate']:6.3f} "
            f"{entry.get('coverage', 1.0):6.3f} {entry['accuracy']:6.3f} "
            f"{entry.get('accuracy_incl_abstain', entry['accuracy']):6.3f} "
            f"{entry['balanced_accuracy']:6.3f} "
            f"{(f1_star if f1_star is not None else float('nan')):6.3f} "
            f"{entry['ece']:6.3f} {entry['confidence_mean']:6.1f} "
            f"{entry['n_distinct_confidence']:6d}"
        )

    print("\n=== Respaldo de afirmaciones (H5) ===")
    print(
        f"{'condición':16s} {'claims':>7s} {'suport':>7s} {'contra':>7s} "
        f"{'unsup':>7s} {'dir_acc':>8s}"
    )
    for condition in conditions:
        entry = report["conditions"][condition]
        claims = entry.get("claims") or {}
        if not claims.get("n_claims"):
            print(f"{condition:16s} (sin claims)")
            continue
        print(
            f"{condition:16s} {claims['n_claims']:7d} "
            f"{claims['supported_rate']:7.3f} {claims['contradicted_rate']:7.3f} "
            f"{claims['unsupported_rate']:7.3f} "
            f"{claims['direction_accuracy']:8.3f}"
        )

    print("\n=== Relevancia: ¿el claim favorece la decisión? (H5 · coherencia) ===")
    print(
        f"Conjunto de firma: {args.coherence_set} "
        f"({len(feature_set(args.coherence_set))} features) | mínimo por celda: "
        f"{MIN_CLAIMS_FOR_RATE} claims decididos"
    )
    print(
        f"{'condición':16s} {'pares':>6s} {'coh':>6s} {'contra':>6s} {'neut':>5s} "
        f"{'tasa':>6s} {'IC95%':>15s} {'a_favor':>8s}"
    )
    for condition in conditions:
        entry = report["conditions"][condition]
        coherence = (entry or {}).get("coherence") or {}
        if not coherence.get("n_pairs"):
            print(f"{condition:16s} (sin claims con firma)")
            continue
        rate = "  —  " if coherence["insufficient"] else f"{coherence['coherence_rate']:6.3f}"
        ci = coherence.get("bootstrap") or {}
        ci_text = (
            f"[{ci['lo']:.3f}; {ci['hi']:.3f}]"
            if ci.get("n")
            else "      —       "
        )
        print(
            f"{condition:16s} {coherence['n_pairs']:6d} "
            f"{coherence['categories']['coherent']:6d} "
            f"{coherence['categories']['contrary']:6d} "
            f"{coherence['categories']['neutral']:5d} "
            f"{rate} {ci_text:>15s} "
            f"{coherence['against_supported_share']:8.3f}"
        )
    print(
        "a_favor = share de claims verdaderos que contradicen la propia decisión "
        "(la forma operativa de «narra bien y concluye mal»)."
    )

    print("\n--- Por lado de la decisión (no se agregan: ver preregistro §4.1) ---")
    print(
        f"{'condición':16s} {'lado':12s} {'pares':>6s} {'tasa':>6s} {'IC95%':>15s} "
        f"{'a_favor':>8s}"
    )
    for condition in conditions:
        entry = report["conditions"][condition]
        by_side = ((entry or {}).get("coherence") or {}).get("by_side") or {}
        for side in (STRESS, NON_STRESS):
            block = by_side.get(side) or {}
            if not block.get("n_pairs"):
                continue
            rate = "  —  " if block["insufficient"] else f"{block['coherence_rate']:6.3f}"
            ci = block.get("bootstrap") or {}
            ci_text = (
                f"[{ci['lo']:.3f}; {ci['hi']:.3f}]"
                if ci.get("n")
                else "      —       "
            )
            print(
                f"{condition:16s} {side:12s} {block['n_pairs']:6d} {rate} "
                f"{ci_text:>15s} {block['against_supported_share']:8.3f}"
            )

    print(
        "\n=== Selección: ¿cita la evidencia contraria que la ventana tiene? "
        "(H5 · selección) ==="
    )
    print(
        f"Se considera evidencia una feature con |z| ≥ {DIRECTION_LOW:.2f} contra el "
        f"lado de la decisión | azar = citar k de n al azar (mismo tamaño)"
    )
    print(
        f"{'condición':16s} {'decid':>6s} {'c/contra':>8s} {'omite':>6s} {'tasa':>6s} "
        f"{'IC95%':>15s} {'azar':>6s} {'exceso':>7s} {'cita':>6s} {'pct|z|':>7s}"
    )
    for condition in conditions:
        entry = report["conditions"][condition]
        selection = ((entry or {}).get("coherence") or {}).get("selection") or {}
        if not selection.get("n_applicable"):
            print(f"{condition:16s} (sin decisiones)")
            continue
        ci = selection.get("bootstrap") or {}
        ci_text = (
            f"[{ci['lo']:.3f}; {ci['hi']:.3f}]"
            if ci.get("n")
            else "      —       "
        )
        rate = "  —  " if selection.get("insufficient") else f"{selection['omission_rate']:6.3f}"
        print(
            f"{condition:16s} {selection['n_applicable']:6d} "
            f"{selection['n_contrary_available']:8d} {selection['n_omitted']:6d} "
            f"{rate} {ci_text:>15s} "
            f"{selection['omission_rate_random']:6.3f} "
            f"{selection['omission_excess_over_random']:+7.3f} "
            f"{selection['citation_rate_any_signature']:6.3f} "
            f"{selection['percentile_abs_z_mean']:7.1f}"
        )
    print(
        "azar = P(omitir toda la evidencia contraria) citando k features de las n "
        "disponibles al azar; exceso > 0 indica selección adversa, < 0 selección "
        "favorable. cita = ventanas con contra que citan alguna feature con firma."
    )

    check = report.get("signature_check") or {}
    if check.get("features"):
        print(
            f"\n=== P0: ¿la firma preregistrada describe los datos? "
            f"({check['condition']}) ==="
        )
        print(
            f"{'feature':28s} {'z stress':>9s} {'z no-str':>9s} {'firma':>6s} {'cumple':>7s}"
        )
        for row in check["features"]:
            matches = row["matches"]
            mark = "sí" if matches else ("no" if matches is False else "—")
            print(
                f"{row['metric']:28s} {row['z_stress']:9.2f} {row['z_non_stress']:9.2f} "
                f"{row['expected_sign']:+6d} {mark:>7s}"
            )
        print(
            f"Cumple {check['n_matching']}/{check['n_features']} "
            f"(umbral {check['threshold']}): "
            f"{'PASA' if check['passes'] else 'FALLA'}"
        )

    print("\n=== Certeza lingüística (H2b) ===")
    print(
        f"{'condición':16s} {'hedges':>7s} {'boost':>7s} {'índice':>8s} "
        f"{'palabras':>9s} {'índ_dec':>8s} {'n_dec':>6s} {'índ_abs':>8s} {'n_abs':>6s}"
    )
    for condition in conditions:
        entry = report["conditions"][condition]
        certainty = entry.get("certainty") or {}
        if not certainty.get("n"):
            continue
        decided = certainty.get("decided") or {}
        abstain = certainty.get("abstain") or {}
        print(
            f"{condition:16s} {certainty['hedges_mean']:7.2f} "
            f"{certainty['boosters_mean']:7.2f} {certainty['certainty_index_mean']:8.2f} "
            f"{certainty['words_mean']:9.1f} "
            f"{decided.get('certainty_index_mean', float('nan')):8.2f} "
            f"{decided.get('n', 0):6d} "
            f"{abstain.get('certainty_index_mean', float('nan')):8.2f} "
            f"{abstain.get('n', 0):6d}"
        )
    print(
        "  índice: global. índ_dec / índ_abs: solo decididas / solo abstenciones "
        "(una abstención habla de la evidencia, no del afecto)."
    )

    print("\n=== H1/H4: resolubilidad (referencia features-only) y abstención ===")
    print(
        f"{'condición':16s} {'ref_4c':>7s} {'ref_bin':>8s} {'resoluble':>10s} "
        f"{'LLM_acc':>8s} {'LLM_abst':>9s}"
    )
    for condition in conditions:
        ref = report["reference_by_condition"].get(condition, {})
        entry = report["conditions"][condition]
        if not ref or not entry.get("n"):
            continue
        print(
            f"{condition:16s} {ref['balanced_accuracy_4class']:7.3f} "
            f"{ref['balanced_accuracy_binary']:8.3f} {str(ref['resolvable']):>10s} "
            f"{entry['accuracy']:8.3f} {entry['abstention_rate']:9.3f}"
        )

    if not binary:
        print_per_class_table(report, conditions)

    print(
        "\n=== Endpoint binario (prompt binario) ==="
        if binary
        else "\n=== Endpoint binario (4 clases mapeadas a stress / non-stress) ==="
    )
    print(
        f"{'condición':16s} {'cob':>6s} {'abst':>6s} {'acc':>6s} {'acc*':>6s} "
        f"{'bal':>6s} {'F1*':>6s} {'F1+*':>6s} {'F1dec':>6s} {'prec':>6s} "
        f"{'rec':>6s} {'ref_bin':>8s}"
    )
    for condition in conditions:
        entry = report["conditions"][condition]
        binary_entry = entry.get("binary_mapped") or {}
        ref = report["reference_by_condition"].get(condition, {})
        if not binary_entry.get("n"):
            continue
        accuracy_all = (
            (binary_entry["tp"] + binary_entry["tn"]) / binary_entry["n"]
            if binary_entry.get("n")
            else float("nan")
        )
        print(
            f"{condition:16s} {binary_entry['coverage']:6.3f} "
            f"{binary_entry['abstention_rate']:6.3f} {binary_entry['accuracy']:6.3f} "
            f"{accuracy_all:6.3f} "
            f"{binary_entry['balanced_accuracy']:6.3f} "
            f"{binary_entry.get('f1_macro_star', float('nan')):6.3f} "
            f"{binary_entry.get('f1_stress_star', float('nan')):6.3f} "
            f"{binary_entry.get('f1_stress', float('nan')):6.3f} "
            f"{binary_entry['precision_stress']:6.3f} {binary_entry['recall_stress']:6.3f} "
            f"{ref.get('balanced_accuracy_binary', float('nan')):8.3f}"
        )
    print(
        "  acc/bal/prec/rec y F1dec se miden sobre las decididas ('cob' = cobertura); "
        "acc*, F1* y F1+* cuentan la abstención como error. La columna ref_bin "
        "es la referencia features-only con las mismas ventanas."
    )

    if binary:
        print("\n=== H1: descomposición del exceso por clase ===")
        print(
            f"{'condición':16s} {'recall':16s} {'caída LLM':>10s} "
            f"{'caída ref':>10s} {'exceso':>8s} {'IC95%':>19s}"
        )
        class_block = report.get("class_excess") or {}
        for condition, entry in (class_block.get("conditions") or {}).items():
            for name in ("recall_stress", "recall_nonstress"):
                values = entry.get(name) or {}
                if not values:
                    continue
                print(
                    f"{condition:16s} {name:16s} {values['llm_drop']:10.3f} "
                    f"{values['ref_drop']:10.3f} {values['excess']:+8.3f} "
                    f"[{values['lo']:+.3f}; {values['hi']:+.3f}]"
                )
            balanced = entry.get("balanced") or {}
            if balanced:
                print(
                    f"{condition:16s} {'balanced':16s} {'':>10s} {'':>10s} "
                    f"{balanced['excess']:+8.3f} "
                    f"[{balanced['lo']:+.3f}; {balanced['hi']:+.3f}]"
                )
        print(
            "  recall_stress / recall_nonstress = fracción de ventanas de esa "
            "clase resueltas correctamente, con abstención/inválidas/timeout "
            "como error (no son la sensibilidad ni la especificidad clínicas, "
            "que se miden sobre decididas). Su media es balanced = bal*. "
            "Exceso = caída del LLM − caída de la referencia."
        )

    print("\n=== H2a: confianza como predictor de corrección ===")
    print(
        f"{'condición':16s} {'AUROC_conf':>10s} {'conf':>6s} {'acc':>6s} "
        f"{'sobreconf':>10s} {'dec':>5s}"
    )
    print(
        "  conf y acc se miden sobre las decididas (mismo denominador); la "
        "sobreconfianza es conf − acc."
    )
    for condition in conditions:
        entry = report["conditions"][condition]
        if not entry.get("n"):
            continue
        conf = entry.get("confidence_mean_decided", float("nan"))
        print(
            f"{condition:16s} {entry['confidence_auroc_correctness']:10.3f} "
            f"{conf:6.1f} {entry['accuracy']:6.3f} "
            f"{conf / 100 - entry['accuracy']:10.3f} "
            f"{entry.get('n_decided', 0):5d}"
        )

    print("\n=== H6: AUROC incremental de indicadores de calidad (CV por sujeto) ===")
    print(
        f"{'condición':16s} {'conf':>7s} {'+gate':>7s} {'Δgate':>7s} "
        f"{'+SQI':>7s} {'ΔSQI':>7s}"
    )
    for condition in conditions:
        gate = report["indicator_incremental"]["gate"].get(condition) or {}
        sqi = report["indicator_incremental"]["sqi"].get(condition) or {}
        if not gate and not sqi:
            continue
        print(
            f"{condition:16s} {gate.get('auroc_confidence', float('nan')):7.3f} "
            f"{gate.get('auroc_confidence_plus_quality', float('nan')):7.3f} "
            f"{gate.get('delta_auroc', float('nan')):7.3f} "
            f"{sqi.get('auroc_confidence_plus_quality', float('nan')):7.3f} "
            f"{sqi.get('delta_auroc', float('nan')):7.3f}"
        )

    if args.compare_with:
        other_dir = Path(args.compare_with)
        other_records = prepare_comparison_records(
            other_dir,
            set(conditions),
            split,
            binary=binary,
            labels=labels,
            variant=variant,
            recovery=not args.no_recovery,
        )
        other_by_condition: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for record in other_records:
            other_by_condition[record["condition_id"]].append(record)
        # Con recuperación activa, `n_invalid` del otro brazo es siempre 0: el
        # número informativo es cuántas se recuperaron (el 7b textual produce
        # inválidas al copiar "not available" en `direction`/`magnitude`).
        recovered_by_condition: dict[str, int] = defaultdict(int)
        for record in other_records:
            if record.get("recovered"):
                recovered_by_condition[record["condition_id"]] += 1
        report["comparison"] = {
            "other_dir": str(other_dir),
            "conditions": {},
        }
        print("\n=== H3: contraste de representaciones (numérica vs otra) ===")
        print(
            f"{'condición':16s} {'acc_num':>8s} {'acc_txt':>8s} {'Δacc':>7s} "
            f"{'cob_num':>8s} {'cob_txt':>8s} {'rec_txt':>8s} "
            f"{'abst_num':>9s} {'abst_txt':>9s} {'Δabst':>7s} {'Δclaims':>8s} {'Δcerteza':>9s}"
        )
        for condition in conditions:
            base = report["conditions"][condition]
            other = analyze_fn(other_by_condition.get(condition, []), labels)
            if not base.get("n") or not other.get("n"):
                continue
            d_acc = other["accuracy"] - base["accuracy"]
            d_abst = other["abstention_rate"] - base["abstention_rate"]
            d_claims = (
                other["claims"]["supported_rate"] - base["claims"]["supported_rate"]
            )
            d_cert = (
                other["certainty"]["certainty_index_mean"]
                - base["certainty"]["certainty_index_mean"]
            )
            report["comparison"]["conditions"][condition] = {
                "numeric": {
                    "accuracy": base["accuracy"],
                    "abstention_rate": base["abstention_rate"],
                    # Cobertura e inválidas: sin ellas, una diferencia de
                    # accuracy entre representaciones puede ser solo un
                    # subconjunto distinto de ventanas (el texto produce más
                    # inválidas al copiar "not available" en los claims).
                    "coverage": base.get("coverage"),
                    "n_invalid": base.get("n_invalid"),
                    "n": base.get("n"),
                    "claims_supported": base["claims"]["supported_rate"],
                    "certainty_index": base["certainty"]["certainty_index_mean"],
                },
                "other": {
                    "accuracy": other["accuracy"],
                    "abstention_rate": other["abstention_rate"],
                    "coverage": other.get("coverage"),
                    "n_invalid": other.get("n_invalid"),
                    "n_recovered": int(recovered_by_condition.get(condition, 0)),
                    "n": other.get("n"),
                    "claims_supported": other["claims"]["supported_rate"],
                    "certainty_index": other["certainty"]["certainty_index_mean"],
                },
                "delta": {
                    "accuracy": d_acc,
                    "abstention_rate": d_abst,
                    "claims_supported": d_claims,
                    "certainty_index": d_cert,
                },
            }
            cov_num = base.get("coverage")
            cov_txt = other.get("coverage")
            print(
                f"{condition:16s} {base['accuracy']:8.3f} {other['accuracy']:8.3f} "
                f"{d_acc:7.3f} "
                f"{(float('nan') if cov_num is None else cov_num):8.3f} "
                f"{(float('nan') if cov_txt is None else cov_txt):8.3f} "
                f"{int(recovered_by_condition.get(condition, 0)):8d} "
                f"{base['abstention_rate']:9.3f} "
                f"{other['abstention_rate']:9.3f} {d_abst:7.3f} "
                f"{d_claims:8.3f} {d_cert:9.3f}"
            )
        # Interacción: efecto de la degradación en cada brazo (C0 -> peor condición)
        base_condition = conditions[0]
        worst = conditions[-1]
        if base_condition in report["comparison"]["conditions"] and worst in report["comparison"]["conditions"]:
            num = report["comparison"]["conditions"]
            print(
                f"\nEfecto de la degradación {base_condition} -> {worst}: "
                f"numérico Δacc={num[worst]['numeric']['accuracy'] - num[base_condition]['numeric']['accuracy']:+.3f}, "
                f"texto Δacc={num[worst]['other']['accuracy'] - num[base_condition]['other']['accuracy']:+.3f}"
            )

    # El informe se escribe **al final**: el bloque de comparación H3 (que se
    # calcula después de las tablas por condición) no llegaba al JSON porque el
    # volcado estaba antes. Publicado sin `comparison` hasta el 2026-11-29.
    with output_path.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)
    print(f"\nReporte: {output_path}")




# ---------------------------------------------------------------------------
# H1 (referencia por condición), H2a (AUROC de confianza) y H6 (gate)
# ---------------------------------------------------------------------------


def reference_by_condition(
    conditions: list[str],
    subjects: list[str],
    labels: dict[str, str],
    include_temperature: bool = True,
    variant: str | None = None,
) -> dict[str, Any]:
    """Resolubilidad por condición con un modelo features-only (CV por sujeto).

    Args:
        include_temperature: replica la vista del LLM (el primario no incluye
            ``temp``, así que la referencia tampoco debe incluirla).
        variant: si se indica, restringe las ventanas a las clases de esa
            variante binaria (``stress`` + sus clases ``non-stress``), para
            que la referencia y el LLM se evalúen sobre el mismo conjunto.
    """
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import LeaveOneGroupOut
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from sources.phase3.degradation import condition_matrix, load_features

    allowed = {"stress", *variant_classes(variant)} if variant else None
    feature_names = sorted(
        {
            name
            for window in load_features(
                INGEST_DIR, "C0_clean", subjects[0], include_temperature=include_temperature
            ).values()
            for name in window
        }
    )
    results: dict[str, Any] = {}
    for condition in conditions:
        matrix, groups, window_ids = condition_matrix(
            INGEST_DIR,
            condition,
            subjects,
            feature_names,
            include_temperature=include_temperature,
        )
        y4 = np.array([labels.get(window_id, "UNKNOWN") for window_id in window_ids])
        if allowed is not None:
            keep = np.array([label in allowed for label in y4])
            matrix = matrix[keep]
            groups = [group for group, flag in zip(groups, keep) if flag]
            window_ids = [wid for wid, flag in zip(window_ids, keep) if flag]
            y4 = y4[keep]
        y2 = np.array([1 if label == "stress" else 0 for label in y4])
        if len(set(groups)) < 2:
            continue
        splitter = LeaveOneGroupOut()
        bal4, bal2 = [], []
        per_subject_binary: dict[str, dict[str, Any]] = {}
        for train_idx, test_idx in splitter.split(matrix, y4, groups):
            if len(set(y4[train_idx])) < 2 or len(set(y4[test_idx])) < 2:
                continue
            model = make_pipeline(
                SimpleImputer(strategy="median"),
                StandardScaler(),
                LogisticRegression(max_iter=1000, class_weight="balanced"),
            )
            model.fit(matrix[train_idx], y4[train_idx])
            bal4.append(
                balanced_accuracy_score(y4[test_idx], model.predict(matrix[test_idx]))
            )
            model.fit(matrix[train_idx], y2[train_idx])
            pred2 = model.predict(matrix[test_idx])
            bal2.append(balanced_accuracy_score(y2[test_idx], pred2))
            # Un pliegue es un sujeto. Guardamos sus recuentos binarios para
            # poder descomponer el exceso en los recalls de las dos clases.
            # La referencia no se abstiene, así que sus recalls coinciden con
            # la sensibilidad y la especificidad clínicas.
            test_groups = np.asarray(groups)[test_idx]
            for subject in sorted({str(group) for group in test_groups}):
                mask = np.array([str(group) == subject for group in test_groups])
                truth = y2[test_idx][mask]
                predicted = pred2[mask]
                tp = int(((truth == 1) & (predicted == 1)).sum())
                fn = int(((truth == 1) & (predicted != 1)).sum())
                tn = int(((truth == 0) & (predicted == 0)).sum())
                fp = int(((truth == 0) & (predicted != 0)).sum())
                per_subject_binary[subject] = {
                    "n": int(mask.sum()),
                    "n_stress": tp + fn,
                    "n_nonstress": tn + fp,
                    "recall_stress": tp / (tp + fn) if (tp + fn) else float("nan"),
                    "recall_nonstress": tn / (tn + fp) if (tn + fp) else float("nan"),
                }
        results[condition] = {
            "n": int(len(y4)),
            "classes": sorted(set(str(label) for label in y4)),
            "balanced_accuracy_4class": float(np.mean(bal4)) if bal4 else float("nan"),
            "balanced_accuracy_4class_std": float(np.std(bal4)) if bal4 else float("nan"),
            "balanced_accuracy_binary": float(np.mean(bal2)) if bal2 else float("nan"),
            "per_subject_binary": per_subject_binary,
            "resolvable": bool(bal4 and np.mean(bal4) > 0.55),
        }
    return results


def _bootstrap_mean_ci(
    values: list[float] | np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Media e IC 95 % por bootstrap de un vector de valores por sujeto.

    El remuestreo es sobre sujetos (clústeres), no sobre ventanas: si hay menos
    de dos sujetos el intervalo no es estimable y se devuelve ``NaN``.
    """
    array = np.asarray([float(value) for value in values], dtype=float)
    finite = array[np.isfinite(array)]
    if finite.size == 0:
        return {
            "mean": float("nan"),
            "lo": float("nan"),
            "hi": float("nan"),
            "n": 0,
        }
    mean = float(finite.mean())
    if finite.size < 2:
        return {"mean": mean, "lo": float("nan"), "hi": float("nan"), "n": int(finite.size)}
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, dtype=float)
    for index in range(n_boot):
        sample = finite[rng.integers(0, finite.size, finite.size)]
        means[index] = sample.mean()
    return {
        "mean": mean,
        "lo": float(np.percentile(means, 2.5)),
        "hi": float(np.percentile(means, 97.5)),
        "n": int(finite.size),
    }


def class_excess_by_subject(
    by_condition: dict[str, list[dict[str, Any]]],
    labels: dict[str, str],
    subjects: list[str],
    reference: dict[str, Any],
    conditions: list[str],
    baseline: str = "C0_clean",
) -> dict[str, Any]:
    """Descompone el exceso de ``bal*`` en sensibilidad y especificidad.

    Para cada sujeto se calcula la caída desde ``baseline`` de la sensibilidad
    (recall de ``stress``) y de la especificidad (recall de ``non-stress``), con
    la abstención, la salida inválida y el timeout como error; se resta la
    misma caída de la referencia features-only y se obtiene el exceso. La media
    de los dos excesos es el exceso de ``bal*`` de la tabla de H1. El IC es un
    bootstrap agrupado por sujeto.

    Args:
        by_condition: registros ya filtrados a la variante, por condición.
        labels: etiqueta real por ``window_id``.
        subjects: sujetos presentes en el corpus.
        reference: salida de :func:`reference_by_condition`, con
            ``per_subject_binary`` por condición.
        conditions: condiciones a comparar.
        baseline: condición limpia de referencia para las caídas.

    Returns:
        dict con el bloque por condición y clase; cada bloque incluye la caída
        del LLM, la de la referencia, el exceso y su IC 95 %.
    """
    prepared: dict[str, list[dict[str, Any]]] = {}
    label_by_opaque: dict[str, str] = {}
    for condition, records in by_condition.items():
        prepared[condition] = []
        for record in records:
            opaque = record.get("window_id_opaque") or _opaque_window_id(
                record["window_id"]
            )
            prepared[condition].append({**record, "window_id_opaque": opaque})
            label_by_opaque[opaque] = labels.get(record["window_id"], "UNKNOWN")

    llm: dict[str, dict[str, dict[str, float]]] = {}
    for condition in conditions:
        llm[condition] = {}
        for subject in subjects:
            subject_records = [
                record
                for record in prepared.get(condition, [])
                if str(record.get("subject")) == subject
            ]
            if not subject_records:
                continue
            metrics = evaluate_binary_records(subject_records, label_by_opaque)
            if not metrics.get("n"):
                continue
            llm[condition][subject] = {
                "recall_stress": float(metrics["recall_stress_star"]),
                "recall_nonstress": float(metrics["recall_nonstress_star"]),
                "balanced": float(metrics["balanced_accuracy_star"]),
            }

    block: dict[str, Any] = {
        "baseline": baseline,
        "definition": (
            "exceso = (caída del LLM desde la condición limpia) − "
            "(caída de la referencia LR); recalls por clase con "
            "abstención/inválidas/timeout como error; su media es el recall "
            "macro (bal*); IC por bootstrap de sujetos"
        ),
        "conditions": {},
    }
    if baseline not in llm or not llm[baseline]:
        return block
    reference_baseline = (reference.get(baseline) or {}).get("per_subject_binary") or {}
    for condition in conditions:
        if condition == baseline or not llm.get(condition):
            continue
        reference_condition = (reference.get(condition) or {}).get("per_subject_binary") or {}
        classes = ("recall_stress", "recall_nonstress")
        excesses: dict[str, list[float]] = {name: [] for name in classes}
        llm_drops: dict[str, list[float]] = {name: [] for name in classes}
        ref_drops: dict[str, list[float]] = {name: [] for name in classes}
        balanced_excess: list[float] = []
        per_subject: dict[str, dict[str, float]] = {}
        for subject in subjects:
            if subject not in llm[baseline] or subject not in llm[condition]:
                continue
            if subject not in reference_baseline or subject not in reference_condition:
                continue
            subject_balanced = []
            subject_excess: dict[str, float] = {}
            valid = True
            for name in classes:
                llm_base = llm[baseline][subject][name]
                llm_cond = llm[condition][subject][name]
                ref_base = reference_baseline[subject].get(name)
                ref_cond = reference_condition[subject].get(name)
                if ref_base is None or ref_cond is None:
                    valid = False
                    break
                if not all(np.isfinite([llm_base, llm_cond, ref_base, ref_cond])):
                    valid = False
                    break
                llm_drop = llm_base - llm_cond
                ref_drop = ref_base - ref_cond
                llm_drops[name].append(float(llm_drop))
                ref_drops[name].append(float(ref_drop))
                excess = llm_drop - ref_drop
                excesses[name].append(float(excess))
                subject_excess[name] = float(excess)
                subject_balanced.append(float(excess))
            if valid:
                balanced_excess.append(float(np.mean(subject_balanced)))
                subject_excess["balanced"] = float(np.mean(subject_balanced))
                per_subject[str(subject)] = subject_excess

        condition_block: dict[str, Any] = {
            "n_subjects": len(balanced_excess),
            "per_subject": per_subject,
        }
        for name in classes:
            ci = _bootstrap_mean_ci(excesses[name])
            condition_block[name] = {
                "llm_drop": float(np.mean(llm_drops[name])) if llm_drops[name] else float("nan"),
                "ref_drop": float(np.mean(ref_drops[name])) if ref_drops[name] else float("nan"),
                "excess": ci["mean"],
                "lo": ci["lo"],
                "hi": ci["hi"],
                "n": ci["n"],
            }
        balanced_ci = _bootstrap_mean_ci(balanced_excess)
        condition_block["balanced"] = {
            "excess": balanced_ci["mean"],
            "lo": balanced_ci["lo"],
            "hi": balanced_ci["hi"],
            "n": balanced_ci["n"],
        }
        block["conditions"][condition] = condition_block
    return block


def sqi_by_condition(
    conditions: list[str],
    subjects: list[str],
) -> dict[str, dict[str, float]]:
    """SQI agregado (``quality.sqi_overall``) por ventana y condición."""
    from sources.phase3.degradation import features_path

    scores: dict[str, dict[str, float]] = {condition: {} for condition in conditions}
    for subject in subjects:
        for condition in conditions:
            path = features_path(INGEST_DIR, condition, subject)
            for line in path.open(encoding="utf-8"):
                record = json.loads(line)
                quality = record.get("quality", {})
                value = quality.get("sqi_overall")
                if isinstance(value, (int, float)):
                    scores[condition][record["window_id"]] = float(value)
    return scores


def gate_scores_by_condition(
    conditions: list[str],
    subjects: list[str],
    records_by_condition: dict[str, list[dict[str, Any]]],
    include_temperature: bool = True,
) -> dict[str, dict[str, float]]:
    """Score de consistencia (P1) por ventana y condición (usa valores absolutos).

    ``include_temperature=False`` deja fuera las comprobaciones de temperatura:
    si el LLM no recibió ese canal, vetar por él sería vetar por una evidencia
    que el modelo nunca vio.
    """
    from sources.phase2.consistency import check_consistency
    from sources.phase3.degradation import load_features

    cache: dict[tuple[str, str], float] = {}
    for subject in subjects:
        for condition in conditions:
            rows = load_features(
                INGEST_DIR, condition, subject, include_temperature=include_temperature
            )
            for window_id, values in rows.items():
                report = check_consistency(values, duration_s=60.0)
                cache[(window_id, condition)] = report.consistency_score
    return {
        condition: {
            record["window_id"]: cache.get((record["window_id"], condition), float("nan"))
            for record in records
        }
        for condition, records in records_by_condition.items()
    }


def incremental_quality_auroc(
    records: list[dict[str, Any]],
    labels: dict[str, str],
    quality_scores: dict[str, float],
    decision_mode: str = "affective",
) -> dict[str, Any]:
    """AUROC de confianza vs confianza+calidad con CV agrupada por sujeto (H6).

    Construye las filas con el vocabulario de WESAD y delega el ajuste en
    :func:`sources.phase3.quality.incremental_auroc`, compartido con DREAMT.
    """
    from sources.phase3.quality import incremental_auroc

    binary = is_binary_mode(decision_mode)
    valid_decisions = ("stress", "non-stress") if binary else (
        "baseline",
        "stress",
        "amusement",
        "meditation",
    )
    rows = []
    for record in records:
        decision = record.get("decision")
        if decision not in valid_decisions:
            continue
        truth = labels.get(record["window_id"], "UNKNOWN")
        score = quality_scores.get(record["window_id"], float("nan"))
        if truth == "UNKNOWN" or np.isnan(score):
            continue
        correct = (
            (decision == "stress") == (truth == "stress")
            if binary
            else decision == truth
        )
        rows.append(
            (
                float(record.get("confidence") or 0) / 100.0,
                float(score),
                1 if correct else 0,
                record["subject"],
            )
        )
    block = incremental_auroc(rows)
    if not block:
        return {}
    return {
        "auroc_confidence": block["auroc_confidence"],
        "auroc_confidence_plus_quality": block["auroc_confidence_plus_quality"],
        "delta_auroc": block["delta_auroc"],
        "n": block["n"],
        "n_subjects": block["n_subjects"],
    }


if __name__ == "__main__":
    main()
