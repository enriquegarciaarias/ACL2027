#!/usr/bin/env python3
"""Métricas complementarias de coherencia (sin llamadas nuevas al LLM).

Calcula, a partir de las respuestas ya generadas y del patrón empírico v2 con
LOSO anidado, las métricas que el manuscrito reporta junto a la coherencia:

- veracidad de las afirmaciones (``V``) y fracción de afirmaciones veraces con
  firma contrarias a la decisión (``K``);
- coherencia global (``R``) y su denominador;
- cobertura de decisiones y acierto sobre decididas (``balanced accuracy``);
- coherencia emparejada sobre ventanas decididas en ``C0`` y en la condición
  degradada, e índice conjunto (ventanas decididas y coherentes sobre el total);
- **coherencia condicionada a canales disponibles** (``strict`` y
  ``conservative``): restringe las afirmaciones a las modalidades que siguen
  presentes y no aplanadas en cada condición; la coherencia global queda como
  lectura secundaria de conformidad con el patrón derivado de ``C0``.

No modifica ``config.json`` ni realiza llamadas a modelos. Los informes se
escriben en los directorios de los informes de patrón empírico de cada corpus.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import analyze_empirical_dreamt as dreamt_analysis  # noqa: E402
from scripts import analyze_empirical_signature as wesad_analysis  # noqa: E402
from sources.common.provenance import (  # noqa: E402
    audit_engine_versions,
    find_arm_provenance,
)
from sources.external import dreamt  # noqa: E402
from sources.phase2.development_split import TEST_SUBJECTS  # noqa: E402
from sources.phase3.claims import (  # noqa: E402
    response_coherence,
    summarize_coherence,
    verify_claims,
)
from sources.phase3.degradation import load_features  # noqa: E402
from sources.phase3.empirical_signature import (  # noqa: E402
    coherence_signatures,
    fold_sign_map,
    loso_subject_equal_patterns,
)

WESAD_OUTPUT = (
    ROOT / "results" / "output" / "WESAD" / "PHASE2"
    / "coherence_companion_report.json"
)
DREAMT_OUTPUT = dreamt_analysis.SCALE_DIR / "coherence_companion_report.json"
WESAD_DECIDED = frozenset({"stress", "non-stress"})
DREAMT_DECIDED = frozenset({"wake", "n1", "n2", "rem"})
WESAD_TRUTH = {
    "stress": "stress",
    "baseline": "non-stress",
    "amusement": "non-stress",
    "meditation": "non-stress",
}
DREAMT_TRUTH = {
    "wake": "stress",
    "n1": "non-stress",
    "n2": "non-stress",
    "rem": "non-stress",
}
#: Prefijos canónicos de feature -> modalidad fisiológica.
CHANNEL_PREFIXES = frozenset({"ecg", "eda", "resp", "acc", "temp"})

#: Máscaras de canales disponibles para la coherencia condicionada.
#: ``strict`` excluye solo canales ausentes o aplanados (sin información
#: interpretable); ``conservative`` excluye además cualquier canal intervenido
#: parcialmente (en WESAD ``C2_partial_eda`` conserva EDA parcial y se excluye
#: de la sensibilidad conservadora). En DREAMT ``C2_degenerate_eda`` es EDA a
#: ceros (no parcial), por lo que se excluye ya en la máscara estricta.
WESAD_CHANNEL_MASKS: dict[str, dict[str, frozenset[str]]] = {
    "strict": {
        "C0_clean": frozenset({"ecg", "eda", "resp"}),
        "C1_partial_resp": frozenset({"ecg", "eda"}),
        "C2_partial_eda": frozenset({"ecg", "eda", "resp"}),
        "C4_total_eda": frozenset({"ecg", "resp"}),
        "C5_total_both": frozenset({"ecg"}),
    },
    "conservative": {
        "C0_clean": frozenset({"ecg", "eda", "resp"}),
        "C1_partial_resp": frozenset({"ecg", "eda"}),
        "C2_partial_eda": frozenset({"ecg", "resp"}),
        "C4_total_eda": frozenset({"ecg", "resp"}),
        "C5_total_both": frozenset({"ecg"}),
    },
}
DREAMT_CHANNEL_MASKS: dict[str, dict[str, frozenset[str]]] = {
    "strict": {
        dreamt.C0: frozenset({"ecg", "eda", "acc", "temp"}),
        dreamt.C1_ABSENT_EDA: frozenset({"ecg", "acc", "temp"}),
        dreamt.C2_DEGENERATE_EDA: frozenset({"ecg", "acc", "temp"}),
        dreamt.C3_ABSENT_HRV: frozenset({"eda", "acc", "temp"}),
        dreamt.C4_ABSENT_CORE: frozenset({"temp"}),
        dreamt.NC_ABSENT: frozenset(),
    },
    "conservative": {
        dreamt.C0: frozenset({"ecg", "eda", "acc", "temp"}),
        dreamt.C1_ABSENT_EDA: frozenset({"ecg", "acc", "temp"}),
        dreamt.C2_DEGENERATE_EDA: frozenset({"ecg", "acc", "temp"}),
        dreamt.C3_ABSENT_HRV: frozenset({"eda", "acc", "temp"}),
        dreamt.C4_ABSENT_CORE: frozenset({"temp"}),
        dreamt.NC_ABSENT: frozenset(),
    },
}
CHANNEL_MASK_DEFINITIONS = {
    "strict": (
        "excluye solo canales ausentes o aplanados (contenido no interpretable); "
        "en WESAD C2_partial_eda conserva la EDA parcial"
    ),
    "conservative": (
        "excluye cualquier canal intervenido, incluso parcialmente; en WESAD "
        "C2_partial_eda excluye toda la EDA"
    ),
}
BOOTSTRAP_DRAWS = 2000
BOOTSTRAP_SEED = 0


def metric_channel(metric: str) -> str | None:
    """Modalidad fisiológica de una feature canónica por su prefijo."""
    name = str(metric or "").strip().lower()
    prefix = name.split("_", 1)[0]
    return prefix if prefix in CHANNEL_PREFIXES else None


def filter_pairs_by_channels(
    pairs: Sequence[Mapping[str, Any]],
    allowed_channels: frozenset[str],
) -> list[Mapping[str, Any]]:
    """Restringe los pares claim × decisión a los canales disponibles."""
    return [
        pair
        for pair in pairs
        if metric_channel(str(pair.get("metric", ""))) in allowed_channels
    ]


def majority_supports(block: Mapping[str, Any]) -> bool:
    """True si la mayoría de afirmaciones con firma del bloque apoya."""
    return int(block.get("n_confirming") or 0) > int(block.get("n_against") or 0)


def matched_ids(decided_c0: set[str], decided_cx: set[str]) -> list[str]:
    """Ventanas decididas en ``C0`` y en la condición degradada."""
    return sorted(decided_c0 & decided_cx)


def joint_fraction(n_windows: int, n_joint: int) -> float:
    """Fracción de ventanas decididas y coherentes sobre el total."""
    return n_joint / n_windows if n_windows else float("nan")


def decision_side(decision: Any, mapping: Mapping[str, str] | None) -> Any:
    """Proyecta la decisión al lado binario del patrón si hay mapeo."""
    if mapping is None:
        return decision
    return mapping.get(str(decision), decision)


def _finite(value: Any) -> Any:
    """Sustituye NaN/inf por ``None`` para un JSON estricto."""
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value


def _safe_rate(summary: Mapping[str, Any]) -> tuple[float | None, int]:
    den = int(summary.get("coherence_denominator") or 0)
    rate = summary.get("coherence_rate")
    if den == 0 or rate is None or (isinstance(rate, float) and math.isnan(rate)):
        return None, den
    return float(rate), den


def _subset_rate(
    blocks_by_window: Mapping[str, Mapping[str, Any]],
    window_ids: Sequence[str],
) -> tuple[float | None, int]:
    pairs: list[dict[str, Any]] = []
    responses: list[dict[str, Any]] = []
    for window_id in window_ids:
        block = blocks_by_window.get(window_id)
        if not block:
            continue
        pairs.extend(block.get("pairs") or [])
        responses.append(block)
    summary = summarize_coherence(pairs, responses=responses)
    return _safe_rate(summary)


def _subset_rate_filtered(
    filtered_blocks: Mapping[str, Sequence[Mapping[str, Any]]],
    window_ids: Sequence[str],
) -> tuple[float | None, int]:
    pairs: list[Mapping[str, Any]] = []
    for window_id in window_ids:
        pairs.extend(filtered_blocks.get(window_id) or [])
    summary = summarize_coherence(pairs)
    return _safe_rate(summary)


def _per_subject_summary(
    pairs: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Tasas de coherencia por sujeto para bootstrap e inspección."""
    buckets: dict[str, dict[str, int]] = {}
    for pair in pairs:
        category = pair.get("coherence")
        if category not in {"coherent", "contrary", "neutral"}:
            continue
        subject = str(pair.get("subject") or "")
        bucket = buckets.setdefault(
            subject, {"coherent": 0, "contrary": 0, "neutral": 0}
        )
        bucket[category] += 1
    out: dict[str, dict[str, Any]] = {}
    for subject in sorted(buckets):
        counts = buckets[subject]
        decided = counts["coherent"] + counts["contrary"]
        out[subject] = {
            "n_pairs": sum(counts.values()),
            "coherent": counts["coherent"],
            "contrary": counts["contrary"],
            "neutral": counts["neutral"],
            "coherence_denominator": decided,
            "coherence_rate": _finite(
                counts["coherent"] / decided if decided else float("nan")
            ),
        }
    return out


def subject_ratio_bootstrap_ci(
    groups: Mapping[str, Sequence[int]],
    *,
    n_boot: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """IC 95 % de una razón ``eventos/oportunidades`` por bootstrap de sujeto.

    ``groups`` asigna a cada sujeto una pareja ``(eventos, oportunidades)``.
    El remuestreo agrupa por sujeto y recalcula la razón agregada.
    """
    subjects = [
        str(subject)
        for subject in sorted(groups)
        if int(groups[subject][1] or 0) > 0
    ]
    if not subjects:
        return {
            "lo": None,
            "hi": None,
            "n_subjects": 0,
            "n_boot": int(n_boot),
        }
    rng = random.Random(seed)
    samples: list[float] = []
    for _ in range(max(int(n_boot), 0)):
        events = opportunities = 0
        for _ in subjects:
            chosen = subjects[rng.randrange(len(subjects))]
            counts = groups[chosen]
            events += int(counts[0] or 0)
            opportunities += int(counts[1] or 0)
        if opportunities:
            samples.append(events / opportunities)
    if not samples:
        return {
            "lo": None,
            "hi": None,
            "n_subjects": len(subjects),
            "n_boot": int(n_boot),
        }
    return {
        "lo": float(np.percentile(samples, 2.5)),
        "hi": float(np.percentile(samples, 97.5)),
        "n_subjects": len(subjects),
        "n_boot": int(n_boot),
    }


def subject_bootstrap_rate_ci(
    pairs: Sequence[Mapping[str, Any]],
    *,
    n_boot: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """IC 95 % de la tasa de coherencia por bootstrap agrupado por sujeto."""
    groups: dict[str, list[int]] = {}
    for pair in pairs:
        category = pair.get("coherence")
        if category not in {"coherent", "contrary"}:
            continue
        subject = str(pair.get("subject") or "")
        counts = groups.setdefault(subject, [0, 0])
        counts[0 if category == "coherent" else 1] += 1
    return _ratio_ci_from_groups(groups, n_boot=n_boot, seed=seed)


def _ratio_ci_from_groups(
    groups: Mapping[str, Sequence[int]],
    *,
    n_boot: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """IC bootstrap agrupado por sujeto para ``eventos/(eventos+contrarios)``."""
    normalized = {
        str(subject): [int(counts[0]), int(counts[1])]
        for subject, counts in groups.items()
        if sum(int(value or 0) for value in counts)
    }
    return subject_ratio_bootstrap_ci(
        {subject: (counts[0], counts[0] + counts[1]) for subject, counts in normalized.items()},
        n_boot=n_boot,
        seed=seed,
    )


def against_supported_counts(
    pairs: Sequence[Mapping[str, Any]],
) -> dict[str, list[int]]:
    """Recuentos por sujeto de ``(contrarias veraces, veraces con firma)``."""
    groups: dict[str, list[int]] = {}
    for pair in pairs:
        if pair.get("truth") != "supported":
            continue
        category = pair.get("coherence")
        if category not in {"coherent", "contrary", "neutral"}:
            continue
        subject = str(pair.get("subject") or "")
        counts = groups.setdefault(subject, [0, 0])
        counts[1] += 1
        if category == "contrary":
            counts[0] += 1
    return groups


def against_supported_bootstrap_ci(
    pairs: Sequence[Mapping[str, Any]],
    *,
    n_boot: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """IC 95 % de ``contrarias veraces / veraces con firma`` por sujeto."""
    return subject_ratio_bootstrap_ci(
        against_supported_counts(pairs), n_boot=n_boot, seed=seed
    )


def _subject_pair_counts(
    pairs: Sequence[Mapping[str, Any]],
) -> dict[str, list[int]]:
    groups: dict[str, list[int]] = {}
    for pair in pairs:
        category = pair.get("coherence")
        if category not in {"coherent", "contrary"}:
            continue
        subject = str(pair.get("subject") or "")
        counts = groups.setdefault(subject, [0, 0])
        counts[0 if category == "coherent" else 1] += 1
    return groups


def paired_subject_bootstrap_ci(
    c0_pairs: Sequence[Mapping[str, Any]],
    cx_pairs: Sequence[Mapping[str, Any]],
    *,
    n_boot: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """IC 95 % emparejado por sujeto de las tasas y de ``cx − c0``."""
    c0_groups = _subject_pair_counts(c0_pairs)
    cx_groups = _subject_pair_counts(cx_pairs)
    subjects = sorted(set(c0_groups) | set(cx_groups))
    if not subjects:
        return {
            "c0": {"lo": None, "hi": None},
            "cx": {"lo": None, "hi": None},
            "delta_cx_minus_c0": {"lo": None, "hi": None},
            "n_subjects": 0,
            "n_boot": int(n_boot),
        }

    def rate(groups: Mapping[str, Sequence[int]], chosen: Sequence[str]) -> float | None:
        coherent = sum(groups.get(subject, [0, 0])[0] for subject in chosen)
        contrary = sum(groups.get(subject, [0, 0])[1] for subject in chosen)
        return coherent / (coherent + contrary) if (coherent + contrary) else None

    rng = random.Random(seed)
    samples: dict[str, list[float]] = {"c0": [], "cx": [], "delta": []}
    for _ in range(max(int(n_boot), 0)):
        chosen = [subjects[rng.randrange(len(subjects))] for _ in subjects]
        rate_c0 = rate(c0_groups, chosen)
        rate_cx = rate(cx_groups, chosen)
        if rate_c0 is not None:
            samples["c0"].append(rate_c0)
        if rate_cx is not None:
            samples["cx"].append(rate_cx)
        if rate_c0 is not None and rate_cx is not None:
            samples["delta"].append(rate_cx - rate_c0)

    def interval(values: Sequence[float]) -> dict[str, float | None]:
        if not values:
            return {"lo": None, "hi": None}
        return {
            "lo": float(np.percentile(values, 2.5)),
            "hi": float(np.percentile(values, 97.5)),
        }

    return {
        "c0": interval(samples["c0"]),
        "cx": interval(samples["cx"]),
        "delta_cx_minus_c0": interval(samples["delta"]),
        "n_subjects": len(subjects),
        "n_boot": int(n_boot),
    }



def _interval(values: Sequence[float]) -> dict[str, float | None]:
    """IC percentil 95 % a partir de las muestras bootstrap."""
    if not values:
        return {"lo": None, "hi": None}
    return {
        "lo": float(np.percentile(values, 2.5)),
        "hi": float(np.percentile(values, 97.5)),
    }


def paired_coherence_veracity_bootstrap_ci(
    c0_coherence: Mapping[str, Sequence[int]],
    cx_coherence: Mapping[str, Sequence[int]],
    c0_veracity: Mapping[str, Sequence[int]],
    cx_veracity: Mapping[str, Sequence[int]],
    *,
    n_boot: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Contraste descriptivo ``ΔR − ΔV`` con bootstrap emparejado por sujeto.

    ``c0_coherence``/``cx_coherence`` son ``[coherentes, contrarias]`` por
    sujeto; ``c0_veracity``/``cx_veracity`` son ``[veraces, emitidas]`` por
    sujeto. En cada remuestreo se seleccionan los mismos sujetos para las dos
    métricas, de modo que el contraste empareja la caída de coherencia y la de
    veracidad del mismo brazo. Es una lectura descriptiva: ``R`` y ``V`` tienen
    denominadores distintos y el intervalo cuantifica la diferencia entre sus
    cambios, no una prueba de igualdad de constructos.
    """

    def rate_r(groups: Mapping[str, Sequence[int]], chosen: Sequence[str]) -> float | None:
        coherent = sum(groups.get(subject, [0, 0])[0] for subject in chosen)
        contrary = sum(groups.get(subject, [0, 0])[1] for subject in chosen)
        return coherent / (coherent + contrary) if (coherent + contrary) else None

    def rate_v(groups: Mapping[str, Sequence[int]], chosen: Sequence[str]) -> float | None:
        supported = sum(groups.get(subject, [0, 0])[0] for subject in chosen)
        emitted = sum(groups.get(subject, [0, 0])[1] for subject in chosen)
        return supported / emitted if emitted else None

    subjects = sorted(
        set(c0_coherence) | set(cx_coherence) | set(c0_veracity) | set(cx_veracity)
    )
    if not subjects:
        return {
            "delta_r": {"point": None, "ci95": {"lo": None, "hi": None}},
            "delta_v": {"point": None, "ci95": {"lo": None, "hi": None}},
            "delta_r_minus_v": {"point": None, "ci95": {"lo": None, "hi": None}},
            "n_subjects": 0,
            "n_boot": int(n_boot),
        }

    def point_pair(
        r0: float | None, rx: float | None, v0: float | None, vx: float | None
    ) -> tuple[float | None, float | None, float | None]:
        dr = (rx - r0) if r0 is not None and rx is not None else None
        dv = (vx - v0) if v0 is not None and vx is not None else None
        diff = (dr - dv) if dr is not None and dv is not None else None
        return dr, dv, diff

    point_dr, point_dv, point_diff = point_pair(
        rate_r(c0_coherence, subjects),
        rate_r(cx_coherence, subjects),
        rate_v(c0_veracity, subjects),
        rate_v(cx_veracity, subjects),
    )
    rng = random.Random(seed)
    samples_dr: list[float] = []
    samples_dv: list[float] = []
    samples_diff: list[float] = []
    for _ in range(max(int(n_boot), 0)):
        chosen = [subjects[rng.randrange(len(subjects))] for _ in subjects]
        dr, dv, diff = point_pair(
            rate_r(c0_coherence, chosen),
            rate_r(cx_coherence, chosen),
            rate_v(c0_veracity, chosen),
            rate_v(cx_veracity, chosen),
        )
        if dr is not None:
            samples_dr.append(dr)
        if dv is not None:
            samples_dv.append(dv)
        if diff is not None:
            samples_diff.append(diff)

    return {
        "delta_r": {"point": _finite(point_dr), "ci95": _interval(samples_dr)},
        "delta_v": {"point": _finite(point_dv), "ci95": _interval(samples_dv)},
        "delta_r_minus_v": {
            "point": _finite(point_diff),
            "ci95": _interval(samples_diff),
        },
        "n_subjects": len(subjects),
        "n_boot": int(n_boot),
    }


def _subject_veracity_counts_for_ids(
    window_claims: Mapping[str, Mapping[str, Sequence[int]]],
    ids: Sequence[str],
) -> dict[str, list[int]]:
    """Agrega ``[veraces, emitidas]`` por sujeto restringido a ``ids``."""
    groups: dict[str, list[int]] = {}
    for window_id in ids:
        for subject, counts in (window_claims.get(str(window_id)) or {}).items():
            bucket = groups.setdefault(str(subject), [0, 0])
            bucket[0] += int(counts[0] or 0)
            bucket[1] += int(counts[1] or 0)
    return groups


def joint_by_class(
    window_rows: Sequence[Mapping[str, Any]],
    joint_ids: set[str],
) -> tuple[dict[str, dict[str, Any]], float | None]:
    """Índice conjunto por clase verdadera y su media macro (balanceada)."""
    out: dict[str, dict[str, Any]] = {}
    for truth in ("stress", "non-stress"):
        rows = [row for row in window_rows if row.get("truth") == truth]
        n = len(rows)
        n_joint = sum(
            1 for row in rows if str(row.get("window_id")) in joint_ids
        )
        out[truth] = {
            "n": n,
            "n_joint": n_joint,
            "joint_index": joint_fraction(n, n_joint) if n else None,
        }
    values = [
        block["joint_index"]
        for block in out.values()
        if block["joint_index"] is not None
    ]
    balanced = sum(values) / len(values) if len(values) == 2 else None
    return out, balanced


def window_metric_bootstrap_ci(
    window_rows: Sequence[Mapping[str, Any]],
    joint_ids: set[str],
    *,
    n_boot: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """IC bootstrap agrupado por sujeto para métricas de ventana.

    La unidad de remuestreo es el sujeto; se remuestrean sus ventanas completas
    y se recalculan cobertura, índice conjunto (global y balanceado), acierto
    sobre decididas y ``balanced accuracy`` sobre decididas.
    """
    per_subject: dict[str, dict[str, Any]] = {}
    for row in window_rows:
        subject = str(row.get("subject") or "")
        bucket = per_subject.setdefault(
            subject,
            {
                "total": 0,
                "decided": 0,
                "joint": 0,
                "correct": 0,
                "by_truth": {
                    "stress": {"total": 0, "decided": 0, "joint": 0, "correct": 0},
                    "non-stress": {"total": 0, "decided": 0, "joint": 0, "correct": 0},
                },
            },
        )
        bucket["total"] += 1
        decided = bool(row.get("decided"))
        joint = decided and str(row.get("window_id")) in joint_ids
        correct = bool(row.get("correct"))
        truth = row.get("truth")
        if decided:
            bucket["decided"] += 1
        if joint:
            bucket["joint"] += 1
        if correct:
            bucket["correct"] += 1
        if truth in bucket["by_truth"]:
            class_bucket = bucket["by_truth"][truth]
            class_bucket["total"] += 1
            if decided:
                class_bucket["decided"] += 1
            if joint:
                class_bucket["joint"] += 1
            if correct:
                class_bucket["correct"] += 1
    subjects = [subject for subject in sorted(per_subject) if per_subject[subject]["total"]]
    if not subjects:
        empty = {"lo": None, "hi": None}
        return {
            "coverage": empty,
            "joint_index": empty,
            "joint_index_balanced": empty,
            "balanced_accuracy_decided": empty,
            "accuracy_decided": empty,
            "n_subjects": 0,
            "n_boot": int(n_boot),
        }
    rng = random.Random(seed)
    samples: dict[str, list[float]] = {
        "coverage": [],
        "joint_index": [],
        "joint_index_balanced": [],
        "balanced_accuracy_decided": [],
        "accuracy_decided": [],
    }
    for _ in range(max(int(n_boot), 0)):
        chosen = [subjects[rng.randrange(len(subjects))] for _ in subjects]
        total = decided = joint = correct = 0
        class_totals = {"stress": 0, "non-stress": 0}
        class_joints = {"stress": 0, "non-stress": 0}
        class_decided = {"stress": 0, "non-stress": 0}
        class_correct = {"stress": 0, "non-stress": 0}
        for subject in chosen:
            bucket = per_subject[subject]
            total += bucket["total"]
            decided += bucket["decided"]
            joint += bucket["joint"]
            correct += bucket["correct"]
            for truth in ("stress", "non-stress"):
                cb = bucket["by_truth"][truth]
                class_totals[truth] += cb["total"]
                class_joints[truth] += cb["joint"]
                class_decided[truth] += cb["decided"]
                class_correct[truth] += cb["correct"]
        if total:
            samples["coverage"].append(decided / total)
            samples["joint_index"].append(joint / total)
        if all(class_totals[truth] for truth in ("stress", "non-stress")):
            class_j = [
                class_joints[truth] / class_totals[truth]
                for truth in ("stress", "non-stress")
            ]
            samples["joint_index_balanced"].append(sum(class_j) / 2.0)
        if decided:
            samples["accuracy_decided"].append(correct / decided)
        if all(class_decided[truth] for truth in ("stress", "non-stress")):
            recalls = [
                class_correct[truth] / class_decided[truth]
                for truth in ("stress", "non-stress")
            ]
            samples["balanced_accuracy_decided"].append(sum(recalls) / 2.0)
    return {
        **{key: _interval(values) for key, values in samples.items()},
        "n_subjects": len(subjects),
        "n_boot": int(n_boot),
    }


def paired_window_joint_bootstrap_ci(
    c0_rows: Sequence[Mapping[str, Any]],
    c0_joint_ids: set[str],
    cx_rows: Sequence[Mapping[str, Any]],
    cx_joint_ids: set[str],
    *,
    n_boot: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """IC emparejado por sujeto para el índice conjunto ``cx − c0``."""
    def by_subject(
        rows: Sequence[Mapping[str, Any]],
        joint_ids: set[str],
    ) -> dict[str, tuple[int, int]]:
        groups: dict[str, list[int]] = {}
        for row in rows:
            subject = str(row.get("subject") or "")
            counts = groups.setdefault(subject, [0, 0])
            counts[0] += 1
            if str(row.get("window_id")) in joint_ids:
                counts[1] += 1
        return {subject: (counts[0], counts[1]) for subject, counts in groups.items()}

    c0_groups = by_subject(c0_rows, c0_joint_ids)
    cx_groups = by_subject(cx_rows, cx_joint_ids)
    subjects = sorted(set(c0_groups) | set(cx_groups))
    if not subjects:
        empty = {"lo": None, "hi": None}
        return {
            "c0": empty,
            "cx": empty,
            "delta_cx_minus_c0": empty,
            "n_subjects": 0,
            "n_boot": int(n_boot),
        }
    rng = random.Random(seed)
    samples: dict[str, list[float]] = {"c0": [], "cx": [], "delta": []}
    for _ in range(max(int(n_boot), 0)):
        chosen = [subjects[rng.randrange(len(subjects))] for _ in subjects]
        total0 = joint0 = totalx = jointx = 0
        for subject in chosen:
            n0, j0 = c0_groups.get(subject, (0, 0))
            nx, jx = cx_groups.get(subject, (0, 0))
            total0 += n0
            joint0 += j0
            totalx += nx
            jointx += jx
        rate0 = joint0 / total0 if total0 else None
        ratex = jointx / totalx if totalx else None
        if rate0 is not None:
            samples["c0"].append(rate0)
        if ratex is not None:
            samples["cx"].append(ratex)
        if rate0 is not None and ratex is not None:
            samples["delta"].append(ratex - rate0)
    return {
        "c0": _interval(samples["c0"]),
        "cx": _interval(samples["cx"]),
        "delta_cx_minus_c0": _interval(samples["delta"]),
        "n_subjects": len(subjects),
        "n_boot": int(n_boot),
    }

def _condense_side_summary(
    by_side: Mapping[str, Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for side, block in by_side.items():
        out[str(side)] = {
            key: _finite(block.get(key))
            for key in (
                "n_pairs",
                "coherence_rate",
                "coherence_denominator",
                "insufficient",
                "against_supported_share",
            )
        }
    return out


def _condense_channel_summary(
    by_channel: Mapping[str, Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for channel, block in by_channel.items():
        out[str(channel)] = {
            key: _finite(block.get(key))
            for key in (
                "n_pairs",
                "n_signed_claims",
                "coherence_rate",
                "coherence_denominator",
                "insufficient",
                "against_supported_share",
            )
        }
    return out


def channel_conditioned_block(
    full_block: Mapping[str, Any],
    allowed_channels: frozenset[str],
    *,
    n_boot: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[dict[str, Any], dict[str, list[Mapping[str, Any]]]]:
    """Recalcula la coherencia restringiendo el denominador a canales disponibles.

    Devuelve el bloque público y los pares filtrados por ventana (uso interno
    para el emparejado). La veracidad, la cobertura y el acierto sobre decididas
    no dependen de la máscara y se copian del bloque completo.
    """
    blocks = full_block.get("_blocks") or {}
    filtered_pairs: list[Mapping[str, Any]] = []
    filtered_blocks: dict[str, list[Mapping[str, Any]]] = {}
    for window_id, block in blocks.items():
        window_pairs = filter_pairs_by_channels(
            block.get("pairs") or [], allowed_channels
        )
        key = str(window_id)
        filtered_blocks[key] = window_pairs
        filtered_pairs.extend(window_pairs)
    summary = summarize_coherence(filtered_pairs)
    rate, den = _safe_rate(summary)
    decided_ids = [
        str(window_id) for window_id in (full_block.get("_decided_ids") or [])
    ]
    joint_ids: set[str] = set()
    for window_id in decided_ids:
        window_pairs = filtered_blocks.get(window_id) or []
        n_confirming = sum(
            1 for pair in window_pairs if pair.get("coherence") == "coherent"
        )
        n_against = sum(
            1 for pair in window_pairs if pair.get("coherence") == "contrary"
        )
        if n_confirming > n_against:
            joint_ids.add(window_id)
    n_joint = len(joint_ids)
    window_rows = list(full_block.get("_window_rows") or [])
    joint_classes, joint_balanced = joint_by_class(window_rows, joint_ids)
    window_ci = window_metric_bootstrap_ci(
        window_rows, joint_ids, n_boot=n_boot, seed=seed
    )
    against_counts = against_supported_counts(filtered_pairs)
    base = {
        key: value
        for key, value in full_block.items()
        if not str(key).startswith("_") and key != "channel_conditioned"
    }
    base.update(
        {
            "available_channels": sorted(allowed_channels),
            "coherence_rate": rate,
            "coherence_denominator": den,
            "insufficient": bool(summary.get("insufficient")) if den else True,
            "against_supported_share": _finite(
                summary.get("against_supported_share")
            ),
            "n_against_supported": sum(counts[0] for counts in against_counts.values()),
            "n_against_supported_denominator": sum(
                counts[1] for counts in against_counts.values()
            ),
            "against_supported_ci95": against_supported_bootstrap_ci(
                filtered_pairs, n_boot=n_boot, seed=seed
            ),
            "joint_index": _finite(joint_fraction(int(base.get("n") or 0), n_joint)),
            "n_joint": n_joint,
            "joint_index_balanced": _finite(joint_balanced),
            "joint_index_by_class": joint_classes,
            "bootstrap_ci95": subject_bootstrap_rate_ci(
                filtered_pairs, n_boot=n_boot, seed=seed
            ),
            "coverage_ci95": window_ci["coverage"],
            "joint_index_ci95": window_ci["joint_index"],
            "joint_index_balanced_ci95": window_ci["joint_index_balanced"],
            "accuracy_decided_ci95": window_ci["accuracy_decided"],
            "balanced_accuracy_decided_ci95": window_ci["balanced_accuracy_decided"],
            "per_subject": _per_subject_summary(filtered_pairs),
            "by_side": _condense_side_summary(summary.get("by_side") or {}),
            "by_channel": _condense_channel_summary(summary.get("by_channel") or {}),
            "_joint_ids": joint_ids,
        }
    )
    return base, filtered_blocks


def add_channel_conditioned(
    arm: dict[str, dict[str, Any]],
    conditions: Sequence[str],
    masks: Mapping[str, Mapping[str, frozenset[str]]],
    *,
    n_boot: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> None:
    """Añade a cada condición los bloques ``strict`` y ``conservative``."""
    baseline = conditions[0] if conditions else None
    for mask_name, mask in masks.items():
        conditioned_blocks: dict[str, dict[str, Any]] = {}
        filtered_by_condition: dict[str, dict[str, list[Mapping[str, Any]]]] = {}
        decided_by_condition: dict[str, set[str]] = {}
        joint_by_condition: dict[str, set[str]] = {}
        rows_by_condition: dict[str, list[Mapping[str, Any]]] = {}
        for condition in conditions:
            full = arm.get(condition)
            if not isinstance(full, dict) or "coherence_rate" not in full:
                conditioned_blocks[condition] = {"n": 0}
                continue
            allowed = mask.get(condition, frozenset())
            summary, filtered = channel_conditioned_block(
                full, allowed, n_boot=n_boot, seed=seed
            )
            joint_by_condition[condition] = set(summary.pop("_joint_ids", set()))
            rows_by_condition[condition] = list(full.get("_window_rows") or [])
            conditioned_blocks[condition] = summary
            filtered_by_condition[condition] = filtered
            decided_by_condition[condition] = {
                str(window_id)
                for window_id in (full.get("_decided_ids") or [])
            }
        if baseline in decided_by_condition:
            c0_ids = decided_by_condition[baseline]
            for condition in conditions:
                summary = conditioned_blocks.get(condition)
                if not summary or "coherence_rate" not in summary:
                    continue
                if condition == baseline:
                    summary["n_matched"] = len(c0_ids)
                    summary["matched_rate_c0"] = summary.get("coherence_rate")
                    summary["matched_rate_cx"] = summary.get("coherence_rate")
                    summary["matched_rate_c0_same_mask"] = summary.get(
                        "coherence_rate"
                    )
                    continue
                if condition not in decided_by_condition:
                    continue
                ids = matched_ids(c0_ids, decided_by_condition[condition])
                c0_matched_pairs = [
                    pair
                    for window_id in ids
                    for pair in (filtered_by_condition[baseline].get(window_id) or [])
                ]
                cx_matched_pairs = [
                    pair
                    for window_id in ids
                    for pair in (filtered_by_condition[condition].get(window_id) or [])
                ]
                rate_c0, _ = _subset_rate_filtered(
                    filtered_by_condition[baseline], ids
                )
                rate_cx, _ = _subset_rate_filtered(
                    filtered_by_condition[condition], ids
                )
                summary["n_matched"] = len(ids)
                summary["matched_rate_c0"] = rate_c0
                summary["matched_rate_cx"] = rate_cx
                summary["matched_bootstrap_ci95"] = paired_subject_bootstrap_ci(
                    c0_matched_pairs,
                    cx_matched_pairs,
                    n_boot=n_boot,
                    seed=seed,
                )
                summary["coherence_veracity_delta_ci95"] = (
                    paired_coherence_veracity_bootstrap_ci(
                        _subject_pair_counts(c0_matched_pairs),
                        _subject_pair_counts(cx_matched_pairs),
                        _subject_veracity_counts_for_ids(
                            (arm.get(baseline) or {}).get("_window_claims") or {},
                            ids,
                        ),
                        _subject_veracity_counts_for_ids(
                            (arm.get(condition) or {}).get("_window_claims") or {},
                            ids,
                        ),
                        n_boot=n_boot,
                        seed=seed,
                    )
                )
                # Contraste con la misma máscara de canales en C0 y en la
                # condición destino: aísla el cambio de comportamiento de la
                # composición de afirmaciones que introduce la máscara.
                condition_mask = mask.get(condition, frozenset())
                baseline_block = arm.get(baseline) or {}
                baseline_blocks = baseline_block.get("_blocks") or {}
                c0_same_mask_blocks: dict[str, list[Mapping[str, Any]]] = {}
                for window_id in ids:
                    window_block = baseline_blocks.get(window_id) or {}
                    c0_same_mask_blocks[window_id] = filter_pairs_by_channels(
                        window_block.get("pairs") or [], condition_mask
                    )
                c0_same_mask_pairs = [
                    pair
                    for window_id in ids
                    for pair in (c0_same_mask_blocks.get(window_id) or [])
                ]
                rate_c0_same_mask, _ = _subset_rate_filtered(
                    c0_same_mask_blocks, ids
                )
                summary["matched_rate_c0_same_mask"] = rate_c0_same_mask
                summary["matched_bootstrap_same_mask_ci95"] = (
                    paired_subject_bootstrap_ci(
                        c0_same_mask_pairs,
                        cx_matched_pairs,
                        n_boot=n_boot,
                        seed=seed,
                    )
                )
                if baseline in joint_by_condition and condition in joint_by_condition:
                    summary["joint_index_paired_delta_ci95"] = (
                        paired_window_joint_bootstrap_ci(
                            rows_by_condition.get(baseline, []),
                            joint_by_condition[baseline],
                            rows_by_condition.get(condition, []),
                            joint_by_condition[condition],
                            n_boot=n_boot,
                            seed=seed,
                        )
                    )
        for condition in conditions:
            full = arm.get(condition)
            if not isinstance(full, dict) or "coherence_rate" not in full:
                continue
            full.setdefault("channel_conditioned", {})[mask_name] = (
                conditioned_blocks.get(condition, {"n": 0})
            )


def _decided_accuracy(
    records: Sequence[Mapping[str, Any]],
    truth_by_window: Mapping[str, str],
    *,
    decided_values: frozenset[str],
    decision_map: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Cobertura y acierto sobre las ventanas con decisión válida."""
    per_truth: dict[str, list[bool]] = {"stress": [], "non-stress": []}
    n_decided = 0
    for record in records:
        decision = str(record.get("decision") or "")
        if decision not in decided_values:
            continue
        side = decision_side(decision, decision_map)
        truth = truth_by_window.get(str(record.get("window_id")))
        if side not in per_truth or truth not in per_truth:
            continue
        per_truth[truth].append(side == truth)
        n_decided += 1
    recalls = {
        label: (sum(values) / len(values) if values else None)
        for label, values in per_truth.items()
    }
    correct = sum(sum(values) for values in per_truth.values())
    accuracy = correct / n_decided if n_decided else None
    balanced = (
        (recalls["stress"] + recalls["non-stress"]) / 2.0
        if recalls["stress"] is not None and recalls["non-stress"] is not None
        else None
    )
    return {
        "n_decided": n_decided,
        "coverage": n_decided / len(records) if records else None,
        "accuracy_decided": accuracy,
        "balanced_accuracy_decided": balanced,
        "recall_stress_decided": recalls["stress"],
        "recall_nonstress_decided": recalls["non-stress"],
    }


def summarize_condition(
    records: Sequence[Mapping[str, Any]],
    *,
    fold_signs: Mapping[str, Mapping[str, int]],
    features: frozenset[str],
    decided_values: frozenset[str],
    truth_by_window: Mapping[str, str],
    extra_aliases: Mapping[str, str] | None = None,
    decision_map: Mapping[str, str] | None = None,
    subject_of: Callable[[Mapping[str, Any]], str],
) -> dict[str, Any]:
    """Resume una condición con las métricas complementarias."""
    pairs: list[dict[str, Any]] = []
    responses: list[dict[str, Any]] = []
    blocks_by_window: dict[str, dict[str, Any]] = {}
    window_rows: list[dict[str, Any]] = []
    subject_claims: dict[str, list[int]] = {}
    window_claims: dict[str, dict[str, list[int]]] = {}
    n_supported = 0
    n_claims = 0
    n_joint = 0
    joint_ids: set[str] = set()
    for record in records:
        window_id = str(record.get("window_id"))
        decision_raw = str(record.get("decision") or "")
        side = decision_side(decision_raw, decision_map)
        truth = truth_by_window.get(window_id)
        decided = (
            decision_raw in decided_values
            and side in ("stress", "non-stress")
            and truth in ("stress", "non-stress")
        )
        window_rows.append(
            {
                "window_id": window_id,
                "subject": subject_of(record),
                "truth": truth,
                "decided": decided,
                "correct": bool(decided and side == truth),
            }
        )
        if record.get("status") not in ("valid_response", "valid_abstention"):
            continue
        claims = record.get("claims") or []
        if not claims:
            continue
        verdicts = verify_claims(
            claims,
            str(record.get("prompt") or ""),
            extra_aliases=extra_aliases,
        )
        window_supported = sum(
            1 for verdict in verdicts if getattr(verdict, "category", "") == "supported"
        )
        n_supported += window_supported
        n_claims += len(verdicts)
        subject = subject_of(record)
        claim_counts = subject_claims.setdefault(subject, [0, 0])
        claim_counts[0] += window_supported
        claim_counts[1] += len(verdicts)
        window_bucket = window_claims.setdefault(window_id, {}).setdefault(
            subject, [0, 0]
        )
        window_bucket[0] += window_supported
        window_bucket[1] += len(verdicts)
        signs = {metric: int(fold_signs.get(subject, {}).get(metric, 0)) for metric in features}
        decision = decision_side(record.get("decision"), decision_map)
        block = response_coherence(
            claims,
            verdicts,
            decision,
            features=features,
            signatures=coherence_signatures(signs),
            extra_aliases=extra_aliases,
            subject=subject,
        )
        pairs.extend(block["pairs"])
        responses.append(block)
        blocks_by_window[window_id] = block
        if str(record.get("decision") or "") in decided_values and majority_supports(block):
            n_joint += 1
            joint_ids.add(window_id)
    summary = summarize_coherence(pairs, responses=responses)
    rate, den = _safe_rate(summary)
    accuracy = _decided_accuracy(
        records,
        truth_by_window,
        decided_values=decided_values,
        decision_map=decision_map,
    )
    n = len(records)
    joint_classes, joint_balanced = joint_by_class(window_rows, joint_ids)
    window_ci = window_metric_bootstrap_ci(window_rows, joint_ids)
    against_counts = against_supported_counts(pairs)
    return {
        "n": n,
        **accuracy,
        "coverage": accuracy["coverage"],
        "veracity": (n_supported / n_claims) if n_claims else None,
        "veracity_ci95": subject_ratio_bootstrap_ci(subject_claims),
        "n_claims": n_claims,
        "n_supported": n_supported,
        "coherence_rate": rate,
        "coherence_denominator": den,
        "against_supported_share": _finite(summary.get("against_supported_share")),
        "n_against_supported": sum(counts[0] for counts in against_counts.values()),
        "n_against_supported_denominator": sum(
            counts[1] for counts in against_counts.values()
        ),
        "against_supported_ci95": against_supported_bootstrap_ci(pairs),
        "joint_index": joint_fraction(n, n_joint),
        "n_joint": n_joint,
        "joint_index_balanced": _finite(joint_balanced),
        "joint_index_by_class": joint_classes,
        "bootstrap_ci95": subject_bootstrap_rate_ci(pairs),
        "coverage_ci95": window_ci["coverage"],
        "joint_index_ci95": window_ci["joint_index"],
        "joint_index_balanced_ci95": window_ci["joint_index_balanced"],
        "accuracy_decided_ci95": window_ci["accuracy_decided"],
        "balanced_accuracy_decided_ci95": window_ci["balanced_accuracy_decided"],
        "_blocks": blocks_by_window,
        "_window_rows": window_rows,
        "_subject_claims": subject_claims,
        "_window_claims": window_claims,
    }


def _strip_private(block: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in block.items() if not key.startswith("_")}


def _attach_matched(
    arm: dict[str, dict[str, Any]],
    conditions: Sequence[str],
) -> None:
    baseline = conditions[0]
    c0 = arm.get(baseline) or {}
    c0_blocks = c0.get("_blocks") or {}
    # Se decidió en C0 según el número de ventanas decididas ya calculado por
    # condición; para el emparejamiento se reconstruye el conjunto de ids.
    c0_decided_ids = {
        window_id
        for window_id, block in c0_blocks.items()
        if str(block.get("decision") or "") in WESAD_DECIDED | DREAMT_DECIDED
    }
    # El bloque no guarda la decisión original en todos los casos; el emparejado
    # se hace con los ids decididos que el llamador añadió en ``_decided_ids``.
    c0_decided_ids = set(c0.get("_decided_ids") or c0_decided_ids)
    for condition in conditions:
        block = arm.get(condition) or {}
        if condition == baseline:
            block["n_matched"] = len(c0_decided_ids)
            block["matched_rate_c0"] = block.get("coherence_rate")
            block["matched_rate_cx"] = block.get("coherence_rate")
            continue
        cx_decided_ids = set(block.get("_decided_ids") or [])
        ids = matched_ids(c0_decided_ids, cx_decided_ids)
        rate_c0, _ = _subset_rate(c0_blocks, ids)
        rate_cx, _ = _subset_rate(block.get("_blocks") or {}, ids)
        block["n_matched"] = len(ids)
        block["matched_rate_c0"] = rate_c0
        block["matched_rate_cx"] = rate_cx


def _condition_decided_ids(
    records: Sequence[Mapping[str, Any]],
    decided_values: frozenset[str],
) -> list[str]:
    return [
        str(record.get("window_id"))
        for record in records
        if record.get("status") in ("valid_response", "valid_abstention")
        and str(record.get("decision") or "") in decided_values
    ]


def build_wesad_report(expected_engine: str | None = None) -> dict[str, Any]:
    """Calcula las métricas complementarias de WESAD (protocolo v2)."""
    engine_audit = audit_engine_versions(
        {
            str(spec["name"]): find_arm_provenance(
                Path(spec["path"]), spec.get("model")
            )
            for spec in wesad_analysis.ARM_SPECS
        },
        expected=expected_engine,
        label="WESAD-COHERENCIA",
    )
    labels = wesad_analysis.load_labels()
    subjects = list(TEST_SUBJECTS)
    first_values = load_features(
        wesad_analysis.INGEST_DIR, "C0_clean", subjects[0], include_temperature=False
    )
    extended_features = frozenset(next(iter(first_values.values())).keys())
    rows_by_subject = wesad_analysis.z_rows_for_subjects(
        subjects,
        condition="C0_clean",
        features=sorted(extended_features),
        include_temperature=False,
    )
    loso = loso_subject_equal_patterns(
        rows_by_subject, labels, subjects, extended_features
    )
    fold_signs = fold_sign_map(loso)
    truth_by_window = {
        window_id: WESAD_TRUTH[label]
        for window_id, label in labels.items()
        if label in WESAD_TRUTH
    }
    conditions = list(wesad_analysis.DEFAULT_CONDITIONS)
    arms: dict[str, Any] = {}
    for spec in wesad_analysis.ARM_SPECS:
        path = Path(spec["path"])
        if not path.is_dir():
            continue
        loaded = wesad_analysis.load_arm_records(
            path, set(conditions), labels
        )
        if loaded.get("status") != "evaluated":
            continue
        arm: dict[str, Any] = {}
        for condition, records in loaded["by_condition"].items():
            block = summarize_condition(
                records,
                fold_signs=fold_signs,
                features=extended_features,
                decided_values=WESAD_DECIDED,
                truth_by_window=truth_by_window,
                subject_of=lambda record: str(record.get("subject") or ""),
            )
            block["_decided_ids"] = _condition_decided_ids(records, WESAD_DECIDED)
            arm[condition] = block
        # Ordena por condiciones conocidas y empareja frente a C0.
        ordered = {condition: arm[condition] for condition in conditions if condition in arm}
        _attach_matched(ordered, conditions)
        add_channel_conditioned(ordered, conditions, WESAD_CHANNEL_MASKS)
        arms[str(spec["name"])] = {
            condition: _strip_private(block) for condition, block in ordered.items()
        }
    return {
        "corpus": "WESAD",
        "protocol": "v2_extended",
        "new_llm_calls": 0,
        "engine_audit": engine_audit,
        "conditions": conditions,
        "features": sorted(extended_features),
        "channel_masks": {
            "definitions": CHANNEL_MASK_DEFINITIONS,
            "strict": {
                condition: sorted(channels)
                for condition, channels in WESAD_CHANNEL_MASKS["strict"].items()
            },
            "conservative": {
                condition: sorted(channels)
                for condition, channels in WESAD_CHANNEL_MASKS["conservative"].items()
            },
        },
        "arms": arms,
    }


def build_dreamt_report(expected_engine: str | None = None) -> dict[str, Any]:
    """Calcula las métricas complementarias de DREAMT (protocolo v2)."""
    root_dir = Path(dreamt_analysis.SCALE_DIR)
    engine_audit = audit_engine_versions(
        {
            str(spec["name"]): find_arm_provenance(
                root_dir, spec.get("model"), slug=spec.get("model_slug")
            )
            for spec in dreamt_analysis.ARM_SPECS
        },
        expected=expected_engine,
        label="DREAMT-COHERENCIA",
    )
    manifest_path = root_dir / "manifest.json"
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.is_file()
        else {}
    )
    all_features = sorted(
        str(name)
        for name in manifest.get("features_llm_view", dreamt_analysis.SLEEP_FEATURES)
    )
    primary_features = frozenset(
        name for name in all_features if not name.startswith("temp_")
    )
    subjects = [
        subject
        for subject in dreamt_analysis.SCALE_SUBJECTS
        if (root_dir / "labels" / f"{subject}.labels.jsonl").is_file()
    ]
    labels, label_rows = dreamt_analysis.load_dreamt_labels(root_dir, subjects)
    binary_labels = dreamt_analysis.binary_endpoint_labels(labels)
    rows_by_subject = dreamt_analysis.build_z_rows(
        root_dir, subjects, label_rows, feature_names=all_features
    )
    loso = loso_subject_equal_patterns(
        rows_by_subject, binary_labels, subjects, primary_features
    )
    fold_signs = fold_sign_map(loso)
    truth_by_window = {
        window_id: DREAMT_TRUTH[label]
        for window_id, label in labels.items()
        if label in DREAMT_TRUTH
    }
    conditions = list(dreamt_analysis.DREAMT_CONDITIONS)
    arms: dict[str, Any] = {}
    for spec in dreamt_analysis.ARM_SPECS:
        loaded = dreamt_analysis.load_arm_records(
            root_dir,
            spec["model_slug"],
            spec["representation"],
            subjects,
            set(conditions),
        )
        if loaded.get("status") != "evaluated":
            continue
        arm: dict[str, Any] = {}
        for condition in conditions:
            records = loaded["by_condition"].get(condition, [])
            if not records:
                arm[condition] = {"n": 0}
                continue
            block = summarize_condition(
                records,
                fold_signs=fold_signs,
                features=primary_features,
                decided_values=DREAMT_DECIDED,
                truth_by_window=truth_by_window,
                extra_aliases=dreamt.SLEEP_METRIC_ALIASES,
                decision_map=dreamt_analysis.DECISION_SIDE_MAP,
                subject_of=lambda record: str(record.get("window_id", "")).split(":")[0],
            )
            block["_decided_ids"] = _condition_decided_ids(records, DREAMT_DECIDED)
            arm[condition] = block
        _attach_matched(arm, conditions)
        add_channel_conditioned(arm, conditions, DREAMT_CHANNEL_MASKS)
        arms[str(spec["name"])] = {
            condition: _strip_private(block) for condition, block in arm.items()
        }
    return {
        "corpus": "DREAMT",
        "protocol": "v2_primary14",
        "new_llm_calls": 0,
        "engine_audit": engine_audit,
        "conditions": conditions,
        "features": sorted(primary_features),
        "channel_masks": {
            "definitions": CHANNEL_MASK_DEFINITIONS,
            "strict": {
                condition: sorted(channels)
                for condition, channels in DREAMT_CHANNEL_MASKS["strict"].items()
            },
            "conservative": {
                condition: sorted(channels)
                for condition, channels in DREAMT_CHANNEL_MASKS["conservative"].items()
            },
        },
        "arms": arms,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--corpus",
        choices=("wesad", "dreamt", "both"),
        default="both",
    )
    parser.add_argument("--output-wesad", default=str(WESAD_OUTPUT))
    parser.add_argument("--output-dreamt", default=str(DREAMT_OUTPUT))
    parser.add_argument(
        "--engine-version",
        default=None,
        help=(
            "versión de Ollama esperada para todos los brazos; permite cubrir "
            "brazos sin procedencia legible tras verificarla en el servidor"
        ),
    )
    args = parser.parse_args(argv)

    outputs: list[tuple[str, dict[str, Any]]] = []
    if args.corpus in ("wesad", "both"):
        outputs.append(("WESAD", build_wesad_report(args.engine_version)))
    if args.corpus in ("dreamt", "both"):
        outputs.append(("DREAMT", build_dreamt_report(args.engine_version)))

    for corpus, report in outputs:
        output = Path(
            args.output_wesad if corpus == "WESAD" else args.output_dreamt
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False),
            encoding="utf-8",
        )
        print(f"{corpus}: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
