#!/usr/bin/env python
"""Análisis de los confusores de orden y de actividad en WESAD.

Motivación (revisión externa, 2026-12-12): el paper excluye la temperatura y
el movimiento de la vista del LLM, pero la exclusión se presentaba como una
decisión fisiológica sin la evidencia cuantitativa que la motiva. Este script
mide esa evidencia sobre los artefactos de ``INGEST``, sin llamar al modelo:

- **Temperatura y orden.** Correlación intra-sujeto entre la fase del protocolo
  (posición normalizada 0--1 dentro de la sesión) y ``temp_mean_degc``, más la
  AUC univariante de la temperatura frente a la etiqueta.
- **Movimiento y etiqueta.** AUC univariante intra-sujeto de las features de
  acelerómetro y EMG frente a ``stress`` vs ``baseline`` y frente a
  ``stress`` vs ``non-stress`` (``baseline`` + ``amusement``).
- **Movimiento y orden.** La misma correlación con la fase, para separar un
  atajo de actividad física de un confusor de orden.
- **Solo fase.** Se lee del informe de resolubilidad ya publicado
  (``resolvability_report.json``) el ``balanced accuracy`` de la fase sola en
  cuatro clases; no se recalcula para no duplicar inferencia.

La unidad del contraste es el sujeto: las ventanas de un mismo registro
comparten electrodos, fisiología y protocolo. Por eso se publican la media y el
rango de las correlaciones y AUC por sujeto, y no solo el valor agrupado.

Uso::

    python scripts/analyze_confounders.py
    python scripts/analyze_confounders.py --output /tmp/confounders.json

No modifica ``config.json`` ni ningún artefacto del corpus.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[1]
INGEST_DIR = REPO_ROOT / "results" / "output" / "WESAD" / "INGEST"
PHASE2_DIR = REPO_ROOT / "results" / "output" / "WESAD" / "PHASE2"
DEFAULT_OUTPUT = PHASE2_DIR / "confounders_report.json"
RESOLVABILITY_PATH = PHASE2_DIR / "resolvability_report.json"

EVAL_SUBJECTS = frozenset(
    {"S5", "S6", "S7", "S8", "S9", "S10", "S11", "S13", "S14", "S15", "S16", "S17"}
)
DEV_SUBJECTS = frozenset({"S2", "S3", "S4"})

TEMP_FEATURES = ("temp_mean_degc", "temp_std_degc")
MOTION_FEATURES = (
    "acc.acc_std_g",
    "acc.acc_motion_fraction",
    "emg.emg_rms_mv",
    "wrist_acc.acc_std_g",
    "wrist_acc.acc_motion_fraction",
)


def _finite(value: Any) -> float | None:
    """Devuelve ``float`` si el valor es finito; si no, ``None``."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def load_rows(ingest_dir: Path = INGEST_DIR) -> list[dict[str, Any]]:
    """Carga ventanas y features con fase normalizada por sujeto.

    La fase es ``(t_start - min) / (max - min)`` sobre **todas** las ventanas
    retenidas del sujeto, igual que en ``resolvability_analysis.py``. Así el
    confusor de orden se mide sobre la misma definición que el informe de
    resolubilidad.
    """
    rows: list[dict[str, Any]] = []
    for path in sorted((ingest_dir / "features").glob("S*.features.jsonl")):
        subject = path.name.split(".")[0]
        windows_path = ingest_dir / "windows" / f"{subject}.windows.jsonl"
        windows = {
            json.loads(line)["window_id"]: json.loads(line)
            for line in windows_path.open(encoding="utf-8")
        }
        subject_rows: list[dict[str, Any]] = []
        for line in path.open(encoding="utf-8"):
            record = json.loads(line)
            window = windows.get(record["window_id"])
            if window is None:
                continue
            values: dict[str, float | None] = {}
            for modality in ("ecg", "eda", "resp", "temp", "acc", "emg", "wrist_acc"):
                for name, meta in record.get("features", {}).get(modality, {}).items():
                    key = f"{modality}.{name}"
                    if modality in ("temp",):
                        key = name
                    values[key] = _finite(meta.get("value"))
            subject_rows.append(
                {
                    "subject": subject,
                    "window_id": record["window_id"],
                    "label": window["label"]["name"],
                    "t_start_s": float(window["t_start_s"]),
                    "values": values,
                }
            )
        times = [row["t_start_s"] for row in subject_rows]
        low, high = (min(times), max(times)) if times else (0.0, 0.0)
        for row in subject_rows:
            row["phase"] = (
                (row["t_start_s"] - low) / (high - low) if high > low else 0.0
            )
        rows.extend(subject_rows)
    return rows


def rows_for(scope: str, rows: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """Subconjunto ``all15`` o ``eval12``."""
    if scope == "all15":
        return list(rows)
    if scope == "eval12":
        return [row for row in rows if row["subject"] in EVAL_SUBJECTS]
    raise ValueError(f"scope desconocido: {scope!r}")


def correlation_with_phase(
    rows: Sequence[Mapping[str, Any]], feature: str
) -> dict[str, Any]:
    """Correlación intra-sujeto entre ``feature`` y la fase del protocolo.

    Para cada sujeto se calcula Pearson y Spearman sobre las ventanas con valor
    finito. El resumen publica la media, la mediana, el rango y cuántos sujetos
    superan ``|r| > 0,5``. También incluye la correlación agrupada (todas las
    ventanas) y la centrada por sujeto, que elimina las diferencias de nivel
    entre sujetos.
    """
    by_subject: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        by_subject.setdefault(str(row["subject"]), []).append(row)

    pearson: list[float] = []
    spearman: list[float] = []
    per_subject: dict[str, dict[str, float]] = {}
    pooled_x: list[float] = []
    pooled_y: list[float] = []
    centered_x: list[float] = []
    centered_y: list[float] = []
    for subject in sorted(by_subject):
        block = by_subject[subject]
        pairs = [
            (float(row["phase"]), float(row["values"][feature]))
            for row in block
            if _finite(row["values"].get(feature)) is not None
        ]
        if len(pairs) < 4:
            continue
        x = np.asarray([pair[0] for pair in pairs], dtype=float)
        y = np.asarray([pair[1] for pair in pairs], dtype=float)
        if float(np.std(x)) == 0.0 or float(np.std(y)) == 0.0:
            continue
        r = float(stats.pearsonr(x, y).statistic)
        rho = float(stats.spearmanr(x, y).statistic)
        pearson.append(r)
        spearman.append(rho)
        per_subject[subject] = {"pearson": r, "spearman": rho, "n": int(len(x))}
        pooled_x.extend(x.tolist())
        pooled_y.extend(y.tolist())
        centered_x.extend((x - x.mean()).tolist())
        centered_y.extend((y - y.mean()).tolist())

    def _summary(values: Iterable[float]) -> dict[str, Any]:
        array = np.asarray(list(values), dtype=float)
        if array.size == 0:
            return {
                "n_subjects": 0,
                "mean": None,
                "median": None,
                "min": None,
                "max": None,
                "n_abs_gt_0_5": 0,
            }
        return {
            "n_subjects": int(array.size),
            "mean": float(array.mean()),
            "median": float(np.median(array)),
            "min": float(array.min()),
            "max": float(array.max()),
            "n_abs_gt_0_5": int(np.sum(np.abs(array) > 0.5)),
        }

    return {
        "feature": feature,
        "per_subject": per_subject,
        "pearson": _summary(pearson),
        "spearman": _summary(spearman),
        "pooled_pearson": (
            float(stats.pearsonr(pooled_x, pooled_y).statistic)
            if len(pooled_x) >= 2 and float(np.std(pooled_x)) > 0.0
            and float(np.std(pooled_y)) > 0.0
            else None
        ),
        "within_centered_pearson": (
            float(stats.pearsonr(centered_x, centered_y).statistic)
            if len(centered_x) >= 2 and float(np.std(centered_x)) > 0.0
            and float(np.std(centered_y)) > 0.0
            else None
        ),
    }


def within_subject_auc(
    rows: Sequence[Mapping[str, Any]],
    feature: str,
    *,
    positive: str = "stress",
    negative: Sequence[str] = ("baseline",),
) -> dict[str, Any]:
    """AUC univariante intra-sujeto de ``feature`` para separar dos lados.

    Se calcula una AUC por sujeto (la dirección es la de la feature, no se
    invierte) y se resume con media, mediana y rango. Es la comprobación de
    atajo: una feature que separa ``stress`` de ``baseline`` dentro del mismo
    sujeto transporta información de la etiqueta, no solo del registro.
    """
    negatives = set(negative)
    per_subject: dict[str, float] = {}
    by_subject: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        by_subject.setdefault(str(row["subject"]), []).append(row)
    for subject in sorted(by_subject):
        labels: list[int] = []
        values: list[float] = []
        for row in by_subject[subject]:
            value = _finite(row["values"].get(feature))
            if value is None:
                continue
            if row["label"] == positive:
                labels.append(1)
                values.append(value)
            elif row["label"] in negatives:
                labels.append(0)
                values.append(value)
        if len(set(labels)) < 2 or len(labels) < 4:
            continue
        if len(set(values)) < 2:
            continue
        per_subject[subject] = float(roc_auc_score(labels, values))
    array = np.asarray(list(per_subject.values()), dtype=float)
    return {
        "feature": feature,
        "positive": positive,
        "negative": sorted(negatives),
        "per_subject": per_subject,
        "n_subjects": int(array.size),
        "mean": float(array.mean()) if array.size else None,
        "median": float(np.median(array)) if array.size else None,
        "min": float(array.min()) if array.size else None,
        "max": float(array.max()) if array.size else None,
    }


def read_phase_only() -> dict[str, Any] | None:
    """Lee ``time_only.multiclass_rf`` del informe de resolubilidad."""
    if not RESOLVABILITY_PATH.is_file():
        return None
    document = json.loads(RESOLVABILITY_PATH.read_text(encoding="utf-8"))
    block = (
        document.get("reference", {}).get("time_only", {}).get("multiclass_rf")
    )
    if not isinstance(block, dict):
        return None
    return {
        "source": str(RESOLVABILITY_PATH.relative_to(REPO_ROOT)),
        "n": block.get("n"),
        "balanced_accuracy": block.get("balanced_accuracy"),
        "ci95": block.get("ci95"),
        "call_at_margin": block.get("call_at_margin"),
    }


def analyze(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Construye el informe completo para ``all15`` y ``eval12``."""
    report: dict[str, Any] = {
        "n_windows": len(rows),
        "subjects": sorted({str(row["subject"]) for row in rows}),
        "phase_definition": (
            "(t_start - min(t_start)) / (max(t_start) - min(t_start)) "
            "por sujeto, sobre todas las ventanas retenidas"
        ),
        "phase_only": read_phase_only(),
        "scopes": {},
    }
    for scope in ("all15", "eval12"):
        subset = rows_for(scope, rows)
        report["scopes"][scope] = {
            "n_windows": len(subset),
            "n_subjects": len({str(row["subject"]) for row in subset}),
            "temperature_phase": [
                correlation_with_phase(subset, feature) for feature in TEMP_FEATURES
            ],
            "temperature_label": [
                within_subject_auc(subset, feature)
                for feature in TEMP_FEATURES
            ]
            + [
                within_subject_auc(
                    subset,
                    "temp_mean_degc",
                    negative=("baseline", "amusement"),
                )
            ],
            "motion_phase": [
                correlation_with_phase(subset, feature) for feature in MOTION_FEATURES
            ],
            "motion_label": [
                within_subject_auc(subset, feature) for feature in MOTION_FEATURES
            ]
            + [
                within_subject_auc(
                    subset,
                    feature,
                    negative=("baseline", "amusement"),
                )
                for feature in MOTION_FEATURES
            ],
        }
    return report


def _print_summary(report: Mapping[str, Any]) -> None:
    """Resumen legible para la terminal."""
    print(f"Ventanas: {report['n_windows']} · sujetos: {len(report['subjects'])}")
    phase = report.get("phase_only")
    if phase:
        print(
            "Solo fase (4 clases): "
            f"balanced={phase['balanced_accuracy']:.3f} "
            f"IC95={phase['ci95']} ({phase['source']})"
        )
    for scope, block in report["scopes"].items():
        print(f"\n[{scope}] n={block['n_windows']} sujetos={block['n_subjects']}")
        temp = block["temperature_phase"][0]
        print(
            "  temp ~ fase: "
            f"r media={temp['pearson']['mean']:.3f} "
            f"[{temp['pearson']['min']:.3f}, {temp['pearson']['max']:.3f}] · "
            f"|r|>0,5 en {temp['pearson']['n_abs_gt_0_5']}/"
            f"{temp['pearson']['n_subjects']} · "
            f"centrada={temp['within_centered_pearson']:.3f}"
        )
        temp_label = block["temperature_label"][0]
        temp_non = block["temperature_label"][-1]
        print(
            "  temp AUC stress/baseline: "
            f"{temp_label['mean']:.3f} "
            f"[{temp_label['min']:.3f}, {temp_label['max']:.3f}] · "
            f"stress/non-stress: {temp_non['mean']:.3f} "
            f"[{temp_non['min']:.3f}, {temp_non['max']:.3f}]"
        )
        for row in block["motion_label"][: len(MOTION_FEATURES)]:
            if row["feature"] == "acc.acc_std_g":
                print(
                    "  acc_std_g AUC stress/baseline: "
                    f"{row['mean']:.3f} "
                    f"[{row['min']:.3f}, {row['max']:.3f}]"
                )
            if row["feature"] == "emg.emg_rms_mv":
                print(
                    "  emg_rms AUC stress/baseline: "
                    f"{row['mean']:.3f} "
                    f"[{row['min']:.3f}, {row['max']:.3f}]"
                )
        motion = block["motion_phase"][0]
        print(
            "  acc_std_g ~ fase: "
            f"r media={motion['pearson']['mean']:.3f} "
            f"[{motion['pearson']['min']:.3f}, {motion['pearson']['max']:.3f}] · "
            f"|r|>0,5 en {motion['pearson']['n_abs_gt_0_5']}/"
            f"{motion['pearson']['n_subjects']}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="ruta del informe JSON (por defecto: %(default)s)",
    )
    args = parser.parse_args()
    rows = load_rows()
    report = analyze(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    _print_summary(report)
    print(f"\nInforme escrito en {args.output}")


if __name__ == "__main__":
    main()
