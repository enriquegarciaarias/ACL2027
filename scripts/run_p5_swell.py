"""Fase 0 del brazo externo SWELL-KW: integración sin llamadas al LLM.

El runner construye, para la cohorte congelada en ``docs/piloto_swell.md``:

- la auditoría de las tablas F1/F2/overview (etiquetas, huecos y timestamps
  truncados reparados);
- las ventanas de 60 s de la cohorte primaria (``HR+RMSSD+SCL`` presentes en
  F1) y la sensibilidad por disponibilidad de SCL;
- la alineación del minuto crudo ``.S00`` con F1 (media de SCL cruda frente a
  SCL de F1) y la extracción cruda de ECG a 2048 Hz y EDA a 4 Hz;
- las features canónicas de 14 (9 EDA + 5 ECG) y la firma de 11 features sin
  respiración (``NO_RESP_FEATURES``);
- las condiciones C0/C1/C2/C4 antes de extraer features, la referencia
  supervisada LOSO entrenada en C0 y transferida sin reentrenar, el perfil
  A1/A3 y el pre-chequeo P0 de la firma;
- los prompts numéricos con IDs opacos y sin etiqueta, sujeto ni tiempo.

No importa el cliente LLM ni ejecuta Ollama. El diseño y los umbrales están
congelados en ``docs/piloto_swell.md``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sources.external import swell
from sources.phase2.prompt_builder import assert_no_leakage, estimate_tokens
from sources.phase3.signatures import sign_of

DEFAULT_OUTPUT = REPO_ROOT / "results" / "output" / "SWELL" / "PHASE2" / "phase0"
FEATURE_VERSION = "swell-kw-stress-v1"
VIEW_FULL = "ecg_eda"
VIEW_EDA = "eda_only"
VIEW_ECG = "ecg_only"
VIEWS: dict[str, tuple[str, ...]] = {
    VIEW_FULL: swell.ALL_FEATURES,
    VIEW_EDA: swell.EDA_FEATURES,
    VIEW_ECG: swell.ECG_FEATURES,
}
ALIGNMENT_TOLERANCE = 0.05
REFERENCE_MINIMUM = 0.65
REFERENCE_TARGET = 0.70


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def write_jsonl_atomic(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def combined_hash(values: Sequence[str]) -> str:
    digest = hashlib.sha256()
    for value in sorted(values):
        digest.update(value.encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def parse_subjects(raw: str | None) -> tuple[str, ...]:
    if raw is None:
        return swell.COHORT_SUBJECTS
    names = [part.strip().upper() for part in str(raw).split(",") if part.strip()]
    if not names:
        return swell.COHORT_SUBJECTS
    outside = [name for name in names if name not in swell.COHORT_SUBJECTS]
    if outside:
        raise SystemExit(
            f"[SWELL] sujetos fuera de la cohorte congelada: {outside}. "
            f"Cohorte: {swell.COHORT_SUBJECTS}"
        )
    wanted = set(names)
    return tuple(subject for subject in swell.COHORT_SUBJECTS if subject in wanted)


# ---------------------------------------------------------------------------
# Referencia supervisada y métricas
# ---------------------------------------------------------------------------


def _matrix(
    rows: Sequence[Mapping[str, Any]],
    names: Sequence[str],
) -> tuple[np.ndarray, np.ndarray, int]:
    """Matriz de z-scores con None -> NaN; devuelve también y y nº imputados."""
    X: list[list[float]] = []
    y: list[int] = []
    n_missing = 0
    for row in rows:
        values: list[float] = []
        for name in names:
            value = row["zvalues"].get(name)
            if value is None:
                n_missing += 1
                values.append(float("nan"))
            else:
                values.append(float(value))
        X.append(values)
        y.append(1 if row["class"] == "stress" else 0)
    return np.asarray(X, dtype=float), np.asarray(y, dtype=int), n_missing


def _defined_features(
    rows: Sequence[Mapping[str, Any]],
    names: Sequence[str],
) -> list[str]:
    return [
        name
        for name in names
        if any(row["zvalues"].get(name) is not None for row in rows)
    ]


def _rows_for(
    rows_by_subject: Mapping[str, Sequence[Mapping[str, Any]]],
    condition: str,
) -> dict[str, list[Mapping[str, Any]]]:
    out: dict[str, list[Mapping[str, Any]]] = {}
    for subject, rows in sorted(rows_by_subject.items()):
        selected = [row for row in rows if row.get("condition_id") == condition]
        if selected:
            out[subject] = selected
    return out


def reference_transfer(
    rows_by_subject: Mapping[str, Sequence[Mapping[str, Any]]],
    feature_names: Sequence[str],
    *,
    view: str,
    train_condition: str = swell.C0,
    eval_condition: str = swell.C0,
) -> dict[str, Any]:
    """LOSO con entrenamiento en ``train_condition`` y evaluación sin reentrenar.

    Las features ausentes en evaluación se imputan con la mediana del
    entrenamiento (``SimpleImputer``); si una condición no tiene ninguna feature
    definida se declara no evaluable en vez de inventar un balanced.
    """
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (
        accuracy_score,
        balanced_accuracy_score,
        f1_score,
        roc_auc_score,
    )
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    names = list(feature_names)
    eval_by_subject = _rows_for(rows_by_subject, eval_condition)
    train_by_subject = _rows_for(rows_by_subject, train_condition)
    if not eval_by_subject:
        return {
            "available": False,
            "view": view,
            "condition": eval_condition,
            "train_condition": train_condition,
            "eval_condition": eval_condition,
            "reason": "sin ventanas en la condición evaluada",
        }
    all_eval_rows = [row for rows in eval_by_subject.values() for row in rows]
    defined = _defined_features(all_eval_rows, names)
    if not defined:
        return {
            "available": False,
            "view": view,
            "condition": eval_condition,
            "train_condition": train_condition,
            "eval_condition": eval_condition,
            "n_windows": len(all_eval_rows),
            "n_subjects": len(eval_by_subject),
            "n_features": len(names),
            "n_features_defined": 0,
            "reason": "sin features definidas en la condición evaluada",
        }

    predictions: list[int] = []
    probabilities: list[float] = []
    y_true: list[int] = []
    n_imputed = 0
    folds: list[dict[str, Any]] = []
    for held_out, eval_rows in sorted(eval_by_subject.items()):
        train_rows = [
            row
            for subject, rows in train_by_subject.items()
            if subject != held_out
            for row in rows
        ]
        if not train_rows:
            continue
        X_train, y_train, _ = _matrix(train_rows, names)
        if len(set(y_train.tolist())) < 2:
            continue
        X_eval, y_eval, missing_eval = _matrix(eval_rows, names)
        n_imputed += missing_eval
        if len(set(y_eval.tolist())) < 2:
            continue
        model = make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            StandardScaler(),
            LogisticRegression(max_iter=2000, class_weight="balanced"),
        )
        model.fit(X_train, y_train)
        pred = model.predict(X_eval)
        proba = model.predict_proba(X_eval)[:, 1]
        predictions.extend(int(value) for value in pred)
        probabilities.extend(float(value) for value in proba)
        y_true.extend(int(value) for value in y_eval)
        folds.append(
            {
                "subject": held_out,
                "n": int(len(eval_rows)),
                "n_stress": int((y_eval == 1).sum()),
                "n_nonstress": int((y_eval == 0).sum()),
                "accuracy": float(accuracy_score(y_eval, pred)),
                "balanced_accuracy": float(balanced_accuracy_score(y_eval, pred)),
            }
        )

    if not y_true:
        return {
            "available": False,
            "view": view,
            "condition": eval_condition,
            "train_condition": train_condition,
            "eval_condition": eval_condition,
            "reason": "muestra insuficiente para LOSO",
        }
    y_array = np.asarray(y_true, dtype=int)
    pred_array = np.asarray(predictions, dtype=int)
    prob_array = np.asarray(probabilities, dtype=float)
    balanced = float(balanced_accuracy_score(y_array, pred_array))
    result = {
        "available": True,
        "view": view,
        "condition": eval_condition,
        "train_condition": train_condition,
        "eval_condition": eval_condition,
        "n_windows": int(len(y_array)),
        "n_subjects": int(len(folds)),
        "n_features": len(names),
        "n_features_defined": len(defined),
        "defined_features": defined,
        "n_imputed": int(n_imputed),
        "accuracy": float(accuracy_score(y_array, pred_array)),
        "balanced_accuracy": balanced,
        "f1_macro": float(f1_score(y_array, pred_array, average="macro")),
        "auroc": (
            float(roc_auc_score(y_array, prob_array))
            if len(set(y_array.tolist())) == 2
            else float("nan")
        ),
        "coverage": 1.0,
        "thresholds": {"minimum": REFERENCE_MINIMUM, "target": REFERENCE_TARGET},
        "verdict": (
            "pass"
            if balanced >= REFERENCE_TARGET
            else "minimum"
            if balanced >= REFERENCE_MINIMUM
            else "fail"
        ),
        "folds": folds,
    }
    return result


def _bootstrap_ci(values: Sequence[float], *, n_boot: int, seed: int) -> dict[str, Any]:
    array = np.asarray([float(v) for v in values if math.isfinite(float(v))], dtype=float)
    if array.size == 0:
        return {"lo": float("nan"), "hi": float("nan"), "n": 0}
    if array.size < 2 or n_boot <= 0:
        return {"lo": float("nan"), "hi": float("nan"), "n": int(array.size)}
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot, dtype=float)
    for index in range(n_boot):
        draws[index] = float(array[rng.integers(0, array.size, array.size)].mean())
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {"lo": float(lo), "hi": float(hi), "n": int(array.size)}


def summarize_folds(
    result: Mapping[str, Any],
    *,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    if not result.get("available"):
        return {"n_subjects": 0}
    values = [float(fold["balanced_accuracy"]) for fold in result.get("folds", [])]
    array = np.asarray(values, dtype=float)
    if array.size == 0:
        return {"n_subjects": 0}
    return {
        "n_subjects": int(array.size),
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "sd": float(array.std(ddof=1)) if array.size > 1 else float("nan"),
        "min": float(array.min()),
        "max": float(array.max()),
        "mean_ci95": _bootstrap_ci(array.tolist(), n_boot=n_boot, seed=seed),
    }


# ---------------------------------------------------------------------------
# P0 de la firma
# ---------------------------------------------------------------------------


def signature_check_values(
    rows_by_subject: Mapping[str, Mapping[str, Mapping[str, float | None]]],
    labels: Mapping[str, str],
    subjects: Sequence[str],
    *,
    features: Sequence[str] | frozenset[str],
    threshold: int,
) -> dict[str, Any]:
    names = sorted(features)
    observed: dict[str, dict[str, list[float]]] = {
        metric: {"stress": [], "non-stress": []} for metric in names
    }
    for subject in subjects:
        for window_id, row in rows_by_subject.get(subject, {}).items():
            label = labels.get(window_id)
            if label not in {"stress", "baseline", "non-stress"}:
                continue
            side = "stress" if label == "stress" else "non-stress"
            for metric in names:
                value = row.get(metric)
                if value is not None:
                    observed[metric][side].append(float(value))
    rows: list[dict[str, Any]] = []
    n_matching = 0
    for metric in names:
        stress = observed[metric]["stress"]
        non_stress = observed[metric]["non-stress"]
        z_stress = float(np.median(stress)) if stress else float("nan")
        z_non = float(np.median(non_stress)) if non_stress else float("nan")
        expected = sign_of(metric, names)
        if math.isnan(z_stress) or math.isnan(z_non) or z_stress == z_non:
            matches: bool | None = None
        else:
            matches = (z_stress - z_non) * expected > 0
        if matches:
            n_matching += 1
        signature = swell.STRESS_SIGNATURE.get(metric)
        rows.append(
            {
                "metric": metric,
                "channel": signature.channel if signature else None,
                "level": signature.level if signature else None,
                "expected_sign": expected,
                "z_stress": z_stress,
                "z_non_stress": z_non,
                "matches": matches,
                "n_stress": len(stress),
                "n_non_stress": len(non_stress),
            }
        )
    return {
        "features": names,
        "n_features": len(names),
        "n_matching": n_matching,
        "threshold": threshold,
        "passes": n_matching >= threshold,
        "feature_rows": rows,
    }


def signature_loso(
    rows_by_subject: Mapping[str, Mapping[str, Mapping[str, float | None]]],
    labels: Mapping[str, str],
    subjects: Sequence[str],
    *,
    features: Sequence[str] | frozenset[str],
    threshold: int,
) -> dict[str, Any]:
    ordered = list(subjects)
    full = signature_check_values(
        rows_by_subject, labels, ordered, features=features, threshold=threshold
    )
    full_matches = {row["metric"]: row["matches"] for row in full["feature_rows"]}
    rows: list[dict[str, Any]] = []
    stability = {metric: 0 for metric in full["features"]}
    for held_out in ordered:
        rest = [subject for subject in ordered if subject != held_out]
        result = signature_check_values(
            rows_by_subject, labels, rest, features=features, threshold=threshold
        )
        rows.append(
            {
                "held_out": held_out,
                "n_subjects": len(rest),
                "n_matching": result["n_matching"],
                "passes": result["passes"],
            }
        )
        for row in result["feature_rows"]:
            if row["matches"] == full_matches[row["metric"]]:
                stability[row["metric"]] += 1
    counts = [row["n_matching"] for row in rows]
    return {
        "n_subjects": len(ordered),
        "full": full,
        "rows": rows,
        "n_matching_min": min(counts) if counts else None,
        "n_matching_max": max(counts) if counts else None,
        "all_pass": all(row["passes"] for row in rows) if rows else None,
        "feature_stability": [
            {
                "metric": metric,
                "n_same_sign": stability[metric],
                "n_folds": len(rows),
                "stable": stability[metric] == len(rows),
            }
            for metric in full["features"]
        ],
    }


# ---------------------------------------------------------------------------
# Fase prepare
# ---------------------------------------------------------------------------


def _prompt_stats(prompt_rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, list[int]] = defaultdict(list)
    for row in prompt_rows:
        grouped[str(row["condition_id"])].append(int(row["estimated_tokens"]))
    out: dict[str, Any] = {"by_condition": {}, "all": {}}
    all_tokens: list[int] = []
    for condition, tokens in sorted(grouped.items()):
        all_tokens.extend(tokens)
        out["by_condition"][condition] = {
            "n": len(tokens),
            "min": min(tokens),
            "max": max(tokens),
            "mean": float(np.mean(tokens)),
        }
    if all_tokens:
        out["all"] = {
            "n": len(all_tokens),
            "min": min(all_tokens),
            "max": max(all_tokens),
            "mean": float(np.mean(all_tokens)),
        }
    return out


def phase_prepare(args: argparse.Namespace) -> int:
    data_root = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    subjects = parse_subjects(args.subjects)
    n_boot = int(args.n_boot)
    seed = int(args.seed)
    cfg = swell.feature_config()

    if output_dir.exists() and any(output_dir.iterdir()) and not args.force and not args.dry_run:
        print(f"[SWELL] {output_dir} ya tiene contenido; usa --force para regenerarlo.")
        return 3

    print(f"[SWELL] cohorte: {subjects}")
    rows = swell.parse_f1(root=data_root)
    overview = swell.parse_overview(root=data_root)
    f2_rows = swell.parse_f2(root=data_root)
    table_audit = swell.audit_tables(rows, overview, f2_rows)
    cohort = swell.cohort_summary(rows)

    primary_windows = swell.select_windows(rows, subjects, require_all_three=True)
    sensitivity_windows = swell.select_windows(rows, subjects, require_all_three=False)
    primary_ids = {window.window_id for window in primary_windows}

    issues: list[str] = []
    if table_audit["label_mismatches"]:
        issues.append(
            f"etiquetas F1/overview discrepantes: {len(table_audit['label_mismatches'])}"
        )
    is_full_cohort = tuple(subjects) == swell.COHORT_SUBJECTS
    if is_full_cohort:
        if len(primary_windows) != swell.EXPECTED_PRIMARY_WINDOWS:
            issues.append(
                f"ventanas primarias {len(primary_windows)} != "
                f"{swell.EXPECTED_PRIMARY_WINDOWS} esperadas"
            )
        if len(sensitivity_windows) != swell.EXPECTED_SCL_ONLY_WINDOWS:
            issues.append(
                f"ventanas SCL-only {len(sensitivity_windows)} != "
                f"{swell.EXPECTED_SCL_ONLY_WINDOWS} esperadas"
            )

    raw_headers: dict[tuple[str, int], dict[str, Any]] = {}
    blocks_by_subject: dict[str, list[int]] = defaultdict(list)
    for window in sensitivity_windows:
        if window.block not in blocks_by_subject[window.subject]:
            blocks_by_subject[window.subject].append(window.block)
    for subject in subjects:
        blocks_by_subject[subject] = sorted(blocks_by_subject.get(subject, []))
        for block in blocks_by_subject[subject]:
            try:
                raw_path = swell.raw_file_for(subject, block, data_root)
                header = swell.parse_poly5_header(raw_path)
            except swell.SwellError as exc:
                issues.append(f"{subject} bloque {block}: {exc}")
                continue
            if abs(header.fs - swell.FS_RAW) > 1e-6:
                issues.append(
                    f"{subject} bloque {block}: fs {header.fs} != {swell.FS_RAW}"
                )
            if header.n_channels < 8:
                issues.append(
                    f"{subject} bloque {block}: {header.n_channels} canales < 8"
                )
            raw_headers[(subject, block)] = {
                "file": raw_path.name,
                "version": header.version,
                "fs": header.fs,
                "n_channels": header.n_channels,
                "n_samples": header.n_blocks * header.samples_per_block,
                "start_time": header.start_time.isoformat(timespec="seconds"),
            }

    print(
        f"[SWELL] F1 {len(rows)} filas | cohorte: {len(primary_windows)} primarias, "
        f"{len(sensitivity_windows)} SCL-only | crudos: {len(raw_headers)}"
    )
    if args.dry_run:
        print(
            f"[SWELL] dry-run: {len(primary_windows)} ventanas primarias, "
            f"{len(sensitivity_windows)} SCL-only, "
            f"{len(primary_windows) * len(swell.CONDITIONS)} prompts previstos. "
            f"Incidencias: {len(issues)}"
        )
        return 0 if not issues else 4

    started = time.time()
    primary_rows_by_subject: dict[str, list[dict[str, Any]]] = {}
    primary_z_rows: dict[str, dict[str, dict[str, float | None]]] = {}
    primary_labels: dict[str, str] = {}
    sens_rows_by_subject: dict[str, list[dict[str, Any]]] = {}
    sens_z_rows: dict[str, dict[str, dict[str, float | None]]] = {}
    sens_labels: dict[str, str] = {}
    all_prompt_rows: list[dict[str, Any]] = []
    all_condition_rows: list[dict[str, Any]] = []
    alignment_diffs: list[float] = []
    raw_errors: list[str] = []
    leakage_errors: list[str] = []

    for subject in subjects:
        subject_sensitivity = sorted(
            (w for w in sensitivity_windows if w.subject == subject),
            key=lambda w: (w.block, w.timestamp),
        )
        subject_primary_ids = {w.window_id for w in primary_windows if w.subject == subject}
        records: list[dict[str, Any]] = []
        windows_rows: list[dict[str, Any]] = []
        features_rows: list[dict[str, Any]] = []
        labels_rows: list[dict[str, Any]] = []

        by_block: dict[int, list[swell.SwellWindow]] = defaultdict(list)
        for window in subject_sensitivity:
            by_block[window.block].append(window)

        for block, block_windows in sorted(by_block.items()):
            raw_path = swell.raw_file_for(subject, block, data_root)
            raw_data = swell.read_poly5_channels(raw_path)
            header = raw_data.header
            eda_index = raw_data.channels.index(swell.RAW_EDA_CHANNEL)
            for window in block_windows:
                in_primary = window.window_id in subject_primary_ids
                minute_index = swell.raw_minute_index(window.timestamp, header.start_time)
                start_raw = minute_index * swell.WINDOW_SAMPLES_RAW
                end_raw = start_raw + swell.WINDOW_SAMPLES_RAW
                alignment: dict[str, Any] = {
                    "raw_file": raw_path.name,
                    "raw_start_time": header.start_time.isoformat(timespec="seconds"),
                    "minute_index": minute_index,
                    "f1_scl": window.scl,
                }
                try:
                    raw_scl_mean = float(
                        raw_data.values[start_raw:end_raw, eda_index].astype(np.float64).mean()
                    )
                    segment = swell.segment_for_window(raw_data, minute_index)
                    abs_diff = (
                        abs(raw_scl_mean - float(window.scl))
                        if window.scl is not None
                        else None
                    )
                    alignment["raw_scl_mean"] = raw_scl_mean
                    alignment["abs_diff"] = abs_diff
                    if abs_diff is not None:
                        alignment_diffs.append(abs_diff)
                    clean_features, clean_notes = swell.extract_features(segment, cfg)
                    condition_features = (
                        swell.extract_condition_features(segment, cfg)
                        if in_primary
                        else None
                    )
                except swell.SwellError as exc:
                    raw_errors.append(f"{window.window_id}: {exc}")
                    alignment["error"] = str(exc)
                    clean_features, clean_notes = swell.extract_features(
                        {"ecg": np.array([np.nan]), "eda": np.array([np.nan])}, cfg
                    )
                    condition_features = None
                clean_flat = swell.flatten_features(clean_features)
                window_row = {
                    "window_id": window.window_id,
                    "window_id_opaque": window.window_id_opaque,
                    "subject": window.subject,
                    "block": window.block,
                    "condition": window.condition,
                    "label": window.label,
                    "class": window.klass,
                    "timestamp": swell.format_timestamp_ms(window.timestamp),
                    "source_row": window.source_row,
                    "in_primary": in_primary,
                    "f1": {
                        "hr": window.hr,
                        "rmssd_s": window.rmssd_s,
                        "rmssd_ms": (
                            None if window.rmssd_s is None else window.rmssd_s * 1000.0
                        ),
                        "scl": window.scl,
                    },
                    "alignment": alignment,
                }
                windows_rows.append(window_row)
                features_rows.append(
                    {
                        "window_id": window.window_id,
                        "window_id_opaque": window.window_id_opaque,
                        "in_primary": in_primary,
                        "features": clean_features,
                        "notes": clean_notes,
                        "alignment": alignment,
                    }
                )
                labels_rows.append(
                    {
                        "window_id": window.window_id,
                        "window_id_opaque": window.window_id_opaque,
                        "subject": window.subject,
                        "block": window.block,
                        "condition": window.condition,
                        "label": window.label,
                        "class": window.klass,
                        "in_primary": in_primary,
                    }
                )
                records.append(
                    {
                        "window": window,
                        "in_primary": in_primary,
                        "alignment": alignment,
                        "features": clean_features,
                        "notes": clean_notes,
                        "flat": clean_flat,
                        "condition_features": condition_features,
                    }
                )

        primary_records = [record for record in records if record["in_primary"]]
        centers, scales = swell.reference_from_rows(
            [{"flat": record["flat"]} for record in primary_records],
            swell.ALL_FEATURES,
        )
        subject_condition_rows: list[dict[str, Any]] = []
        subject_prompt_rows: list[dict[str, Any]] = []
        subject_z_rows: dict[str, dict[str, float | None]] = {}
        for record in primary_records:
            window: swell.SwellWindow = record["window"]
            condition_features = record["condition_features"] or {}
            for condition in swell.CONDITIONS:
                if condition in condition_features:
                    condition_feature_nested = condition_features[condition][0]
                    flat_condition = swell.flatten_features(condition_feature_nested)
                else:
                    flat_condition = swell.empty_flat()
                flat_condition = {
                    name: flat_condition.get(name) for name in swell.ALL_FEATURES
                }
                zvalues = swell.z_from_reference(flat_condition, centers, scales)
                condition_row = {
                    "window_id": window.window_id,
                    "condition_id": condition,
                    "label": window.label,
                    "class": window.klass,
                    "zvalues": zvalues,
                    "n_available": sum(value is not None for value in zvalues.values()),
                }
                subject_condition_rows.append(condition_row)
                all_condition_rows.append(condition_row)
                prompt = swell.build_prompt(window, zvalues, int(args.num_ctx))
                try:
                    assert_no_leakage(prompt)
                except Exception as exc:  # noqa: BLE001
                    leakage_errors.append(f"{window.window_id}/{condition}: {exc}")
                prompt_row = {
                    "window_id": window.window_id,
                    "window_id_opaque": window.window_id_opaque,
                    "condition_id": condition,
                    "prompt": prompt,
                    "prompt_sha256": sha256_text(prompt),
                    "estimated_tokens": estimate_tokens(prompt),
                    "n_available": sum(value is not None for value in zvalues.values()),
                }
                subject_prompt_rows.append(prompt_row)
                all_prompt_rows.append(prompt_row)
                if condition == swell.C0:
                    subject_z_rows[window.window_id] = zvalues
                    primary_labels[window.window_id] = window.klass
        primary_rows_by_subject[subject] = subject_condition_rows
        primary_z_rows[subject] = subject_z_rows

        sens_centers, sens_scales = swell.reference_from_rows(
            [{"flat": record["flat"]} for record in records],
            swell.ALL_FEATURES,
        )
        subject_sens_rows: list[dict[str, Any]] = []
        subject_sens_z: dict[str, dict[str, float | None]] = {}
        for record in records:
            window = record["window"]
            flat = {name: record["flat"].get(name) for name in swell.ALL_FEATURES}
            zvalues = swell.z_from_reference(flat, sens_centers, sens_scales)
            subject_sens_rows.append(
                {
                    "window_id": window.window_id,
                    "condition_id": swell.C0,
                    "label": window.label,
                    "class": window.klass,
                    "zvalues": zvalues,
                    "n_available": sum(value is not None for value in zvalues.values()),
                }
            )
            subject_sens_z[window.window_id] = zvalues
            sens_labels[window.window_id] = window.klass
        sens_rows_by_subject[subject] = subject_sens_rows
        sens_z_rows[subject] = subject_sens_z

        per_subject_alignment = [
            record["alignment"].get("abs_diff")
            for record in records
            if record["alignment"].get("abs_diff") is not None
        ]
        write_json(
            output_dir / "data" / f"{subject}.json",
            {
                "subject": subject,
                "primary_windows": len(primary_records),
                "scl_only_windows": len(records),
                "raw_files": {
                    str(block): raw_headers[(subject, block)]
                    for block in sorted(by_block)
                    if (subject, block) in raw_headers
                },
                "alignment": {
                    "n_checked": len(per_subject_alignment),
                    "median_abs_diff": (
                        float(np.median(per_subject_alignment))
                        if per_subject_alignment
                        else None
                    ),
                    "max_abs_diff": (
                        float(np.max(per_subject_alignment))
                        if per_subject_alignment
                        else None
                    ),
                },
            },
        )
        write_jsonl_atomic(output_dir / "windows" / f"{subject}.windows.jsonl", windows_rows)
        write_jsonl_atomic(output_dir / "features" / f"{subject}.features.jsonl", features_rows)
        write_jsonl_atomic(output_dir / "labels" / f"{subject}.labels.jsonl", labels_rows)
        write_jsonl_atomic(
            output_dir / "conditions" / f"{subject}.conditions.jsonl",
            subject_condition_rows,
        )
        write_jsonl_atomic(
            output_dir / "prompts" / f"{subject}.prompts.jsonl",
            subject_prompt_rows,
        )
        write_json(
            output_dir / "reference" / f"{subject}.json",
            {
                "subject": subject,
                "primary": {
                    "centers": centers,
                    "scales": scales,
                    "n_windows": len(primary_records),
                },
                "sensitivity_scl_only": {
                    "centers": sens_centers,
                    "scales": sens_scales,
                    "n_windows": len(records),
                },
            },
        )
        print(
            f"[SWELL] {subject}: {len(records)} ventanas "
            f"({len(primary_records)} primarias), "
            f"{len(subject_prompt_rows)} prompts"
        )

    # Auditoría global de alineación
    max_diff = float(np.max(alignment_diffs)) if alignment_diffs else None
    median_diff = float(np.median(alignment_diffs)) if alignment_diffs else None
    n_beyond = sum(1 for value in alignment_diffs if value > ALIGNMENT_TOLERANCE)
    if raw_errors:
        issues.extend(raw_errors)
    if n_beyond:
        issues.append(
            f"{n_beyond} ventanas con |SCL_cruda - SCL_F1| > {ALIGNMENT_TOLERANCE}"
        )
    if len(alignment_diffs) != len(sensitivity_windows):
        issues.append(
            f"alineaciones {len(alignment_diffs)} != ventanas SCL-only "
            f"{len(sensitivity_windows)}"
        )

    # Referencias
    references: dict[str, dict[str, Any]] = {}
    for view, names in VIEWS.items():
        references[view] = {}
        for condition in swell.CONDITIONS:
            references[view][condition] = reference_transfer(
                primary_rows_by_subject,
                names,
                view=view,
                train_condition=swell.C0,
                eval_condition=condition,
            )
    sensitivity_reference: dict[str, Any] = {}
    for view, names in VIEWS.items():
        sensitivity_reference[view] = reference_transfer(
            sens_rows_by_subject,
            names,
            view=view,
            train_condition=swell.C0,
            eval_condition=swell.C0,
        )

    full_c0 = references[VIEW_FULL][swell.C0]
    reference_adequacy = {
        "A1": {
            "view": VIEW_FULL,
            "condition": swell.C0,
            "balanced_accuracy": full_c0.get("balanced_accuracy"),
            "subjects": summarize_folds(full_c0, n_boot=n_boot, seed=seed),
        },
        "A3": {
            condition: {
                "available": references[VIEW_FULL][condition].get("available"),
                "balanced_accuracy": references[VIEW_FULL][condition].get(
                    "balanced_accuracy"
                ),
                "n_features_defined": references[VIEW_FULL][condition].get(
                    "n_features_defined"
                ),
                "subjects": summarize_folds(
                    references[VIEW_FULL][condition], n_boot=n_boot, seed=seed
                ),
            }
            for condition in swell.CONDITIONS
        },
        "B": {
            "available": False,
            "reason": "fase 0 sin respuestas del LLM; se evaluará en etapa 2 (TOST)",
        },
    }

    # P0 firma
    primary_labels_p0 = {
        wid: ("stress" if label == "stress" else "baseline")
        for wid, label in primary_labels.items()
    }
    sens_labels_p0 = {
        wid: ("stress" if label == "stress" else "baseline")
        for wid, label in sens_labels.items()
    }
    signature_features = swell.signature_features()
    p0_primary_full = signature_check_values(
        primary_z_rows,
        primary_labels_p0,
        subjects,
        features=signature_features,
        threshold=swell.P0_THRESHOLD,
    )
    p0_primary = {
        "condition": swell.C0,
        "features": signature_features,
        "n_features": len(signature_features),
        "threshold": swell.P0_THRESHOLD,
        "n_matching": p0_primary_full["n_matching"],
        "passes": p0_primary_full["passes"],
        "feature_rows": p0_primary_full["feature_rows"],
        "loso": signature_loso(
            primary_z_rows,
            primary_labels_p0,
            subjects,
            features=signature_features,
            threshold=swell.P0_THRESHOLD,
        ),
    }
    p0_sensitivity_full = signature_check_values(
        sens_z_rows,
        sens_labels_p0,
        subjects,
        features=signature_features,
        threshold=swell.P0_THRESHOLD,
    )
    p0_sensitivity = {
        "condition": swell.C0,
        "features": signature_features,
        "n_features": len(signature_features),
        "threshold": swell.P0_THRESHOLD,
        "n_matching": p0_sensitivity_full["n_matching"],
        "passes": p0_sensitivity_full["passes"],
        "feature_rows": p0_sensitivity_full["feature_rows"],
        "loso": signature_loso(
            sens_z_rows,
            sens_labels_p0,
            subjects,
            features=signature_features,
            threshold=swell.P0_THRESHOLD,
        ),
    }

    # Disponibilidad de features por condición
    availability: dict[str, dict[str, Any]] = {}
    totals_by_condition: dict[str, int] = defaultdict(int)
    available_by_condition: dict[str, dict[str, int]] = defaultdict(
        lambda: defaultdict(int)
    )
    for row in all_condition_rows:
        condition = row["condition_id"]
        totals_by_condition[condition] += 1
        for name in swell.ALL_FEATURES:
            if row["zvalues"].get(name) is not None:
                available_by_condition[condition][name] += 1
    for condition in swell.CONDITIONS:
        total = totals_by_condition.get(condition, 0)
        availability[condition] = {
            name: {
                "available": available_by_condition[condition].get(name, 0),
                "total": total,
                "fraction": (
                    available_by_condition[condition].get(name, 0) / total
                    if total
                    else None
                ),
            }
            for name in swell.ALL_FEATURES
        }

    prompt_stats = _prompt_stats(all_prompt_rows)
    max_tokens = prompt_stats.get("all", {}).get("max")
    expected_prompts = len(primary_windows) * len(swell.CONDITIONS)
    prompt_ok = (
        max_tokens is not None
        and int(max_tokens) <= int(args.num_ctx)
        and len(all_prompt_rows) == expected_prompts
        and not leakage_errors
    )
    if leakage_errors:
        issues.extend(leakage_errors)
    if len(all_prompt_rows) != expected_prompts:
        issues.append(
            f"prompts {len(all_prompt_rows)} != {expected_prompts} esperados"
        )
    data_ok = not issues
    reference_ok = bool(
        full_c0.get("available")
        and full_c0.get("balanced_accuracy", float("nan")) >= REFERENCE_MINIMUM
    )
    counts_ok = (
        not is_full_cohort
        or (
            len(primary_windows) == swell.EXPECTED_PRIMARY_WINDOWS
            and len(sensitivity_windows) == swell.EXPECTED_SCL_ONLY_WINDOWS
        )
    )
    checks = [
        {
            "name": "tables_labels_and_counts",
            "passed": bool(data_ok and counts_ok),
        },
        {
            "name": "raw_alignment",
            "passed": bool(data_ok and not raw_errors and not n_beyond),
            "value": max_diff,
            "tolerance": ALIGNMENT_TOLERANCE,
        },
        {
            "name": "prompt_format_and_leakage",
            "passed": bool(prompt_ok),
            "max_tokens": max_tokens,
            "num_ctx": int(args.num_ctx),
        },
        {
            "name": "reference_c0_minimum",
            "passed": reference_ok,
            "value": full_c0.get("balanced_accuracy"),
            "threshold": REFERENCE_MINIMUM,
        },
    ]
    p0_ok = bool(p0_primary["passes"])
    gate = {
        "phase0_overall": "pass" if all(check["passed"] for check in checks) else "fail",
        "checks": checks,
        "p0_signature": {
            "passed": p0_ok,
            "n_matching": p0_primary["n_matching"],
            "threshold": swell.P0_THRESHOLD,
            "n_features": len(signature_features),
        },
        "reference_thresholds": {
            "minimum": REFERENCE_MINIMUM,
            "target": REFERENCE_TARGET,
            "verdict": full_c0.get("verdict"),
        },
        "B_equivalence": {"available": False, "reason": "pendiente de etapa 2 (LLM)"},
    }

    file_hashes = {
        "F1": swell.sha256_file(swell.f1_path(data_root)),
        "F2": swell.sha256_file(swell.f2_path(data_root)),
        "overview": swell.sha256_file(swell.overview_path(data_root)),
    }
    report = {
        "phase": "0",
        "dataset": "SWELL-KW",
        "generated_at": utc_now(),
        "data_dir": str(data_root),
        "output_dir": str(output_dir),
        "cohort": swell.cohort_metadata(),
        "subjects": list(subjects),
        "cohort_audit": cohort,
        "tables": table_audit,
        "conditions": list(swell.CONDITIONS),
        "condition_notes": swell.CONDITION_NOTES,
        "feature_version": FEATURE_VERSION,
        "views": {view: list(names) for view, names in VIEWS.items()},
        "signature_features": signature_features,
        "signature_table": swell.signature_rows(),
        "n_primary_windows": len(primary_windows),
        "n_scl_only_windows": len(sensitivity_windows),
        "n_prompts": len(all_prompt_rows),
        "n_prompts_expected": expected_prompts,
        "feature_availability": availability,
        "reference": {
            "views": references,
            "sensitivity_scl_only_c0": sensitivity_reference,
        },
        "reference_adequacy": reference_adequacy,
        "p0": {
            "primary": p0_primary,
            "sensitivity_scl_only": p0_sensitivity,
        },
        "prompt_stats": prompt_stats,
        "validation": {
            "all_ok": bool(data_ok and prompt_ok),
            "issues": issues,
            "label_mismatches": table_audit["label_mismatches"],
            "n_timestamps_repaired": table_audit["n_timestamps_repaired"],
            "raw_alignment": {
                "n_checked": len(alignment_diffs),
                "max_abs_diff": max_diff,
                "median_abs_diff": median_diff,
                "tolerance": ALIGNMENT_TOLERANCE,
                "n_beyond_tolerance": n_beyond,
            },
            "raw_headers": {
                f"{subject}:c{block}": info
                for (subject, block), info in sorted(raw_headers.items())
            },
        },
        "gate": gate,
        "file_sha256": file_hashes,
        "data_sha256": combined_hash(list(file_hashes.values())),
        "elapsed_s": round(time.time() - started, 2),
        "notes": [
            "Fase 0 sin llamadas al LLM.",
            "Etiqueta primaria N (no estrés) frente a I/T (estrés); R se excluye.",
            "La cohorte primaria exige HR+RMSSD+SCL en F1 (703 ventanas); la sensibilidad SCL-only tiene 820.",
            "La firma disponible es el subconjunto sin respiración de 11/12 features (NO_RESP_FEATURES).",
            "C1/C2/C4 se aplican al array antes de extraer features; la referencia se entrena en C0 y se evalúa sin reentrenar en las demás condiciones.",
            "A1/A3 se reportan por sujeto con bootstrap; B (paridad LLM-referencia) queda pendiente de etapa 2.",
            "P0 usa el umbral congelado 10/11; su fallo limita la lectura de H5 en este corpus, no la extracción de fase 0.",
        ],
    }
    write_json(output_dir / "phase0_report.json", report)
    write_json(
        output_dir / "manifest.json",
        {
            "phase": "0",
            "dataset": "SWELL-KW",
            "generated_at": report["generated_at"],
            "data_dir": report["data_dir"],
            "subjects": list(subjects),
            "cohort": report["cohort"],
            "conditions": report["conditions"],
            "n_primary_windows": len(primary_windows),
            "n_scl_only_windows": len(sensitivity_windows),
            "n_prompts": len(all_prompt_rows),
            "num_ctx": int(args.num_ctx),
            "feature_version": FEATURE_VERSION,
            "data_sha256": report["data_sha256"],
            "phase0_overall": gate["phase0_overall"],
            "p0_verdict": "pass" if p0_ok else "fail",
        },
    )

    print(
        f"[SWELL] fase 0 {gate['phase0_overall']}: {len(subjects)} sujetos, "
        f"{len(primary_windows)} ventanas primarias, {len(sensitivity_windows)} SCL-only, "
        f"{len(all_prompt_rows)} prompts; tokens max {max_tokens}; "
        f"alineación max {max_diff}; {report['elapsed_s']} s"
    )
    if full_c0.get("available"):
        print(
            f"[SWELL] referencia {VIEW_FULL} C0: balanced "
            f"{full_c0['balanced_accuracy']:.3f} (AUROC {full_c0['auroc']:.3f}, "
            f"imputadas {full_c0['n_imputed']}) -> {full_c0['verdict']}"
        )
    else:
        print(f"[SWELL] referencia {VIEW_FULL} C0: no disponible ({full_c0.get('reason')})")
    for condition in swell.CONDITIONS:
        result = references[VIEW_FULL][condition]
        if result.get("available"):
            print(
                f"[SWELL] referencia {VIEW_FULL} {condition}: balanced "
                f"{result['balanced_accuracy']:.3f} "
                f"(definidas {result['n_features_defined']}/{result['n_features']})"
            )
        else:
            print(
                f"[SWELL] referencia {VIEW_FULL} {condition}: no evaluable "
                f"({result.get('reason', 'sin datos')})"
            )
    print(
        f"[SWELL] P0 primaria: {p0_primary['n_matching']}/"
        f"{len(signature_features)} {'pass' if p0_ok else 'fail'} "
        f"(umbral {swell.P0_THRESHOLD})"
    )
    print(f"[SWELL] salida: {output_dir}")
    return 0 if data_ok and prompt_ok else 4


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=["prepare"], default="prepare")
    parser.add_argument("--data-dir", default=str(swell.SWELL_ROOT))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--subjects", default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--num-ctx", type=int, default=8192)
    parser.add_argument("--n-boot", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if args.phase == "prepare":
        return phase_prepare(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
