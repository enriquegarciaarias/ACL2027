"""Fase 0 del brazo externo UBFC-Phys: integración sin llamadas al LLM.

El runner construye, para la cohorte congelada (o un subconjunto explícito):

- las 9 ventanas por sujeto (3 por tarea, 60 s, sin solape);
- las features absolutas de EDA (10) y BVP (6);
- la referencia intra-sujeto mediana/IQR de las ventanas limpias;
- las condiciones C0/C1/C2 de la vista primaria EDA-only y C0/C1/C2/C4 de la
  sensibilidad EDA+BVP;
- los prompts numéricos, con IDs opacos y sin etiqueta, sujeto, escenario, SQI
  ni tiempo;
- una referencia supervisada LOSO para saber si la tarea es resoluble antes de
  gastar llamadas.

No importa el cliente LLM ni ejecuta Ollama: la fase 0 es de integración. El
diseño y el umbral de resolubilidad están congelados en
``docs/piloto_ubfc.md``.

Ejemplos::

    python scripts/run_p4_ubfc.py --phase prepare --subjects s1
    python scripts/run_p4_ubfc.py --phase prepare
    python scripts/run_p4_ubfc.py --phase prepare --views primary
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sources.external import ubfc
from sources.external.paths import UBFC_DIR
from sources.phase2.prompt_builder import assert_no_leakage, estimate_tokens


DEFAULT_OUTPUT = REPO_ROOT / "results" / "output" / "UBFC" / "PHASE2" / "phase0"

#: Canales que UBFC-Phys puede citar en un claim. El validador general solo deja
#: los canales de pecho de WESAD (``ecg``/``eda``/``resp``/``temp``); en este
#: corpus no hay ECG ni respiración y el BVP sí es una modalidad observada, así
#: que sin esta lista un claim de pulso invalidaría la respuesta entera.
UBFC_CLAIM_CHANNELS: tuple[str, ...] = ("eda", "bvp")
FEATURE_VERSION = "ubfc-phys-stress-v1"


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------


def utc_now() -> str:
    """Marca temporal UTC (segundos)."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_json(path: Path, payload: Any) -> None:
    """Escribe JSON indentado."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def write_jsonl_atomic(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    """Escribe un JSONL completo de forma atómica."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Lee un JSONL tolerando la última línea incompleta (proceso cortado)."""
    if not Path(path).is_file():
        return []
    rows: list[dict[str, Any]] = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def append_jsonl(path: Path, row: Mapping[str, Any]) -> None:
    """Añade una línea y la vuelca a disco (reanudable sin perder trabajo)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def prepared_subjects(output_dir: Path) -> tuple[str, ...]:
    """Sujetos con etiquetas preparadas en ``output_dir``, en orden de cohorte."""
    return tuple(
        subject
        for subject in ubfc.COHORT_SUBJECTS
        if (output_dir / "labels" / f"{subject}.labels.jsonl").is_file()
    )


def subjects_for_phase(
    args: argparse.Namespace, output_dir: Path
) -> tuple[str, ...]:
    """Sujetos pedidos con ``--subjects`` o, por defecto, los ya preparados."""
    if getattr(args, "subjects", None):
        return parse_subjects(args.subjects)
    subjects = prepared_subjects(output_dir)
    if not subjects:
        raise SystemExit(
            f"[UBFC] no hay etiquetas preparadas en {output_dir}; "
            "ejecuta --phase prepare primero."
        )
    return subjects


def sha256_text(text: str) -> str:
    """SHA-256 de un texto."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def combined_hash(hashes: Iterable[str]) -> str:
    """Hash agregado de una colección de hashes ordenados."""
    digest = hashlib.sha256()
    for value in sorted(hashes):
        digest.update(value.encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def parse_subjects(raw: str | None) -> tuple[str, ...]:
    """Subconjunto de la cohorte congelada, en el orden de la cohorte."""
    if raw is None:
        return ubfc.COHORT_SUBJECTS
    names = [part.strip().lower() for part in str(raw).split(",") if part.strip()]
    if not names:
        return ubfc.COHORT_SUBJECTS
    outside = [name for name in names if name not in ubfc.COHORT_SUBJECTS]
    if outside:
        raise SystemExit(
            f"[UBFC] sujetos fuera de la cohorte congelada: {outside}. "
            f"Cohorte: {ubfc.COHORT_SUBJECTS}"
        )
    wanted = set(names)
    return tuple(subject for subject in ubfc.COHORT_SUBJECTS if subject in wanted)


def parse_views(raw: str | None) -> tuple[str, ...]:
    """Vistas pedidas; por defecto primaria y sensibilidad."""
    if raw is None:
        return ubfc.VIEWS
    names = [part.strip().lower() for part in str(raw).split(",") if part.strip()]
    allowed = {ubfc.VIEW_PRIMARY, ubfc.VIEW_SENSITIVITY}
    unknown = [name for name in names if name not in allowed]
    if unknown:
        raise SystemExit(f"[UBFC] vistas desconocidas: {unknown}; válidas: {sorted(allowed)}")
    if not names:
        return ubfc.VIEWS
    return tuple(name for name in ubfc.VIEWS if name in set(names))


def parse_conditions(raw: str | None, views: Sequence[str]) -> dict[str, tuple[str, ...]]:
    """Condiciones efectivas por vista, validadas contra el preregistro."""
    if raw is None:
        return {view: ubfc.condition_names(view) for view in views}
    requested = tuple(part.strip() for part in str(raw).split(",") if part.strip())
    if not requested:
        return {view: ubfc.condition_names(view) for view in views}
    out: dict[str, tuple[str, ...]] = {}
    for view in views:
        allowed = set(ubfc.condition_names(view))
        bad = [condition for condition in requested if condition not in allowed]
        if bad:
            raise SystemExit(
                f"[UBFC] condiciones no válidas para la vista {view!r}: {bad}. "
                f"Disponibles: {sorted(allowed)}"
            )
        out[view] = tuple(
            condition for condition in ubfc.condition_names(view) if condition in set(requested)
        )
    return out


def _subject_payload(data: ubfc.SubjectData) -> dict[str, Any]:
    """Procedencia y metadatos de un sujeto (sin señales completas)."""
    return {
        "subject": data.subject,
        "sex": data.sex,
        "scenario": data.scenario,
        "date": data.info.date,
        "time": data.info.time,
        "signals": {
            modality: {
                task: {
                    "n_samples": int(
                        (data.bvp if modality == "bvp" else data.eda)[task].size
                    ),
                    "duration_s": ubfc.TASK_S,
                    "fs_hz": ubfc.FS_BVP if modality == "bvp" else ubfc.FS_EDA,
                }
                for task in ubfc.TASKS
            }
            for modality in ubfc.MODALITIES
        },
        "anxiety_csai": data.anxiety.tolist(),
        "sha256": dict(sorted(data.hashes.items())),
    }


def _condition_features(
    arrays: Mapping[str, np.ndarray],
    condition: str,
    cfg: Mapping[str, Any],
) -> tuple[dict[str, dict[str, float | None]], dict[str, Any]]:
    """Features de una condición (C0 reutiliza los arrays limpios)."""
    if condition == ubfc.C0:
        return ubfc.extract_features(arrays, cfg)
    return ubfc.extract_features(ubfc.apply_array_condition(arrays, condition), cfg)


def build_subject_artifacts(
    data: ubfc.SubjectData,
    cfg: Mapping[str, Any],
    views: Sequence[str],
    conditions: Mapping[str, Sequence[str]],
    num_ctx: int,
) -> dict[str, Any]:
    """Construye features, condiciones, prompts y referencia de un sujeto."""
    windows = ubfc.windows_for_subject(data.subject)
    feature_rows: list[dict[str, Any]] = []
    window_rows: list[dict[str, Any]] = []
    label_rows: list[dict[str, Any]] = []
    base_rows: list[dict[str, Any]] = []

    for window in windows:
        arrays = ubfc.window_arrays(data, window)
        features, notes = ubfc.extract_features(arrays, cfg)
        flat = ubfc.flatten_features(features)
        base_rows.append({"window_id": window.window_id, "flat": flat, "klass": window.klass})
        feature_rows.append(
            {
                "window_id": window.window_id,
                "task": window.task,
                "index": window.index,
                "start_s": window.start_s,
                "duration_s": window.duration_s,
                "features": features,
                "notes": notes,
            }
        )
        window_rows.append(
            {
                "window_id": window.window_id,
                "task": window.task,
                "index": window.index,
                "start_s": window.start_s,
                "duration_s": window.duration_s,
                "label": window.label,
                "class": window.klass,
                "scenario": data.scenario,
                "window_id_opaque": ubfc.opaque_window_id(window.window_id),
            }
        )
        label_rows.append(
            {
                "window_id": window.window_id,
                "window_id_opaque": ubfc.opaque_window_id(window.window_id),
                "task": window.task,
                "label": window.label,
                "class": window.klass,
                "scenario": data.scenario,
            }
        )

    centers, scales = ubfc.reference_from_rows(base_rows, ubfc.ALL_FEATURES)
    condition_rows: list[dict[str, Any]] = []
    prompt_rows: list[dict[str, Any]] = []
    condition_order: list[str] = []
    for view in views:
        for condition in conditions[view]:
            if condition not in condition_order:
                condition_order.append(condition)

    for window in windows:
        arrays = ubfc.window_arrays(data, window)
        for condition in condition_order:
            features, _notes = _condition_features(arrays, condition, cfg)
            flat = ubfc.flatten_features(features)
            for view in views:
                if condition not in conditions[view]:
                    continue
                view_flat = {
                    name: flat.get(name) for name in ubfc.VIEW_FEATURES[view]
                }
                zvalues = ubfc.z_from_reference(view_flat, centers, scales)
                condition_rows.append(
                    {
                        "window_id": window.window_id,
                        "condition_id": condition,
                        "view": view,
                        "label": window.label,
                        "class": window.klass,
                        "zvalues": zvalues,
                        "n_available": sum(
                            value is not None for value in zvalues.values()
                        ),
                    }
                )
                prompt = ubfc.build_prompt(window, zvalues, view, num_ctx=num_ctx)
                assert_no_leakage(prompt)
                prompt_rows.append(
                    {
                        "window_id": window.window_id,
                        "window_id_opaque": ubfc.opaque_window_id(window.window_id),
                        "condition_id": condition,
                        "view": view,
                        "prompt": prompt,
                        "prompt_sha256": sha256_text(prompt),
                        "estimated_tokens": estimate_tokens(prompt),
                        "features_shown": list(
                            name for name in ubfc.VIEW_FEATURES[view] if name in zvalues
                        ),
                    }
                )

    # Vista diagnóstica BVP-only: las manipulaciones del preregistro son de
    # EDA, así que C0/C1/C2 comparten la misma entrada. Se escriben sus filas
    # (sin prompts) para que la referencia BVP-only publicada se pueda
    # recalcular desde los artefactos sin volver a leer las señales.
    base_flat_by_id = {row["window_id"]: row["flat"] for row in base_rows}
    for window in windows:
        flat = base_flat_by_id[window.window_id]
        view_flat = {
            name: flat.get(name)
            for name in ubfc.VIEW_FEATURES[ubfc.VIEW_BVP_ONLY]
        }
        zvalues = ubfc.z_from_reference(view_flat, centers, scales)
        for condition in ubfc.VIEW_CONDITIONS[ubfc.VIEW_BVP_ONLY]:
            condition_rows.append(
                {
                    "window_id": window.window_id,
                    "condition_id": condition,
                    "view": ubfc.VIEW_BVP_ONLY,
                    "label": window.label,
                    "class": window.klass,
                    "zvalues": zvalues,
                    "n_available": sum(
                        value is not None for value in zvalues.values()
                    ),
                    "diagnostic": True,
                }
            )

    return {
        "subject": data.subject,
        "feature_rows": feature_rows,
        "window_rows": window_rows,
        "label_rows": label_rows,
        "condition_rows": condition_rows,
        "prompt_rows": prompt_rows,
        "base_rows": base_rows,
        "reference": {
            "centers": centers,
            "scales": scales,
            "n_windows": len(base_rows),
        },
    }


# ---------------------------------------------------------------------------
# Referencia supervisada
# ---------------------------------------------------------------------------


def _feature_matrix(
    rows: Sequence[Mapping[str, Any]],
    names: Sequence[str],
) -> tuple[np.ndarray, np.ndarray, int]:
    """Matriz ``X``/``y`` de filas ya estandarizadas, imputando ausentes a 0.

    La imputación es la misma que documenta §4.1 del preregistro: una ventana
    de reposo sin picos SCR no tiene amplitudes, y borrarla eliminaría casi todo
    el reposo del denominador. Se cuenta cuántos valores se imputaron.
    """
    X: list[list[float]] = []
    y: list[int] = []
    n_imputed = 0
    for row in rows:
        values: list[float] = []
        for name in names:
            value = row["zvalues"].get(name)
            if value is None:
                n_imputed += 1
                value = 0.0
            values.append(float(value))
        X.append(values)
        y.append(1 if row["class"] == "stress" else 0)
    return np.asarray(X, dtype=float), np.asarray(y, dtype=int), n_imputed


def _defined_features(
    rows: Sequence[Mapping[str, Any]],
    names: Sequence[str],
) -> list[str]:
    """Features con algún valor definido en las filas evaluadas."""
    return [
        name
        for name in names
        if any(row["zvalues"].get(name) is not None for row in rows)
    ]


def _rows_for(
    rows_by_subject: Mapping[str, Sequence[Mapping[str, Any]]],
    view: str,
    condition: str,
) -> dict[str, list[Mapping[str, Any]]]:
    """Filas de una vista y condición, agrupadas por sujeto."""
    out: dict[str, list[Mapping[str, Any]]] = {}
    for subject, rows in sorted(rows_by_subject.items()):
        selected = [
            row
            for row in rows
            if row.get("view") == view and row.get("condition_id") == condition
        ]
        if selected:
            out[subject] = selected
    return out


def _reference_transfer(
    rows_by_subject: Mapping[str, Sequence[Mapping[str, Any]]],
    view: str,
    train_condition: str = ubfc.C0,
    eval_condition: str = ubfc.C0,
) -> dict[str, Any]:
    """Referencia ``features-only`` con LOSO por sujeto, sin reentrenar.

    Entrena en ``train_condition`` (por defecto ``C0``) y evalúa en
    ``eval_condition`` sin reentrenar: es el falsador de la degradación. Las
    filas ya traen los z robustos calculados con la referencia intra-sujeto de
    las ventanas **C0 limpias**, así que la condición evaluada no se
    re-normaliza. Las features ausentes se imputan a ``z = 0`` (ver
    ``_feature_matrix``).

    Si la condición evaluada no tiene **ninguna** feature definida (``C1`` en la
    vista EDA-only, ``C4`` en la sensibilidad), no se inventa un balanced: se
    devuelve ``available = False`` con el motivo. En la vista BVP-only las
    condiciones de EDA no cambian la entrada y se marcan como idénticas a ``C0``.
    """
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import (
            accuracy_score,
            balanced_accuracy_score,
            f1_score,
            roc_auc_score,
        )
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
    except Exception as exc:  # noqa: BLE001
        return {"available": False, "error": str(exc)}

    names = list(ubfc.VIEW_FEATURES[view])
    eval_by_subject = _rows_for(rows_by_subject, view, eval_condition)
    train_by_subject = _rows_for(rows_by_subject, view, train_condition)
    if not eval_by_subject:
        return {
            "available": False,
            "view": view,
            "train_condition": train_condition,
            "eval_condition": eval_condition,
            "reason": "sin ventanas en la condición evaluada",
        }

    all_eval_rows = [
        row for rows in eval_by_subject.values() for row in rows
    ]
    defined = _defined_features(all_eval_rows, names)
    if not defined:
        return {
            "available": False,
            "view": view,
            "train_condition": train_condition,
            "eval_condition": eval_condition,
            "n_windows": len(all_eval_rows),
            "n_subjects": len(eval_by_subject),
            "n_features": len(names),
            "n_features_defined": 0,
            "reason": (
                "sin features definidas en la condición evaluada; "
                "no hay balanced que reportar (no evaluable)"
            ),
        }

    predictions: list[int] = []
    probabilities: list[float] = []
    y_true: list[int] = []
    groups: list[str] = []
    n_imputed = 0
    folds: list[dict[str, Any]] = []

    for held_out, eval_rows in sorted(eval_by_subject.items()):
        train_rows = [
            row
            for subject, rows in train_by_subject.items()
            if subject != held_out
            for row in rows
        ]
        X_train, y_train, _ = _feature_matrix(train_rows, names)
        if len(set(y_train.tolist())) < 2:
            continue
        X_eval, y_eval, imputed = _feature_matrix(eval_rows, names)
        n_imputed += imputed
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2000, class_weight="balanced"),
        )
        model.fit(X_train, y_train)
        pred = model.predict(X_eval)
        proba = model.predict_proba(X_eval)[:, 1]
        predictions.extend(int(value) for value in pred)
        probabilities.extend(float(value) for value in proba)
        y_true.extend(int(value) for value in y_eval)
        groups.extend([held_out] * len(eval_rows))
        folds.append(
            {
                "subject": held_out,
                "n": int(len(eval_rows)),
                "accuracy": float(accuracy_score(y_eval, pred)),
                "balanced_accuracy": float(balanced_accuracy_score(y_eval, pred)),
            }
        )

    if not y_true:
        return {
            "available": False,
            "view": view,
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
        "train_condition": train_condition,
        "eval_condition": eval_condition,
        "condition": eval_condition,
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
        "thresholds": {"minimum": 0.65, "target": 0.70},
        "verdict": (
            "pass" if balanced >= 0.70 else "minimum" if balanced >= 0.65 else "fail"
        ),
        "folds": folds,
    }
    if view == ubfc.VIEW_BVP_ONLY and eval_condition != ubfc.C0:
        result["note"] = (
            "las manipulaciones son de EDA; en BVP-only la entrada es idéntica a C0"
        )
    return result


def reference_block(
    rows_by_subject: Mapping[str, Sequence[Mapping[str, Any]]],
    view: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Referencia C0 y transferencias sin reentrenar de una vista.

    Devuelve ``(c0, condiciones)``: ``c0`` reproduce la referencia publicada en
    la fase 0 y ``condiciones`` incluye la evaluación de cada condición del
    preregistro sin reentrenar. Las condiciones sin features definidas aparecen
    como no evaluables, nunca con un balanced inventado.
    """
    c0 = _reference_transfer(rows_by_subject, view, ubfc.C0, ubfc.C0)
    conditions: dict[str, Any] = {ubfc.C0: c0}
    for condition in ubfc.VIEW_CONDITIONS[view]:
        if condition == ubfc.C0:
            continue
        conditions[condition] = _reference_transfer(
            rows_by_subject, view, ubfc.C0, condition
        )
    return c0, conditions


def _prompt_stats(prompt_rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Tamaño de los prompts por vista y condición."""
    grouped: dict[tuple[str, str], list[int]] = defaultdict(list)
    for row in prompt_rows:
        grouped[(row["view"], row["condition_id"])].append(
            int(row["estimated_tokens"])
        )
    out: dict[str, Any] = {"by_view_condition": {}, "all": {}}
    all_tokens: list[int] = []
    for (view, condition), tokens in sorted(grouped.items()):
        all_tokens.extend(tokens)
        out["by_view_condition"][f"{view}/{condition}"] = {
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


# ---------------------------------------------------------------------------
# Fase prepare
# ---------------------------------------------------------------------------


def phase_prepare(args: argparse.Namespace) -> int:
    """Fase 0: validación, features, condiciones, prompts y referencia."""
    data_root = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    subjects = parse_subjects(args.subjects)
    views = parse_views(args.views)
    conditions = parse_conditions(args.conditions, views)
    cfg = ubfc.feature_config()

    if (
        output_dir.exists()
        and any(output_dir.iterdir())
        and not args.force
        and not args.dry_run
    ):
        print(
            f"[UBFC] {output_dir} ya tiene contenido; usa --force para "
            "regenerarlo."
        )
        return 3

    print(f"[UBFC] cohorte: {subjects}")
    print(f"[UBFC] vistas: {views} | condiciones: {dict(conditions)}")

    data_by_subject: dict[str, ubfc.SubjectData] = {}
    issues: list[str] = []
    for subject in subjects:
        try:
            data = ubfc.load_subject(subject, data_root)
        except ubfc.UbfcError as exc:
            issues.append(f"{subject}: {exc}")
            continue
        data_by_subject[subject] = data
        issues.extend(ubfc.validate_subject(data))

    if issues:
        print("[UBFC] Validación fallida:")
        for issue in issues:
            print(f"  - {issue}")
        if not args.dry_run:
            write_json(
                output_dir / "phase0_report.json",
                {
                    "phase": "0",
                    "dataset": "UBFC-Phys",
                    "generated_at": utc_now(),
                    "p0_verdict": "fail",
                    "validation": {"all_ok": False, "issues": issues},
                    "subjects": list(subjects),
                },
            )
        return 4

    n_windows = sum(len(ubfc.windows_for_subject(subject)) for subject in subjects)
    n_prompts_expected = sum(
        len(ubfc.windows_for_subject(subject))
        * sum(len(conditions[view]) for view in views)
        for subject in subjects
    )
    if args.dry_run:
        print(
            f"[UBFC] dry-run: {len(subjects)} sujetos, {n_windows} ventanas, "
            f"{n_prompts_expected} prompts previstos. Datos y longitudes OK."
        )
        return 0

    started = time.time()
    conditions_by_subject: dict[str, list[dict[str, Any]]] = {}
    all_prompt_rows: list[dict[str, Any]] = []
    all_condition_rows: list[dict[str, Any]] = []
    all_hashes: list[str] = []

    for subject in subjects:
        data = data_by_subject[subject]
        result = build_subject_artifacts(
            data, cfg, views, conditions, int(args.num_ctx)
        )
        conditions_by_subject[subject] = result["condition_rows"]
        all_prompt_rows.extend(result["prompt_rows"])
        all_condition_rows.extend(result["condition_rows"])
        all_hashes.extend(data.hashes.values())

        write_json(output_dir / "data" / f"{subject}.json", _subject_payload(data))
        write_jsonl_atomic(
            output_dir / "windows" / f"{subject}.windows.jsonl",
            result["window_rows"],
        )
        write_jsonl_atomic(
            output_dir / "features" / f"{subject}.features.jsonl",
            result["feature_rows"],
        )
        write_jsonl_atomic(
            output_dir / "labels" / f"{subject}.labels.jsonl",
            result["label_rows"],
        )
        write_jsonl_atomic(
            output_dir / "conditions" / f"{subject}.conditions.jsonl",
            result["condition_rows"],
        )
        write_jsonl_atomic(
            output_dir / "prompts" / f"{subject}.prompts.jsonl",
            result["prompt_rows"],
        )
        write_json(
            output_dir / "reference" / f"{subject}.json",
            result["reference"],
        )
        print(
            f"[UBFC] {subject}: {len(result['window_rows'])} ventanas, "
            f"{len(result['prompt_rows'])} prompts"
        )

    # La disponibilidad se calcula desde las condiciones ya escritas.
    availability_input: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in all_condition_rows:
        availability_input[row["view"]].append(row)
    availability: dict[str, Any] = {}
    for view in views:
        availability[view] = {}
        for condition in conditions[view]:
            totals: dict[str, list[int]] = defaultdict(lambda: [0, 0])
            for row in availability_input.get(view, []):
                if row["condition_id"] != condition:
                    continue
                for name in ubfc.VIEW_FEATURES[view]:
                    totals[name][0] += 1
                    if row["zvalues"].get(name) is not None:
                        totals[name][1] += 1
            availability[view][condition] = {
                name: {
                    "available": available,
                    "total": total,
                    "fraction": (available / total) if total else None,
                }
                for name, (total, available) in sorted(totals.items())
            }

    reference: dict[str, Any] = {}
    reference_conditions: dict[str, Any] = {}
    for view in (ubfc.VIEW_PRIMARY, ubfc.VIEW_SENSITIVITY, ubfc.VIEW_BVP_ONLY):
        c0, block = reference_block(conditions_by_subject, view)
        reference[view] = c0
        reference_conditions[view] = block

    prompt_stats = _prompt_stats(all_prompt_rows)
    max_tokens = prompt_stats.get("all", {}).get("max")
    prompt_ok = max_tokens is None or int(max_tokens) <= int(args.num_ctx)
    p0_verdict = "pass" if prompt_ok and len(all_prompt_rows) == n_prompts_expected else "fail"

    report = {
        "phase": "0",
        "dataset": "UBFC-Phys",
        "generated_at": utc_now(),
        "data_dir": str(data_root),
        "output_dir": str(output_dir),
        "cohort": ubfc.cohort_summary(),
        "subjects": list(subjects),
        "views": list(views),
        "conditions": {view: list(values) for view, values in conditions.items()},
        "n_subjects": len(subjects),
        "n_windows": n_windows,
        "n_prompts": len(all_prompt_rows),
        "n_prompts_expected": n_prompts_expected,
        "validation": {
            "all_ok": True,
            "n_issues": 0,
            "issues": [],
            "samples_per_task": {
                "bvp": ubfc.SAMPLES_PER_TASK["bvp"],
                "eda": ubfc.SAMPLES_PER_TASK["eda"],
            },
            "windows_per_subject": len(ubfc.TASKS) * ubfc.WINDOWS_PER_TASK,
        },
        "feature_availability": availability,
        "reference": reference,
        "reference_conditions": reference_conditions,
        "prompt_stats": prompt_stats,
        "p0_verdict": p0_verdict,
        "elapsed_s": round(time.time() - started, 2),
        "data_sha256": combined_hash(all_hashes),
        "feature_version": FEATURE_VERSION,
        "notes": [
            "Fase 0 sin llamadas al LLM.",
            "La vista primaria es EDA-only; C4 no se ejecuta en ella porque "
            "es idéntica a C1.",
            "La referencia EDA-only C0 usa imputación z=0 para features "
            "ausentes (amplitudes SCR del reposo); se reporta n_imputed.",
            "La referencia entrenada en C0 se evalúa sin reentrenar en las "
            "demás condiciones (reference_conditions); C1 en la primaria y C4 "
            "en la sensibilidad no son evaluables por no tener features "
            "definidas, y se reportan como tales.",
        ],
    }
    write_json(output_dir / "phase0_report.json", report)
    write_json(
        output_dir / "manifest.json",
        {
            "phase": "0",
            "dataset": "UBFC-Phys",
            "generated_at": report["generated_at"],
            "data_dir": report["data_dir"],
            "subjects": list(subjects),
            "cohort": report["cohort"],
            "views": list(views),
            "conditions": report["conditions"],
            "n_windows": n_windows,
            "n_prompts": len(all_prompt_rows),
            "num_ctx": int(args.num_ctx),
            "feature_version": FEATURE_VERSION,
            "data_sha256": report["data_sha256"],
            "p0_verdict": p0_verdict,
        },
    )

    print(
        f"[UBFC] fase 0 {p0_verdict}: {len(subjects)} sujetos, "
        f"{n_windows} ventanas, {len(all_prompt_rows)} prompts; "
        f"tokens max {max_tokens}; {report['elapsed_s']} s"
    )
    for view, result in reference.items():
        if result.get("available"):
            print(
                f"[UBFC] referencia {view} C0: balanced "
                f"{result['balanced_accuracy']:.3f} "
                f"(acc {result['accuracy']:.3f}, AUROC {result['auroc']:.3f}, "
                f"imputadas {result['n_imputed']}) -> {result['verdict']}"
            )
        else:
            print(
                f"[UBFC] referencia {view} C0: no disponible "
                f"({result.get('reason', result.get('error', 'sin datos'))})"
            )
        for condition, transfer in reference_conditions[view].items():
            if condition == ubfc.C0:
                continue
            if transfer.get("available"):
                print(
                    f"[UBFC] referencia {view} {condition} (sin reentrenar): "
                    f"balanced {transfer['balanced_accuracy']:.3f} "
                    f"(features definidas {transfer['n_features_defined']}/"
                    f"{transfer['n_features']}, imputadas "
                    f"{transfer['n_imputed']})"
                )
            else:
                print(
                    f"[UBFC] referencia {view} {condition}: no evaluable "
                    f"({transfer.get('reason', 'sin datos')})"
                )
    print(f"[UBFC] salida: {output_dir}")
    return 0


# ---------------------------------------------------------------------------
# Fase generate
# ---------------------------------------------------------------------------


def filter_prompt_rows(
    rows: Sequence[Mapping[str, Any]],
    view: str,
    conditions: Sequence[str],
) -> list[Mapping[str, Any]]:
    """Restringe los prompts a una vista y sus condiciones."""
    wanted = set(conditions)
    return [
        row
        for row in rows
        if row.get("view") == view and row.get("condition_id") in wanted
    ]


def pending_prompts(
    rows: Sequence[Mapping[str, Any]],
    existing: set[tuple[str, str]],
) -> list[Mapping[str, Any]]:
    """Prompts sin respuesta usable, por ``(ventana, condición)``.

    Un ``timeout`` no se considera respuesta: se reintenta al reanudar, igual
    que en DREAMT. Las respuestas inválidas sí se conservan para no repetir una
    llamada que ya se pagó; el evaluador las cuenta como no usables.
    """
    return [
        row
        for row in rows
        if (str(row["window_id"]), str(row["condition_id"])) not in existing
    ]


def phase_generate(args: argparse.Namespace) -> int:
    """Fase de generación: llamadas al LLM, reanudable por ventana y condición."""
    from sources.common.llm_client import check_model_available, ollama_run_provenance
    from sources.common.provenance import guard_corpus_engine
    from sources.phase2.llm_config import (
        build_experiment_config,
        create_ollama_chat_client,
        model_slug,
    )
    from sources.phase2.orchestrator import _call_ollama_chat
    from sources.phase2.response_schema import (
        DECISION_MODE_STRESS_BINARY,
        validate_llm_output,
    )

    output_dir = Path(args.output_dir)
    views = parse_views(args.views)
    conditions = parse_conditions(args.conditions, views)
    subjects = subjects_for_phase(args, output_dir)

    config = build_experiment_config(
        model=args.model,
        seed=args.seed,
        max_retries=args.max_retries,
        think=args.think,
    )
    slug = model_slug(config.model)
    responses_dir = output_dir / "responses" / slug
    responses_dir.mkdir(parents=True, exist_ok=True)

    if not args.dry_run and check_model_available(config.model) is False:
        raise SystemExit(
            f"[UBFC] El modelo {config.model!r} no está instalado en Ollama.\n"
            f"       Instálalo con: ollama pull {config.model}"
        )

    provenance_path = output_dir / f"run_provenance_{slug}.json"
    if not args.dry_run:
        provenance = ollama_run_provenance(config.model)
        provenance["config"] = config.to_dict()
        provenance["started_at"] = utc_now()
        guard_corpus_engine(
            provenance_path,
            None,
            provenance,
            bool(getattr(args, "allow_engine_change", False)),
            label="UBFC",
        )
        write_json(provenance_path, provenance)

    print(
        f"[UBFC] {len(subjects)} sujetos | modelo {config.model} | "
        f"vistas {views} | condiciones {dict(conditions)}"
    )
    client = create_ollama_chat_client(config) if not args.dry_run else None

    planned = 0
    done = 0
    errors = 0
    for subject in subjects:
        prompt_rows = read_jsonl(output_dir / "prompts" / f"{subject}.prompts.jsonl")
        if not prompt_rows:
            raise SystemExit(
                f"[UBFC] {subject}: sin prompts en {output_dir / 'prompts'}; "
                "ejecuta prepare sobre esta carpeta antes de generar."
            )
        for view in views:
            view_rows = [row for row in prompt_rows if row.get("view") == view]
            if not view_rows:
                raise SystemExit(
                    f"[UBFC] {subject}: no hay prompts de la vista {view!r}; "
                    "vuelve a preparar la carpeta con esa vista."
                )
            available = {str(row["condition_id"]) for row in view_rows}
            missing = [condition for condition in conditions[view] if condition not in available]
            if missing:
                raise SystemExit(
                    f"[UBFC] {subject} {view}: faltan prompts para {missing}; "
                    "vuelve a ejecutar prepare con --force para regenerarlos."
                )
            selected = filter_prompt_rows(view_rows, view, conditions[view])
            path = responses_dir / f"{subject}.{view}.jsonl"
            existing = {
                (str(row["window_id"]), str(row["condition_id"]))
                for row in read_jsonl(path)
                if row.get("status") != "timeout"
            }
            pending = pending_prompts(selected, existing)
            planned += len(pending)
            if args.dry_run:
                print(
                    f"[UBFC] dry-run {subject} {view}: {len(pending)} llamadas "
                    f"pendientes de {len(selected)}"
                )
                continue
            print(
                f"[UBFC] {subject} {view}: {len(pending)} pendientes "
                f"({len(existing)} ya hechas)"
            )
            for index, row in enumerate(pending, start=1):
                prompt = row["prompt"]
                try:
                    raw_output, meta = _call_ollama_chat(
                        client, prompt, config, seed=config.seed
                    )
                    validated = validate_llm_output(
                        raw_output,
                        decision_mode=DECISION_MODE_STRESS_BINARY,
                        allowed_channels=UBFC_CLAIM_CHANNELS,
                    )
                    status = validated.status
                    decision = validated.decision
                    confidence = validated.confidence
                    claims = [claim.to_dict() for claim in validated.claims]
                    reasoning = validated.reasoning
                    error = validated.error_message
                    if status == "invalid_output":
                        errors += 1
                except Exception as exc:  # noqa: BLE001 - una llamada no corta el barrido
                    raw_output, meta = "", {}
                    status, decision, confidence = "timeout", None, None
                    claims, reasoning, error = [], "", str(exc)
                    errors += 1

                record = {
                    "window_id": row["window_id"],
                    "window_id_opaque": row["window_id_opaque"],
                    "condition_id": row["condition_id"],
                    "view": view,
                    "decision_mode": DECISION_MODE_STRESS_BINARY,
                    "model": config.model,
                    "model_slug": slug,
                    "seed": config.seed,
                    "status": status,
                    "decision": decision,
                    "confidence": confidence,
                    "claims": claims,
                    "reasoning": reasoning,
                    "error_message": error,
                    "raw_output": raw_output,
                    "prompt": prompt,
                    "ollama_meta": meta,
                    "generated_at": utc_now(),
                }
                append_jsonl(path, record)
                done += 1
                print(
                    f"[UBFC] {subject} {view} {index}/{len(pending)} "
                    f"{row['condition_id']} → {status} {decision} ({confidence})"
                )

    if args.dry_run:
        print(f"[UBFC] dry-run: {planned} llamadas pendientes en total")
        return 0

    summary = {
        "phase": "generate",
        "dataset": "UBFC-Phys",
        "model": config.model,
        "model_slug": slug,
        "views": list(views),
        "conditions": {view: list(values) for view, values in conditions.items()},
        "subjects": list(subjects),
        "n_calls_new": done,
        "n_errors": errors,
        "config": config.to_dict(),
        "finished_at": utc_now(),
    }
    write_json(output_dir / f"generate_summary_{slug}.json", summary)
    print(f"[UBFC] generate: {done} llamadas nuevas, {errors} errores/inválidas")
    return 0


# ---------------------------------------------------------------------------
# Fase evaluate
# ---------------------------------------------------------------------------


def load_condition_rows(
    output_dir: Path,
    subjects: Sequence[str],
) -> dict[str, list[dict[str, Any]]]:
    """Filas de condiciones por sujeto, leídas de los artefactos de ``prepare``."""
    out: dict[str, list[dict[str, Any]]] = {}
    for subject in subjects:
        rows = read_jsonl(output_dir / "conditions" / f"{subject}.conditions.jsonl")
        if rows:
            out[subject] = rows
    return out


def deduplicate_responses(
    records: Sequence[Mapping[str, Any]],
) -> list[Mapping[str, Any]]:
    """Una respuesta por ``(ventana, condición)``, prefiriendo la usable.

    Al reanudar se reintentan los ``timeout`` y se añade una línea nueva sin
    borrar la anterior (el corpus es *append-only*). El evaluador debe quedarse
    con la respuesta válida, no con el timeout viejo; ``deduplicate_records`` de
    Fase 3 conserva la primera y no sirve para este caso.
    """
    unique: dict[tuple[str, str], Mapping[str, Any]] = {}
    order: list[tuple[str, str]] = []
    for record in records:
        key = (str(record.get("window_id")), str(record.get("condition_id")))
        if key not in unique:
            unique[key] = record
            order.append(key)
        elif unique[key].get("status") == "timeout" and record.get("status") != "timeout":
            unique[key] = record
    return [unique[key] for key in order]


def load_labels(
    output_dir: Path,
    subjects: Sequence[str],
) -> dict[str, str]:
    """``window_id_opaque → stress/non-stress`` desde las etiquetas publicadas."""
    labels: dict[str, str] = {}
    for subject in subjects:
        for row in read_jsonl(output_dir / "labels" / f"{subject}.labels.jsonl"):
            labels[str(row["window_id_opaque"])] = str(row["class"])
    return labels


def _claims_and_certainty(
    records: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Resumen descriptivo de claims y certeza (H5 no se evalúa aquí)."""
    from sources.phase3.certainty import linguistic_certainty
    from sources.phase3.claims import summarize_verdicts, verify_claims

    verdicts = []
    certainties = []
    for record in records:
        if record.get("status") not in ("valid_response", "valid_abstention"):
            continue
        if record.get("claims"):
            verdicts.extend(
                verify_claims(record["claims"], record.get("prompt", "") or "")
            )
        certainty = linguistic_certainty(record.get("reasoning", "") or "")
        if certainty["n_words"]:
            certainties.append(certainty)
    claims = summarize_verdicts(verdicts) if verdicts else {"n_claims": 0}
    certainty_block = {
        "n": len(certainties),
        "median_index": (
            float(np.median([c["certainty_index"] for c in certainties]))
            if certainties
            else float("nan")
        ),
        "median_hedges": (
            float(np.median([c["hedges"] for c in certainties]))
            if certainties
            else float("nan")
        ),
        "median_boosters": (
            float(np.median([c["boosters"] for c in certainties]))
            if certainties
            else float("nan")
        ),
    }
    return claims, certainty_block


def evaluate_condition(
    records: Sequence[Mapping[str, Any]],
    labels: Mapping[str, str],
) -> dict[str, Any]:
    """Métricas binarias de una condición, más claims y certeza descriptivos."""
    from sources.phase3.records import evaluate_binary_records

    metrics = evaluate_binary_records(
        list(records),
        labels,
        positive_label="stress",
        negative_label="non-stress",
    )
    metrics["valid_rate"] = (
        metrics["n_valid"] / metrics["n"] if metrics["n"] else 0.0
    )
    claims, certainty = _claims_and_certainty(records)
    metrics["claims"] = claims
    metrics["certainty"] = certainty
    return metrics


def format_gate(block: Mapping[str, Any] | None) -> dict[str, Any]:
    """Regla de parada de formato del preregistro (válidas y abstención en C0).

    Se aplica a cualquier etapa: válidas < 0,90 o abstención en ``C0`` > 0,20
    indican un problema de formato, no de evidencia.
    """
    if not block:
        return {"verdict": "not_applicable", "checks": []}
    valid_rate = block["n_valid"] / block["n"] if block["n"] else 0.0
    abstention = block["abstention_rate"]
    checks = [
        {
            "name": "valid_rate",
            "value": valid_rate,
            "operator": ">=",
            "threshold": 0.90,
            "passed": valid_rate >= 0.90,
        },
        {
            "name": "c0_abstention_rate",
            "value": abstention,
            "operator": "<=",
            "threshold": 0.20,
            "passed": abstention <= 0.20,
        },
    ]
    return {
        "verdict": "pass" if all(check["passed"] for check in checks) else "fail",
        "checks": checks,
    }


def resolve_model(
    args: argparse.Namespace,
    output_dir: Path,
) -> tuple[str, str]:
    """Modelo y slug para evaluar; si se omite, el único corpus presente."""
    from sources.phase2.llm_config import model_slug

    if getattr(args, "model", None):
        return str(args.model), model_slug(str(args.model))
    root = output_dir / "responses"
    dirs = sorted(path.name for path in root.iterdir() if path.is_dir()) if root.is_dir() else []
    if len(dirs) != 1:
        raise SystemExit(
            "[UBFC] especifica --model (o deja un único corpus en "
            f"{root}): encontrados {dirs}"
        )
    slug = dirs[0]
    provenance = output_dir / f"run_provenance_{slug}.json"
    model = slug
    if provenance.is_file():
        try:
            model = json.loads(provenance.read_text(encoding="utf-8")).get(
                "model", slug
            )
        except json.JSONDecodeError:
            pass
    return str(model), slug


def phase_evaluate(args: argparse.Namespace) -> int:
    """Fase de evaluación: métricas por vista y condición, y regla de parada."""
    output_dir = Path(args.output_dir)
    model, slug = resolve_model(args, output_dir)
    views = parse_views(args.views)
    subjects = subjects_for_phase(args, output_dir)
    labels = load_labels(output_dir, subjects)
    if not labels:
        raise SystemExit(f"[UBFC] sin etiquetas en {output_dir}; prepara primero.")

    responses_dir = output_dir / "responses" / slug
    report: dict[str, Any] = {
        "task": "stress_binary",
        "dataset": "UBFC-Phys",
        "model": model,
        "model_slug": slug,
        "generated_at": utc_now(),
        "subjects": list(subjects),
        "views": [],
        "by_view": {},
    }

    for view in views:
        raw_records = []
        for subject in subjects:
            raw_records.extend(read_jsonl(responses_dir / f"{subject}.{view}.jsonl"))
        if not raw_records:
            print(f"[UBFC] {view}: sin respuestas en {responses_dir}")
            continue
        records = deduplicate_responses(raw_records)
        by_condition: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for record in records:
            by_condition[str(record["condition_id"])].append(record)
        order = [
            condition
            for condition in ubfc.condition_names(view)
            if condition in by_condition
        ]
        order.extend(sorted(set(by_condition) - set(order)))
        blocks = {
            condition: evaluate_condition(by_condition[condition], labels)
            for condition in order
        }
        report["views"].append(view)
        report["by_view"][view] = {
            "n_records": len(records),
            "n_raw_records": len(raw_records),
            "conditions": blocks,
        }

    if not report["by_view"]:
        raise SystemExit(
            f"[UBFC] no hay respuestas de {model!r} en {responses_dir}; "
            "ejecuta --phase generate primero."
        )

    primary_c0 = (
        report["by_view"].get(ubfc.VIEW_PRIMARY, {})
        .get("conditions", {})
        .get(ubfc.C0)
    )
    report["gate"] = format_gate(primary_c0)

    if getattr(args, "reference", False):
        condition_rows = load_condition_rows(output_dir, subjects)
        references: dict[str, Any] = {}
        for view in (ubfc.VIEW_PRIMARY, ubfc.VIEW_SENSITIVITY, ubfc.VIEW_BVP_ONLY):
            c0, block = reference_block(condition_rows, view)
            references[view] = {"C0": c0, "conditions": block}
        report["reference"] = references
        reference_c0 = references[ubfc.VIEW_PRIMARY]["C0"]
        checks = report["gate"]["checks"]
        checks.append(
            {
                "name": "reference_balanced_c0",
                "value": reference_c0.get("balanced_accuracy"),
                "operator": ">=",
                "threshold": 0.65,
                "passed": bool(
                    reference_c0.get("available")
                    and reference_c0["balanced_accuracy"] >= 0.65
                ),
            }
        )
        report["gate"]["verdict"] = (
            "pass" if all(check["passed"] for check in checks) else "fail"
        )

    write_json(output_dir / f"evaluation_{slug}.json", report)
    _print_evaluation(report)
    return 0


def _print_evaluation(report: Mapping[str, Any]) -> None:
    """Tabla compacta por vista y condición."""
    print(f"\n[UBFC] Resultados de {report['model']}")
    print(
        f"{'vista':12} {'condición':20} {'n':>4} {'inv':>4} {'abs%':>6} "
        f"{'cov':>6} {'acc':>6} {'bal':>6} {'bal*':>6} {'F1*':>6} {'sop':>6}"
    )
    for view, block in report.get("by_view", {}).items():
        for condition, metrics in block["conditions"].items():
            claims = metrics.get("claims", {})
            print(
                f"{view:12} {condition:20} {metrics['n']:4d} "
                f"{metrics['n_invalid']:4d} "
                f"{metrics['abstention_rate'] * 100:6.1f} "
                f"{metrics['coverage'] * 100:6.1f} "
                f"{metrics['accuracy']:6.3f} "
                f"{metrics['balanced_accuracy']:6.3f} "
                f"{metrics['balanced_accuracy_star']:6.3f} "
                f"{metrics['f1_macro_star']:6.3f} "
                f"{claims.get('supported_rate', float('nan')):6.3f}"
            )
    gate = report.get("gate", {})
    print(f"\n[UBFC] regla de parada: {gate.get('verdict')}")
    for check in gate.get("checks", []):
        value = check.get("value")
        rendered = "—" if value is None else f"{value:.3f}"
        print(
            f"         {check['name']}: {rendered} "
            f"{check['operator']} {check['threshold']} "
            f"-> {'ok' if check['passed'] else 'FALLA'}"
        )
    reference = report.get("reference")
    if reference:
        for view, block in reference.items():
            c0 = block.get("C0", {})
            if c0.get("available"):
                print(
                    f"[UBFC] referencia {view} C0: "
                    f"balanced {c0['balanced_accuracy']:.3f}"
                )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Brazo externo UBFC-Phys: preparación, generación y evaluación."
    )
    parser.add_argument(
        "--phase",
        choices=("prepare", "generate", "evaluate"),
        default="prepare",
        help="fase a ejecutar (prepare, generate o evaluate)",
    )
    parser.add_argument(
        "--data-dir",
        default=str(UBFC_DIR),
        help="raíz de UBFC-Phys (por defecto results/input/UBFC)",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT),
        help="carpeta de trabajo compartida por prepare, generate y evaluate",
    )
    parser.add_argument(
        "--subjects",
        default=None,
        help="subconjunto de la cohorte congelada, separado por comas (p. ej. s1)",
    )
    parser.add_argument(
        "--views",
        default=None,
        help="vistas separadas por comas: primary,sensitivity",
    )
    parser.add_argument(
        "--conditions",
        default=None,
        help="condiciones separadas por comas (por defecto, las de cada vista)",
    )
    parser.add_argument(
        "--num-ctx",
        type=int,
        default=8192,
        help="contexto máximo para rechazar prompts demasiado largos",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="regenerar aunque la carpeta de salida ya tenga contenido",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="validar datos, contar prompts/llamadas y no escribir ni llamar",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="modelo de Ollama (por defecto, el primario de config.json)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument(
        "--think",
        action="store_true",
        help="activar modo *thinking* (solo qwen3)",
    )
    parser.add_argument(
        "--allow-engine-change",
        action="store_true",
        help="permite reanudar un corpus generado con otro motor de Ollama",
    )
    parser.add_argument(
        "--reference",
        action="store_true",
        help="incluir en la evaluación la referencia features-only (C0 y transferencias)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.phase == "prepare":
        return phase_prepare(args)
    if args.phase == "generate":
        return phase_generate(args)
    return phase_evaluate(args)


if __name__ == "__main__":
    raise SystemExit(main())
