#!/usr/bin/env python
"""E19 — corrupción realista de EDA/respiración sobre las 424 ventanas primarias.

Fases:

- ``calibrate``: sin LLM. Extrae features de la rejilla de calibración sobre la
  señal cruda corrompida (ruido, pérdida en bloques y deriva lenta), calcula la
  referencia logística LOSO de 19 features sin temperatura y aplica la regla
  preregistrada de dos pasos; congela ``design_manifest.json`` y escribe las
  features de las cuatro condiciones calibradas.
- ``export``: reconstruye prompts con el prompt publicado sin cambios y verifica
  que ``C0_clean`` coincide byte a byte con las 424 respuestas publicadas de
  ``qwen2.5:7b`` y ``qwen3:14b``; las condiciones nuevas solo cambian el bloque
  de valores de features.
- ``generate``: llamadas al LLM con reanudación por ``(modelo, condición,
  ventana)``, un job por modelo, y procedencia de Ollama.
- ``evaluate``: ``bal*``, exceso de H1, bootstrap agrupado por sujeto (2.000
  remuestreos, semilla 20261215), cobertura/abstención, cambios pareados y
  métricas H5 descriptivas.

Todo se aísla en ``results/output/WESAD/PHASE2/realistic_corruption/``; no se
modifica ``INGEST/``, el corpus publicado, el prompt, la firma ni ``config.json``.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(SCRIPTS_DIR))

import run_fewshot_h5_sensitivity as fs5  # noqa: E402
import run_h5_claims_only as clm  # noqa: E402
import run_h5_sufficiency as suf  # noqa: E402
from sources.common.llm_client import (  # noqa: E402
    check_model_available,
    ollama_run_provenance,
)
from sources.common.paramsManager import deep_merge  # noqa: E402
from sources.common.provenance import (  # noqa: E402
    code_fingerprint,
    library_versions,
    sha256_file,
    sha256_json,
    utc_now,
)
from sources.ingestion.config import (  # noqa: E402
    DEFAULTS as INGESTION_DEFAULTS,
    validate_config,
)
from sources.ingestion.features import eda as eda_features  # noqa: E402
from sources.ingestion.features import resp as resp_features  # noqa: E402
from sources.ingestion.features import sqi as sqi_features  # noqa: E402
from sources.ingestion.represent import LLM_ALLOWED_FEATURES  # noqa: E402
from sources.phase2.binary_variants import variant_classes  # noqa: E402
from sources.phase2.development_split import TEST_SUBJECTS  # noqa: E402
from sources.phase2.llm_config import (  # noqa: E402
    build_experiment_config,
    create_ollama_chat_client,
    model_slug,
)
from sources.phase2.orchestrator import _call_ollama_chat  # noqa: E402
from sources.phase2.response_schema import (  # noqa: E402
    DECISION_MODE_STRESS_BINARY,
    validate_llm_output,
)
from sources.phase3.degradation import CHEST_MODALITIES  # noqa: E402
from sources.phase3.repetition_stats import subject_bootstrap  # noqa: E402
from sources.phase3.realistic_corruption import (  # noqa: E402
    CHANNEL_EDA,
    CHANNEL_MODALITY,
    CHANNEL_RESP,
    CONDITION_BOTH_MIXED,
    CONDITION_EDA_DRIFT,
    CONDITION_EDA_LOSS,
    CONDITION_EDA_NOISE,
    DEFAULT_ALPHA_GRID,
    DEFAULT_BETA_GRID,
    DEFAULT_LOSS_GRID,
    DEFAULT_SEED,
    EVALUATION_CONDITIONS,
    NEW_CONDITIONS,
    corrupt_window,
    robust_scale,
)
from sources.phase3.signatures import NON_STRESS, STRESS  # noqa: E402

PHASE2_DIR = suf.PHASE2_DIR
INGEST_DIR = suf.INGEST_DIR
OUTPUT_DIR = PHASE2_DIR / "realistic_corruption"

E19_MODELS: tuple[str, ...] = ("qwen2.5:7b", "qwen3:14b")
NONSTRESS_VARIANT = clm.NONSTRESS_VARIANT
NONSTRESS_CLASSES = tuple(variant_classes(NONSTRESS_VARIANT))
LLM_SEED = 42
LLM_TEMPERATURE = 0.3
BOOTSTRAP_DRAWS = 2000
BOOTSTRAP_SEED = 20261215
CALIBRATION_FLOOR = 0.60
CALIBRATION_TARGET = 0.75
N_PRIMARY_WINDOWS = 424
N_STRESS_WINDOWS = 127
N_NONSTRESS_WINDOWS = 297

CODE_SCOPE: tuple[str, ...] = (
    "sources/phase3/realistic_corruption.py",
    "sources/ingestion/features",
    "sources/ingestion/config.py",
    "sources/phase2/prompt_builder.py",
    "scripts/run_realistic_corruption.py",
)

FEATURE_LINE_RE = re.compile(r"^(  - [a-z0-9_]+:).*$", re.MULTILINE)


# ---------------------------------------------------------------------------
# Rutas y E/S
# ---------------------------------------------------------------------------
def output_root(output_dir: Path | str | None = None) -> Path:
    """Raíz aislada de E19 (o el ``--output-dir`` indicado)."""
    return Path(output_dir) if output_dir else OUTPUT_DIR


def manifest_path(root: Path) -> Path:
    return root / "design_manifest.json"


def calibration_report_path(root: Path) -> Path:
    return root / "calibration_report.json"


def export_path(root: Path) -> Path:
    return root / "export.json"


def features_dir(root: Path) -> Path:
    return root / "features"


def condition_features_path(root: Path, condition: str, subject: str) -> Path:
    return features_dir(root) / condition / f"{subject}.features.jsonl"


def model_dir(root: Path, model: str) -> Path:
    return root / model_slug(model)


def response_path(root: Path, model: str, subject: str, condition: str) -> Path:
    return model_dir(root, model) / f"{subject}.{condition}.jsonl"


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=False),
        encoding="utf-8",
    )
    tmp.replace(path)


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
    tmp.replace(path)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


# ---------------------------------------------------------------------------
# Configuración de features (solo lectura de config.json)
# ---------------------------------------------------------------------------
def load_feature_config(config_path: Path | str | None = None) -> dict[str, Any]:
    """Configuración de ingesta resuelta sin escribir ``config.json``.

    Hace merge profundo de ``params.ingestion`` sobre los defaults del módulo y
    valida el resultado. Si no hay ``config.json`` usa ``config_example.json``.
    """
    cfg = copy.deepcopy(INGESTION_DEFAULTS)
    path = (
        Path(config_path)
        if config_path is not None
        else REPO_ROOT / "config.json"
    )
    if not path.is_file():
        path = REPO_ROOT / "config_example.json"
    if path.is_file():
        doc = json.loads(path.read_text(encoding="utf-8"))
        params = doc.get("params", {}) if isinstance(doc, dict) else {}
        ingestion = params.get("ingestion", {}) if isinstance(params, dict) else {}
        if isinstance(ingestion, dict):
            cfg = deep_merge(cfg, ingestion)
    validate_config(cfg)
    return cfg


# ---------------------------------------------------------------------------
# Selección de las 424 ventanas primarias
# ---------------------------------------------------------------------------
def _subject_from_window(window_id: str) -> str:
    return fs5._subject_from_window(window_id)


def select_primary_windows(labels: Mapping[str, str]) -> list[str]:
    """Devuelve las 424 ventanas primarias de evaluación en orden estable.

    Excluye ``meditation`` y cualquier etiqueta fuera de las tres clases
    binarias de ``schmidt`` (``stress``, ``baseline``, ``amusement``). Falla si
    el recuento no es exactamente 424 (127 estrés / 297 no estrés).
    """
    allowed = set(suf.allowed_truths())
    expected = {
        wid
        for wid, label in labels.items()
        if label in allowed and _subject_from_window(wid) in TEST_SUBJECTS
    }
    counts = Counter(labels[wid] for wid in expected)
    n_stress = int(counts.get(STRESS, 0))
    n_nonstress = int(sum(counts.get(c, 0) for c in allowed - {STRESS}))
    if (
        len(expected) != N_PRIMARY_WINDOWS
        or n_stress != N_STRESS_WINDOWS
        or n_nonstress != N_NONSTRESS_WINDOWS
    ):
        raise SystemExit(
            "[realistic_corruption] selección de ventanas inesperada: "
            f"n={len(expected)} stress={n_stress} non-stress={n_nonstress}"
        )
    return sorted(
        expected,
        key=lambda wid: (
            TEST_SUBJECTS.index(_subject_from_window(wid)),
            wid,
        ),
    )


def _selected_subjects(selected_ids: Sequence[str]) -> list[str]:
    present = {_subject_from_window(wid) for wid in selected_ids}
    return [s for s in TEST_SUBJECTS if s in present]


# ---------------------------------------------------------------------------
# Features limpias, referencias y matrices
# ---------------------------------------------------------------------------
def _record_values(
    record: Mapping[str, Any], *, include_temperature: bool = False
) -> dict[str, float | None]:
    """Valores de las features del LLM (19 sin temperatura) de un registro."""
    values: dict[str, float | None] = {}
    features = record.get("features", {}) or {}
    for modality in CHEST_MODALITIES:
        if modality == "temp" and not include_temperature:
            continue
        block = features.get(modality, {}) or {}
        for name, meta in block.items():
            if name not in LLM_ALLOWED_FEATURES:
                continue
            if isinstance(meta, Mapping):
                value = meta.get("value")
            else:
                value = meta
            values[name] = value
    return values


def load_clean_reference_data(
    subjects: Sequence[str],
) -> tuple[
    dict[str, dict[str, dict[str, float | None]]],
    dict[str, tuple[list[str], dict[str, float], dict[str, float]]],
    list[str],
]:
    """Valores C0 limpios y referencias intra-sujeto del corpus canónico."""
    clean_values: dict[str, dict[str, dict[str, float | None]]] = {}
    refs: dict[str, tuple[list[str], dict[str, float], dict[str, float]]] = {}
    names_union: set[str] = set()
    for subject in subjects:
        names, centers, scales = suf.subject_references(
            subject, include_temperature=False
        )
        names_union.update(names)
        refs[subject] = (list(names), centers, scales)
        clean_values[subject] = suf.condition_values(
            subject, "C0_clean", include_temperature=False
        )
    feature_names = sorted(names_union)
    return clean_values, refs, feature_names


def build_z_matrix(
    selected_ids: Sequence[str],
    values_by_subject: Mapping[str, Mapping[str, Mapping[str, float | None]]],
    refs: Mapping[str, tuple[list[str], Mapping[str, float], Mapping[str, float]]],
    feature_names: Sequence[str],
) -> tuple[np.ndarray, list[str]]:
    """Matriz z (ventana × feature) con la referencia limpia del sujeto."""
    matrix = np.full((len(selected_ids), len(feature_names)), np.nan, dtype=float)
    groups: list[str] = []
    for row_idx, window_id in enumerate(selected_ids):
        subject = _subject_from_window(window_id)
        groups.append(subject)
        _, centers, scales = refs[subject]
        values = values_by_subject.get(subject, {}).get(window_id, {})
        for col_idx, name in enumerate(feature_names):
            raw = values.get(name)
            if raw is None:
                continue
            try:
                value = float(raw)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(value):
                continue
            scale = float(scales.get(name, 1.0) or 1.0)
            center = float(centers.get(name, 0.0))
            matrix[row_idx, col_idx] = (value - center) / scale
    return matrix, groups


def _varying_features(matrix: np.ndarray) -> int:
    if matrix.size == 0 or matrix.ndim != 2:
        return 0
    count = 0
    for col_idx in range(matrix.shape[1]):
        column = matrix[:, col_idx]
        finite = column[np.isfinite(column)]
        if finite.size >= 2 and float(np.var(finite)) > 1e-24:
            count += 1
    return count


def loso_predictions(
    matrix: np.ndarray,
    groups: Sequence[str],
    y2: np.ndarray,
    window_ids: Sequence[str],
) -> tuple[dict[str, str], str | None]:
    """Predicciones LOSO de la referencia logística (19 features, balanceada)."""
    try:
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import LeaveOneGroupOut
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
    except Exception as exc:  # pragma: no cover - dependencia ausente
        return {}, f"import_error: {exc}"

    if len(set(groups)) < 2:
        return {}, "fewer_than_two_groups"
    predictions: dict[str, str] = {}
    try:
        splitter = LeaveOneGroupOut()
        for train_idx, test_idx in splitter.split(matrix, y2, groups):
            if len(set(y2[train_idx])) < 2 or len(set(y2[test_idx])) < 1:
                continue
            model = Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    (
                        "logreg",
                        LogisticRegression(max_iter=1000, class_weight="balanced"),
                    ),
                ]
            )
            model.fit(matrix[train_idx], y2[train_idx])
            for idx, pred in zip(test_idx, model.predict(matrix[test_idx])):
                predictions[str(window_ids[int(idx)])] = (
                    STRESS if int(pred) == 1 else NON_STRESS
                )
    except Exception as exc:
        return {}, f"reference_error: {exc}"
    return predictions, None


def reference_metrics(
    matrix: np.ndarray,
    groups: Sequence[str],
    y2: np.ndarray,
    window_ids: Sequence[str],
    truth_sides: Mapping[str, str],
) -> tuple[dict[str, Any], dict[str, str]]:
    """``bal_ref`` y diagnóstico de la referencia LOSO de una condición."""
    predictions, error = loso_predictions(matrix, groups, y2, window_ids)
    rows = []
    for window_id in window_ids:
        truth = truth_sides.get(window_id)
        pred = predictions.get(window_id)
        if truth in (STRESS, NON_STRESS) and pred in (STRESS, NON_STRESS):
            rows.append(
                {"window_id": window_id, "truth_side": truth, "ref_side": pred}
            )
    balanced = fs5._balanced_paired(rows, "ref_side") if rows else float("nan")
    finite = bool(math.isfinite(balanced) and error is None)
    varying = _varying_features(matrix)
    n_missing = int(np.isnan(matrix).sum())
    n_inf = int(np.isinf(matrix).sum())
    report = {
        "balanced": float(balanced) if finite else None,
        "finite": finite,
        "features_not_constant": varying > 0,
        "varying_features": varying,
        "n_windows": len(window_ids),
        "n_subjects": len(set(groups)),
        "n_predictions": len(rows),
        "n_missing_values": n_missing,
        "n_inf_values": n_inf,
        "reference_error": error,
    }
    return report, predictions


# ---------------------------------------------------------------------------
# Regla de calibración preregistrada
# ---------------------------------------------------------------------------
def candidate_eligible(
    entry: Mapping[str, Any], floor: float = CALIBRATION_FLOOR
) -> bool:
    """Elegibilidad: referencia finita, features no constantes y ``bal >= 0.60``."""
    balanced = entry.get("balanced")
    if not bool(entry.get("finite")) or not bool(entry.get("features_not_constant")):
        return False
    if balanced is None:
        return False
    try:
        value = float(balanced)
    except (TypeError, ValueError):
        return False
    return bool(math.isfinite(value) and value >= float(floor))


def _entry_beta(entry: Mapping[str, Any]) -> float:
    if "beta" in entry:
        return float(entry["beta"])
    return float((entry.get("parameters") or {}).get("beta"))


def _entry_alpha(entry: Mapping[str, Any]) -> float:
    if "alpha" in entry:
        return float(entry["alpha"])
    return float((entry.get("parameters") or {}).get("alpha"))


def _entry_p(entry: Mapping[str, Any]) -> float:
    if "p" in entry:
        return float(entry["p"])
    return float((entry.get("parameters") or {}).get("p"))


def select_beta(
    entries: Sequence[Mapping[str, Any]],
    *,
    floor: float = CALIBRATION_FLOOR,
    target: float = CALIBRATION_TARGET,
) -> Mapping[str, Any] | None:
    """Paso 1: ``bal_ref >= 0.60``, la más cercana a 0.75; empate: menor beta."""
    eligible = [e for e in entries if candidate_eligible(e, floor)]
    if not eligible:
        return None
    return min(
        eligible,
        key=lambda e: (
            abs(float(e["balanced"]) - float(target)),
            _entry_beta(e),
        ),
    )


def select_alpha_p(
    pairs: Sequence[Mapping[str, Any]],
    *,
    floor: float = CALIBRATION_FLOOR,
    target: float = CALIBRATION_TARGET,
) -> Mapping[str, Any] | None:
    """Paso 2: todas las condiciones elegibles; mixta más cercana a 0.75.

    Empate: menor alpha y después menor p.
    """
    eligible = []
    for pair in pairs:
        conditions = pair.get("conditions") or {}
        if all(
            candidate_eligible(conditions.get(cond, {}), floor)
            for cond in (
                CONDITION_EDA_NOISE,
                CONDITION_EDA_LOSS,
                CONDITION_BOTH_MIXED,
            )
        ):
            eligible.append(pair)
    if not eligible:
        return None

    def _key(pair: Mapping[str, Any]) -> tuple[float, float, float]:
        mixed = pair["conditions"][CONDITION_BOTH_MIXED]
        return (
            abs(float(mixed["balanced"]) - float(target)),
            _entry_alpha(pair),
            _entry_p(pair),
        )

    return min(eligible, key=_key)


# ---------------------------------------------------------------------------
# Datos de ventana, especificaciones de corrupción y extracción
# ---------------------------------------------------------------------------
def load_window_rows(
    selected_ids: Sequence[str], subjects: Sequence[str]
) -> dict[str, list[dict[str, Any]]]:
    """Filas de ``INGEST/windows/{S}.windows.jsonl`` de las ventanas elegidas."""
    by_subject: dict[str, list[dict[str, Any]]] = defaultdict(list)
    wanted = set(selected_ids)
    for subject in subjects:
        path = INGEST_DIR / "windows" / f"{subject}.windows.jsonl"
        if not path.is_file():
            raise SystemExit(
                f"[realistic_corruption] falta el fichero de ventanas: {path}"
            )
        for row in _load_jsonl(path):
            window_id = str(row.get("window_id"))
            if window_id in wanted:
                by_subject[subject].append(row)
    found = {str(row.get("window_id")) for rows in by_subject.values() for row in rows}
    missing = wanted - found
    if missing:
        raise SystemExit(
            f"[realistic_corruption] faltan {len(missing)} ventanas en INGEST/windows"
        )
    order = {wid: idx for idx, wid in enumerate(selected_ids)}
    for subject in by_subject:
        by_subject[subject].sort(key=lambda row: order[str(row["window_id"])])
    return dict(by_subject)


def _canonical_path(subject: str) -> Path:
    return INGEST_DIR / "canonical" / f"{subject}.npz"


def _clean_feature_records_path(subject: str) -> Path:
    return INGEST_DIR / "features" / f"{subject}.features.jsonl"


def _make_spec(
    variant_id: str,
    family: str,
    channels: Sequence[str],
    mechanisms: Sequence[str],
    *,
    alpha: float = 0.0,
    loss: float = 0.0,
    beta: float = 0.0,
) -> dict[str, Any]:
    return {
        "variant_id": variant_id,
        "family": family,
        "channels": tuple(channels),
        "mechanisms": tuple(mechanisms),
        "alpha": float(alpha),
        "loss": float(loss),
        "beta": float(beta),
    }


def _noise_variant_id(alpha: float) -> str:
    return f"noise_{alpha:g}"


def _loss_variant_id(p: float) -> str:
    return f"loss_{p:g}"


def _drift_variant_id(beta: float) -> str:
    return f"drift_{beta:g}"


def _mixed_variant_id(alpha: float, p: float) -> str:
    return f"mixed_a{alpha:g}_p{p:g}"


def drift_specs(betas: Sequence[float] = DEFAULT_BETA_GRID) -> list[dict[str, Any]]:
    return [
        _make_spec(
            _drift_variant_id(beta),
            CONDITION_EDA_DRIFT,
            (CHANNEL_EDA,),
            ("drift",),
            beta=beta,
        )
        for beta in betas
    ]


def noise_specs(alphas: Sequence[float] = DEFAULT_ALPHA_GRID) -> list[dict[str, Any]]:
    return [
        _make_spec(
            _noise_variant_id(alpha),
            CONDITION_EDA_NOISE,
            (CHANNEL_EDA,),
            ("noise",),
            alpha=alpha,
        )
        for alpha in alphas
    ]


def loss_specs(ps: Sequence[float] = DEFAULT_LOSS_GRID) -> list[dict[str, Any]]:
    return [
        _make_spec(
            _loss_variant_id(p),
            CONDITION_EDA_LOSS,
            (CHANNEL_EDA,),
            ("loss",),
            loss=p,
        )
        for p in ps
    ]


def mixed_specs(
    alphas: Sequence[float],
    ps: Sequence[float],
    beta: float,
) -> list[dict[str, Any]]:
    return [
        _make_spec(
            _mixed_variant_id(alpha, p),
            CONDITION_BOTH_MIXED,
            (CHANNEL_EDA, CHANNEL_RESP),
            ("noise", "loss", "drift"),
            alpha=alpha,
            loss=p,
            beta=beta,
        )
        for alpha in alphas
        for p in ps
    ]


def _spec_parameters(spec: Mapping[str, Any]) -> dict[str, float]:
    mechanisms = set(spec.get("mechanisms", ()))
    params: dict[str, float] = {}
    if "noise" in mechanisms:
        params["alpha"] = float(spec.get("alpha", 0.0))
    if "loss" in mechanisms:
        params["p"] = float(spec.get("loss", 0.0))
    if "drift" in mechanisms:
        params["beta"] = float(spec.get("beta", 0.0))
    return params


def _fallback_llm_features(modality: str) -> dict[str, Any]:
    prefix = f"{modality}_"
    return {
        name: {"value": None, "kind": "derived"}
        for name in sorted(LLM_ALLOWED_FEATURES)
        if name.startswith(prefix)
    }


def _safe_extract(
    modality: str,
    signal: np.ndarray,
    *,
    fs: float,
    cfg: Mapping[str, Any],
    coverage: float,
    duration_s: float,
) -> tuple[dict[str, Any], dict[str, Any], bool]:
    extractor = eda_features.extract if modality == "eda" else resp_features.extract
    try:
        feats, quality = extractor(
            signal,
            fs=fs,
            cfg=cfg,
            coverage=coverage,
            duration_s=duration_s,
        )
        return feats, quality, False
    except Exception:  # noqa: BLE001 - se documenta como fallo de extracción
        return (
            _fallback_llm_features(modality),
            {"sqi": 0.0, "flags": ["extract_failed"]},
            True,
        )


def _spec_corruption_kwargs(spec: Mapping[str, Any]) -> dict[str, float]:
    mechanisms = set(spec.get("mechanisms", ()))
    return {
        "noise": float(spec.get("alpha", 0.0)) if "noise" in mechanisms else 0.0,
        "loss": float(spec.get("loss", 0.0)) if "loss" in mechanisms else 0.0,
        "drift": float(spec.get("beta", 0.0)) if "drift" in mechanisms else 0.0,
    }


def extract_variant_data(
    specs: Sequence[Mapping[str, Any]],
    *,
    selected_ids: Sequence[str],
    subjects: Sequence[str],
    window_rows: Mapping[str, Sequence[Mapping[str, Any]]],
    clean_values: Mapping[str, Mapping[str, Mapping[str, float | None]]],
    refs: Mapping[
        str, tuple[list[str], Mapping[str, float], Mapping[str, float]]
    ],
    feature_names: Sequence[str],
    cfg: Mapping[str, Any],
    seed: int,
) -> dict[str, dict[str, Any]]:
    """Extrae matrices crudas/z y resúmenes SQI para todas las variantes.

    Carga una vez el canónico de cada sujeto y calcula ``s_c`` sobre todo el
    canal limpio del sujeto. Devuelve, por variante, la matriz cruda, la matriz
    z con la referencia C0 limpia y el resumen de SQI/fallos.
    """
    n_rows = len(selected_ids)
    n_features = len(feature_names)
    window_index = {wid: idx for idx, wid in enumerate(selected_ids)}
    data: dict[str, dict[str, Any]] = {}
    for spec in specs:
        vid = str(spec["variant_id"])
        data[vid] = {
            "spec": dict(spec),
            "raw": np.full((n_rows, n_features), np.nan, dtype=float),
            "z": np.full((n_rows, n_features), np.nan, dtype=float),
            "sqi": {mod: [] for mod in ("eda", "resp")},
            "failures": 0,
        }

    for subject in subjects:
        canonical = _canonical_path(subject)
        if not canonical.is_file():
            raise SystemExit(
                f"[realistic_corruption] falta el canónico: {canonical}"
            )
        with np.load(canonical, allow_pickle=False) as npz:
            arrays = {
                CHANNEL_EDA: np.asarray(npz[CHANNEL_EDA]),
                CHANNEL_RESP: np.asarray(npz[CHANNEL_RESP]),
            }
        scales = {
            CHANNEL_EDA: robust_scale(arrays[CHANNEL_EDA]),
            CHANNEL_RESP: robust_scale(arrays[CHANNEL_RESP]),
        }
        _, centers, ref_scales = refs[subject]
        subject_windows = window_rows.get(subject, ())
        for spec in specs:
            vid = str(spec["variant_id"])
            bucket = data[vid]
            kwargs = _spec_corruption_kwargs(spec)
            for window in subject_windows:
                window_id = str(window["window_id"])
                start, end = window["ranges"]["chest"]
                fs = float(window["fs"]["chest"])
                duration_s = float(window.get("duration_s") or 60.0)
                coverage = float((window.get("coverage") or {}).get("chest", 1.0))
                merged = dict(clean_values.get(subject, {}).get(window_id, {}))
                for channel in spec["channels"]:
                    modality = CHANNEL_MODALITY[channel]
                    signal = np.asarray(arrays[channel][start:end], dtype=float)
                    corrupted = corrupt_window(
                        signal,
                        channel=channel,
                        subject=subject,
                        window_id=window_id,
                        condition=str(spec["family"]),
                        seed=seed,
                        scale=scales[channel],
                        fs=fs,
                        duration_s=duration_s,
                        **kwargs,
                    )
                    feats, quality, failed = _safe_extract(
                        modality,
                        corrupted,
                        fs=fs,
                        cfg=cfg,
                        coverage=coverage,
                        duration_s=duration_s,
                    )
                    if failed:
                        bucket["failures"] += 1
                    sqi_value = quality.get("sqi")
                    if sqi_value is not None:
                        try:
                            bucket["sqi"][modality].append(float(sqi_value))
                        except (TypeError, ValueError):
                            pass
                    for name, meta in feats.items():
                        if name not in LLM_ALLOWED_FEATURES:
                            continue
                        value = meta.get("value") if isinstance(meta, Mapping) else meta
                        merged[name] = value
                row_idx = window_index[window_id]
                for col_idx, name in enumerate(feature_names):
                    raw = merged.get(name)
                    if raw is None:
                        continue
                    try:
                        value = float(raw)
                    except (TypeError, ValueError):
                        continue
                    if not math.isfinite(value):
                        continue
                    bucket["raw"][row_idx, col_idx] = value
                    scale = float(ref_scales.get(name, 1.0) or 1.0)
                    center = float(centers.get(name, 0.0))
                    bucket["z"][row_idx, col_idx] = (value - center) / scale
    return data


def _feature_distribution(
    matrix: np.ndarray, feature_names: Sequence[str]
) -> dict[str, dict[str, Any]]:
    distribution: dict[str, dict[str, Any]] = {}
    for col_idx, name in enumerate(feature_names):
        column = matrix[:, col_idx] if matrix.size else np.zeros(0)
        finite = column[np.isfinite(column)]
        distribution[name] = {
            "mean": float(np.mean(finite)) if finite.size else None,
            "std": float(np.std(finite)) if finite.size else None,
            "n_missing": int(column.size - finite.size),
        }
    return distribution


def _sqi_summary(values: Sequence[float]) -> dict[str, Any]:
    finite = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not finite:
        return {"mean": None, "min": None, "max": None, "n": 0}
    return {
        "mean": float(np.mean(finite)),
        "min": float(np.min(finite)),
        "max": float(np.max(finite)),
        "n": len(finite),
    }


def variant_entry(
    variant_id: str,
    spec: Mapping[str, Any],
    bucket: Mapping[str, Any],
    *,
    groups: Sequence[str],
    y2: np.ndarray,
    selected_ids: Sequence[str],
    truth_sides: Mapping[str, str],
    feature_names: Sequence[str],
) -> dict[str, Any]:
    """Construye la entrada de informe de una variante (sin LLM)."""
    metrics, _ = reference_metrics(
        bucket["z"], groups, y2, selected_ids, truth_sides
    )
    entry = {
        "variant_id": variant_id,
        "condition_id": str(spec["family"]),
        "channels": list(spec["channels"]),
        "mechanisms": list(spec["mechanisms"]),
        "parameters": _spec_parameters(spec),
        **metrics,
        "sqi": {
            modality: _sqi_summary(values)
            for modality, values in bucket["sqi"].items()
            if values or modality in ("eda", "resp")
        },
        "extraction_failures": int(bucket["failures"]),
        "feature_distribution": _feature_distribution(
            bucket["raw"], feature_names
        ),
    }
    entry["eligible"] = candidate_eligible(entry)
    return entry


# ---------------------------------------------------------------------------
# Manifiesto congelado, features calibradas y fase de calibración
# ---------------------------------------------------------------------------
def _selection_condition_specs(
    alpha: float, p: float, beta: float
) -> dict[str, dict[str, Any]]:
    return {
        CONDITION_EDA_NOISE: _make_spec(
            CONDITION_EDA_NOISE,
            CONDITION_EDA_NOISE,
            (CHANNEL_EDA,),
            ("noise",),
            alpha=alpha,
        ),
        CONDITION_EDA_LOSS: _make_spec(
            CONDITION_EDA_LOSS,
            CONDITION_EDA_LOSS,
            (CHANNEL_EDA,),
            ("loss",),
            loss=p,
        ),
        CONDITION_EDA_DRIFT: _make_spec(
            CONDITION_EDA_DRIFT,
            CONDITION_EDA_DRIFT,
            (CHANNEL_EDA,),
            ("drift",),
            beta=beta,
        ),
        CONDITION_BOTH_MIXED: _make_spec(
            CONDITION_BOTH_MIXED,
            CONDITION_BOTH_MIXED,
            (CHANNEL_EDA, CHANNEL_RESP),
            ("noise", "loss", "drift"),
            alpha=alpha,
            loss=p,
            beta=beta,
        ),
    }


def build_design_manifest(
    *,
    selected_ids: Sequence[str],
    labels: Mapping[str, str],
    clean_metrics: Mapping[str, Any],
    cfg: Mapping[str, Any],
    selected: Mapping[str, float],
    seed: int = DEFAULT_SEED,
    config_path: Path | str | None = None,
) -> dict[str, Any]:
    """Manifiesto inmutable de E19 (se escribe una vez en ``calibrate``)."""
    alpha = float(selected["alpha"])
    p = float(selected["p"])
    beta = float(selected["beta"])
    conditions = []
    for spec in _selection_condition_specs(alpha, p, beta).values():
        conditions.append(
            {
                "id": spec["family"],
                "channels": list(spec["channels"]),
                "mechanisms": list(spec["mechanisms"]),
                "parameters": _spec_parameters(spec),
            }
        )
    cfg_path = (
        Path(config_path)
        if config_path is not None
        else (
            REPO_ROOT / "config.json"
            if (REPO_ROOT / "config.json").is_file()
            else REPO_ROOT / "config_example.json"
        )
    )
    try:
        code_hash = code_fingerprint(CODE_SCOPE)
    except Exception:  # noqa: BLE001
        code_hash = None
    try:
        cfg_sha = sha256_file(cfg_path) if cfg_path.is_file() else None
    except Exception:  # noqa: BLE001
        cfg_sha = None
    truth_counts = Counter(labels[wid] for wid in selected_ids)
    return {
        "experiment": "realistic_corruption",
        "schema_version": "1.0",
        "generated_at": utc_now(),
        "seed": int(seed),
        "sample": {
            "n_windows": len(selected_ids),
            "subjects": _selected_subjects(selected_ids),
            "nonstress_variant": NONSTRESS_VARIANT,
            "include_temperature": False,
            "truth_counts": {str(k): int(v) for k, v in sorted(truth_counts.items())},
            "nonstress_total": int(
                sum(v for k, v in truth_counts.items() if k != STRESS)
            ),
            "window_ids_sha256": sha256_json(list(selected_ids)),
        },
        "conditions": conditions,
        "reference": {
            "method": "logistic_loso_19_features_no_temperature_schmidt",
            "clean_balanced": clean_metrics.get("balanced"),
            "calibration_floor": CALIBRATION_FLOOR,
            "calibration_target": CALIBRATION_TARGET,
            "bootstrap_draws": BOOTSTRAP_DRAWS,
            "bootstrap_seed": BOOTSTRAP_SEED,
        },
        "selection": {"alpha": alpha, "p": p, "beta": beta},
        "corruption": {
            "order": ["noise", "loss", "drift"],
            "noise": "AWGN N(0,(alpha*s_c)^2)",
            "loss": "bloques contiguos de 2 s sin solape + interpolación lineal",
            "drift": "beta*s_c*[0.6*r*(2u-1)+0.4*sin(2*pi*u+phi)]",
            "alpha_grid": list(DEFAULT_ALPHA_GRID),
            "loss_grid": list(DEFAULT_LOSS_GRID),
            "beta_grid": list(DEFAULT_BETA_GRID),
        },
        "features_config_sha256": sha256_json(cfg.get("features", {})),
        "config_json_sha256": cfg_sha,
        "code_fingerprint": code_hash,
        "versions": library_versions(),
    }


def freeze_design_manifest(
    path: Path, manifest: Mapping[str, Any], *, force: bool = False
) -> str:
    """Escribe ``design_manifest.json`` una vez y devuelve su SHA-256."""
    if path.exists() and not force:
        raise SystemExit(
            f"[realistic_corruption] el manifiesto ya existe y está congelado: "
            f"{path} (usa --force para recalibrar)"
        )
    _write_json(path, manifest)
    return sha256_file(path)


def _fallback_full_features(
    modality: str, clean_block: Mapping[str, Any]
) -> dict[str, Any]:
    fallback: dict[str, Any] = {}
    for name, meta in clean_block.items():
        if isinstance(meta, Mapping):
            item = dict(meta)
            item["value"] = None
            fallback[name] = item
        else:
            fallback[name] = {"value": None}
    if not fallback:
        fallback = _fallback_llm_features(modality)
    return fallback


def write_calibrated_features(
    root: Path,
    *,
    selected_ids: Sequence[str],
    subjects: Sequence[str],
    window_rows: Mapping[str, Sequence[Mapping[str, Any]]],
    specs_by_condition: Mapping[str, Mapping[str, Any]],
    feature_names: Sequence[str],
    cfg: Mapping[str, Any],
    seed: int,
) -> dict[str, Any]:
    """Extrae y guarda las features/SQI de las cuatro condiciones elegidas."""
    summary: dict[str, Any] = {
        "generated_at": utc_now(),
        "seed": int(seed),
        "conditions": {},
    }
    accumulators: dict[str, dict[str, Any]] = {}
    for condition in NEW_CONDITIONS:
        accumulators[condition] = {
            "n_windows": 0,
            "extraction_failures": 0,
            "overall_sqi": [],
            "sqi": {"eda": [], "resp": []},
            "rows": [],
        }

    for subject in subjects:
        canonical = _canonical_path(subject)
        with np.load(canonical, allow_pickle=False) as npz:
            arrays = {
                CHANNEL_EDA: np.asarray(npz[CHANNEL_EDA]),
                CHANNEL_RESP: np.asarray(npz[CHANNEL_RESP]),
            }
        scales = {
            CHANNEL_EDA: robust_scale(arrays[CHANNEL_EDA]),
            CHANNEL_RESP: robust_scale(arrays[CHANNEL_RESP]),
        }
        clean_records = {
            str(row["window_id"]): row
            for row in _load_jsonl(_clean_feature_records_path(subject))
        }
        for condition in NEW_CONDITIONS:
            spec = specs_by_condition[condition]
            kwargs = _spec_corruption_kwargs(spec)
            out_rows: list[dict[str, Any]] = []
            accum = accumulators[condition]
            for window in window_rows.get(subject, ()):
                window_id = str(window["window_id"])
                clean_record = clean_records.get(window_id)
                if clean_record is None:
                    raise SystemExit(
                        f"[realistic_corruption] falta feature limpia {subject} "
                        f"{window_id}"
                    )
                start, end = window["ranges"]["chest"]
                fs = float(window["fs"]["chest"])
                duration_s = float(window.get("duration_s") or 60.0)
                coverage = float((window.get("coverage") or {}).get("chest", 1.0))
                features = dict(clean_record.get("features", {}))
                per_modality = {
                    modality: {
                        "sqi": block.get("sqi"),
                        "flags": list(block.get("flags", [])),
                    }
                    for modality, block in (
                        clean_record.get("quality", {}).get("per_modality", {}) or {}
                    ).items()
                }
                for channel in spec["channels"]:
                    modality = CHANNEL_MODALITY[channel]
                    signal = np.asarray(arrays[channel][start:end], dtype=float)
                    corrupted = corrupt_window(
                        signal,
                        channel=channel,
                        subject=subject,
                        window_id=window_id,
                        condition=condition,
                        seed=seed,
                        scale=scales[channel],
                        fs=fs,
                        duration_s=duration_s,
                        **kwargs,
                    )
                    extractor = (
                        eda_features.extract if modality == "eda" else resp_features.extract
                    )
                    try:
                        feats, quality = extractor(
                            corrupted,
                            fs=fs,
                            cfg=cfg,
                            coverage=coverage,
                            duration_s=duration_s,
                        )
                    except Exception:  # noqa: BLE001
                        accum["extraction_failures"] += 1
                        feats = _fallback_full_features(
                            modality, features.get(modality, {}) or {}
                        )
                        quality = {"sqi": 0.0, "flags": ["extract_failed"]}
                    features[modality] = feats
                    per_modality[modality] = {
                        "sqi": quality.get("sqi"),
                        "flags": list(quality.get("flags", [])),
                    }
                    sqi_val = quality.get("sqi")
                    if sqi_val is not None:
                        try:
                            accum["sqi"][modality].append(float(sqi_val))
                        except (TypeError, ValueError):
                            pass
                quality = sqi_features.combine(per_modality, cfg)
                if quality.get("sqi_overall") is not None:
                    accum["overall_sqi"].append(float(quality["sqi_overall"]))
                record = {
                    "window_id": window_id,
                    "subject": subject,
                    "condition_id": condition,
                    "features": features,
                    "quality": quality,
                    "corruption": {
                        "condition_id": condition,
                        "family": spec["family"],
                        "channels": list(spec["channels"]),
                        "mechanisms": list(spec["mechanisms"]),
                        "parameters": _spec_parameters(spec),
                        "seed": int(seed),
                    },
                    "config_fingerprint": clean_record.get("config_fingerprint"),
                    "feature_version": clean_record.get("feature_version"),
                    "schema_version": clean_record.get("schema_version"),
                }
                out_rows.append(record)
                accum["n_windows"] += 1
                accum["rows"].append(_record_values(record))
            _write_jsonl(
                condition_features_path(root, condition, subject), out_rows
            )

    for condition in NEW_CONDITIONS:
        accum = accumulators[condition]
        spec = specs_by_condition[condition]
        raw = np.full(
            (len(accum["rows"]), len(feature_names)), np.nan, dtype=float
        )
        for row_idx, values in enumerate(accum["rows"]):
            for col_idx, name in enumerate(feature_names):
                raw_val = values.get(name)
                if raw_val is None:
                    continue
                try:
                    val = float(raw_val)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(val):
                    raw[row_idx, col_idx] = val
        summary["conditions"][condition] = {
            "condition_id": condition,
            "channels": list(spec["channels"]),
            "mechanisms": list(spec["mechanisms"]),
            "parameters": _spec_parameters(spec),
            "n_windows": accum["n_windows"],
            "n_subjects": len(subjects),
            "extraction_failures": accum["extraction_failures"],
            "sqi": {
                "overall": _sqi_summary(accum["overall_sqi"]),
                "eda": _sqi_summary(accum["sqi"]["eda"]),
                "resp": _sqi_summary(accum["sqi"]["resp"]),
            },
            "feature_distribution": _feature_distribution(raw, feature_names),
        }
    _write_json(features_dir(root) / "features_summary.json", summary)
    return summary


def calibrate_phase(
    *,
    output_dir: Path | str | None = None,
    seed: int = DEFAULT_SEED,
    force: bool = False,
    config_path: Path | str | None = None,
) -> dict[str, Any]:
    """Fase ``calibrate``: referencia LOSO, regla de dos pasos y congelado."""
    root = output_root(output_dir)
    manifest_file = manifest_path(root)
    if manifest_file.exists() and not force:
        raise SystemExit(
            f"[realistic_corruption] el manifiesto ya existe y está congelado: "
            f"{manifest_file} (usa --force para recalibrar)"
        )
    labels = clm.load_labels()
    selected_ids = select_primary_windows(labels)
    subjects = _selected_subjects(selected_ids)
    window_rows = load_window_rows(selected_ids, subjects)
    clean_values, refs, feature_names = load_clean_reference_data(subjects)
    clean_matrix, groups = build_z_matrix(
        selected_ids, clean_values, refs, feature_names
    )
    y2 = np.asarray(
        [1 if labels[wid] == STRESS else 0 for wid in selected_ids], dtype=int
    )
    truth_sides = {wid: fs5._truth_side(labels.get(wid)) for wid in selected_ids}
    clean_metrics, _ = reference_metrics(
        clean_matrix, groups, y2, selected_ids, truth_sides
    )
    cfg = load_feature_config(config_path)
    truth_counts = Counter(labels[wid] for wid in selected_ids)
    report: dict[str, Any] = {
        "experiment": "realistic_corruption",
        "phase": "calibrate",
        "generated_at": utc_now(),
        "seed": int(seed),
        "sample": {
            "n_windows": len(selected_ids),
            "subjects": subjects,
            "truth_counts": {str(k): int(v) for k, v in sorted(truth_counts.items())},
        },
        "criteria": {
            "floor": CALIBRATION_FLOOR,
            "target": CALIBRATION_TARGET,
            "step1": "beta elegible con bal_ref >= 0.60, más cercana a 0.75; empate menor beta",
            "step2": "alpha x p con las tres condiciones elegibles; mixta más cercana a 0.75; empate menor alpha y p",
        },
        "clean_reference": clean_metrics,
        "n_condition_matrices_evaluated": 0,
        "selected": None,
        "design_manifest_sha256": None,
    }

    # Paso 1: deriva sobre EDA.
    drift = drift_specs(DEFAULT_BETA_GRID)
    drift_data = extract_variant_data(
        drift,
        selected_ids=selected_ids,
        subjects=subjects,
        window_rows=window_rows,
        clean_values=clean_values,
        refs=refs,
        feature_names=feature_names,
        cfg=cfg,
        seed=seed,
    )
    drift_entries = []
    for spec in drift:
        vid = str(spec["variant_id"])
        drift_entries.append(
            variant_entry(
                vid,
                spec,
                drift_data[vid],
                groups=groups,
                y2=y2,
                selected_ids=selected_ids,
                truth_sides=truth_sides,
                feature_names=feature_names,
            )
        )
    report["n_condition_matrices_evaluated"] = len(drift_entries)
    selected_beta_entry = select_beta(drift_entries)
    report["step1"] = {
        "target_condition": CONDITION_EDA_DRIFT,
        "candidates": drift_entries,
        "selected": selected_beta_entry,
    }
    if selected_beta_entry is None:
        report.update(
            {
                "stopped": True,
                "stop_reason": "ninguna beta de deriva cumple bal_ref >= 0.60",
                "step2": None,
            }
        )
        _write_json(calibration_report_path(root), report)
        return report

    beta_val = _entry_beta(selected_beta_entry)
    report["stopped"] = False

    # Paso 2: ruido y pérdida sobre EDA + mixta EDA/respiración con beta fija.
    noise = noise_specs(DEFAULT_ALPHA_GRID)
    loss = loss_specs(DEFAULT_LOSS_GRID)
    mixed = mixed_specs(DEFAULT_ALPHA_GRID, DEFAULT_LOSS_GRID, beta_val)
    step2_specs = noise + loss + mixed
    spec_lookup = {str(spec["variant_id"]): spec for spec in step2_specs}
    step2_data = extract_variant_data(
        step2_specs,
        selected_ids=selected_ids,
        subjects=subjects,
        window_rows=window_rows,
        clean_values=clean_values,
        refs=refs,
        feature_names=feature_names,
        cfg=cfg,
        seed=seed,
    )
    pair_entries: list[dict[str, Any]] = []
    n_eval_step2 = 0
    for alpha in DEFAULT_ALPHA_GRID:
        for p in DEFAULT_LOSS_GRID:
            condition_variants = {
                CONDITION_EDA_NOISE: _noise_variant_id(alpha),
                CONDITION_EDA_LOSS: _loss_variant_id(p),
                CONDITION_BOTH_MIXED: _mixed_variant_id(alpha, p),
            }
            condition_entries: dict[str, Any] = {}
            for condition, vid in condition_variants.items():
                spec = spec_lookup[vid]
                entry = variant_entry(
                    vid,
                    spec,
                    step2_data[vid],
                    groups=groups,
                    y2=y2,
                    selected_ids=selected_ids,
                    truth_sides=truth_sides,
                    feature_names=feature_names,
                )
                entry["condition_id"] = condition
                condition_entries[condition] = entry
                n_eval_step2 += 1
            pair_entries.append(
                {
                    "alpha": float(alpha),
                    "p": float(p),
                    "conditions": condition_entries,
                    "eligible": all(
                        condition_entries[cond]["eligible"]
                        for cond in (
                            CONDITION_EDA_NOISE,
                            CONDITION_EDA_LOSS,
                            CONDITION_BOTH_MIXED,
                        )
                    ),
                }
            )
    report["n_condition_matrices_evaluated"] = (
        len(drift_entries) + n_eval_step2
    )
    selected_pair = select_alpha_p(pair_entries)
    report["step2"] = {
        "beta": beta_val,
        "candidates": pair_entries,
        "selected": selected_pair,
    }
    if selected_pair is None:
        report.update(
            {
                "stopped": True,
                "stop_reason": (
                    "ninguna pareja alpha x p cumple elegibilidad en las tres "
                    "condiciones"
                ),
            }
        )
        _write_json(calibration_report_path(root), report)
        return report

    alpha_val = _entry_alpha(selected_pair)
    p_val = _entry_p(selected_pair)
    selected = {"alpha": alpha_val, "p": p_val, "beta": beta_val}
    report["selected"] = selected
    specs_by_condition = _selection_condition_specs(alpha_val, p_val, beta_val)
    features_summary = write_calibrated_features(
        root,
        selected_ids=selected_ids,
        subjects=subjects,
        window_rows=window_rows,
        specs_by_condition=specs_by_condition,
        feature_names=feature_names,
        cfg=cfg,
        seed=seed,
    )
    manifest = build_design_manifest(
        selected_ids=selected_ids,
        labels=labels,
        clean_metrics=clean_metrics,
        cfg=cfg,
        selected=selected,
        seed=seed,
        config_path=config_path,
    )
    manifest_sha = freeze_design_manifest(
        manifest_file, manifest, force=force
    )
    report["design_manifest_sha256"] = manifest_sha
    report["features_summary_file"] = str(
        features_dir(root) / "features_summary.json"
    )
    report["features_summary"] = {
        condition: {
            key: value
            for key, value in condition_summary.items()
            if key != "feature_distribution"
        }
        for condition, condition_summary in features_summary[
            "conditions"
        ].items()
    }
    _write_json(calibration_report_path(root), report)
    return report


# ---------------------------------------------------------------------------
# Fase: export (prompts verificados contra el corpus publicado)
# ---------------------------------------------------------------------------
def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalize_feature_values(prompt: str) -> str:
    """Sustituye solo las líneas de valores de features por ``<value>``.

    Conserva intactos roles, reglas, few-shot e identificador opaco; sirve para
    comprobar que una condición nueva solo cambia el bloque de valores.
    """
    return FEATURE_LINE_RE.sub(r"\1 <value>", prompt)


def load_condition_values_map(
    root: Path,
    condition: str,
    selected_ids: Sequence[str],
    subjects: Sequence[str],
) -> dict[str, dict[str, dict[str, float | None]]]:
    """Carga los valores de features guardados para una condición calibrada."""
    wanted = set(selected_ids)
    result: dict[str, dict[str, dict[str, float | None]]] = {}
    for subject in subjects:
        path = condition_features_path(root, condition, subject)
        if not path.is_file():
            raise SystemExit(
                f"[realistic_corruption] falta features calibradas: {path}"
            )
        rows = {str(r["window_id"]): r for r in _load_jsonl(path)}
        result[subject] = {}
        for window_id in selected_ids:
            if _subject_from_window(window_id) != subject:
                continue
            record = rows.get(window_id)
            if record is None:
                raise SystemExit(
                    f"[realistic_corruption] falta {condition} {subject} "
                    f"{window_id} en {path}"
                )
            result[subject][window_id] = _record_values(
                record, include_temperature=False
            )
        expected_subject = {
            wid for wid in selected_ids if _subject_from_window(wid) == subject
        }
        missing = expected_subject - set(result[subject])
        if missing:
            raise SystemExit(
                f"[realistic_corruption] faltan {len(missing)} ventanas en "
                f"{path}"
            )
    return result


def build_prompt_with_values(
    record: Mapping[str, Any],
    values: Mapping[str, float | None],
    centers: Mapping[str, float],
    scales: Mapping[str, float],
    config: Any,
) -> str:
    payload = clm.build_payload_for(
        record, values, centers, scales, include_temperature=False
    )
    return clm.build_published_prompt(
        payload, record, config, use_few_shot=True
    )


def export_phase(
    *,
    output_dir: Path | str | None = None,
    config: Any | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Construye y valida ``export.json`` a partir del manifiesto congelado."""
    root = output_root(output_dir)
    manifest_file = manifest_path(root)
    if not manifest_file.is_file():
        raise SystemExit(
            "[realistic_corruption] falta design_manifest.json; ejecuta "
            "primero --phase calibrate"
        )
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    manifest_sha = sha256_file(manifest_file)
    labels = clm.load_labels()
    selected_ids = select_primary_windows(labels)
    if manifest.get("experiment") != "realistic_corruption":
        raise SystemExit(
            "[realistic_corruption] design_manifest.json no es de E19"
        )
    if (
        manifest.get("sample", {}).get("window_ids_sha256")
        != sha256_json(list(selected_ids))
    ):
        raise SystemExit(
            "[realistic_corruption] las ventanas del manifiesto no coinciden "
            "con las 424 ventanas primarias actuales"
        )
    existing_path = export_path(root)
    expected_prompts = len(selected_ids) * len(NEW_CONDITIONS)
    if not force and existing_path.is_file():
        try:
            existing = json.loads(existing_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            existing = None
        if (
            isinstance(existing, dict)
            and existing.get("design_manifest_sha256") == manifest_sha
            and existing.get("prompt_invariant_pass") is True
            and existing.get("n_windows") == len(selected_ids)
            and existing.get("conditions") == list(NEW_CONDITIONS)
            and len(existing.get("prompts") or []) == expected_prompts
        ):
            return existing

    if config is None:
        config = build_experiment_config(
            model=E19_MODELS[0],
            temperature=LLM_TEMPERATURE,
            seed=LLM_SEED,
            max_retries=3,
            cascade_enabled=False,
        )
    subjects = _selected_subjects(selected_ids)
    clean_values, refs, _ = load_clean_reference_data(subjects)
    new_values = {
        condition: load_condition_values_map(
            root, condition, selected_ids, subjects
        )
        for condition in NEW_CONDITIONS
    }
    published_by_model: dict[str, dict[str, dict[str, Any]]] = {}
    c0_checks: dict[str, dict[str, Any]] = {}
    wanted = set(selected_ids)
    for model in E19_MODELS:
        records = fs5._load_published_records(
            model, "numeric", ("C0_clean",), labels
        )
        by_wid = {
            str(row.get("window_id")): row
            for row in records
            if row.get("condition_id") == "C0_clean"
            and str(row.get("window_id")) in wanted
        }
        published_by_model[model] = by_wid
        missing = sorted(wanted - set(by_wid))
        status_counts = Counter(
            str(by_wid[wid].get("status")) for wid in selected_ids if wid in by_wid
        )
        if missing:
            raise SystemExit(
                f"[realistic_corruption] {model}: faltan {len(missing)} "
                "respuestas C0 publicadas de las 424 ventanas"
            )
        n_match = 0
        n_diff = 0
        for wid in selected_ids:
            record = by_wid[wid]
            subject = _subject_from_window(wid)
            _, centers, scales = refs[subject]
            prompt_c0 = build_prompt_with_values(
                record,
                clean_values[subject].get(wid, {}),
                centers,
                scales,
                config,
            )
            if prompt_c0 == str(record.get("prompt") or ""):
                n_match += 1
            else:
                n_diff += 1
        c0_checks[model] = {
            "n_expected": len(selected_ids),
            "n_found": len(by_wid),
            "n_missing": len(missing),
            "status_counts": dict(status_counts),
            "n_prompt_match": n_match,
            "n_prompt_diff": n_diff,
        }
        if n_diff:
            raise SystemExit(
                f"[realistic_corruption] {model}: {n_diff} prompts C0 "
                "reconstruidos no coinciden con los publicados"
            )

    base_model = E19_MODELS[0]
    base_records = published_by_model[base_model]
    prompt_rows: list[dict[str, Any]] = []
    n_template_checked = 0
    n_template_match = 0
    n_template_diff = 0
    for wid in selected_ids:
        subject = _subject_from_window(wid)
        _, centers, scales = refs[subject]
        base_record = base_records[wid]
        for condition in NEW_CONDITIONS:
            values = new_values[condition][subject][wid]
            prompt = build_prompt_with_values(
                base_record, values, centers, scales, config
            )
            normalized = normalize_feature_values(prompt)
            for model in E19_MODELS:
                published_prompt = str(
                    published_by_model[model][wid].get("prompt") or ""
                )
                n_template_checked += 1
                if normalized == normalize_feature_values(published_prompt):
                    n_template_match += 1
                else:
                    n_template_diff += 1
            prompt_rows.append(
                {
                    "subject": subject,
                    "condition_id": condition,
                    "window_id": wid,
                    "window_id_opaque": base_record.get("window_id_opaque"),
                    "duration_s": base_record.get("duration_s"),
                    "truth": labels.get(wid),
                    "features_sha256": sha256_json(values),
                    "prompt_sha256": _sha256_text(prompt),
                    "template_sha256": _sha256_text(normalized),
                    "prompt": prompt,
                }
            )
    if n_template_diff:
        raise SystemExit(
            f"[realistic_corruption] {n_template_diff} prompts nuevos no "
            "conservan la plantilla publicada"
        )
    export = {
        "experiment": "realistic_corruption",
        "phase": "export",
        "generated_at": utc_now(),
        "design_manifest_sha256": manifest_sha,
        "seed": manifest.get("seed", DEFAULT_SEED),
        "models_checked": list(E19_MODELS),
        "conditions": list(NEW_CONDITIONS),
        "all_conditions": list(EVALUATION_CONDITIONS),
        "n_windows": len(selected_ids),
        "selected_windows": list(selected_ids),
        "selected_subjects": subjects,
        "c0_checks": c0_checks,
        "template_check": {
            "n_checked": n_template_checked,
            "n_match": n_template_match,
            "n_diff": n_template_diff,
        },
        "prompt_invariant_pass": True,
        "n_prompts": len(prompt_rows),
        "prompts": prompt_rows,
    }
    _write_json(existing_path, export)
    return export


# ---------------------------------------------------------------------------
# Fase: generate
# ---------------------------------------------------------------------------
def _existing_response_records(path: Path) -> dict[str, dict[str, Any]]:
    existing: dict[str, dict[str, Any]] = {}
    for row in _load_jsonl(path):
        if row.get("status") == "timeout":
            continue
        existing[str(row.get("window_id"))] = row
    return existing


def load_model_records(
    root: Path, model: str
) -> dict[tuple[str, str], dict[str, Any]]:
    records: dict[tuple[str, str], dict[str, Any]] = {}
    directory = model_dir(root, model)
    if not directory.is_dir():
        return records
    for path in sorted(directory.glob("*.jsonl")):
        for row in _load_jsonl(path):
            if row.get("status") == "timeout":
                continue
            key = (str(row.get("condition_id")), str(row.get("window_id")))
            records[key] = row
    return records


def generate_phase(
    model: str,
    config: Any,
    *,
    client: dict[str, Any] | None = None,
    seed: int = DEFAULT_SEED,
    llm_seed: int = LLM_SEED,
    output_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Genera las 4 condiciones nuevas para un modelo, con reanudación."""
    root = output_root(output_dir)
    export = export_phase(output_dir=root, config=config)
    if not export.get("prompt_invariant_pass"):
        raise SystemExit(
            "[realistic_corruption] export no supera la invariancia de prompt"
        )
    available = check_model_available(model)
    if available is False:
        raise SystemExit(
            f"[realistic_corruption] el modelo {model} no está disponible "
            "en Ollama"
        )
    if client is None:
        client = create_ollama_chat_client(config)
    totals = {"n_calls": 0, "n_cached": 0, "n_errors": 0}
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in export["prompts"]:
        grouped[(str(row["condition_id"]), str(row["subject"]))].append(row)
    for condition in NEW_CONDITIONS:
        for subject in export["selected_subjects"]:
            rows = sorted(
                grouped.get((condition, subject), []),
                key=lambda item: str(item["window_id"]),
            )
            if not rows:
                continue
            path = response_path(root, model, subject, condition)
            path.parent.mkdir(parents=True, exist_ok=True)
            existing = _existing_response_records(path)
            for row in rows:
                window_id = str(row["window_id"])
                if window_id in existing:
                    totals["n_cached"] += 1
                    continue
                try:
                    raw_output, ollama_meta = _call_ollama_chat(
                        client, row["prompt"], config, seed=llm_seed
                    )
                    validated = validate_llm_output(
                        raw_output,
                        decision_mode=DECISION_MODE_STRESS_BINARY,
                    )
                    status = validated.status
                    decision = validated.decision
                    confidence = validated.confidence
                    claims = [claim.to_dict() for claim in validated.claims]
                    reasoning = validated.reasoning
                    error = validated.error_message
                except Exception as exc:  # noqa: BLE001
                    raw_output, ollama_meta = "", {}
                    status, decision, confidence = "timeout", "", 0
                    claims, reasoning = [], ""
                    error = str(exc)
                result = {
                    "experiment": "realistic_corruption",
                    "model": model,
                    "condition_id": condition,
                    "representation": "numeric",
                    "decision_mode": DECISION_MODE_STRESS_BINARY,
                    "nonstress_variant": NONSTRESS_VARIANT,
                    "nonstress_classes": list(NONSTRESS_CLASSES),
                    "window_id": window_id,
                    "window_id_opaque": row.get("window_id_opaque"),
                    "subject": subject,
                    "truth": row.get("truth"),
                    "status": status,
                    "decision": decision,
                    "confidence": confidence,
                    "claims": claims,
                    "reasoning": reasoning,
                    "error_message": error,
                    "raw_output": raw_output,
                    "prompt": row["prompt"],
                    "prompt_sha256": row["prompt_sha256"],
                    "features_sha256": row.get("features_sha256"),
                    "design_manifest_sha256": export["design_manifest_sha256"],
                    "corruption_seed": int(seed),
                    "llm_seed": int(llm_seed),
                    "seed": int(llm_seed),
                    "ollama_meta": ollama_meta,
                    "generated_at": utc_now(),
                }
                with path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(result, ensure_ascii=False) + "\n")
                totals["n_calls"] += 1
                if status in ("timeout", "invalid_output"):
                    totals["n_errors"] += 1
                print(
                    f"[E19] {condition} {subject} {window_id}: "
                    f"{status} decision={decision!r}"
                )
    all_records = load_model_records(root, model)
    provenance = ollama_run_provenance(model)
    summary = {
        "experiment": "realistic_corruption",
        "phase": "generate",
        "generated_at": utc_now(),
        "model": model,
        "model_slug": model_slug(model),
        "conditions": list(NEW_CONDITIONS),
        "design_manifest_sha256": export["design_manifest_sha256"],
        "corruption_seed": int(seed),
        "llm_seed": int(llm_seed),
        "temperature": getattr(config, "temperature", LLM_TEMPERATURE),
        "n_calls": totals["n_calls"],
        "n_cached": totals["n_cached"],
        "n_errors": totals["n_errors"],
        "n_responses_total": len(all_records),
        "ollama_version": provenance.get("ollama_version"),
        "model_digest": provenance.get("model_digest"),
        "provenance": provenance,
    }
    _write_json(model_dir(root, model) / "run_provenance.json", summary)
    return summary


# ---------------------------------------------------------------------------
# Fase: evaluate
# ---------------------------------------------------------------------------
def _finite_or_none(value: Any) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _safe_diff(left: Any, right: Any) -> float | None:
    a = _finite_or_none(left)
    b = _finite_or_none(right)
    if a is None or b is None:
        return None
    return a - b


def bootstrap_rows(
    rows: Sequence[Mapping[str, Any]], statistic: Any
) -> dict[str, Any]:
    """Bootstrap agrupado por sujeto con la semilla preregistrada de E19."""
    clusters: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        clusters[str(row.get("subject") or "")].append(row)
    return subject_bootstrap(
        clusters,
        statistic,
        draws=BOOTSTRAP_DRAWS,
        seed=BOOTSTRAP_SEED,
    )


def condition_block_e19(
    paired: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Bloque de decisión/H5 y cambios pareados con bootstrap de E19."""
    alt_rows = [item["alt_row"] for item in paired]
    base_rows = [item["base_row"] for item in paired]
    alt_h5 = fs5._h5_summary(alt_rows)
    base_h5 = fs5._h5_summary(base_rows)
    alt_h5["coherence_bootstrap"] = bootstrap_rows(
        alt_rows, lambda rows: fs5._h5_rate_from_rows(rows)
    )
    base_h5["coherence_bootstrap"] = bootstrap_rows(
        base_rows, lambda rows: fs5._h5_rate_from_rows(rows)
    )
    alt_decision = fs5._decision_summary(paired, "alt_side", "alt_status")
    base_decision = fs5._decision_summary(paired, "base_side", "base_status")
    delta_balanced = alt_decision["balanced"] - base_decision["balanced"]
    delta_coherence = (
        (alt_h5["coherence_rate"] or float("nan"))
        - (base_h5["coherence_rate"] or float("nan"))
    )
    return {
        "n_paired": len(paired),
        "alt": {"decision": alt_decision, "h5": alt_h5},
        "base": {"decision": base_decision, "h5": base_h5},
        "paired": {
            "agreement_decided": fs5._paired_agreement(
                paired, "base_side", "alt_side"
            ),
            "changes": {
                "stress_to_nonstress": sum(
                    1
                    for item in paired
                    if item["base_side"] == STRESS
                    and item["alt_side"] == NON_STRESS
                ),
                "nonstress_to_stress": sum(
                    1
                    for item in paired
                    if item["base_side"] == NON_STRESS
                    and item["alt_side"] == STRESS
                ),
                "decided_to_abstain": sum(
                    1
                    for item in paired
                    if item["base_side"] in (STRESS, NON_STRESS)
                    and item["alt_side"] is None
                ),
                "abstain_to_decided": sum(
                    1
                    for item in paired
                    if item["base_side"] is None
                    and item["alt_side"] in (STRESS, NON_STRESS)
                ),
            },
            "delta_balanced": delta_balanced,
            "delta_coherence": delta_coherence,
            "bootstrap_delta_balanced": bootstrap_rows(
                paired,
                lambda items: fs5._balanced_paired(items, "alt_side")
                - fs5._balanced_paired(items, "base_side"),
            ),
            "bootstrap_delta_coherence": bootstrap_rows(
                paired,
                lambda items: fs5._h5_rate_from_rows(
                    [item["alt_row"] for item in items]
                )
                - fs5._h5_rate_from_rows(
                    [item["base_row"] for item in items]
                ),
            ),
        },
    }


def _llm_loss_stat(items: Sequence[Mapping[str, Any]]) -> float:
    return fs5._balanced_paired(items, "base_side") - fs5._balanced_paired(
        items, "alt_side"
    )


def _reference_loss_stat(items: Sequence[Mapping[str, Any]]) -> float:
    return fs5._balanced_paired(
        items, "ref_base_side"
    ) - fs5._balanced_paired(items, "ref_alt_side")


def _excess_stat(items: Sequence[Mapping[str, Any]]) -> float:
    return _llm_loss_stat(items) - _reference_loss_stat(items)


def classify_h1_reading(excesses: Mapping[str, float | None]) -> str:
    """Lectura preregistrada del patrón de excesos de H1 en E19."""
    if any(excesses.get(cond) is None for cond in NEW_CONDITIONS):
        return "indeterminado"
    values = [float(excesses[cond]) for cond in NEW_CONDITIONS]
    mixed = float(excesses[CONDITION_BOTH_MIXED])
    if all(value > 0.0 for value in values):
        return "apoyo_direccion"
    if mixed <= 0.0 or (min(values) < 0.0 < max(values)):
        return "limite_alcance"
    return "resultado_mixto"


def _reference_report_for_e19(
    root: Path,
    *,
    selected_ids: Sequence[str],
    subjects: Sequence[str],
    labels: Mapping[str, str],
    new_values: Mapping[str, Mapping[str, Mapping[str, Mapping[str, float | None]]]],
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, str]]]:
    clean_values, refs, feature_names = load_clean_reference_data(subjects)
    y2 = np.asarray(
        [1 if labels[wid] == STRESS else 0 for wid in selected_ids], dtype=int
    )
    truth_sides = {wid: fs5._truth_side(labels.get(wid)) for wid in selected_ids}
    predictions_by_condition: dict[str, dict[str, str]] = {}
    reports: dict[str, dict[str, Any]] = {}
    for condition in EVALUATION_CONDITIONS:
        values_map = (
            clean_values
            if condition == "C0_clean"
            else new_values[condition]
        )
        matrix, groups = build_z_matrix(
            selected_ids, values_map, refs, feature_names
        )
        metrics, predictions = reference_metrics(
            matrix, groups, y2, selected_ids, truth_sides
        )
        predictions_by_condition[condition] = predictions
        reports[condition] = metrics
    clean_balanced = reports["C0_clean"].get("balanced")
    for condition, entry in reports.items():
        entry["loss_vs_C0"] = _safe_diff(
            clean_balanced, entry.get("balanced")
        )
    return reports, predictions_by_condition


def evaluate_phase(
    model: str,
    *,
    output_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Fase ``evaluate`` para un modelo (C0 publicado + 4 condiciones nuevas)."""
    root = output_root(output_dir)
    export_file = export_path(root)
    if not export_file.is_file():
        raise SystemExit(
            "[realistic_corruption] falta export.json; ejecuta --phase export"
        )
    export = json.loads(export_file.read_text(encoding="utf-8"))
    if not export.get("prompt_invariant_pass"):
        raise SystemExit(
            "[realistic_corruption] export.json no supera la invariancia"
        )
    labels = clm.load_labels()
    selected_ids = select_primary_windows(labels)
    if export.get("selected_windows") != list(selected_ids):
        raise SystemExit(
            "[realistic_corruption] las ventanas de export.json no coinciden "
            "con las 424 primarias"
        )
    subjects = _selected_subjects(selected_ids)
    new_values = {
        condition: load_condition_values_map(
            root, condition, selected_ids, subjects
        )
        for condition in NEW_CONDITIONS
    }
    reference_report, reference_predictions = _reference_report_for_e19(
        root,
        selected_ids=selected_ids,
        subjects=subjects,
        labels=labels,
        new_values=new_values,
    )

    published = fs5._load_published_records(
        model,
        "numeric",
        ("C0_clean", "C4_total_eda", "C5_total_both"),
        labels,
    )
    pub_map = {
        (str(row.get("condition_id")), str(row.get("window_id"))): row
        for row in published
    }
    base_rows: dict[str, dict[str, Any]] = {}
    baseline_missing = 0
    for window_id in selected_ids:
        subject = _subject_from_window(window_id)
        record = pub_map.get(("C0_clean", window_id))
        if record is None:
            baseline_missing += 1
            record = {"status": "missing", "decision": None, "claims": []}
            prompt = ""
        else:
            prompt = str(record.get("prompt") or "")
        base_rows[window_id] = fs5._make_h5_row(
            record,
            prompt,
            labels.get(window_id),
            subject,
            "C0_clean",
            window_id,
        )
    baseline_rows = [base_rows[wid] for wid in selected_ids]
    baseline_decision = fs5._decision_summary(
        baseline_rows, "side", "status"
    )
    baseline_h5 = fs5._h5_summary(baseline_rows)
    baseline_h5["coherence_bootstrap"] = bootstrap_rows(
        baseline_rows, lambda rows: fs5._h5_rate_from_rows(rows)
    )

    model_records = load_model_records(root, model)
    conditions_report: dict[str, Any] = {}
    missing_by_condition: dict[str, int] = {}
    for condition in NEW_CONDITIONS:
        paired: list[dict[str, Any]] = []
        no_record = 0
        status_counts: Counter[str] = Counter()
        for window_id in selected_ids:
            subject = _subject_from_window(window_id)
            record = model_records.get((condition, window_id))
            if record is None:
                no_record += 1
                status_counts["missing"] += 1
                record_for_row: Mapping[str, Any] = {
                    "status": "missing",
                    "decision": None,
                    "claims": [],
                    "error_message": "missing_response",
                }
                prompt = ""
            else:
                status_counts[str(record.get("status"))] += 1
                record_for_row = record
                prompt = str(record.get("prompt") or "")
            alt_row = fs5._make_h5_row(
                record_for_row,
                prompt,
                labels.get(window_id),
                subject,
                condition,
                window_id,
            )
            base_row = base_rows[window_id]
            paired.append(
                {
                    "subject": subject,
                    "window_id": window_id,
                    "condition_id": condition,
                    "truth_side": base_row.get("truth_side"),
                    "base_row": base_row,
                    "alt_row": alt_row,
                    "base_side": base_row.get("side"),
                    "alt_side": alt_row.get("side"),
                    "base_status": base_row.get("status"),
                    "alt_status": alt_row.get("status"),
                    "ref_base_side": reference_predictions["C0_clean"].get(
                        window_id
                    ),
                    "ref_alt_side": reference_predictions[condition].get(
                        window_id
                    ),
                }
            )
        missing_by_condition[condition] = no_record
        block = condition_block_e19(paired)
        block["n_response_records"] = len(selected_ids) - no_record
        block["n_missing_responses"] = no_record
        block["response_status_counts"] = dict(status_counts)
        base_bal = _finite_or_none(
            block["base"]["decision"].get("balanced")
        )
        alt_bal = _finite_or_none(block["alt"]["decision"].get("balanced"))
        ref_base_bal = _finite_or_none(
            reference_report["C0_clean"].get("balanced")
        )
        ref_alt_bal = _finite_or_none(
            reference_report[condition].get("balanced")
        )
        llm_loss = _safe_diff(base_bal, alt_bal)
        ref_loss = _safe_diff(ref_base_bal, ref_alt_bal)
        excess = _safe_diff(llm_loss, ref_loss)
        block["reference"] = {
            "base_balanced": ref_base_bal,
            "condition_balanced": ref_alt_bal,
            "loss": ref_loss,
        }
        block["h1"] = {
            "llm_loss": llm_loss,
            "reference_loss": ref_loss,
            "excess": excess,
            "llm_loss_bootstrap": bootstrap_rows(paired, _llm_loss_stat),
            "reference_loss_bootstrap": bootstrap_rows(
                paired, _reference_loss_stat
            ),
            "excess_bootstrap": bootstrap_rows(paired, _excess_stat),
        }
        conditions_report[condition] = block

    h1_excess = {
        condition: conditions_report[condition]["h1"]
        for condition in NEW_CONDITIONS
    }
    excess_values = {
        condition: conditions_report[condition]["h1"]["excess"]
        for condition in NEW_CONDITIONS
    }
    published_context: dict[str, Any] = {}
    for condition in ("C4_total_eda", "C5_total_both"):
        rows = []
        for window_id in selected_ids:
            record = pub_map.get((condition, window_id))
            if record is None:
                continue
            rows.append(
                fs5._make_h5_row(
                    record,
                    str(record.get("prompt") or ""),
                    labels.get(window_id),
                    _subject_from_window(window_id),
                    condition,
                    window_id,
                )
            )
        published_context[condition] = {
            "n_windows": len(rows),
            "decision": fs5._decision_summary(rows, "side", "status"),
            "h5": fs5._h5_summary(rows),
        }
    total_missing = sum(missing_by_condition.values()) + baseline_missing
    report = {
        "experiment": "realistic_corruption",
        "phase": "evaluate",
        "generated_at": utc_now(),
        "model": model,
        "model_slug": model_slug(model),
        "bootstrap": {
            "unit": "subject",
            "draws": BOOTSTRAP_DRAWS,
            "seed": BOOTSTRAP_SEED,
        },
        "design_manifest_sha256": export.get("design_manifest_sha256"),
        "n_windows": len(selected_ids),
        "selected_subjects": subjects,
        "conditions": list(EVALUATION_CONDITIONS),
        "reference": {
            "method": "logistic_loso_19_features_no_temperature_schmidt",
            "conditions": reference_report,
        },
        "baseline": {
            "condition_id": "C0_clean",
            "source": "published",
            "n_missing_responses": baseline_missing,
            "decision": baseline_decision,
            "h5": baseline_h5,
        },
        "conditions_report": conditions_report,
        "h1_excess": h1_excess,
        "h1_reading": classify_h1_reading(excess_values),
        "published_context": published_context,
        "completeness": {
            "n_missing_responses": total_missing,
            "missing_by_condition": missing_by_condition,
            "baseline_missing": baseline_missing,
            "complete": total_missing == 0,
        },
    }
    _write_json(model_dir(root, model) / "report.json", report)
    return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _llm_config_from_args(args: argparse.Namespace) -> Any:
    return build_experiment_config(
        model=args.model,
        temperature=args.llm_temperature,
        seed=args.llm_seed,
        max_retries=3,
        think=True if args.think else None,
        cascade_enabled=False,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--phase",
        required=True,
        choices=("calibrate", "export", "generate", "evaluate"),
    )
    parser.add_argument("--model", default=E19_MODELS[0])
    parser.add_argument(
        "--representation", choices=("numeric",), default="numeric"
    )
    parser.add_argument("--output-dir", default=None)
    parser.add_argument(
        "--max-windows",
        type=int,
        default=None,
        help="Compatibilidad con el despacho común; E19 usa siempre 424 ventanas.",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--llm-seed", type=int, default=LLM_SEED)
    parser.add_argument(
        "--llm-temperature", type=float, default=LLM_TEMPERATURE
    )
    parser.add_argument("--think", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.phase == "calibrate":
        report = calibrate_phase(
            output_dir=args.output_dir,
            seed=args.seed,
            force=args.force,
        )
        print(
            json.dumps(
                {
                    "phase": "calibrate",
                    "stopped": report.get("stopped"),
                    "selected": report.get("selected"),
                    "n_condition_matrices_evaluated": report.get(
                        "n_condition_matrices_evaluated"
                    ),
                    "design_manifest_sha256": report.get(
                        "design_manifest_sha256"
                    ),
                },
                ensure_ascii=False,
            )
        )
        return 0
    if args.phase == "export":
        export = export_phase(
            output_dir=args.output_dir,
            config=_llm_config_from_args(args),
            force=args.force,
        )
        print(
            json.dumps(
                {
                    "phase": "export",
                    "n_prompts": export.get("n_prompts"),
                    "prompt_invariant_pass": export.get(
                        "prompt_invariant_pass"
                    ),
                    "c0_checks": export.get("c0_checks"),
                },
                ensure_ascii=False,
            )
        )
        return 0
    if args.phase == "generate":
        config = _llm_config_from_args(args)
        client = create_ollama_chat_client(config)
        summary = generate_phase(
            args.model,
            config,
            client=client,
            seed=args.seed,
            llm_seed=args.llm_seed,
            output_dir=args.output_dir,
        )
        print(
            json.dumps(
                {
                    "phase": "generate",
                    "model": summary.get("model"),
                    "n_calls": summary.get("n_calls"),
                    "n_cached": summary.get("n_cached"),
                    "n_errors": summary.get("n_errors"),
                    "n_responses_total": summary.get("n_responses_total"),
                },
                ensure_ascii=False,
            )
        )
        return 0
    report = evaluate_phase(args.model, output_dir=args.output_dir)
    print(
        json.dumps(
            {
                "phase": "evaluate",
                "model": report.get("model"),
                "h1_excess": {
                    cond: report["h1_excess"][cond].get("excess")
                    for cond in NEW_CONDITIONS
                },
                "h1_reading": report.get("h1_reading"),
                "complete": report.get("completeness", {}).get("complete"),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
