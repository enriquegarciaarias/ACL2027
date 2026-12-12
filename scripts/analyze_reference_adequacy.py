#!/usr/bin/env python
"""Auditoría del cribado de referencia y de la paridad LLM-referencia.

Motivación: el cribado de un segundo corpus no debería depender de un umbral
absoluto sobre la *balanced accuracy* de la referencia (por ejemplo, ≥ 0,85).
Lo que H1 necesita es que la referencia sea una magnitud **medible y estable**
y que el LLM esté **a la par** con ella en limpio; el exceso de pérdida se lee
después como diferencia de caídas respecto a C0.

El script no llama al LLM. Calcula, para WESAD y UBFC-Phys:

* **A1**: balanced LOSO de la referencia (media e IC *bootstrap* por sujeto).
* **A2**: distribución por sujeto (mediana, IQR, mínimo; IC *bootstrap*).
* **A3**: perfil de la referencia en cada condición de degradación.
* **B**: diferencia LLM-referencia en C0, emparejada por sujeto, IC y TOST.

La lectura correcta de B es la de una **salvaguarda de interpretabilidad y
potencia**, no una condición de identificabilidad de H1: el estimando de H1 es
la diferencia de caídas y la brecha en limpio se cancela algebraicamente.

Uso:
    .venv/bin/python scripts/analyze_reference_adequacy.py --dataset wesad
    .venv/bin/python scripts/analyze_reference_adequacy.py --dataset ubfc
    .venv/bin/python scripts/analyze_reference_adequacy.py --dataset both
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PHASE2 = ROOT / "results" / "output" / "WESAD" / "PHASE2"
BINARY_DIR = PHASE2 / "degradation_binary_schmidt_notemp"
TEXT_DIR = PHASE2 / "degradation_text_binary_schmidt_notemp"
WESAD_CONDITIONS = (
    "C0_clean",
    "C1_partial_resp",
    "C2_partial_eda",
    "C4_total_eda",
    "C5_total_both",
)
UBFC_OUT = ROOT / "results" / "output" / "UBFC" / "PHASE2" / "phase0"
UBFC_CONDITIONS = (
    "C0_clean",
    "C1_absent_eda",
    "C2_degenerate_eda",
    "C4_absent_core",
)
WESAD_ARMS: tuple[tuple[str, Path], ...] = (
    ("7b-num", BINARY_DIR / "qwen2_5_7b"),
    ("14b-num", BINARY_DIR / "qwen3_14b"),
    ("7b-text", TEXT_DIR / "qwen2_5_7b"),
    ("14b-text", TEXT_DIR / "qwen3_14b"),
)
STRESS = "stress"
NON_STRESS = "non-stress"
DECIDED = {STRESS, NON_STRESS}


def _finite(values: Sequence[float]) -> np.ndarray:
    """Vector de floats finitos; descarta NaN e infinitos."""
    array = np.asarray([float(value) for value in values], dtype=float)
    return array[np.isfinite(array)]


def bootstrap_ci(
    values: Sequence[float],
    statistic: Callable[[np.ndarray], float] = np.mean,
    *,
    n_boot: int = 5000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, float | int]:
    """IC *bootstrap* percentil de una estadística sobre sujetos.

    El remuestreo es sobre sujetos (clústeres), no sobre ventanas: con menos de
    dos sujetos el intervalo no es estimable.
    """
    array = _finite(values)
    if array.size < 2 or n_boot <= 0:
        return {"lo": float("nan"), "hi": float("nan"), "n": int(array.size)}
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot, dtype=float)
    for index in range(n_boot):
        sample = array[rng.integers(0, array.size, array.size)]
        draws[index] = float(statistic(sample))
    lo, hi = np.percentile(draws, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"lo": float(lo), "hi": float(hi), "n": int(array.size)}


def per_subject_balanced(
    per_subject_binary: Mapping[str, Mapping[str, Any]],
) -> dict[str, float]:
    """Balanced accuracy por sujeto a partir de los dos *recalls* binarios.

    ``reference_by_condition`` guarda, por sujeto, ``recall_stress`` y
    ``recall_nonstress``. Su media es la balanced accuracy de ese pliegue (el
    sujeto retenido), que es la unidad del *bootstrap* agrupado.
    """
    balanced: dict[str, float] = {}
    for subject, row in per_subject_binary.items():
        recall_stress = row.get("recall_stress")
        recall_nonstress = row.get("recall_nonstress")
        if recall_stress is None or recall_nonstress is None:
            continue
        value = (float(recall_stress) + float(recall_nonstress)) / 2.0
        if math.isfinite(value):
            balanced[str(subject)] = value
    return balanced


def summarize_subjects(
    values: Sequence[float],
    *,
    n_boot: int = 5000,
    seed: int = 42,
) -> dict[str, Any]:
    """Resumen por sujeto con IC *bootstrap* de media, mediana e IQR."""
    array = _finite(values)
    if array.size == 0:
        return {"n_subjects": 0}
    iqr = lambda sample: float(  # noqa: E731 - función local corta
        np.percentile(sample, 75) - np.percentile(sample, 25)
    )
    loo = [
        float((array.sum() - value) / (array.size - 1))
        for value in array
        if array.size > 1
    ]
    return {
        "n_subjects": int(array.size),
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "iqr": iqr(array),
        "min": float(array.min()),
        "max": float(array.max()),
        "sd": float(array.std(ddof=1)) if array.size > 1 else float("nan"),
        "mean_ci95": bootstrap_ci(array, np.mean, n_boot=n_boot, seed=seed),
        "median_ci95": bootstrap_ci(array, np.median, n_boot=n_boot, seed=seed),
        "iqr_ci95": bootstrap_ci(array, iqr, n_boot=n_boot, seed=seed),
        "loo_mean_range": [min(loo), max(loo)] if loo else [],
    }


def _t_cdf(value: float, df: int) -> float:
    """CDF de Student; cae a la normal si ``scipy`` no está disponible."""
    try:
        from scipy.stats import t as student_t  # noqa: PLC0415 - opcional

        return float(student_t.cdf(value, df))
    except Exception:  # noqa: BLE001 - dependencia opcional
        return 0.5 * (1.0 + math.erf(value / math.sqrt(2.0)))


def paired_equivalence(
    llm: Mapping[str, float],
    reference: Mapping[str, float],
    *,
    margin: float = 0.05,
    n_boot: int = 5000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Diferencia LLM-referencia emparejada por sujeto y TOST.

    La hipótesis de equivalencia es ``|media(dif)| < margin``. Se reportan el
    IC *bootstrap* al 90 % (el que exige TOST a ``alpha=0,05``) y al 95 %, y el
    p-valor TOST (máximo de las dos pruebas unilaterales). ``equivalent`` es
    ``True`` solo si el TOST rechaza ambas hipótesis nulas.
    """
    subjects = sorted(set(llm) & set(reference))
    diffs = np.asarray(
        [float(llm[subject]) - float(reference[subject]) for subject in subjects],
        dtype=float,
    )
    diffs = diffs[np.isfinite(diffs)]
    if diffs.size < 2:
        return {"n_subjects": int(diffs.size), "equivalent": False}
    mean = float(diffs.mean())
    sd = float(diffs.std(ddof=1))
    se = sd / math.sqrt(diffs.size)
    df = diffs.size - 1
    if se == 0.0:
        p_low = 0.0 if mean + margin > 0 else 1.0
        p_high = 0.0 if mean - margin < 0 else 1.0
    else:
        p_low = 1.0 - _t_cdf((mean + margin) / se, df)
        p_high = _t_cdf((mean - margin) / se, df)
    p_tost = max(p_low, p_high)
    return {
        "n_subjects": int(diffs.size),
        "mean_diff": mean,
        "sd_diff": sd,
        "se_diff": se,
        "ci90": bootstrap_ci(diffs, np.mean, n_boot=n_boot, seed=seed, alpha=0.10),
        "ci95": bootstrap_ci(diffs, np.mean, n_boot=n_boot, seed=seed, alpha=0.05),
        "p_tost": float(p_tost),
        "margin": float(margin),
        "equivalent": bool(p_tost < alpha),
    }


def _balanced_star_by_subject(
    records: Sequence[Mapping[str, Any]],
    labels: Mapping[str, str],
) -> dict[str, dict[str, float]]:
    """``bal*`` por sujeto (abstención como error) y cobertura."""
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for record in records:
        grouped.setdefault(str(record.get("subject")), []).append(record)
    out: dict[str, dict[str, float]] = {}
    for subject, rows in grouped.items():
        truth = np.asarray(
            [1 if labels.get(str(row.get("window_id"))) == STRESS else 0 for row in rows],
            dtype=int,
        )
        decisions = np.asarray(
            [
                1
                if row.get("decision") == STRESS
                else 0
                if row.get("decision") == NON_STRESS
                else -1
                for row in rows
            ],
            dtype=int,
        )
        tp = int(((truth == 1) & (decisions == 1)).sum())
        fn = int(((truth == 1) & (decisions != 1)).sum())
        tn = int(((truth == 0) & (decisions == 0)).sum())
        fp = int(((truth == 0) & (decisions != 0)).sum())
        recall_stress = tp / (tp + fn) if (tp + fn) else float("nan")
        recall_nonstress = tn / (tn + fp) if (tn + fp) else float("nan")
        out[subject] = {
            "n": float(len(rows)),
            "balanced_star": (recall_stress + recall_nonstress) / 2.0,
            "coverage": float((decisions != -1).mean()),
            "recall_stress_star": recall_stress,
            "recall_nonstress_star": recall_nonstress,
        }
    return out


def wesad_block(
    *,
    variant: str = "schmidt",
    n_boot: int = 5000,
    margin: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]:
    """A1–A3 y B para el diseño primario de WESAD."""
    from scripts.analyze_degradation import (  # noqa: PLC0415 - import pesado
        filter_primary_variant,
        load_labels,
        load_records,
        reference_by_condition,
    )

    labels = load_labels()
    report_path = PHASE2 / "degradation_report_schmidt_qwen2_5_7b.json"
    subjects = json.loads(report_path.read_text(encoding="utf-8"))["subjects"]
    reference = reference_by_condition(
        list(WESAD_CONDITIONS),
        subjects,
        labels,
        include_temperature=False,
        variant=variant,
    )

    conditions: dict[str, Any] = {}
    for condition, block in reference.items():
        balanced = per_subject_balanced(block.get("per_subject_binary", {}))
        conditions[condition] = {
            "n_windows": block.get("n"),
            "balanced_accuracy": block.get("balanced_accuracy_binary"),
            "subjects": summarize_subjects(
                list(balanced.values()), n_boot=n_boot, seed=seed
            ),
        }

    arms: dict[str, Any] = {}
    for arm, directory in WESAD_ARMS:
        records = load_records(Path(directory), {"C0_clean"}, "evaluation")
        records = filter_primary_variant(records, labels, variant)
        per_subject = _balanced_star_by_subject(records, labels)
        llm = {
            subject: row["balanced_star"]
            for subject, row in per_subject.items()
            if math.isfinite(row["balanced_star"])
        }
        arms[arm] = {
            "n_records": len(records),
            "balanced_star": summarize_subjects(
                list(llm.values()), n_boot=n_boot, seed=seed
            ),
            "coverage_min": min(
                (row["coverage"] for row in per_subject.values()), default=float("nan")
            ),
            "parity_vs_reference": paired_equivalence(
                llm,
                per_subject_balanced(reference["C0_clean"]["per_subject_binary"]),
                margin=margin,
                n_boot=n_boot,
                seed=seed,
            ),
        }

    return {
        "dataset": "WESAD",
        "variant": variant,
        "subjects": subjects,
        "conditions": conditions,
        "arms": arms,
    }


def ubfc_block(
    *,
    view: str = "primary",
    n_boot: int = 5000,
    seed: int = 42,
) -> dict[str, Any]:
    """A1–A3 para la referencia de UBFC-Phys (sin B: no hay LLM por sujeto)."""
    from scripts.run_p4_ubfc import (  # noqa: PLC0415 - import pesado
        _reference_transfer,
        load_condition_rows,
    )

    report = json.loads((UBFC_OUT / "phase0_report.json").read_text(encoding="utf-8"))
    subjects = report["cohort"]["subjects"]
    rows = load_condition_rows(UBFC_OUT, subjects)
    conditions: dict[str, Any] = {}
    for condition in UBFC_CONDITIONS:
        result = _reference_transfer(rows, view, eval_condition=condition)
        if not result.get("available"):
            conditions[condition] = {
                "available": False,
                "reason": result.get("reason"),
            }
            continue
        folds = [float(fold["balanced_accuracy"]) for fold in result.get("folds", [])]
        conditions[condition] = {
            "available": True,
            "n_windows": result.get("n_windows"),
            "balanced_accuracy": result.get("balanced_accuracy"),
            "subjects": summarize_subjects(folds, n_boot=n_boot, seed=seed),
        }
    return {
        "dataset": "UBFC-Phys",
        "view": view,
        "subjects": subjects,
        "conditions": conditions,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        choices=["wesad", "ubfc", "both"],
        default="both",
        help="Corpus a auditar.",
    )
    parser.add_argument(
        "--view",
        default="primary",
        choices=["primary", "sensitivity"],
        help="Vista de UBFC-Phys (la primaria es EDA-only).",
    )
    parser.add_argument(
        "--n-boot",
        type=int,
        default=5000,
        help="Remuestreos bootstrap por sujeto.",
    )
    parser.add_argument(
        "--margin",
        type=float,
        default=0.05,
        help="Margen de equivalencia de B (diferencia de balanced en C0).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Semilla del bootstrap.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Ruta del JSON de salida (por defecto, junto a los resultados).",
    )
    args = parser.parse_args(argv)

    output: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "margin": args.margin,
        "n_boot": args.n_boot,
        "seed": args.seed,
    }
    if args.dataset in ("wesad", "both"):
        output["wesad"] = wesad_block(
            n_boot=args.n_boot, margin=args.margin, seed=args.seed
        )
    if args.dataset in ("ubfc", "both"):
        output["ubfc"] = ubfc_block(
            view=args.view, n_boot=args.n_boot, seed=args.seed
        )

    if args.json_out is not None:
        json_out = args.json_out
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(
            json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"\nJSON: {json_out}")
    else:
        written: list[Path] = []
        header = {
            key: output[key]
            for key in ("generated_at", "margin", "n_boot", "seed")
        }
        if "wesad" in output:
            path = PHASE2 / "reference_adequacy.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                json.dumps({**header, "wesad": output["wesad"]}, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            written.append(path)
        if "ubfc" in output:
            path = UBFC_OUT / "reference_adequacy.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                json.dumps({**header, "ubfc": output["ubfc"]}, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            written.append(path)
        for path in written:
            print(f"\nJSON: {path}")
    print(f"\nBloques: {', '.join(key for key in ('wesad', 'ubfc') if key in output)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
