#!/usr/bin/env python
"""Inferencia confirmatoria de H1: LOSO, permutación, Holm y MDE.

Lee los informes de ``analyze_degradation.py`` que ya incluyen el bloque
``class_excess.conditions[cond].per_subject`` y calcula, para cada modelo y
condición, el exceso de ``balanced accuracy`` por sujeto:

- media, desviación típica e IC percentil por bootstrap de sujetos;
- rango *leave-one-subject-out* (LOSO) y cambio máximo al retirar un sujeto;
- p-valor de permutación de signos pareada (exacta con n <= 16; Monte Carlo
  con semilla fija en otro caso), Wilcoxon y t pareada;
- mínimo efecto detectable (MDE) a la potencia indicada;
- ajuste de Holm sobre la familia de contrastes.

La familia por defecto son los cuatro excesos primarios de H1: los dos
modelos (7b y 14b) en ``C4_total_eda`` y ``C5_total_both``. F1, los recalls
por clase, el control de familia y los corpus externos no entran en esta
familia: son robustez, descomposición o validación, no pruebas confirmatorias
independientes.

Uso:
    python scripts/analyze_h1_inference.py \\
        --report 7b=results/output/WESAD/PHASE2/degradation_report_schmidt_qwen2_5_7b.json \\
        --report 14b=results/output/WESAD/PHASE2/degradation_report_schmidt_qwen3_14b.json \\
        --output results/output/WESAD/PHASE2/h1_inference.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from scipy import stats

DEFAULT_CONDITIONS = ("C4_total_eda", "C5_total_both")
DEFAULT_METRIC = "balanced"


def _as_float(value: Any) -> float:
    """Convierte a ``float`` y rechaza valores no finitos."""
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"valor no finito: {value!r}")
    return number


def exact_sign_flip_p(values: Iterable[float]) -> float:
    """p-valor bilateral de permutación de signos.

    Con ``n <= 16`` enumera las ``2**n`` combinaciones; con más sujetos usa
    Monte Carlo (20.000 remuestreos, semilla 42). El estadístico es la media.
    """
    array = np.asarray([_as_float(value) for value in values], dtype=float)
    n = int(array.size)
    if n == 0:
        return float("nan")
    observed = abs(float(array.mean()))
    if n <= 16:
        hits = 0
        total = 0
        for signs in itertools.product((-1.0, 1.0), repeat=n):
            total += 1
            if abs(float(np.mean(array * np.asarray(signs)))) >= observed - 1e-15:
                hits += 1
        return hits / total
    rng = np.random.default_rng(42)
    hits = 0
    draws = 20_000
    for _ in range(draws):
        signs = rng.choice((-1.0, 1.0), size=n)
        if abs(float(np.mean(array * signs))) >= observed - 1e-15:
            hits += 1
    return (hits + 1) / (draws + 1)


def loso_summary(values: Iterable[float]) -> dict[str, Any]:
    """Rango LOSO y cambio máximo de la media al retirar cada sujeto."""
    array = np.asarray([_as_float(value) for value in values], dtype=float)
    n = int(array.size)
    if n < 2:
        return {
            "min": float("nan"),
            "max": float("nan"),
            "max_abs_change": float("nan"),
            "all_positive": False,
            "n": n,
        }
    means = np.asarray(
        [float(np.delete(array, index).mean()) for index in range(n)], dtype=float
    )
    full = float(array.mean())
    return {
        "min": float(means.min()),
        "max": float(means.max()),
        "max_abs_change": float(np.max(np.abs(means - full))),
        "all_positive": bool(np.all(means > 0)),
        "n": n,
    }


def minimum_detectable_effect(
    values: Iterable[float], *, alpha: float = 0.05, power: float = 0.8
) -> float:
    """MDE de un t-test pareado bilateral con la SD observada.

    ``MDE = (t_{1-alpha/2, n-1} + t_{power, n-1}) * sd / sqrt(n)``. Es una
    aproximación normal; se reporta como referencia de potencia, no como
    sustitución del contraste de permutación.
    """
    array = np.asarray([_as_float(value) for value in values], dtype=float)
    n = int(array.size)
    if n < 2:
        return float("nan")
    sd = float(array.std(ddof=1))
    df = n - 1
    t_alpha = float(stats.t.ppf(1.0 - alpha / 2.0, df))
    t_power = float(stats.t.ppf(power, df))
    return (t_alpha + t_power) * sd / math.sqrt(n)


def holm_adjust(pvalues: Iterable[float]) -> list[float]:
    """Ajuste de Holm sobre una familia de p-valores."""
    values = [_as_float(pvalue) for pvalue in pvalues]
    m = len(values)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda index: values[index])
    adjusted = [1.0] * m
    running = 0.0
    for rank, index in enumerate(order):
        candidate = (m - rank) * values[index]
        running = max(running, candidate)
        adjusted[index] = min(1.0, running)
    return adjusted


def bootstrap_ci(
    values: Iterable[float], *, n_boot: int = 2000, seed: int = 42
) -> tuple[float, float]:
    """IC percentil 95 % de la media por bootstrap de sujetos."""
    array = np.asarray([_as_float(value) for value in values], dtype=float)
    if array.size < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, dtype=float)
    for index in range(n_boot):
        sample = array[rng.integers(0, array.size, array.size)]
        means[index] = float(sample.mean())
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _load_report(path: Path, conditions: tuple[str, ...], metric: str) -> list[dict[str, Any]]:
    document = json.loads(path.read_text(encoding="utf-8"))
    model = str(document.get("model") or path.stem)
    class_excess = (document.get("class_excess") or {}).get("conditions") or {}
    rows: list[dict[str, Any]] = []
    for condition in conditions:
        block = class_excess.get(condition) or {}
        per_subject = block.get("per_subject") or {}
        if not per_subject:
            raise ValueError(
                f"{path} no tiene per_subject para {condition}; regenera el "
                "informe con analyze_degradation.py después del cambio de "
                "2026-12-12."
            )
        values = {
            str(subject): _as_float(payload[metric])
            for subject, payload in sorted(per_subject.items())
        }
        rows.append(
            {
                "model": model,
                "condition": condition,
                "metric": metric,
                "values": values,
            }
        )
    return rows


def analyze(
    reports: dict[str, Path],
    *,
    conditions: tuple[str, ...] = DEFAULT_CONDITIONS,
    metric: str = DEFAULT_METRIC,
    alpha: float = 0.05,
    power: float = 0.8,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Calcula la inferencia de H1 y el ajuste de Holm de la familia."""
    rows: list[dict[str, Any]] = []
    for name, path in reports.items():
        for row in _load_report(path, conditions, metric):
            row["name"] = name
            values = np.asarray(list(row["values"].values()), dtype=float)
            row["n"] = int(values.size)
            row["mean"] = float(values.mean())
            row["sd"] = float(values.std(ddof=1)) if values.size > 1 else float("nan")
            row["ci"] = list(bootstrap_ci(values, n_boot=n_boot, seed=seed))
            row["loso"] = loso_summary(values)
            row["p_perm"] = exact_sign_flip_p(values)
            row["p_wilcoxon"] = (
                float(stats.wilcoxon(values, alternative="two-sided").pvalue)
                if values.size >= 2 and np.any(values != 0)
                else float("nan")
            )
            row["p_t"] = (
                float(stats.ttest_1samp(values, 0.0).pvalue)
                if values.size >= 2
                else float("nan")
            )
            row["mde"] = minimum_detectable_effect(values, alpha=alpha, power=power)
            rows.append(row)
    adjusted = holm_adjust([row["p_perm"] for row in rows])
    for row, pvalue in zip(rows, adjusted):
        row["p_holm"] = pvalue
    return {
        "family": (
            "H1 primaria: exceso de balanced accuracy en C4 y C5 para 7b y "
            "14b (4 contrastes); F1, recalls, llama y corpus externos quedan "
            "fuera"
        ),
        "metric": metric,
        "alpha": alpha,
        "power": power,
        "method": (
            "bootstrap de sujetos; permutación de signos pareada exacta "
            "(n<=16); Holm sobre la familia; MDE por t pareado"
        ),
        "rows": rows,
    }


def _print_table(document: dict[str, Any]) -> None:
    header = (
        f"{'modelo':6s} {'condición':16s} {'n':>3s} {'media':>7s} "
        f"{'LOSO':>15s} {'máx|Δ|':>7s} {'p_perm':>8s} {'p_Holm':>8s} "
        f"{'MDE':>6s}"
    )
    print(header)
    for row in document["rows"]:
        loso = row["loso"]
        print(
            f"{row['name']:6s} {row['condition']:16s} {row['n']:3d} "
            f"{row['mean']:7.3f} "
            f"[{loso['min']:.3f}; {loso['max']:.3f}] "
            f"{loso['max_abs_change']:7.3f} {row['p_perm']:8.5f} "
            f"{row['p_holm']:8.5f} {row['mde']:6.3f}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--report",
        action="append",
        required=True,
        metavar="NOMBRE=RUTA",
        help="Informe de analyze_degradation.py con per_subject (repetible).",
    )
    parser.add_argument(
        "--conditions",
        default=",".join(DEFAULT_CONDITIONS),
        help="Condiciones separadas por comas.",
    )
    parser.add_argument("--metric", default=DEFAULT_METRIC)
    parser.add_argument("--output", default="")
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--power", type=float, default=0.8)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    reports: dict[str, Path] = {}
    for item in args.report:
        if "=" not in item:
            raise SystemExit(f"--report espera NOMBRE=RUTA, recibido: {item!r}")
        name, raw_path = item.split("=", 1)
        reports[name] = Path(raw_path)
    conditions = tuple(part.strip() for part in args.conditions.split(",") if part.strip())
    document = analyze(
        reports,
        conditions=conditions,
        metric=args.metric,
        alpha=args.alpha,
        power=args.power,
        n_boot=args.n_boot,
        seed=args.seed,
    )
    _print_table(document)
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(document, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(f"\nInforme: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
