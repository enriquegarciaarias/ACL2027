#!/usr/bin/env python3
"""Nulo de composición para la sensibilidad de la firma de H5.

La tasa de coherencia del conjunto primario pondera cada claim: la EDA aporta
8 de las 12 firmas. Los conjuntos ``no_eda`` (4) y ``ecg_only`` (3) cambian a la
vez el número y la composición, así que su trayectoria no se puede comparar
directamente con el primario. Este script enumera **todos** los subconjuntos del
primario del mismo tamaño que cada conjunto observado y sitúa la trayectoria
observada en esa distribución. Es un diagnóstico post hoc, no un contraste
confirmatorio, y no vuelve a llamar al modelo.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.analyze_degradation import (  # noqa: E402
    DEFAULT_CONDITIONS,
    DEGRADATION_DIR,
    _claims_and_certainty,
    apply_recovery,
    filter_primary_variant,
    infer_include_temperature,
    infer_variant,
    load_labels,
    load_records,
    provenance,
)
from sources.phase2.response_schema import (  # noqa: E402
    DECISION_MODE_AFFECTIVE,
    DECISION_MODE_STRESS_BINARY,
)
from sources.phase3.degradation import resolve_degradation_dir  # noqa: E402
from sources.phase3.signatures import FEATURE_SETS, PRIMARY_FEATURES, feature_set  # noqa: E402

DEFAULT_SETS = ("compact", "no_eda", "ecg_only", "no_resp")


def _coherence_rate(counts: Mapping[str, Mapping[str, int]], features: Iterable[str]) -> float:
    coherent = sum(int(counts.get(metric, {}).get("coherent", 0)) for metric in features)
    contrary = sum(int(counts.get(metric, {}).get("contrary", 0)) for metric in features)
    decided = coherent + contrary
    return coherent / decided if decided else float("nan")


def metric_counts_from_pairs(
    pairs_by_condition: Mapping[str, Iterable[Mapping[str, Any]]],
) -> dict[str, dict[str, dict[str, int]]]:
    """Conteos ``coherent``/``contrary`` por condición y métrica."""
    counts: dict[str, dict[str, dict[str, int]]] = {}
    for condition, pairs in pairs_by_condition.items():
        condition_counts: dict[str, dict[str, int]] = {}
        for pair in pairs:
            metric = str(pair.get("metric") or "")
            category = pair.get("coherence")
            if not metric or category not in {"coherent", "contrary"}:
                continue
            bucket = condition_counts.setdefault(metric, {"coherent": 0, "contrary": 0})
            bucket[category] += 1
        counts[condition] = condition_counts
    return counts


def trajectory(
    metric_counts: Mapping[str, Mapping[str, Mapping[str, int]]],
    features: Iterable[str],
    *,
    base: str = "C0_clean",
    degraded: str = "C5_total_both",
) -> dict[str, Any]:
    """Tasa por condición y diferencias respecto de ``base``."""
    rates = {
        condition: _coherence_rate(counts, features)
        for condition, counts in metric_counts.items()
    }
    base_rate = rates.get(base, float("nan"))
    degraded_rate = rates.get(degraded, float("nan"))
    return {
        "rates": rates,
        "delta": (
            degraded_rate - base_rate
            if not np.isnan(base_rate) and not np.isnan(degraded_rate)
            else float("nan")
        ),
    }


def _distribution(values: list[float], observed: float) -> dict[str, Any]:
    clean = [value for value in values if not np.isnan(value)]
    if not clean:
        return {"n": 0}
    array = np.asarray(clean, dtype=float)
    rank = float(np.mean(array <= observed)) if not np.isnan(observed) else float("nan")
    return {
        "n": int(array.size),
        "mean": float(np.mean(array)),
        "p2_5": float(np.percentile(array, 2.5)),
        "p50": float(np.percentile(array, 50)),
        "p97_5": float(np.percentile(array, 97.5)),
        "min": float(np.min(array)),
        "max": float(np.max(array)),
        "percentile": rank * 100.0 if not np.isnan(rank) else float("nan"),
        "two_sided_p": 2 * min(rank, 1 - rank) if not np.isnan(rank) else float("nan"),
    }


def composition_null(
    metric_counts: Mapping[str, Mapping[str, Mapping[str, int]]],
    observed_sets: Mapping[str, Iterable[str]],
    *,
    base: str = "C0_clean",
    degraded: str = "C5_total_both",
) -> dict[str, Any]:
    """Compara cada conjunto observado con todos los subconjuntos del mismo tamaño."""
    by_size: dict[int, list[tuple[str, ...]]] = defaultdict(list)
    observed_features = {name: tuple(sorted(features)) for name, features in observed_sets.items()}
    for features in observed_features.values():
        by_size[len(features)].append(features)

    distributions: dict[int, dict[str, Any]] = {}
    for size in sorted(by_size):
        values = []
        for features in itertools.combinations(sorted(PRIMARY_FEATURES), size):
            values.append(trajectory(metric_counts, features, base=base, degraded=degraded)["delta"])
        distributions[size] = {"delta": values}

    result: dict[str, Any] = {}
    for name, features in observed_features.items():
        size = len(features)
        observed = trajectory(metric_counts, features, base=base, degraded=degraded)
        result[name] = {
            "size": size,
            "features": list(features),
            "observed": observed,
            "null": _distribution(distributions[size]["delta"], observed["delta"]),
        }
    return result


def _load_records(
    *,
    model: str,
    representation: str,
    degradation_dir: str,
    conditions: list[str],
    split: str,
    nonstress_variant: str,
    temperature: str,
    no_recovery: bool,
) -> tuple[list[dict[str, Any]], dict[str, str], dict[str, Any]]:
    labels = load_labels()
    if degradation_dir:
        directory = Path(degradation_dir)
    else:
        directory = resolve_degradation_dir(
            DEGRADATION_DIR.parent,
            model=model,
            representation=representation,
            decision_mode="binary" if nonstress_variant else None,
            nonstress_variant=nonstress_variant or None,
            temperature_mode=temperature or None,
        )
    if not directory.is_dir():
        raise SystemExit(f"No existe el directorio de respuestas: {directory}")
    records = load_records(directory, set(conditions), split)
    if not records:
        raise SystemExit(f"Sin respuestas en {directory} para esas condiciones.")
    binary = provenance(records).get("decision_mode") == DECISION_MODE_STRESS_BINARY
    if not no_recovery:
        records, _ = apply_recovery(
            records,
            decision_mode=DECISION_MODE_STRESS_BINARY if binary else DECISION_MODE_AFFECTIVE,
        )
    variant = None
    include_temperature = True
    if binary:
        variant = nonstress_variant or infer_variant(records)
        include_temperature = (
            temperature == "include" if temperature else infer_include_temperature(records)
        )
        records = filter_primary_variant(records, labels, variant)
    return records, labels, {
        "degradation_dir": str(directory),
        "decision_mode": "binary" if binary else "affective",
        "nonstress_variant": variant,
        "include_temperature": include_temperature,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="", help="Modelo del corpus.")
    parser.add_argument("--representation", default="numeric", choices=["numeric", "text"])
    parser.add_argument("--degradation-dir", default="")
    parser.add_argument("--conditions", default=",".join(DEFAULT_CONDITIONS))
    parser.add_argument("--split", default="evaluation", choices=["evaluation", "development", "all"])
    parser.add_argument("--nonstress-variant", default="")
    parser.add_argument("--temperature", default="", choices=["", "include", "exclude"])
    parser.add_argument("--sets", default=",".join(DEFAULT_SETS))
    parser.add_argument("--output", default="")
    parser.add_argument("--no-recovery", action="store_true")
    args = parser.parse_args(argv)

    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
    observed_names = [s.strip() for s in args.sets.split(",") if s.strip()]
    for name in observed_names:
        if name not in FEATURE_SETS:
            raise SystemExit(f"Conjunto desconocido: {name}. Válidos: {sorted(FEATURE_SETS)}")
    if "C0_clean" not in conditions or "C5_total_both" not in conditions:
        raise SystemExit("Se necesitan C0_clean y C5_total_both para la trayectoria.")

    records, labels, meta = _load_records(
        model=args.model,
        representation=args.representation,
        degradation_dir=args.degradation_dir,
        conditions=conditions,
        split=args.split,
        nonstress_variant=args.nonstress_variant,
        temperature=args.temperature,
        no_recovery=args.no_recovery,
    )
    binary = meta["decision_mode"] == "binary"
    by_condition: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_condition[record["condition_id"]].append(record)

    pairs_by_condition: dict[str, list[dict[str, Any]]] = {}
    for condition in conditions:
        _claims, _certainty, coherence = _claims_and_certainty(
            by_condition.get(condition, []),
            "primary",
            labels,
            binary=binary,
            include_pairs=True,
        )
        pairs_by_condition[condition] = coherence.get("pairs", [])
    counts = metric_counts_from_pairs(pairs_by_condition)
    observed = {name: feature_set(name) for name in observed_names}
    null = composition_null(counts, observed)

    report = {
        "kind": "composition_null/1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": args.model or provenance(records).get("model"),
        "representation": args.representation,
        **meta,
        "split": args.split,
        "n_responses": len(records),
        "conditions": conditions,
        "primary_features": sorted(PRIMARY_FEATURES),
        "sets": null,
    }
    output = Path(args.output or ROOT / "results" / "output" / "WESAD" / "PHASE2" / "composition_null.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        f"{'conjunto':10s} {'n':>3s} {'Δobs':>7s} {'p2.5':>7s} {'p50':>7s} {'p97.5':>7s} {'pct':>6s}"
    )
    for name, block in null.items():
        observed_delta = block["observed"]["delta"]
        null_block = block["null"]
        print(
            f"{name:10s} {block['size']:3d} {observed_delta:7.3f} "
            f"{null_block.get('p2_5', float('nan')):7.3f} "
            f"{null_block.get('p50', float('nan')):7.3f} "
            f"{null_block.get('p97_5', float('nan')):7.3f} "
            f"{null_block.get('percentile', float('nan')):6.1f}"
        )
    print(f"Informe: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
