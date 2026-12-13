#!/usr/bin/env python3
"""P0 de la firma de H5 sobre desarrollo y evaluación, con LOSO.

Comprueba, sin llamar al modelo, si la mediana de ``z`` por clase real en
``C0`` sigue la tabla de firma. El cálculo es el mismo que
``scripts/analyze_degradation.py`` (``signature_check``), pero aquí:

- se ejecuta sobre **S2–S4** (desarrollo), que no estaban en el P0 publicado;
- se repite en **S5–S17** (evaluación) para comprobar que la lectura no cambia;
- se añade *leave-one-subject-out*: se retira cada sujeto de evaluación y se
  recuenta cuántas features conservan el signo esperado.

No modifica la firma, el preregistro ni ningún informe publicado. No usa LLM.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.analyze_degradation import INGEST_DIR, load_labels  # noqa: E402
from sources.phase2.development_split import DEV_SUBJECTS, TEST_SUBJECTS  # noqa: E402
from sources.phase3.degradation import load_features, subject_reference, z_scores  # noqa: E402
from sources.phase3.signatures import PRIMARY_FEATURES, STRESS_SIGNATURE, sign_of  # noqa: E402

DEFAULT_OUTPUT = (
    ROOT / "results" / "output" / "WESAD" / "PHASE2" / "signature_p0_report.json"
)
P0_CONDITION = "C0_clean"
P0_THRESHOLD = 10


def z_rows_for_subjects(
    subjects: Iterable[str],
    *,
    condition: str = P0_CONDITION,
    features: Iterable[str] = PRIMARY_FEATURES,
    include_temperature: bool = False,
) -> dict[str, dict[str, dict[str, float | None]]]:
    """``z`` intra-sujeto de ``C0`` para los sujetos indicados.

    La referencia es la mediana/IQR de las ventanas limpias del propio sujeto,
    igual que en la representación numérica. El clip es el de
    ``sources.phase3.degradation.z_scores``.
    """
    names = list(features)
    out: dict[str, dict[str, dict[str, float | None]]] = {}
    for subject in subjects:
        values = load_features(
            INGEST_DIR,
            condition,
            subject,
            include_temperature=include_temperature,
        )
        centers, scales = subject_reference(values, names)
        out[subject] = {
            window_id: z_scores(row, centers, scales)
            for window_id, row in values.items()
        }
    return out


def signature_check_values(
    rows_by_subject: Mapping[str, Mapping[str, Mapping[str, float | None]]],
    labels: Mapping[str, str],
    subjects: Iterable[str],
    *,
    features: Iterable[str] = PRIMARY_FEATURES,
    condition: str = P0_CONDITION,
    threshold: int | None = None,
) -> dict[str, Any]:
    """P0 a partir de filas ``z`` ya calculadas.

    ``matches`` compara la mediana de ``z`` en ``stress`` frente a
    ``non-stress`` con el signo esperado. No usa LLM ni etiquetas para fijar la
    tabla: solo para separar las ventanas.
    """
    names = sorted(features)
    expected_threshold = (
        P0_THRESHOLD if set(names) == set(PRIMARY_FEATURES) else None
    )
    if threshold is None:
        threshold = expected_threshold

    observed: dict[str, dict[str, list[float]]] = {
        metric: {"stress": [], "non-stress": []} for metric in names
    }
    for subject in subjects:
        for window_id, row in rows_by_subject.get(subject, {}).items():
            label = labels.get(window_id)
            if label not in {"stress", "baseline", "amusement", "meditation"}:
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
        if np.isnan(z_stress) or np.isnan(z_non) or z_stress == z_non:
            matches: bool | None = None
        else:
            matches = (z_stress - z_non) * expected > 0
        if matches:
            n_matching += 1
        signature = STRESS_SIGNATURE.get(metric)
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
        "condition": condition,
        "features": names,
        "n_features": len(names),
        "n_matching": n_matching,
        "threshold": threshold,
        "passes": (n_matching >= threshold) if threshold is not None else None,
        "feature_rows": rows,
    }


def loso_check(
    rows_by_subject: Mapping[str, Mapping[str, Mapping[str, float | None]]],
    labels: Mapping[str, str],
    subjects: Iterable[str],
    *,
    features: Iterable[str] = PRIMARY_FEATURES,
    condition: str = P0_CONDITION,
) -> dict[str, Any]:
    """P0 al retirar cada sujeto (leave-one-subject-out)."""
    ordered = list(subjects)
    full = signature_check_values(
        rows_by_subject, labels, ordered, features=features, condition=condition
    )
    full_matches = {row["metric"]: row["matches"] for row in full["feature_rows"]}
    rows: list[dict[str, Any]] = []
    stability = {metric: 0 for metric in full["features"]}
    for held_out in ordered:
        rest = [subject for subject in ordered if subject != held_out]
        result = signature_check_values(
            rows_by_subject, labels, rest, features=features, condition=condition
        )
        rows.append(
            {
                "held_out": held_out,
                "n_subjects": len(rest),
                "n_matching": result["n_matching"],
                "threshold": result["threshold"],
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
        "all_pass": (
            all(row["passes"] for row in rows)
            if rows and rows[0]["passes"] is not None
            else None
        ),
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


def build_report(
    *,
    labels: Mapping[str, str] | None = None,
    features: Iterable[str] = PRIMARY_FEATURES,
    condition: str = P0_CONDITION,
) -> dict[str, Any]:
    """Informe completo: desarrollo, evaluación y LOSO de evaluación."""
    labels = labels or load_labels()
    all_rows = z_rows_for_subjects(
        list(DEV_SUBJECTS) + list(TEST_SUBJECTS),
        condition=condition,
        features=features,
    )
    dev = signature_check_values(
        all_rows, labels, DEV_SUBJECTS, features=features, condition=condition
    )
    evaluation = signature_check_values(
        all_rows, labels, TEST_SUBJECTS, features=features, condition=condition
    )
    return {
        "kind": "signature_p0/1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "condition": condition,
        "features": sorted(features),
        "p0_threshold": P0_THRESHOLD if set(features) == set(PRIMARY_FEATURES) else None,
        "development": dev,
        "evaluation": evaluation,
        "loso": {
            "development": loso_check(
                all_rows, labels, DEV_SUBJECTS, features=features, condition=condition
            ),
            "evaluation": loso_check(
                all_rows, labels, TEST_SUBJECTS, features=features, condition=condition
            ),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument(
        "--features",
        default=",".join(sorted(PRIMARY_FEATURES)),
        help="Features de la firma separadas por coma (por defecto, primaria).",
    )
    args = parser.parse_args(argv)
    features = frozenset(feature.strip() for feature in args.features.split(",") if feature.strip())
    report = build_report(features=features)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    for split in ("development", "evaluation"):
        block = report[split]
        print(
            f"{split}: n_matching={block['n_matching']}/{block['n_features']} "
            f"threshold={block['threshold']} passes={block['passes']}"
        )
    evaluation_loso = report["loso"]["evaluation"]
    print(
        "LOSO evaluación: "
        f"n_matching {evaluation_loso['n_matching_min']}–{evaluation_loso['n_matching_max']}; "
        f"all_pass={evaluation_loso['all_pass']}"
    )
    print(f"Informe: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
