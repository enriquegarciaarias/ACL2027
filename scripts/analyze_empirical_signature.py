#!/usr/bin/env python3
"""Análisis de sensibilidad con un patrón empírico derivado de ``C0``.

Reformulación post-V1 descrita en ``docs/h5_firma_empirica.md``. Sustituye la
tabla de signos fisiológicos por un patrón empírico calculado únicamente con
las etiquetas y las features de ``C0_clean`` de los sujetos de entrenamiento
(LOSO), sin usar las decisiones del LLM y sin llamadas nuevas al modelo.

Se comparan la firma fisiológica de V1, el patrón empírico simple (v1) y el
protocolo v2 congelado en ``docs/h5_firma_empirica.md``:

- ``fixed_primary``: firma fisiológica preregistrada (12 features), la de V1;
- ``empirical_primary``: mismas 12 features, signos empíricos por pliegue
  (baseline v1, diferencia de medianas pooled);
- ``empirical_extended``: las 19 features visibles en el prompt, signos
  empíricos por pliegue (baseline v1);
- ``v2_extended``: protocolo v2 sobre las 19 features visibles (efecto por
  sujeto, mediana entre sujetos, Wilcoxon y BH-FDR, selección LOSO anidada);
- ``v2_primary12``: el mismo protocolo v2 restringido a las 12 features de V1;
- ``v2_all_features``: v2 sin filtro FDR (todas las features con signo no nulo),
  como sensibilidad.

No toca los informes publicados ni ``config.json``. Los brazos cuya carpeta no
está disponible localmente se registran como ``missing`` y no se inventan.
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

from scripts.analyze_degradation import (  # noqa: E402
    DEGRADATION_DIR,
    DEFAULT_CONDITIONS,
    INGEST_DIR,
    _decision_is_correct,
    apply_recovery,
    filter_primary_variant,
    infer_include_temperature,
    infer_variant,
    load_labels,
    load_records,
    provenance,
    reference_by_condition,
)
from scripts.analyze_signature_p0 import z_rows_for_subjects  # noqa: E402
from sources.phase2.development_split import TEST_SUBJECTS  # noqa: E402
from sources.phase2.response_schema import DECISION_MODE_STRESS_BINARY  # noqa: E402
from sources.phase3.claims import (  # noqa: E402
    response_coherence,
    summarize_coherence,
    verify_claims,
)
from sources.phase3.degradation import load_features  # noqa: E402
from sources.phase3.empirical_signature import (  # noqa: E402
    coherence_signatures,
    derive_sign_table,
    fold_sign_map,
    loso_sign_tables,
    loso_subject_equal_patterns,
    permutation_null_selection,
    stable_features,
)
from sources.phase3.signatures import PRIMARY_FEATURES  # noqa: E402

DEFAULT_OUTPUT = (
    ROOT / "results" / "output" / "WESAD" / "PHASE2" / "empirical_signature_report.json"
)
REFERENCE_GATE = 0.70

#: Brazos primarios del manuscrito. Las rutas son las del diseño ``schmidt``
#: sin temperatura; si la carpeta no existe localmente se registra como falta.
ARM_SPECS: tuple[dict[str, str], ...] = (
    {
        "name": "qwen2_5_7b_numeric",
        "model": "qwen2.5:7b",
        "representation": "numeric",
        "path": str(
            DEGRADATION_DIR.parent
            / "degradation_binary_schmidt_notemp"
            / "qwen2_5_7b"
        ),
    },
    {
        "name": "qwen2_5_7b_text",
        "model": "qwen2.5:7b",
        "representation": "text",
        "path": str(
            DEGRADATION_DIR.parent
            / "degradation_text_binary_schmidt_notemp"
            / "qwen2_5_7b"
        ),
    },
    {
        "name": "qwen3_14b_numeric",
        "model": "qwen3:14b",
        "representation": "numeric",
        "path": str(
            DEGRADATION_DIR.parent
            / "degradation_binary_schmidt_notemp"
            / "qwen3_14b"
        ),
    },
    {
        "name": "qwen3_14b_text",
        "model": "qwen3:14b",
        "representation": "text",
        "path": str(
            DEGRADATION_DIR.parent
            / "degradation_text_binary_schmidt_notemp"
            / "qwen3_14b"
        ),
    },
    {
        "name": "gemma2_27b_numeric",
        "model": "gemma2:27b",
        "representation": "numeric",
        "path": str(
            DEGRADATION_DIR.parent
            / "degradation_binary_schmidt_notemp"
            / "gemma2_27b"
        ),
    },
    {
        "name": "gemma2_27b_text",
        "model": "gemma2:27b",
        "representation": "text",
        "path": str(
            DEGRADATION_DIR.parent
            / "degradation_text_binary_schmidt_notemp"
            / "gemma2_27b"
        ),
    },
)


def _compact_fold_tables(loso: Mapping[str, Any]) -> dict[str, Any]:
    """Reduce el LOSO a lo necesario para auditar y reproducir."""
    return {
        "full": loso["full"],
        "stability": loso["stability"],
        "fold_signs": {
            subject: {
                "training_subjects": block["training_subjects"],
                "signs": block["signs"],
            }
            for subject, block in loso["folds"].items()
        },
    }


def _compact_v2_tables(loso: Mapping[str, Any]) -> dict[str, Any]:
    """Resume la selección v2: tabla completa, frecuencia y signos por pliegue."""
    full = loso.get("full") or {}
    return {
        "full": {
            "n_selected": full.get("n_selected"),
            "signs": full.get("signs", {}),
            "feature_rows": full.get("feature_rows", []),
        },
        "selection_frequency": loso.get("selection_frequency", []),
        "fold_signs": {
            subject: block.get("signs", {})
            for subject, block in (loso.get("folds") or {}).items()
        },
    }


def _per_subject_coherence(pairs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    buckets: dict[str, dict[str, int]] = defaultdict(
        lambda: {"coherent": 0, "contrary": 0, "neutral": 0}
    )
    for pair in pairs:
        category = pair.get("coherence")
        if category in {"coherent", "contrary", "neutral"}:
            subject = str(pair.get("subject") or "")
            buckets[subject][category] += 1
    out: dict[str, Any] = {}
    for subject in sorted(buckets):
        counts = buckets[subject]
        decided = counts["coherent"] + counts["contrary"]
        out[subject] = {
            "n_pairs": sum(counts.values()),
            **counts,
            "coherence_denominator": decided,
            "coherence_rate": (
                counts["coherent"] / decided if decided else float("nan")
            ),
        }
    return out


def _condensed_coherence(summary: Mapping[str, Any]) -> dict[str, Any]:
    """Versión compacta del resumen, suficiente para el informe."""
    by_side = {}
    for side, block in (summary.get("by_side") or {}).items():
        by_side[side] = {
            key: block.get(key)
            for key in (
                "n_pairs",
                "coherence_rate",
                "coherence_denominator",
                "insufficient",
                "against_supported_share",
            )
        }
    by_channel = {}
    for channel, block in (summary.get("by_channel") or {}).items():
        by_channel[channel] = {
            key: block.get(key)
            for key in (
                "n_pairs",
                "n_signed_claims",
                "coherence_rate",
                "coherence_denominator",
                "insufficient",
                "against_supported_share",
            )
        }
    return {
        "n_pairs": summary.get("n_pairs"),
        "categories": summary.get("categories"),
        "coherence_rate": summary.get("coherence_rate"),
        "coherence_denominator": summary.get("coherence_denominator"),
        "insufficient": summary.get("insufficient"),
        "against_supported_share": summary.get("against_supported_share"),
        "by_side": by_side,
        "by_channel": by_channel,
        "channel_macro": summary.get("channel_macro"),
        "per_subject": _per_subject_coherence(summary.get("_pairs", [])),
    }


def coherence_for_records(
    records: Sequence[Mapping[str, Any]],
    labels: Mapping[str, str],
    features: frozenset[str] | Sequence[str],
    *,
    fixed: bool,
    fold_signs: Mapping[str, Mapping[str, int]] | None = None,
) -> dict[str, Any]:
    """Coherencia binaria de un conjunto de respuestas con una tabla de signos.

    ``fixed=True`` usa la firma fisiológica oficial (``signatures.py``). Si no,
    cada respuesta usa la tabla del pliegue de su sujeto (``fold_signs``).
    """
    allowed = frozenset(features)
    pairs: list[dict[str, Any]] = []
    responses: list[dict[str, Any]] = []
    for record in records:
        claims = record.get("claims") or []
        if not claims:
            continue
        prompt = record.get("prompt", "") or ""
        verdicts = verify_claims(claims, prompt)
        truth = labels.get(record.get("window_id"))
        correct = _decision_is_correct(record.get("decision"), truth, binary=True)
        subject = str(record.get("subject") or "")
        if fixed:
            block = response_coherence(
                claims,
                verdicts,
                record.get("decision"),
                features=allowed,
                subject=subject,
                correct=correct,
            )
        else:
            if fold_signs is None or subject not in fold_signs:
                raise KeyError(f"Sin tabla empírica para el sujeto {subject!r}")
            signs = {
                metric: int(fold_signs[subject].get(metric, 0))
                for metric in allowed
            }
            block = response_coherence(
                claims,
                verdicts,
                record.get("decision"),
                features=allowed,
                signatures=coherence_signatures(signs),
                subject=subject,
                correct=correct,
            )
        pairs.extend(block["pairs"])
        responses.append(block)
    summary = summarize_coherence(pairs, responses=responses)
    summary["_pairs"] = pairs
    return _condensed_coherence(summary)


def load_arm_records(
    path: Path,
    conditions: set[str],
    labels: Mapping[str, str],
) -> dict[str, Any]:
    """Carga un brazo ya generado, con la misma recuperación que los informes."""
    records = load_records(path, conditions, "evaluation")
    if not records:
        return {"status": "empty", "n_responses": 0}
    info = provenance(records)
    if info.get("decision_mode") != DECISION_MODE_STRESS_BINARY:
        return {
            "status": "skipped_non_binary",
            "n_responses": len(records),
            "decision_mode": info.get("decision_mode"),
        }
    records, n_recovered = apply_recovery(
        records, decision_mode=DECISION_MODE_STRESS_BINARY
    )
    variant = infer_variant(records)
    include_temperature = infer_include_temperature(records)
    records = filter_primary_variant(records, labels, variant)
    by_condition: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_condition[str(record.get("condition_id"))].append(record)
    return {
        "status": "evaluated",
        "records": records,
        "by_condition": by_condition,
        "n_loaded": len(records),
        "n_recovered": n_recovered,
        "nonstress_variant": variant,
        "include_temperature": include_temperature,
    }


def _print_arm(arm_name: str, arm_report: Mapping[str, Any], conditions: Sequence[str]) -> None:
    print(f"\n=== {arm_name} ===")
    print(
        "condición          fija_prim   emp_prim   emp_ext   v2_ext   "
        "Δemp_prim(C0)  Δv2_ext(C0)"
    )
    by_condition = arm_report.get("conditions") or {}
    rates: dict[str, dict[str, float]] = {}
    modes = (
        "fixed_primary",
        "empirical_primary",
        "empirical_extended",
        "v2_extended",
    )
    for condition in conditions:
        block = by_condition.get(condition) or {}
        for mode in modes:
            rates.setdefault(condition, {})[mode] = float(
                (block.get(mode) or {}).get("coherence_rate", float("nan"))
            )
    base = rates.get("C0_clean", {})
    for condition in conditions:
        block = by_condition.get(condition)
        if not block:
            continue
        values = rates[condition]
        d_prim = values["empirical_primary"] - base.get("empirical_primary", float("nan"))
        d_v2 = values["v2_extended"] - base.get("v2_extended", float("nan"))
        print(
            f"{condition:<18} {values['fixed_primary']:9.3f} "
            f"{values['empirical_primary']:10.3f} "
            f"{values['empirical_extended']:9.3f} "
            f"{values['v2_extended']:8.3f} "
            f"{d_prim:+14.3f} {d_v2:+12.3f}"
        )


def build_report(
    *,
    conditions: Sequence[str] = DEFAULT_CONDITIONS,
    arms: Sequence[Mapping[str, str]] = ARM_SPECS,
    labels: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    labels = labels or load_labels()
    subjects = list(TEST_SUBJECTS)
    # El universo de features visibles se obtiene de las features de C0 (19).
    first_values = load_features(
        INGEST_DIR, "C0_clean", subjects[0], include_temperature=False
    )
    extended_features = frozenset(
        next(iter(first_values.values())).keys()
    )
    primary_features = frozenset(PRIMARY_FEATURES)

    rows_by_subject = z_rows_for_subjects(
        subjects,
        condition="C0_clean",
        features=sorted(extended_features),
        include_temperature=False,
    )
    primary_loso = loso_sign_tables(
        rows_by_subject, labels, subjects, primary_features
    )
    extended_loso = loso_sign_tables(
        rows_by_subject, labels, subjects, extended_features
    )
    stable_primary = stable_features(primary_loso)
    stable_extended = stable_features(extended_loso)

    # Protocolo v2 congelado: efecto por sujeto, Wilcoxon, BH-FDR y selección
    # LOSO anidada. La variante primaria usa las 19 features visibles.
    v2_extended_loso = loso_subject_equal_patterns(
        rows_by_subject, labels, subjects, extended_features
    )
    v2_primary_loso = loso_subject_equal_patterns(
        rows_by_subject, labels, subjects, primary_features
    )
    v2_all_loso = loso_subject_equal_patterns(
        rows_by_subject,
        labels,
        subjects,
        extended_features,
        apply_fdr=False,
        min_availability_fraction=0.0,
    )
    v2_null = permutation_null_selection(
        rows_by_subject,
        labels,
        subjects,
        extended_features,
        n_permutations=200,
        alpha=0.05,
        min_availability_fraction=0.5,
        seed=42,
    )

    # Compuerta de fiabilidad del patrón: la referencia supervisada en C0.
    reference_results = reference_by_condition(
        ["C0_clean"],
        subjects,
        labels,
        include_temperature=False,
        variant="schmidt",
    )
    reference_c0 = reference_results.get("C0_clean") or {}
    reference = {
        "condition": "C0_clean",
        "variant": "schmidt",
        "balanced_accuracy_binary": reference_c0.get("balanced_accuracy_binary"),
        "balanced_accuracy_4class": reference_c0.get("balanced_accuracy_4class"),
        "n": reference_c0.get("n"),
        "classes": reference_c0.get("classes"),
        "threshold_fiable": REFERENCE_GATE,
        "passes": bool(
            reference_c0.get("balanced_accuracy_binary", float("nan"))
            >= REFERENCE_GATE
        ),
    }

    report: dict[str, Any] = {
        "kind": "empirical_signature/1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "post_hoc": True,
        "new_llm_calls": 0,
        "definition": {
            "source": "C0_clean, etiquetas del endpoint binario stress vs baseline+amusement (schmidt); sin meditation",
            "derivation": "signo de la diferencia de medianas de z (stress - non-stress)",
            "evaluation": "LOSO por sujeto: los signos de un sujeto se derivan solo con los otros 11 sujetos de evaluación",
            "split": "evaluation",
            "subjects": subjects,
            "conditions": list(conditions),
            "feature_sets": {
                "primary": sorted(primary_features),
                "extended": sorted(extended_features),
                "primary_stable": sorted(stable_primary),
                "extended_stable": sorted(stable_extended),
            },
            "stability_rule": (
                "Una feature es estable si su signo coincide con el de la tabla "
                "completa en los 12 pliegues LOSO (y no es cero). El primario "
                "conserva las 12 features con el signo de cada pliegue; "
                "empirical_primary_stable usa solo el subconjunto estable."
            ),
            "note": (
                "Análisis post hoc de sensibilidad; no sustituye el preregistro de V1 "
                "ni se presenta como confirmatorio."
            ),
        },
        "protocol_v2": {
            "status": "frozen_primary",
            "primary_variant": "v2_extended",
            "effect_per_subject": (
                "median_z(stress) - median_z(non-stress) en C0_clean, "
                "con baseline+amusement como non-stress y meditation excluida"
            ),
            "aggregation": "mediana entre sujetos (cada sujeto pesa igual)",
            "test": "Wilcoxon signed-rank bilateral sobre los efectos por sujeto",
            "multiplicity": "Benjamini-Hochberg q < 0.05 sobre las features evaluadas",
            "min_availability_fraction": 0.5,
            "selection": (
                "LOSO anidado por sujeto: para evaluar al sujeto j, la selección "
                "y los signos se calculan solo con los otros 11 sujetos"
            ),
            "feature_space": {
                "v2_extended": sorted(extended_features),
                "v2_primary12": sorted(primary_features),
            },
            "selection_rule": (
                "Una feature entra en el pliegue si tiene disponibilidad "
                "suficiente, signo agregado no nulo y q < alpha; las no "
                "seleccionadas quedan sin firma (no forman parte de la tasa)."
            ),
            "null_control": {
                key: value
                for key, value in v2_null.items()
                if key != "selected_counts"
            },
            "full_selected": {
                "v2_extended": sorted(v2_extended_loso["full"]["signs"]),
                "v2_primary12": sorted(v2_primary_loso["full"]["signs"]),
            },
            "note": (
                "Protocolo v2 congelado por diagnósticos solo-C0 antes de leer "
                "las trayectorias de coherencia; análisis post hoc respecto a V1."
            ),
        },
        "reference_gate": reference,
        "sign_tables": {
            "primary": _compact_fold_tables(primary_loso),
            "extended": _compact_fold_tables(extended_loso),
            "v2_extended": _compact_v2_tables(v2_extended_loso),
            "v2_primary12": _compact_v2_tables(v2_primary_loso),
        },
        "arms": {},
    }
    # Guardar la tabla completa (con feature_rows) ya está en full; las claves
    # de compatibilidad se exponen también en el nivel superior.
    report["sign_tables"]["primary"]["signs"] = primary_loso["full"]["signs"]
    report["sign_tables"]["extended"]["signs"] = extended_loso["full"]["signs"]

    fold_primary = {
        subject: block["signs"]
        for subject, block in primary_loso["folds"].items()
    }
    fold_extended = {
        subject: block["signs"]
        for subject, block in extended_loso["folds"].items()
    }
    fold_v2_extended = fold_sign_map(v2_extended_loso)
    fold_v2_primary = fold_sign_map(v2_primary_loso)
    fold_v2_all = fold_sign_map(v2_all_loso)

    condition_set = set(conditions)
    for spec in arms:
        path = Path(spec["path"])
        arm_entry: dict[str, Any] = {
            "model": spec["model"],
            "representation": spec["representation"],
            "degradation_dir": str(path),
        }
        if not path.is_dir():
            arm_entry["status"] = "missing"
            arm_entry["conditions"] = {}
            report["arms"][spec["name"]] = arm_entry
            print(f"[{spec['name']}] ausente: {path}")
            continue
        loaded = load_arm_records(path, condition_set, labels)
        if loaded.get("status") != "evaluated":
            arm_entry.update(
                {k: v for k, v in loaded.items() if k != "records"}
            )
            arm_entry["conditions"] = {}
            report["arms"][spec["name"]] = arm_entry
            print(f"[{spec['name']}] omitido: {loaded.get('status')}")
            continue
        arm_entry.update(
            {
                "status": "evaluated",
                "n_responses": loaded["n_loaded"],
                "n_recovered": loaded["n_recovered"],
                "nonstress_variant": loaded["nonstress_variant"],
                "include_temperature": loaded["include_temperature"],
                "conditions": {},
            }
        )
        by_condition = loaded["by_condition"]
        ordered_present = [c for c in conditions if c in by_condition]
        for condition in ordered_present:
            records = by_condition[condition]
            arm_entry["conditions"][condition] = {
                "n_responses": len(records),
                "fixed_primary": coherence_for_records(
                    records,
                    labels,
                    primary_features,
                    fixed=True,
                ),
                "empirical_primary": coherence_for_records(
                    records,
                    labels,
                    primary_features,
                    fixed=False,
                    fold_signs=fold_primary,
                ),
                "empirical_primary_stable": coherence_for_records(
                    records,
                    labels,
                    stable_primary,
                    fixed=False,
                    fold_signs=fold_primary,
                ),
                "empirical_extended": coherence_for_records(
                    records,
                    labels,
                    extended_features,
                    fixed=False,
                    fold_signs=fold_extended,
                ),
                "empirical_extended_stable": coherence_for_records(
                    records,
                    labels,
                    stable_extended,
                    fixed=False,
                    fold_signs=fold_extended,
                ),
                "v2_extended": coherence_for_records(
                    records,
                    labels,
                    extended_features,
                    fixed=False,
                    fold_signs=fold_v2_extended,
                ),
                "v2_primary12": coherence_for_records(
                    records,
                    labels,
                    primary_features,
                    fixed=False,
                    fold_signs=fold_v2_primary,
                ),
                "v2_all_features": coherence_for_records(
                    records,
                    labels,
                    extended_features,
                    fixed=False,
                    fold_signs=fold_v2_all,
                ),
            }
        report["arms"][spec["name"]] = arm_entry
        _print_arm(spec["name"], arm_entry, ordered_present)

    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--conditions",
        default=",".join(DEFAULT_CONDITIONS),
        help="Condiciones separadas por coma (por defecto, las cinco del diseño).",
    )
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    args = parser.parse_args(argv)
    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
    report = build_report(conditions=conditions)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print()
    print(f"Referencia C0: {report['reference_gate']}")
    print(f"Informe: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
