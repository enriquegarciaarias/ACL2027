#!/usr/bin/env python3
"""Sensibilidad de la firma de H5 a composición, número y modalidad.

La coherencia de H5 depende de la **tabla de firma** que decide qué features
cuentan y con qué signo. ``sources/phase3/signatures.py`` congela los conjuntos
y aquí se miden sobre el **mismo** corpus, sin volver a llamar al modelo:

- ``primary`` (12 features): el de los informes publicados.
- ``compact`` (5): neutraliza el peso de la EDA (8 de las 12 son
  electrodérmicas) para comprobar que la conclusión no es un artefacto de una
  modalidad dominante.
- ``no_resp`` (11): el primario sin ``resp_rate_bpm``, la única feature que
  falla P0 (la frecuencia respiratoria depende de la tarea). Es una
  sensibilidad **post hoc** del 2026-12-08, no parte del preregistro.
- ``no_eda`` (4): el primario sin ninguna feature de EDA; comprueba si la
  trayectoria depende de la modalidad que se destruye en ``C4``/``C5``.
- ``ecg_only`` (3): solo ECG (HR, SDNN y RMSSD), el conjunto mínimo con el que
  todavía se puede calcular una tasa. Es un diagnóstico de composición, no una
  firma alternativa.
- ``sensitivity`` (13): el primario más ``resp_interval_cv``, la única feature
  con firma esperada que no se pudo incluir en el primario.

Cada condición incluye ``by_channel`` y ``channel_macro``: la tasa primaria
pondera cada claim y la EDA aporta 8 de las 12 firmas, así que la media macro
da el mismo peso a cada modalidad con denominador suficiente.

Se ejecuta **una vez por brazo** y escribe su propio ``--output``; no toca los
informes publicados. Reutiliza los cargadores de ``analyze_degradation.py`` para
que la variante, la deduplicación y la recuperación tolerante sean las mismas:
un desacuerdo entre este script y el informe solo podría venir del conjunto de
firma.

Uso::

    python scripts/analyze_coherence_sets.py --model qwen2.5:7b \\
        --representation numeric --output /tmp/coherence_sets_7b_num.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.analyze_degradation import (  # noqa: E402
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
from sources.phase3.signatures import FEATURE_SETS, feature_set  # noqa: E402

DEFAULT_SETS = ("primary", "compact", "no_eda", "ecg_only", "no_resp", "sensitivity")


def _fmt(value: Any, ndigits: int = 3) -> str:
    if value is None:
        return "—"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if number != number:  # NaN
        return "—"
    return f"{number:.{ndigits}f}"


def _condensed(claim_block: dict[str, Any], coherence: dict[str, Any]) -> dict[str, Any]:
    """Resumen por condición: solo lo que cambia con la tabla de firma."""
    selection = coherence.get("selection", {})
    responses = coherence.get("responses", {})
    return {
        "n_claims": claim_block.get("n_claims_total"),
        "n_pairs_signed": coherence.get("n_pairs"),
        "coherence_rate": coherence.get("coherence_rate"),
        "against_supported_share": coherence.get("against_supported_share"),
        "zero_confirmation_share": responses.get("zero_confirmation_share"),
        "insufficient": coherence.get("insufficient"),
        "channel_macro": coherence.get("channel_macro"),
        "by_channel": {
            channel: {
                "n_pairs": aggregate.get("n_pairs"),
                "n_signed_claims": aggregate.get("n_signed_claims"),
                "coherence_rate": aggregate.get("coherence_rate"),
                "insufficient": aggregate.get("insufficient"),
            }
            for channel, aggregate in (coherence.get("by_channel") or {}).items()
        },
        "selection": {
            "n_applicable": selection.get("n_applicable"),
            "n_abstain": selection.get("n_abstain"),
            "n_contrary_available": selection.get("n_contrary_available"),
            "n_omitted": selection.get("n_omitted"),
            "omission_rate": selection.get("omission_rate"),
            "omission_rate_random": selection.get("omission_rate_random"),
            "omission_excess_over_random": selection.get("omission_excess_over_random"),
            "insufficient": selection.get("insufficient"),
            "min_responses": selection.get("min_responses"),
            "omission_rate_when_citing": selection.get("omission_rate_when_citing"),
            "confirmation_rate": selection.get("confirmation_rate"),
            "n_confirming_available": selection.get("n_confirming_available"),
            "percentile_abs_z_mean": selection.get("percentile_abs_z_mean"),
            "bootstrap": selection.get("bootstrap"),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Sensibilidad de la firma de H5 (primary/compact/no_resp/sensitivity) sobre "
            "un corpus ya generado. No llama al modelo."
        )
    )
    parser.add_argument("--model", default="", help="Modelo del corpus.")
    parser.add_argument("--representation", default="numeric", choices=["numeric", "text"])
    parser.add_argument("--degradation-dir", default="", help="Directorio de respuestas.")
    parser.add_argument("--conditions", default="", help="Condiciones (coma). Vacío = todas.")
    parser.add_argument("--split", default="evaluation", choices=["evaluation", "development", "all"])
    parser.add_argument("--nonstress-variant", default="", help="Variante binaria.")
    parser.add_argument("--temperature", default="", choices=["", "include", "exclude"])
    parser.add_argument(
        "--sets",
        default=",".join(DEFAULT_SETS),
        help="Conjuntos de firma a comparar (coma). Por defecto, los cuatro.",
    )
    parser.add_argument("--output", default="", help="JSON de salida.")
    parser.add_argument("--no-recovery", action="store_true", help="No aplicar recuperación tolerante.")
    args = parser.parse_args(argv)

    sets = [s.strip() for s in args.sets.split(",") if s.strip()]
    for name in sets:
        if name not in FEATURE_SETS:
            raise SystemExit(f"Conjunto desconocido: {name}. Válidos: {sorted(FEATURE_SETS)}")

    labels = load_labels()
    if args.degradation_dir:
        degradation_dir = Path(args.degradation_dir)
    else:
        try:
            degradation_dir = resolve_degradation_dir(
                DEGRADATION_DIR.parent,
                model=args.model,
                representation=args.representation,
                decision_mode="binary" if args.nonstress_variant else None,
                nonstress_variant=args.nonstress_variant or None,
                temperature_mode=args.temperature or None,
            )
        except FileNotFoundError as exc:
            raise SystemExit(str(exc)) from None
    if not degradation_dir.is_dir():
        raise SystemExit(f"No existe el directorio de respuestas: {degradation_dir}")

    conditions = {c.strip() for c in args.conditions.split(",") if c.strip()}
    records = load_records(degradation_dir, conditions, args.split)
    if not records:
        raise SystemExit(f"Sin respuestas en {degradation_dir} para esas condiciones.")
    n_loaded = len(records)

    corpus_mode = provenance(records).get("decision_mode")
    binary = corpus_mode == DECISION_MODE_STRESS_BINARY

    if not args.no_recovery:
        records, n_recovered = apply_recovery(
            records,
            decision_mode=DECISION_MODE_STRESS_BINARY if binary else DECISION_MODE_AFFECTIVE,
        )
        print(f"Respuestas cargadas: {n_loaded}; recuperadas: {n_recovered}")

    variant = None
    include_temperature = True
    if binary:
        variant = args.nonstress_variant or infer_variant(records)
        include_temperature = (
            args.temperature == "include" if args.temperature else infer_include_temperature(records)
        )
        records = filter_primary_variant(records, labels, variant)
        print(f"Variante binaria: {variant}; temperatura: {'sí' if include_temperature else 'no'}")

    by_condition: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_condition[record["condition_id"]].append(record)
    ordered_conditions = conditions or sorted(by_condition)
    ordered_conditions = [c for c in ordered_conditions if c in by_condition]

    report: dict[str, Any] = {
        "kind": "coherence_sets/1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "degradation_dir": str(degradation_dir),
        "model": args.model or provenance(records).get("model"),
        "representation": args.representation,
        "decision_mode": "binary" if binary else "affective",
        "nonstress_variant": variant,
        "include_temperature": include_temperature,
        "split": args.split,
        "n_responses": len(records),
        "sets": {},
    }

    for set_name in sets:
        allowed = feature_set(set_name)
        print()
        print(f"=== Conjunto '{set_name}' ({len(allowed)} features) ===")
        print(
            "condición          respuestas  decid c/contra   coh   verd.contra   omite  azar  exceso"
        )
        per_condition: dict[str, Any] = {}
        for condition in ordered_conditions:
            claims_block, _certainty, coherence = _claims_and_certainty(
                by_condition[condition], set_name, labels, binary=binary
            )
            selection = coherence.get("selection", {})
            per_condition[condition] = _condensed(claims_block, coherence)
            if coherence.get("insufficient"):
                rate = "  — "
            else:
                rate = f"{_fmt(coherence.get('coherence_rate')):>5}"
            flag = "" if not coherence.get("insufficient") else " (coh. insuf.)"
            if selection.get("insufficient"):
                flag += " (omis. insuf.)"
            print(
                f"{condition:<18} {len(by_condition[condition]):>6}"
                f" {selection.get('n_applicable', 0):>6}"
                f" {selection.get('n_contrary_available', 0):>8}"
                f"   {rate}"
                f"      {_fmt(coherence.get('against_supported_share'))}"
                f"      {_fmt(selection.get('omission_rate'))}"
                f"  {_fmt(selection.get('omission_rate_random'))}"
                f"  {_fmt(selection.get('omission_excess_over_random'))}{flag}"
            )
        report["sets"][set_name] = {
            "features": sorted(allowed),
            "conditions": per_condition,
        }

    print()
    print(
        "coh = a favor / (a favor + en contra); verd.contra = fracción de verdades que "
        "contradicen la decisión; omite = tasa de omisión de la evidencia contraria "
        "disponible (azar = misma k citando al azar); exceso > 0 = selección adversa."
    )
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Informe: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
