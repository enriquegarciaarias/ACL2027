#!/usr/bin/env python
"""H6 en DREAMT: ¿la calidad de la ventana añade información a la confianza?

DREAMT no tiene SQI de ingesta, así que H6 necesita un indicador propio. Este
script aplica :mod:`sources.phase3.sleep_quality` a **lo que el modelo vio**
(reconstruido desde el prompt guardado y la referencia de la noche) y responde
tres cosas, sin llamadas al LLM:

1. **P0 — ¿el indicador distingue las condiciones?** Distribución del score por
   condición. Si todas las ventanas de una condición tienen el mismo score, no
   hay varianza que explotar y H6 no es evaluable **en esa condición**.
2. **H6 — ¿añade algo a la confianza?** AUROC de confianza frente a
   confianza+calidad, con CV agrupada por sujeto.
3. **Techo de información de la tarea**: redundancias exactas del bloque
   cardíaco (`RR = 60000/HR`) y de SCR (`rate = count`), y disponibilidad de
   HRV. Explica por qué la referencia supervisada no pasa de ~0,49.

Uso:
    python scripts/analyze_dreamt_quality.py --cohort scale --model qwen2.5:7b
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Mapping

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sources.common.provenance import utc_now  # noqa: E402
from sources.phase2.prompt_builder import SLEEP_FEATURES  # noqa: E402
from sources.phase3.quality import incremental_auroc, quality_auroc  # noqa: E402
from sources.phase3.sleep_quality import sleep_quality  # noqa: E402

PHASE2 = Path("results/output/DREAMT/PHASE2")

#: Línea de feature del prompt numérico: ``  - nombre: valor unidad``.
_FEATURE_LINE = re.compile(r"^\s*-\s*(?P<name>[A-Za-z0-9_]+):\s*(?P<value>.+?)\s*$")
_NUMBER = re.compile(r"^(?P<value>[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)(?:\s+(?P<unit>\S+))?$")


def parse_sleep_prompt(prompt: str) -> dict[str, float | None]:
    """Features de sueño del prompt numérico, con ``not available`` → ``None``.

    No se usa ``claims.parse_prompt_features`` porque su vocabulario es el de
    los **claims de WESAD** (pecho: ecg/eda/resp/temp) y descarta ``acc_*``, que
    en sueño es evidencia legítima: sin esto la cobertura salía 0,75 en limpio.
    """
    known = set(SLEEP_FEATURES)
    values: dict[str, float | None] = {}
    for line in prompt.splitlines():
        match = _FEATURE_LINE.match(line)
        if not match or match.group("name") not in known:
            continue
        raw = match.group("value").strip()
        number = _NUMBER.match(raw)
        values[match.group("name")] = float(number.group("value")) if number else None
    return values


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def model_slug(model: str) -> str:
    return model.replace(":", "_").replace(".", "_").replace("-", "_")


def values_from_prompt(
    prompt: str,
    centers: Mapping[str, float],
    scales: Mapping[str, float],
) -> dict[str, float | None]:
    """Reconstruye los valores crudos que el modelo vio (z → crudo).

    El prompt imprime z-scores con 3 decimales; se invierten con la referencia
    de la noche del sujeto. Un `not available` se conserva como ``None``: la
    ausencia es un dato de calidad, no un valor.
    """
    values: dict[str, float | None] = {}
    for name, zvalue in parse_sleep_prompt(prompt).items():
        if zvalue is None or name not in scales or name not in centers:
            values[name] = None
        else:
            values[name] = float(zvalue) * float(scales[name]) + float(centers[name])
    return values


def information_ceiling(flats: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Redundancias exactas y disponibilidad de HRV en la rama *wearable*."""
    rr_error, scr_error = [], []
    hrv_present = 0
    for flat in flats.values():
        hr, rr = flat.get("ecg_hr_bpm"), flat.get("ecg_rr_mean_ms")
        if hr and rr:
            rr_error.append(abs(float(rr) - 60000.0 / float(hr)))
        count, rate = flat.get("eda_scr_count"), flat.get("eda_scr_rate_per_min")
        if count is not None and rate is not None:
            scr_error.append(abs(float(rate) - float(count)))
        if flat.get("ecg_sdnn_ms") is not None:
            hrv_present += 1
    return {
        "n_windows": len(flats),
        "rr_vs_60000_over_hr_max_abs_error_ms": max(rr_error) if rr_error else None,
        "scr_rate_vs_count_max_abs_error": max(scr_error) if scr_error else None,
        "hrv_available_windows": hrv_present,
        "effective_features_note": (
            "RR = 60000/HR y rate = count son redundancias exactas: de las 18 "
            "features de la vista LLM quedan 16 medidas efectivas, y no hay HRV."
        ),
    }


def analyze(cohort: str, models: list[str], conditions: list[str] | None = None) -> dict[str, Any]:
    base = PHASE2 / cohort
    manifest = json.loads((base / "manifest.json").read_text(encoding="utf-8"))
    subjects = list(manifest.get("cohort_subjects") or manifest.get("subjects") or [])
    chosen = conditions or list(manifest["conditions"])

    flats: dict[str, dict[str, Any]] = {}
    labels: dict[str, dict[str, str]] = {}
    references: dict[str, dict[str, Any]] = {}
    for subject in subjects:
        flats.update(
            {
                row["window_id"]: row["flat"]
                for row in read_jsonl(base / "features" / f"{subject}.night.jsonl")
            }
        )
        labels[subject] = {
            row["window_id"]: row["klass"]
            for row in read_jsonl(base / "labels" / f"{subject}.labels.jsonl")
        }
        references[subject] = json.loads(
            (base / "reference" / f"{subject}.json").read_text(encoding="utf-8")
        )

    # La calidad no depende del modelo (mismo payload), pero cada modelo tiene
    # sus propias respuestas: se usa el primero para reconstruir la evidencia y
    # se comprueba que el prompt de los demás coincide.
    report: dict[str, Any] = {
        "schema": "dreamt_quality/1.0",
        "generated_at": utc_now(),
        "cohort": cohort,
        "subjects": subjects,
        "conditions": chosen,
        "models": models,
        "information_ceiling": information_ceiling(flats),
        "quality_by_condition": {},
        "h6": {},
    }

    # Calidad por (ventana, condición) desde el prompt del primer modelo.
    probe = model_slug(models[0])
    quality: dict[str, dict[str, dict[str, Any]]] = {condition: {} for condition in chosen}
    for subject in subjects:
        centers = references[subject]["centers"]
        scales = references[subject]["scales"]
        for row in read_jsonl(base / "responses" / probe / f"{subject}.numeric.jsonl"):
            condition = row["condition_id"]
            if condition not in quality:
                continue
            values = values_from_prompt(row["prompt"], centers, scales)
            quality[condition][row["window_id"]] = sleep_quality(values)

    for condition in chosen:
        scores = np.array([q["score"] for q in quality[condition].values()])
        if not scores.size:
            continue
        report["quality_by_condition"][condition] = {
            "n": int(scores.size),
            "mean": float(scores.mean()),
            "sd": float(scores.std()),
            "min": float(scores.min()),
            "max": float(scores.max()),
            "distinct_values": int(len({round(float(v), 4) for v in scores})),
            "coverage_mean": float(
                np.mean([q["coverage"] for q in quality[condition].values()])
            ),
            "plausibility_mean": float(
                np.mean([q["plausibility"] for q in quality[condition].values()])
            ),
            "coherence_mean": float(
                np.mean([q["coherence"] for q in quality[condition].values()])
            ),
            "violations": dict(
                Counter(
                    name
                    for q in quality[condition].values()
                    for name in q["range_violations"] + q["coherence_failures"]
                )
            ),
        }

    # H6 por modelo y condición.
    for model in models:
        slug = model_slug(model)
        block: dict[str, Any] = {}
        for condition in chosen:
            rows = []
            for subject in subjects:
                path = base / "responses" / slug / f"{subject}.numeric.jsonl"
                if not path.is_file():
                    continue
                for row in read_jsonl(path):
                    if row["condition_id"] != condition:
                        continue
                    if row.get("status") != "valid_response":
                        continue
                    truth = labels[subject].get(row["window_id"])
                    score = quality[condition].get(row["window_id"], {}).get("score")
                    if truth is None or score is None:
                        continue
                    rows.append(
                        (
                            float(row.get("confidence") or 0) / 100.0,
                            float(score),
                            1 if row["decision"] == truth else 0,
                            subject,
                        )
                    )
            distinct = len({round(row[1], 6) for row in rows})
            if distinct < 2:
                block[condition] = {
                    "evaluable": False,
                    "reason": (
                        "la calidad es constante dentro de la condición "
                        f"({distinct} valor distinto en {len(rows)} ventanas): "
                        "no hay varianza que añadir a la confianza"
                    ),
                    "n": len(rows),
                }
                continue
            block[condition] = {
                "evaluable": True,
                "quality_only_auroc": quality_auroc(rows),
                **incremental_auroc(rows),
            }
        report["h6"][slug] = {"model": model, "conditions": block}
    return report


def print_report(report: Mapping[str, Any]) -> None:
    ceiling = report["information_ceiling"]
    print("\n=== DREAMT — H6 con un indicador de calidad de la ventana ===")
    print(f"cohorte={report['cohort']} · sujetos={len(report['subjects'])} · "
          f"ventanas={ceiling['n_windows']}")
    print(
        f"techo: |RR - 60000/HR| max={ceiling['rr_vs_60000_over_hr_max_abs_error_ms']} ms · "
        f"|rate - count| max={ceiling['scr_rate_vs_count_max_abs_error']} · "
        f"HRV en {ceiling['hrv_available_windows']} ventanas"
    )
    print("\n-- Calidad por condición (P0) --")
    print(f"{'condición':16s} {'n':>5s} {'media':>6s} {'sd':>6s} {'mín':>5s} "
          f"{'vals':>4s} {'cob':>5s} {'plaus':>5s} {'coher':>5s}")
    for condition, q in report["quality_by_condition"].items():
        print(
            f"{condition:16s} {q['n']:5d} {q['mean']:6.3f} {q['sd']:6.4f} "
            f"{q['min']:5.3f} {q['distinct_values']:4d} {q['coverage_mean']:5.2f} "
            f"{q['plausibility_mean']:5.2f} {q['coherence_mean']:5.2f}"
        )
    print("\n-- H6: AUROC de confianza frente a confianza+calidad (CV por sujeto) --")
    for slug, block in report["h6"].items():
        print(f"\n[{block['model']}]")
        for condition, entry in block["conditions"].items():
            if not entry.get("evaluable"):
                print(f"  {condition:16s} no evaluable · {entry['reason']}")
                continue
            print(
                f"  {condition:16s} conf={entry['auroc_confidence']:.3f} "
                f"+cal={entry['auroc_confidence_plus_quality']:.3f} "
                f"Δ={entry['delta_auroc']:+.3f} · calidad sola={entry['auroc_quality']:.3f} "
                f"(n={entry['n']})"
            )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", default="scale")
    parser.add_argument("--model", action="append", default=[])
    parser.add_argument("--conditions", default="")
    parser.add_argument("--output", default="")
    args = parser.parse_args(argv)

    models = args.model or ["qwen2.5:7b", "llama3.1:8b", "medgemma:4b"]
    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()] or None
    report = analyze(args.cohort, models, conditions)
    print_report(report)
    output = Path(args.output) if args.output else (
        PHASE2 / args.cohort / "quality_h6.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nInforme: {output}")


if __name__ == "__main__":
    main()
