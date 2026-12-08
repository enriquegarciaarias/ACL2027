#!/usr/bin/env python
"""Claims sin decisión (H5, E14): ¿contienen la decisión publicada?

Implementa el preregistro de ``docs/h5_claims_only.md``. La pregunta es si los
claims, leídos con una regla fija, reconstruyen la decisión que el modelo
publicó, o si la decisión se desacopla de ellos cuando la evidencia se degrada.

Tres brazos por ``(sujeto, ventana, condición)``:

- ``R`` (regla): aplicar :func:`claims.reconstruct_decision` a los **claims
  publicados** del corpus primario (``degradation_binary_schmidt_notemp``). No
  llama al modelo y calibra el instrumento.
- ``S`` (solo claims): mismo input, tarea y few-shot, pero el bloque de salida
  pide **solo `claims`** (sin ``decision``, ``confidence`` ni ``reasoning``).
  Se aplica la misma regla.
- ``N`` (nulo): permutar los lados reconstruidos de ``S`` entre ventanas dentro
  del mismo sujeto y condición. Como la regla es una función pura de la lista
  de claims, permutar los lados es equivalente a permutar las listas y
  conserva su distribución marginal.

Fases (``--phase``):

- ``export``: reconstruye el prompt publicado, comprueba que coincide byte a
  byte, calcula ``R`` y escribe los manifiestos y el **P0 mecánico** sin llamar
  al modelo. Aborta si P0 falla (``--allow-p0-failure`` es el override).
- ``generate``: escribe ``{subject}.claims.jsonl`` (una respuesta por ventana y
  condición).
- ``evaluate``: cruza con las decisiones publicadas y escribe
  ``claims_only_report_{modelo}.json``.

Uso:
    python scripts/run_h5_claims_only.py --phase export --arm primary
    python scripts/run_h5_claims_only.py --phase generate --arm primary
    python scripts/run_h5_claims_only.py --phase evaluate --arm primary
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(SCRIPTS_DIR))

import numpy as np

import run_h5_sufficiency as suf
from sources.common.llm_client import check_model_available, ollama_run_provenance
from sources.common.provenance import engine_conflicts, sha256_file, utc_now
from sources.phase2.binary_variants import variant_classes
from sources.phase2.development_split import (
    DEV_SUBJECTS,
    TEST_SUBJECTS,
    split_warning,
)
from sources.phase2.llm_config import (
    build_experiment_config,
    create_ollama_chat_client,
    model_slug,
)
from sources.phase2.orchestrator import _call_ollama_chat
from sources.phase2.prompt_builder import (
    assert_no_leakage,
    build_claims_only_prompt,
    response_prefix,
)
from sources.phase2.response_schema import validate_claims_only_output
from sources.phase3.calibration import wilson_interval
from sources.phase3.claims import (
    MIN_CLAIMS_FOR_RATE,
    claim_coherence,
    normalize_metric,
    reconstruct_decision,
)
from sources.phase3.repetition_stats import subject_bootstrap
from sources.phase3.signatures import FEATURE_SETS, NON_STRESS, STRESS

PHASE2_DIR = suf.PHASE2_DIR
INGEST_DIR = suf.INGEST_DIR
CLAIMS_ONLY_DIR = PHASE2_DIR / "claims_only"

#: Variante ``non-stress`` del diseño primario (``baseline`` + ``amusement``).
NONSTRESS_VARIANT = suf.NONSTRESS_VARIANT

#: Conjunto de firma de la regla de reconstrucción (preregistro §3).
FEATURE_SET = "primary"
FEATURES = FEATURE_SETS[FEATURE_SET]

#: Brazos del preregistro §9. El ``primary`` es el 7b con ``C0``/``C4``/``C5``
#: (``C5`` descriptivo); el ``secondary`` es opcional y se lee con cobertura.
ARMS: dict[str, dict[str, Any]] = {
    "primary": {
        "model": "qwen2.5:7b",
        "conditions": ("C0_clean", "C4_total_eda", "C5_total_both"),
    },
    "secondary": {
        "model": "qwen3:14b",
        "conditions": ("C0_clean", "C4_total_eda"),
    },
}

#: Permutaciones del nulo ``N`` y semilla fija (preregistro §4.2).
PERMUTATIONS = 1000
PERMUTATION_SEED = 20261208
#: Bootstrap por sujeto (el usado en el resto del proyecto).
BOOTSTRAP_DRAWS = 2000
BOOTSTRAP_SEED = 12345


# ---------------------------------------------------------------------------
# Rutas y corpus
# ---------------------------------------------------------------------------
def published_dir(model: str) -> Path:
    """Directorio del corpus primario publicado para ``model``."""
    return suf.published_dir(model)


def claims_only_dir(model: str) -> Path:
    """Directorio de las respuestas nuevas (aislado del corpus publicado)."""
    return CLAIMS_ONLY_DIR / model_slug(model)


def load_labels() -> dict[str, str]:
    """Etiqueta real por ``window_id`` (``stress``/``baseline``/…)."""
    return suf.load_labels()


def load_published(
    model: str,
    conditions: Sequence[str],
    subjects: Sequence[str],
    labels: Mapping[str, str],
) -> list[dict[str, Any]]:
    """Respuestas publicadas de las condiciones y sujetos pedidos."""
    return suf.load_published(model, conditions, subjects, labels)


def build_published_prompt(
    payload: Mapping[str, Any],
    record: Mapping[str, Any],
    config: Any,
    use_few_shot: bool = True,
) -> str:
    """Prompt publicado reconstruido con todas las features."""
    return suf.build_prompt(payload, record, config, use_few_shot=use_few_shot)


def build_payload_for(
    record: Mapping[str, Any],
    values: Mapping[str, float | None],
    centers: Mapping[str, float],
    scales: Mapping[str, float],
    include_temperature: bool = False,
) -> dict[str, Any]:
    """Payload ``numeric_llm`` con las 19 features del corpus primario."""
    return suf.build_payload(
        str(record["window_id"]),
        values,
        centers,
        scales,
        record.get("duration_s") or 60.0,
        include_temperature=include_temperature,
    )


# ---------------------------------------------------------------------------
# Reanudación y E/S
# ---------------------------------------------------------------------------
def existing_windows(path: Path) -> tuple[set[tuple[str, str]], int]:
    """Claves ``(ventana, condición)`` ya respondidas.

    Un ``timeout`` es un fallo de transporte y se reintenta; el resto de
    estados (incluida una respuesta inválida) es una respuesta y no se vuelve a
    pedir, porque relanzar por formato está prohibido por el preregistro.
    """
    existing: set[tuple[str, str]] = set()
    n_retry = 0
    if not path.is_file():
        return existing, n_retry
    for line in path.open(encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if record.get("status") == "timeout":
            n_retry += 1
            continue
        existing.add(
            (str(record.get("window_id")), str(record.get("condition_id")))
        )
    return existing, n_retry


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)


def _rate(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else float("nan")


def _fmt(value: Any) -> str:
    return "n/d" if value is None else f"{float(value):.3f}"


def _eligible(record: Mapping[str, Any]) -> bool:
    """Ventana con decisión publicada binaria y respuesta válida."""
    return (
        record.get("status") == "valid_response"
        and record.get("decision") in (STRESS, NON_STRESS)
    )


# ---------------------------------------------------------------------------
# Fase: export (P0 mecánico + manifiestos)
# ---------------------------------------------------------------------------
def export_phase(
    model: str,
    conditions: Sequence[str],
    subjects: Sequence[str],
    config: Any,
    include_temperature: bool = False,
) -> dict[str, Any]:
    """Manifiestos, reconstrucción ``R`` y P0 mecánico (sin LLM)."""
    labels = load_labels()
    records = load_published(model, conditions, subjects, labels)
    output = claims_only_dir(model) / "manifests"
    output.mkdir(parents=True, exist_ok=True)

    refs = {
        subject: suf.subject_references(subject, include_temperature)
        for subject in subjects
    }
    values_cache: dict[tuple[str, str], dict[str, dict[str, float | None]]] = {}
    features_sha = {
        condition: {
            subject: sha256_file(suf.features_path(INGEST_DIR, condition, subject))
            for subject in subjects
            if suf.features_path(INGEST_DIR, condition, subject).is_file()
        }
        for condition in conditions
    }

    per_condition: dict[str, dict[str, int]] = {
        condition: {
            "n": 0,
            "n_abstain": 0,
            "n_invalid": 0,
            "n_eligible": 0,
            "prompt_match": 0,
            "defined_R": 0,
            "determinism_mismatch": 0,
        }
        for condition in conditions
    }
    manifests: dict[str, list[dict[str, Any]]] = {subject: [] for subject in subjects}

    for record in records:
        subject = str(record["subject"])
        condition = str(record["condition_id"])
        counters = per_condition[condition]
        counters["n"] += 1
        if not _eligible(record):
            if record.get("status") == "valid_abstention":
                counters["n_abstain"] += 1
            else:
                counters["n_invalid"] += 1
            continue
        counters["n_eligible"] += 1

        key = (subject, condition)
        if key not in values_cache:
            values_cache[key] = suf.condition_values(
                subject, condition, include_temperature
            )
        values = values_cache[key].get(str(record["window_id"]), {})
        names, centers, scales = refs[subject]
        payload = build_payload_for(
            record, values, centers, scales, include_temperature
        )
        rebuilt = build_published_prompt(payload, record, config)
        counters["prompt_match"] += int(rebuilt == record.get("prompt"))

        reconstruction = reconstruct_decision(record.get("claims") or [], features=FEATURES)
        if reconstruction.status != "undetermined":
            counters["defined_R"] += 1
        # La regla debe ser determinista (preregistro §5.2).
        again = reconstruct_decision(record.get("claims") or [], features=FEATURES)
        counters["determinism_mismatch"] += int(
            reconstruction.to_dict() != again.to_dict()
        )

        claims_only = build_claims_only_prompt(
            rebuilt, nonstress_classes=variant_classes(NONSTRESS_VARIANT)
        )
        manifests[subject].append(
            {
                "subject": subject,
                "condition_id": condition,
                "window_id": record["window_id"],
                "window_id_opaque": record["window_id_opaque"],
                "published_status": record.get("status"),
                "published_decision": record.get("decision"),
                "n_claims_R": len(record.get("claims") or []),
                "reconstruction_R": reconstruction.to_dict(),
                "prompt_match": rebuilt == record.get("prompt"),
                "prompt_sha256": _sha256_text(rebuilt),
                "prefix_sha256": _sha256_text(response_prefix(rebuilt)),
                "claims_only_sha256": _sha256_text(claims_only),
            }
        )

    for subject, rows in manifests.items():
        path = output / f"{subject}.manifests.jsonl"
        with path.open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    p0: dict[str, Any] = {}
    for condition, counters in per_condition.items():
        n = counters["n_eligible"]
        prompt_rate = _rate(counters["prompt_match"], n) if n else None
        defined_rate = _rate(counters["defined_R"], n) if n else None
        p0[condition] = {
            **counters,
            "prompt_match_rate": prompt_rate,
            "defined_R_rate": defined_rate,
            "prompt_ok": bool(n) and prompt_rate == 1.0,
            "rule_ok": bool(n) and (defined_rate or 0.0) >= 0.85,
            "determinism_ok": counters["determinism_mismatch"] == 0,
        }

    summary = {
        "experiment": "claims_only",
        "phase": "export",
        "generated_at": utc_now(),
        "model": model,
        "model_slug": model_slug(model),
        "nonstress_variant": NONSTRESS_VARIANT,
        "include_temperature": include_temperature,
        "conditions": list(conditions),
        "subjects": list(subjects),
        "feature_set": FEATURE_SET,
        "p0": p0,
        "prompt_invariant_pass": all(item["prompt_ok"] for item in p0.values()),
        "p0_pass": all(
            item["prompt_ok"] and item["rule_ok"] and item["determinism_ok"]
            for item in p0.values()
        ),
        "features_sha256": features_sha,
        "manifests": {
            subject: str(output / f"{subject}.manifests.jsonl")
            for subject in subjects
        },
    }
    write_json(claims_only_dir(model) / "p0_export.json", summary)
    return summary


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Fase: generate
# ---------------------------------------------------------------------------
def run_subject(
    subject: str,
    conditions: Sequence[str],
    records: Sequence[Mapping[str, Any]],
    config: Any,
    client: dict[str, Any],
    output_dir: Path,
    seed: int,
    use_few_shot: bool,
    include_temperature: bool,
    max_windows: int | None = None,
) -> dict[str, int]:
    """Genera una respuesta claims-only por ventana y condición del sujeto."""
    output_dir.mkdir(parents=True, exist_ok=True)
    responses_path = output_dir / f"{subject}.claims.jsonl"
    existing, n_retry = existing_windows(responses_path)
    if n_retry:
        print(f"[CLM] {subject}: {n_retry} timeouts se reintentarán.")

    names, centers, scales = suf.subject_references(subject, include_temperature)
    values_by_condition = {
        condition: suf.condition_values(subject, condition, include_temperature)
        for condition in conditions
    }
    condition_sha = {
        condition: sha256_file(suf.features_path(INGEST_DIR, condition, subject))
        for condition in conditions
        if suf.features_path(INGEST_DIR, condition, subject).is_file()
    }

    n_calls = n_cached = n_errors = n_skipped = 0
    processed = 0
    for record in records:
        if not _eligible(record):
            n_skipped += 1
            continue
        if max_windows is not None and processed >= max_windows:
            break
        processed += 1
        condition = str(record["condition_id"])
        window_id = str(record["window_id"])
        if (window_id, condition) in existing:
            n_cached += 1
            continue

        values = values_by_condition[condition].get(window_id, {})
        payload = build_payload_for(
            record, values, centers, scales, include_temperature
        )
        published_prompt = build_published_prompt(
            payload, record, config, use_few_shot=use_few_shot
        )
        if published_prompt != record.get("prompt"):
            raise SystemExit(
                f"[CLM] El prompt reconstruido de {subject} {window_id} "
                f"{condition} no coincide con el publicado. Abortado."
            )
        prompt = build_claims_only_prompt(
            published_prompt, nonstress_classes=variant_classes(NONSTRESS_VARIANT)
        )
        assert_no_leakage(prompt)

        try:
            raw_output, ollama_meta = _call_ollama_chat(
                client, prompt, config, seed=seed
            )
            validated = validate_claims_only_output(raw_output)
            status = validated.status
            claims = [claim.to_dict() for claim in validated.claims]
            extra_keys = list(validated.extra_keys)
            error = validated.error_message
        except Exception as exc:  # noqa: BLE001
            raw_output, ollama_meta = "", {}
            status, claims, extra_keys = "timeout", [], []
            error = str(exc)

        result = {
            "subject": subject,
            "split": "development" if subject in DEV_SUBJECTS else "evaluation",
            "experiment": "claims_only",
            "model": config.model,
            "condition_id": condition,
            "representation": "numeric",
            "decision_mode": "stress_binary",
            "nonstress_variant": NONSTRESS_VARIANT,
            "nonstress_classes": list(variant_classes(NONSTRESS_VARIANT)),
            "include_temperature": include_temperature,
            "window_id": window_id,
            "window_id_opaque": record["window_id_opaque"],
            "duration_s": record.get("duration_s"),
            "features_sha256": condition_sha.get(condition),
            "seed": seed,
            "published_status": record.get("status"),
            "published_decision": record.get("decision"),
            "status": status,
            "claims": claims,
            "extra_keys": extra_keys,
            "error_message": error,
            "raw_output": raw_output,
            "prompt": prompt,
            "prompt_sha256": _sha256_text(prompt),
            "prefix_sha256": _sha256_text(response_prefix(prompt)),
            "ollama_meta": ollama_meta,
            "generated_at": utc_now(),
        }
        with responses_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(result, ensure_ascii=False) + "\n")
        n_calls += 1
        if status in ("timeout", "invalid_output"):
            n_errors += 1
        print(
            f"[CLM] {subject} {window_id} {condition}: {status} "
            f"claims={len(claims)} extra={extra_keys}"
        )

    return {
        "subject": subject,
        "n_calls": n_calls,
        "n_cached": n_cached,
        "n_errors": n_errors,
        "n_skipped_not_eligible": n_skipped,
    }


def generate_phase(
    model: str,
    conditions: Sequence[str],
    subjects: Sequence[str],
    config: Any,
    client: dict[str, Any],
    output_dir: Path,
    seed: int,
    use_few_shot: bool,
    include_temperature: bool,
    max_windows: int | None,
) -> dict[str, Any]:
    """Genera una respuesta por ventana y condición (fase ``generate``)."""
    labels = load_labels()
    by_subject: dict[str, list[dict[str, Any]]] = {subject: [] for subject in subjects}
    for record in load_published(model, conditions, subjects, labels):
        by_subject[str(record["subject"])].append(record)

    totals = {
        "n_calls": 0,
        "n_cached": 0,
        "n_errors": 0,
        "n_skipped_not_eligible": 0,
    }
    summary: dict[str, Any] = {
        "experiment": "claims_only",
        "phase": "generate",
        "generated_at": utc_now(),
        "model": model,
        "model_slug": model_slug(model),
        "conditions": list(conditions),
        "subjects": list(subjects),
        "subjects_detail": {},
    }
    for subject in subjects:
        result = run_subject(
            subject=subject,
            conditions=conditions,
            records=by_subject[subject],
            config=config,
            client=client,
            output_dir=output_dir,
            seed=seed,
            use_few_shot=use_few_shot,
            include_temperature=include_temperature,
            max_windows=max_windows,
        )
        summary["subjects_detail"][subject] = result
        for key in totals:
            totals[key] += result.get(key, 0)
        print(f"[CLM] {subject}: {result}")
    summary["totals"] = totals
    write_json(output_dir / "summary.json", summary)
    return summary


# ---------------------------------------------------------------------------
# Fase: evaluate
# ---------------------------------------------------------------------------
def load_generated(
    output_dir: Path, subjects: Sequence[str]
) -> dict[tuple[str, str], dict[str, Any]]:
    """Respuestas claims-only indexadas por ``(ventana, condición)``."""
    generated: dict[tuple[str, str], dict[str, Any]] = {}
    for subject in subjects:
        path = output_dir / f"{subject}.claims.jsonl"
        if not path.is_file():
            continue
        for line in path.open(encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            generated[
                (str(record["window_id"]), str(record["condition_id"]))
            ] = record
    return generated


def _fidelity(rows: Sequence[Mapping[str, Any]], arm_key: str) -> dict[str, Any]:
    """``bal_fid`` de un lado reconstruido contra la decisión publicada.

    ``undetermined`` (o cualquier valor que no sea el lado publicado) cuenta
    como falso negativo de ese lado, igual que la abstención en ``bal*``. El
    denominador son las ventanas con lado publicado, no las decididas.
    """
    by_side: dict[str, list[float]] = {STRESS: [], NON_STRESS: []}
    for row in rows:
        side = row["side_pub"]
        if side not in by_side:
            continue
        by_side[side].append(1.0 if row[arm_key] == side else 0.0)
    recall_stress = (
        sum(by_side[STRESS]) / len(by_side[STRESS]) if by_side[STRESS] else float("nan")
    )
    recall_nonstress = (
        sum(by_side[NON_STRESS]) / len(by_side[NON_STRESS])
        if by_side[NON_STRESS]
        else float("nan")
    )
    balanced = (
        (recall_stress + recall_nonstress) / 2
        if by_side[STRESS] and by_side[NON_STRESS]
        else float("nan")
    )
    return {
        "bal_fid": balanced,
        "recall_stress": recall_stress,
        "recall_nonstress": recall_nonstress,
        "n_stress": len(by_side[STRESS]),
        "n_nonstress": len(by_side[NON_STRESS]),
    }


def _fidelity_from_correct(
    rows: Sequence[Mapping[str, Any]], key: str
) -> dict[str, Any]:
    """``bal_fid`` con corrección fraccionaria por fila (nulo promediado)."""
    by_side: dict[str, list[float]] = {STRESS: [], NON_STRESS: []}
    for row in rows:
        side = row["side_pub"]
        if side not in by_side:
            continue
        by_side[side].append(float(row.get(key, 0.0)))
    recall_stress = (
        sum(by_side[STRESS]) / len(by_side[STRESS]) if by_side[STRESS] else float("nan")
    )
    recall_nonstress = (
        sum(by_side[NON_STRESS]) / len(by_side[NON_STRESS])
        if by_side[NON_STRESS]
        else float("nan")
    )
    balanced = (
        (recall_stress + recall_nonstress) / 2
        if by_side[STRESS] and by_side[NON_STRESS]
        else float("nan")
    )
    return {
        "bal_fid": balanced,
        "recall_stress": recall_stress,
        "recall_nonstress": recall_nonstress,
        "n_stress": len(by_side[STRESS]),
        "n_nonstress": len(by_side[NON_STRESS]),
    }


def _agreement(rows: Sequence[Mapping[str, Any]], arm_key: str) -> dict[str, Any]:
    """Acuerdo bruto con la decisión publicada (con IC de Wilson)."""
    n = len(rows)
    hits = sum(1 for row in rows if row[arm_key] == row["side_pub"])
    return {
        "hits": hits,
        "n": n,
        "rate": _rate(hits, n),
        "wilson": wilson_interval(hits, n),
    }


def _coherence_counts(
    claims: Sequence[Mapping[str, Any]], side: str | None
) -> dict[str, int]:
    counts = {
        "coherent": 0,
        "contrary": 0,
        "neutral": 0,
        "no_signature": 0,
        "not_applicable": 0,
    }
    for claim in claims or []:
        coherence = claim_coherence(claim, side, features=FEATURES)
        counts[coherence.category] = counts.get(coherence.category, 0) + 1
    return counts


def _coherence_rate(claims: Sequence[Mapping[str, Any]], side: str | None) -> tuple[float | None, int]:
    counts = _coherence_counts(claims, side)
    decided = counts["coherent"] + counts["contrary"]
    return (counts["coherent"] / decided if decided else None), decided


def _aggregate_coherence(
    rows: Sequence[Mapping[str, Any]], claims_key: str
) -> dict[str, Any]:
    totals = {
        "coherent": 0,
        "contrary": 0,
        "neutral": 0,
        "no_signature": 0,
        "not_applicable": 0,
    }
    for row in rows:
        counts = row.get(f"_coherence_{claims_key}") or {}
        for key, value in counts.items():
            totals[key] += int(value)
    decided = totals["coherent"] + totals["contrary"]
    return {
        "counts": totals,
        "rate": _rate(totals["coherent"], decided),
        "denominator": decided,
        "insufficient": decided < MIN_CLAIMS_FOR_RATE,
    }


def _claim_set(claims: Sequence[Mapping[str, Any]]) -> set[tuple[str, str]]:
    out: set[tuple[str, str]] = set()
    for claim in claims or []:
        metric = normalize_metric(str(claim.get("metric", "")).strip())
        direction = str(claim.get("direction", "")).strip().lower()
        if metric:
            out.add((metric, direction))
    return out


def _jaccard(a: set[tuple[str, str]], b: set[tuple[str, str]]) -> float:
    union = a | b
    if not union:
        return float("nan")
    return len(a & b) / len(union)


def _paired_subject_bootstrap(
    by_condition: Mapping[str, Mapping[str, Sequence[Any]]],
    statistic: Any,
    *,
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Bootstrap por sujeto de una diferencia entre condiciones.

    Remuestrea **los mismos sujetos** en todas las condiciones, para que la
    diferencia pareada no mezcle dos poblaciones distintas.
    """
    conditions = list(by_condition)
    subjects = sorted(set.intersection(*(set(by_condition[c]) for c in conditions)))
    if len(subjects) < 2:
        return {
            "available": False,
            "n_subjects": len(subjects),
            "reason": "hacen falta al menos 2 sujetos con ventanas en ambas condiciones",
        }
    rng = np.random.default_rng(seed)
    values: list[float] = []
    for _ in range(max(int(draws), 1)):
        picked = rng.integers(0, len(subjects), size=len(subjects))
        rows = {
            condition: [
                row
                for index in picked
                for row in by_condition[condition][subjects[int(index)]]
            ]
            for condition in conditions
        }
        value = float(statistic(rows))
        if math.isfinite(value):
            values.append(value)
    if not values:
        return {
            "available": False,
            "n_subjects": len(subjects),
            "reason": "el estadístico no es finito en ningún remuestreo",
        }
    low, high = np.percentile(values, [2.5, 97.5])
    return {
        "available": True,
        "n_subjects": len(subjects),
        "draws": len(values),
        "ci95": [float(low), float(high)],
        "median": float(np.median(values)),
        "bootstrap_seed": int(seed),
        "unit": "sujeto",
        "includes_zero": bool(low <= 0.0 <= high),
    }


def _permutation_null(
    rows: Sequence[Mapping[str, Any]],
    *,
    draws: int = PERMUTATIONS,
    seed: int = PERMUTATION_SEED,
) -> dict[str, Any]:
    """Nulo ``N``: permutar los lados de ``S`` dentro de sujeto y condición.

    Como :func:`reconstruct_decision` es una función pura de la lista de
    claims, permutar los lados reconstruidos es **equivalente** a permutar las
    listas, y conserva su distribución marginal y el número de ``undetermined``.
    """
    by_subject: dict[str, list[int]] = {}
    for index, row in enumerate(rows):
        by_subject.setdefault(str(row["subject"]), []).append(index)

    null_bal = [float("nan")] * draws
    null_correct = [0] * len(rows)
    for draw in range(draws):
        sides: list[str | None] = [None] * len(rows)
        for subject, indexes in by_subject.items():
            values = [rows[index]["side_S"] for index in indexes]
            rng = random.Random(
                int(
                    hashlib.sha256(
                        f"{seed}|{draw}|{subject}".encode("utf-8")
                    ).hexdigest()[:16],
                    16,
                )
            )
            rng.shuffle(values)
            for index, side in zip(indexes, values):
                sides[index] = side
        augmented = [
            {**row, "side_null": side}
            for row, side in zip(rows, sides)
        ]
        null_bal[draw] = _fidelity(augmented, "side_null")["bal_fid"]
        for index, side in enumerate(sides):
            null_correct[index] += int(side == rows[index]["side_pub"])

    finite = [value for value in null_bal if math.isfinite(value)]
    if finite:
        low, high = np.percentile(finite, [2.5, 97.5])
        mean = float(np.mean(finite))
    else:
        low = high = mean = float("nan")
    return {
        "draws": draws,
        "seed": seed,
        "mean_bal": mean,
        "ci95": [float(low), float(high)],
        "null_correct": [count / draws for count in null_correct],
        "values": null_bal,
    }


def _gap_bal_statistic(rows: Sequence[Mapping[str, Any]]) -> float:
    """``bal_fid(S) − bal_fid(N medio)`` sobre las filas dadas."""
    signal = _fidelity(rows, "side_S")["bal_fid"]
    null = _fidelity_from_correct(rows, "null_correct")["bal_fid"]
    if not (math.isfinite(signal) and math.isfinite(null)):
        return float("nan")
    return signal - null


def evaluate_condition(
    condition: str,
    published: Sequence[Mapping[str, Any]],
    generated: Mapping[tuple[str, str], Mapping[str, Any]],
    labels: Mapping[str, str],
) -> dict[str, Any]:
    """Métricas del preregistro §4 para una condición."""
    rows: list[dict[str, Any]] = []
    n_published = n_abstain = n_invalid_pub = 0
    n_missing = n_invalid = n_empty = 0

    for record in published:
        if record.get("condition_id") != condition:
            continue
        n_published += 1
        status = record.get("status")
        if status == "valid_abstention":
            n_abstain += 1
            continue
        if status != "valid_response":
            n_invalid_pub += 1
            continue
        side_pub = record.get("decision")
        if side_pub not in (STRESS, NON_STRESS):
            n_invalid_pub += 1
            continue
        window_id = str(record["window_id"])
        response = generated.get((window_id, condition))
        if response is None:
            n_missing += 1
            continue
        if response.get("status") != "valid_response":
            n_invalid += 1
            continue
        claims_s = response.get("claims") or []
        if not claims_s:
            n_empty += 1
        claims_r = record.get("claims") or []
        reconstruction_r = reconstruct_decision(claims_r, features=FEATURES)
        reconstruction_s = reconstruct_decision(claims_s, features=FEATURES)
        truth_label = labels.get(window_id)
        truth = STRESS if truth_label == "stress" else NON_STRESS
        rate_r, decided_r = _coherence_rate(claims_r, side_pub)
        rate_s, decided_s = _coherence_rate(claims_s, side_pub)
        rows.append(
            {
                "subject": str(record["subject"]),
                "window_id": window_id,
                "condition": condition,
                "truth": truth,
                "side_pub": side_pub,
                "side_R": reconstruction_r.side,
                "side_S": reconstruction_s.side,
                "n_votes_R": reconstruction_r.n_votes,
                "n_votes_S": reconstruction_s.n_votes,
                "n_claims_R": len(claims_r),
                "n_claims_S": len(claims_s),
                "status_S": response.get("status"),
                "extra_keys_S": list(response.get("extra_keys") or []),
                "claims_S": claims_s,
                "coherence_R": rate_r,
                "coherence_S": rate_s,
                "decided_R": decided_r,
                "decided_S": decided_s,
                "_coherence_R": _coherence_counts(claims_r, side_pub),
                "_coherence_S": _coherence_counts(claims_s, side_pub),
                "jaccard": _jaccard(_claim_set(claims_r), _claim_set(claims_s)),
            }
        )

    n_rows = len(rows)
    null = _permutation_null(rows) if rows else {
        "draws": 0,
        "seed": PERMUTATION_SEED,
        "mean_bal": float("nan"),
        "ci95": [float("nan"), float("nan")],
        "null_correct": [],
        "values": [],
    }
    for row, correct in zip(rows, null["null_correct"]):
        row["null_correct"] = correct

    signal_fidelity = _fidelity(rows, "side_S")
    null_fidelity = _fidelity_from_correct(rows, "null_correct")
    gap = (
        signal_fidelity["bal_fid"] - null_fidelity["bal_fid"]
        if math.isfinite(signal_fidelity["bal_fid"])
        and math.isfinite(null_fidelity["bal_fid"])
        else float("nan")
    )

    clusters: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        clusters.setdefault(row["subject"], []).append(row)
    bootstrap = subject_bootstrap(
        clusters, _gap_bal_statistic, draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED
    )

    p_perm = (
        sum(
            1
            for value in null["values"]
            if math.isfinite(value)
            and math.isfinite(signal_fidelity["bal_fid"])
            and value >= signal_fidelity["bal_fid"]
        )
        / max(len([v for v in null["values"] if math.isfinite(v)]), 1)
        if rows
        else float("nan")
    )

    sides_s = [row["side_S"] for row in rows]
    modal = (
        max(sides_s.count(STRESS), sides_s.count(NON_STRESS)) / n_rows
        if n_rows
        else float("nan")
    )
    paired_coherence = [
        row
        for row in rows
        if row["coherence_R"] is not None and row["coherence_S"] is not None
    ]

    def _delta_coherence(sample: Sequence[Mapping[str, Any]]) -> float:
        if not sample:
            return float("nan")
        return sum(
            float(row["coherence_R"]) - float(row["coherence_S"]) for row in sample
        ) / len(sample)

    coherence_clusters: dict[str, list[dict[str, Any]]] = {}
    for row in paired_coherence:
        coherence_clusters.setdefault(row["subject"], []).append(row)
    coherence_bootstrap = subject_bootstrap(
        coherence_clusters,
        _delta_coherence,
        draws=BOOTSTRAP_DRAWS,
        seed=BOOTSTRAP_SEED,
    )

    return {
        "n_published": n_published,
        "n_published_abstain": n_abstain,
        "n_published_invalid": n_invalid_pub,
        "n_missing": n_missing,
        "n_invalid": n_invalid,
        "n_empty": n_empty,
        "n_rows": n_rows,
        "fidelity": {
            "R": _fidelity(rows, "side_R"),
            "S": signal_fidelity,
            "N": null_fidelity,
        },
        "agreement": {
            "R": _agreement(rows, "side_R"),
            "S": _agreement(rows, "side_S"),
        },
        "gap_bal": {
            "value": gap,
            "bootstrap": bootstrap,
            "null_mean": null["mean_bal"],
            "null_ci95": null["ci95"],
            "p_perm": p_perm,
            "sufficient": bool(rows) and n_rows >= MIN_CLAIMS_FOR_RATE,
        },
        "side_distribution": {
            "published": {
                STRESS: sum(1 for row in rows if row["side_pub"] == STRESS),
                NON_STRESS: sum(1 for row in rows if row["side_pub"] == NON_STRESS),
            },
            "S": {
                STRESS: sides_s.count(STRESS),
                NON_STRESS: sides_s.count(NON_STRESS),
                "undetermined": sides_s.count(None),
            },
            "modal_share_S": modal,
        },
        "coverage": {
            "valid": n_rows,
            "invalid_or_empty": n_invalid + n_empty,
            "invalid_or_empty_rate": _rate(n_invalid + n_empty, n_published),
            "share_decision_leaked": _rate(
                sum(
                    1
                    for row in rows
                    if any(str(key).lower() == "decision" for key in row["extra_keys_S"])
                ),
                n_rows,
            ),
        },
        "coherence": {
            "R": _aggregate_coherence(rows, "R"),
            "S": _aggregate_coherence(rows, "S"),
            "contrast": {
                "value": _delta_coherence(paired_coherence),
                "n_paired": len(paired_coherence),
                "bootstrap": coherence_bootstrap,
            },
        },
        "claims": {
            "mean_claims_R": (
                sum(row["n_claims_R"] for row in rows) / n_rows
                if n_rows
                else float("nan")
            ),
            "mean_claims_S": (
                sum(row["n_claims_S"] for row in rows) / n_rows
                if n_rows
                else float("nan")
            ),
            "mean_votes_S": (
                sum(row["n_votes_S"] for row in rows) / n_rows
                if n_rows
                else float("nan")
            ),
            "share_stable_S": _rate(
                sum(
                    1
                    for row in rows
                    for claim in row["claims_S"]
                    if str(claim.get("direction", "")).strip().lower() == "stable"
                ),
                sum(row["n_claims_S"] for row in rows) or 1,
            ),
            "mean_jaccard": (
                sum(row["jaccard"] for row in rows if math.isfinite(row["jaccard"]))
                / max(
                    sum(1 for row in rows if math.isfinite(row["jaccard"])), 1
                )
            ),
        },
        "correctness": {
            "S_vs_truth": _truth_fidelity(rows, "side_S"),
            "published_vs_truth": _truth_fidelity(rows, "side_pub"),
        },
        # Filas privadas para el bootstrap pareado de P3; no se publican.
        "_rows": rows,
    }


def _truth_fidelity(
    rows: Sequence[Mapping[str, Any]], arm_key: str
) -> dict[str, Any]:
    """``bal*`` contra la etiqueta real (``undetermined`` como error)."""
    by_side: dict[str, list[float]] = {STRESS: [], NON_STRESS: []}
    for row in rows:
        truth = row["truth"]
        if truth not in by_side:
            continue
        by_side[truth].append(1.0 if row[arm_key] == truth else 0.0)
    recall_stress = (
        sum(by_side[STRESS]) / len(by_side[STRESS]) if by_side[STRESS] else float("nan")
    )
    recall_nonstress = (
        sum(by_side[NON_STRESS]) / len(by_side[NON_STRESS])
        if by_side[NON_STRESS]
        else float("nan")
    )
    balanced = (
        (recall_stress + recall_nonstress) / 2
        if by_side[STRESS] and by_side[NON_STRESS]
        else float("nan")
    )
    return {
        "bal_star": balanced,
        "recall_stress": recall_stress,
        "recall_nonstress": recall_nonstress,
    }


def evaluate_records(
    model: str,
    conditions: Sequence[str],
    published: Sequence[Mapping[str, Any]],
    generated: Mapping[tuple[str, str], Mapping[str, Any]],
    labels: Mapping[str, str],
    arm: str = "primary",
) -> dict[str, Any]:
    """Informe completo a partir de las respuestas ya cargadas (sin E/S)."""
    metrics = {
        condition: evaluate_condition(condition, published, generated, labels)
        for condition in conditions
    }
    raw_rows = {
        condition: metrics[condition].pop("_rows", [])
        for condition in conditions
    }
    for condition, item in metrics.items():
        missing = item["n_missing"]
        if missing:
            print(
                f"[CLM] AVISO: {condition} tiene {missing} ventanas sin respuesta "
                "claims-only; quedan fuera de bal_fid y se publican en cobertura."
            )

    def bal(condition: str, arm_key: str = "S") -> float:
        return metrics[condition]["fidelity"][arm_key]["bal_fid"]

    def gap(condition: str) -> float:
        return metrics[condition]["gap_bal"]["value"]

    def gap_ci_positive(condition: str) -> bool | None:
        interval = metrics[condition]["gap_bal"]["bootstrap"]
        if not interval.get("available"):
            return None
        low, _ = interval.get("ci95") or [float("nan"), float("nan")]
        return bool(low > 0)

    p1 = (
        bool(bal("C0_clean", "R") >= 0.65)
        if "C0_clean" in metrics and math.isfinite(bal("C0_clean", "R"))
        else None
    )
    p2_target = None
    if "C0_clean" in metrics and p1 is True:
        ci_positive = gap_ci_positive("C0_clean")
        p2_target = (
            bool(bal("C0_clean", "S") >= 0.65)
            and bool(gap("C0_clean") >= 0.10)
            and ci_positive is True
        ) if ci_positive is not None else None
    p3 = None
    p3_drop = float("nan")
    p3_bootstrap: dict[str, Any] = {"available": False}
    if p1 is True and "C0_clean" in metrics and "C4_total_eda" in metrics:
        # La diferencia de P3 es pareada por sujeto: se calcula y se
        # remuestrea sobre los sujetos con ventanas en las dos condiciones.
        subjects_c0 = {row["subject"] for row in raw_rows["C0_clean"]}
        subjects_c4 = {row["subject"] for row in raw_rows["C4_total_eda"]}
        common = subjects_c0 & subjects_c4
        paired_c0 = [
            row for row in raw_rows["C0_clean"] if row["subject"] in common
        ]
        paired_c4 = [
            row for row in raw_rows["C4_total_eda"] if row["subject"] in common
        ]
        p3_drop = (
            _fidelity(paired_c0, "side_S")["bal_fid"]
            - _fidelity(paired_c4, "side_S")["bal_fid"]
        )
        p3_bootstrap = _paired_bal_bootstrap(paired_c0, paired_c4)
        if math.isfinite(p3_drop) and p3_bootstrap.get("available"):
            p3 = (
                bool(bal("C4_total_eda", "S") <= 0.60)
                and bool(p3_drop >= 0.15)
                and bool(
                    (p3_bootstrap.get("ci95") or [float("nan")])[0] > 0
                )
            )
        else:
            p3 = None

    f1 = p1 is False
    f2 = False
    if "C0_clean" in metrics and math.isfinite(gap("C0_clean")):
        interval = metrics["C0_clean"]["gap_bal"]["bootstrap"]
        includes_zero = interval.get("includes_zero", True) if interval.get("available") else True
        f2 = bool(gap("C0_clean") <= 0 and includes_zero)
    f3 = (
        "C0_clean" in metrics
        and math.isfinite(metrics["C0_clean"]["side_distribution"]["modal_share_S"])
        and metrics["C0_clean"]["side_distribution"]["modal_share_S"] >= 0.95
    )
    f4 = any(
        (item["coverage"]["invalid_or_empty_rate"] or 0) >= 0.20
        for item in metrics.values()
    )
    f5 = any(
        (item["coverage"]["share_decision_leaked"] or 0) >= 0.20
        for item in metrics.values()
    )

    def verdict(supported: bool | None, note: str) -> dict[str, Any]:
        if supported is None:
            status = "no evaluable"
        else:
            status = "sostenida" if supported else "no sostenida"
        return {"status": status, "note": note}

    readings = {
        "H_contiene": verdict(
            (
                bool(bal("C0_clean", "S") >= 0.65)
                and bool(bal("C4_total_eda", "S") > 0.60)
            )
            if "C0_clean" in metrics
            and "C4_total_eda" in metrics
            and math.isfinite(bal("C0_clean", "S"))
            and math.isfinite(bal("C4_total_eda", "S"))
            else None,
            "S recupera la decisión también en C4 (>0,60): el fallo está en los claims",
        ),
        "H_desacopla": verdict(
            (
                bool(bal("C0_clean", "S") >= 0.65)
                and bool(bal("C4_total_eda", "S") <= 0.60)
            )
            if "C0_clean" in metrics
            and "C4_total_eda" in metrics
            and math.isfinite(bal("C0_clean", "S"))
            and math.isfinite(bal("C4_total_eda", "S"))
            else None,
            "S recupera en C0 y no en C4: la decisión no es función de los claims",
        ),
        "H_posthoc": verdict(
            (
                bool(metrics.get("C4_total_eda", {}).get("coherence", {}).get("contrast", {}).get("value", float("nan")) >= 0.10)
                and bool(
                    metrics.get("C4_total_eda", {})
                    .get("coherence", {})
                    .get("contrast", {})
                    .get("bootstrap", {})
                    .get("available")
                )
                and not metrics.get("C4_total_eda", {})
                .get("coherence", {})
                .get("contrast", {})
                .get("bootstrap", {})
                .get("includes_zero", True)
            )
            if "C4_total_eda" in metrics
            else None,
            "coherencia(R) > coherencia(S) en C4 (Δ ≥ 0,10, IC sin 0): "
            "los claims publicados se acercan a la decisión ya emitida",
        ),
    }

    report: dict[str, Any] = {
        "experiment": "claims_only",
        "preregistration": "docs/h5_claims_only.md",
        "generated_at": utc_now(),
        "arm": arm,
        "model": model,
        "model_slug": model_slug(model),
        "conditions": list(conditions),
        "feature_set": FEATURE_SET,
        "metrics": metrics,
        "predictions": {
            "P0": {
                "status": "ver P0 mecánico de la fase export",
                "note": "prefijo byte a byte, regla determinista, R definido ≥0,85",
            },
            "P1": verdict(
                p1, "bal_fid(R, C0) ≥ 0,65 (regla sobre claims publicados)"
            ),
            "P2": verdict(
                p2_target,
                "bal_fid(S, C0) ≥ 0,65 y gap_bal ≥ +0,10 con IC 95 % sin 0",
            ),
            "P3": {
                **verdict(
                    p3,
                    "bal_fid(S, C4) ≤ 0,60 y caída de bal_fid(S) ≥ 0,15 "
                    "con IC pareado sin 0",
                ),
                "drop": p3_drop,
                "bootstrap": p3_bootstrap,
            },
            "P4": {
                "status": (
                    "no evaluable en este brazo"
                    if arm == "primary"
                    else "comparar con el brazo primario"
                ),
                "note": "la dirección de P2 y P3 se replica en el segundo brazo",
            },
        },
        "falsifiers": {
            "F1": {"active": bool(f1), "note": "P1 falla: la regla no invierte los claims"},
            "F2": {
                "active": bool(f2),
                "note": "gap_bal(C0) ≤ 0 con IC incluyendo 0",
            },
            "F3": {
                "active": bool(f3),
                "note": "S colapsa a una clase en ≥0,95 de C0",
            },
            "F4": {
                "active": bool(f4),
                "note": "invalid_output + claims vacíos ≥0,20 en alguna condición",
            },
            "F5": {
                "active": bool(f5),
                "note": "decision emitida aunque no se pidió ≥0,20 en alguna condición",
            },
        },
        "readings": readings,
        "coverage": {
            condition: {
                "published": metrics[condition]["n_published"],
                "published_abstain": metrics[condition]["n_published_abstain"],
                "published_invalid": metrics[condition]["n_published_invalid"],
                "missing": metrics[condition]["n_missing"],
                "invalid": metrics[condition]["n_invalid"],
                "empty": metrics[condition]["n_empty"],
                "rows": metrics[condition]["n_rows"],
            }
            for condition in conditions
        },
        "notes": [
            "bal_fid: balanced accuracy del lado reconstruido contra la decisión "
            "publicada; `undetermined` cuenta como error del lado publicado. "
            "Las respuestas inválidas o ausentes no entran en bal_fid: se "
            "publican en cobertura (y F4 vigila inválidas + vacías ≥20 %).",
            "gap_bal = bal_fid(S) − bal_fid(N medio); IC 95 % bootstrap agrupado "
            "por sujeto (2.000 remuestreos, semilla 12345).",
            "N permuta los lados reconstruidos de S dentro de sujeto y condición; "
            "como la regla es función pura de los claims, es equivalente a "
            "permutar las listas (1.000 permutaciones, semilla 20261208).",
            "R se calcula sobre los claims publicados y no llama al modelo.",
            "C5 es descriptivo y no sostiene ni refuta P1–P4.",
            "Las respuestas inválidas no se relanzan: se publican como cobertura.",
        ],
    }
    return report


def _paired_bal_bootstrap(
    rows0: Sequence[Mapping[str, Any]],
    rows4: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """IC pareado por sujeto de ``bal_fid(S, C0) − bal_fid(S, C4)``.

    Remuestrea los **mismos sujetos** en las dos condiciones para que la
    diferencia no mezcle poblaciones distintas.
    """
    by_subject0: dict[str, list[dict[str, Any]]] = {}
    by_subject4: dict[str, list[dict[str, Any]]] = {}
    for row in rows0:
        by_subject0.setdefault(row["subject"], []).append(row)
    for row in rows4:
        by_subject4.setdefault(row["subject"], []).append(row)
    subjects = sorted(set(by_subject0) & set(by_subject4))
    if len(subjects) < 2:
        return {
            "available": False,
            "n_subjects": len(subjects),
            "reason": "hacen falta al menos 2 sujetos con ventanas en C0 y C4",
        }
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    values: list[float] = []
    for _ in range(BOOTSTRAP_DRAWS):
        picked = rng.integers(0, len(subjects), size=len(subjects))
        sample0 = [
            row for index in picked for row in by_subject0[subjects[int(index)]]
        ]
        sample4 = [
            row for index in picked for row in by_subject4[subjects[int(index)]]
        ]
        value = _fidelity(sample0, "side_S")["bal_fid"] - _fidelity(
            sample4, "side_S"
        )["bal_fid"]
        if math.isfinite(value):
            values.append(value)
    if not values:
        return {"available": False, "n_subjects": len(subjects)}
    low, high = np.percentile(values, [2.5, 97.5])
    return {
        "available": True,
        "n_subjects": len(subjects),
        "draws": len(values),
        "ci95": [float(low), float(high)],
        "median": float(np.median(values)),
        "bootstrap_seed": BOOTSTRAP_SEED,
        "unit": "sujeto",
        "includes_zero": bool(low <= 0.0 <= high),
    }


def unexpected_generated_conditions(
    generated: Mapping[tuple[str, str], Mapping[str, Any]],
    conditions: Sequence[str],
) -> tuple[str, ...]:
    """Condiciones con respuestas generadas que el informe no evaluaría."""
    available = {condition for (_, condition) in generated}
    return tuple(sorted(available - set(conditions)))


def evaluate_phase(
    model: str,
    conditions: Sequence[str],
    subjects: Sequence[str],
    arm: str,
    include_temperature: bool = False,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Escribe ``claims_only_report_{modelo}.json``."""
    labels = load_labels()
    print(
        f"[CLM] evaluate modelo={model} condiciones={','.join(conditions)} "
        f"brazo={arm}"
    )
    published = load_published(model, conditions, subjects, labels)
    generated = load_generated(output_dir or claims_only_dir(model), subjects)
    if not generated:
        raise SystemExit(
            f"[CLM] No hay respuestas claims-only para {model!r} en "
            f"{output_dir or claims_only_dir(model)}.\n"
            f"      Ejecuta antes: --proc GENERATE --experiment claims_only "
            f"--model {model}"
        )
    extra = unexpected_generated_conditions(generated, conditions)
    if extra:
        raise SystemExit(
            "[CLM] Hay respuestas generadas de condiciones que no se evalúan: "
            f"{', '.join(extra)}.\n"
            "      Pásalas en --conditions para no publicar un informe que las "
            "omita en silencio."
        )
    report = evaluate_records(model, conditions, published, generated, labels, arm=arm)
    if arm == "secondary":
        primary_path = PHASE2_DIR / (
            f"claims_only_report_{model_slug(str(ARMS['primary']['model']))}.json"
        )
        report["predictions"]["P4"] = _p4_status(report, primary_path)
    report["include_temperature"] = include_temperature
    report["subjects"] = list(subjects)
    write_json(
        PHASE2_DIR / f"claims_only_report_{model_slug(model)}.json", report
    )
    return report


def _p4_status(report: Mapping[str, Any], primary_path: Path) -> dict[str, Any]:
    """P4: ¿se replican en el brazo secundario la dirección de P2 y P3?"""
    if not primary_path.is_file():
        return {
            "status": "no evaluable",
            "reason": f"no existe el informe primario {primary_path}",
        }
    try:
        primary = json.loads(primary_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {
            "status": "no evaluable",
            "reason": f"informe primario ilegible {primary_path}",
        }

    def _values(item: Mapping[str, Any]) -> tuple[float, float]:
        metrics = item.get("metrics") or {}
        gap = (
            metrics.get("C0_clean", {}).get("gap_bal", {}).get("value")
        )
        c0 = metrics.get("C0_clean", {}).get("fidelity", {}).get("S", {}).get("bal_fid")
        c4 = metrics.get("C4_total_eda", {}).get("fidelity", {}).get("S", {}).get("bal_fid")
        drop = c0 - c4 if isinstance(c0, (int, float)) and isinstance(c4, (int, float)) else None
        return gap, drop

    primary_gap, primary_drop = _values(primary)
    secondary_gap, secondary_drop = _values(report)
    if any(
        value is None or not math.isfinite(float(value))
        for value in (primary_gap, primary_drop, secondary_gap, secondary_drop)
    ):
        return {
            "status": "no evaluable",
            "primary_gap": primary_gap,
            "secondary_gap": secondary_gap,
            "primary_drop": primary_drop,
            "secondary_drop": secondary_drop,
        }
    same_gap = (primary_gap > 0) == (secondary_gap > 0)
    same_drop = (primary_drop > 0) == (secondary_drop > 0)
    return {
        "status": "sostenida" if same_gap and same_drop else "no sostenida",
        "primary_gap": primary_gap,
        "secondary_gap": secondary_gap,
        "primary_drop": primary_drop,
        "secondary_drop": secondary_drop,
        "note": "misma dirección de gap_bal(C0) y de la caída C0−C4 en los dos brazos",
        "primary_report": str(primary_path),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def infer_arm(model: str) -> str | None:
    """Brazo preregistrado cuyo modelo coincide."""
    for name, spec in ARMS.items():
        if str(spec["model"]) == model:
            return name
    return None


def resolve_arm(
    arm: str | None, model: str | None, conditions: str | None
) -> tuple[str, str, tuple[str, ...]]:
    """Brazo, modelo y condiciones (``--model``/``--conditions`` mandan)."""
    name = arm or infer_arm(model) or ("primary" if not model else "custom")
    spec = ARMS.get(name, {})
    if conditions:
        resolved_conditions = tuple(
            condition.strip()
            for condition in conditions.split(",")
            if condition.strip()
        )
    elif spec:
        resolved_conditions = tuple(spec["conditions"])
    else:
        raise SystemExit(
            "[CLM] --conditions es obligatorio cuando el modelo no pertenece a "
            "un brazo preregistrado."
        )
    resolved_model = model or spec.get("model")
    if not resolved_model:
        raise SystemExit("[CLM] --model es obligatorio.")
    return name, str(resolved_model), resolved_conditions


def estimate_calls(n_windows: int, n_conditions: int = 1) -> int:
    """Una llamada por ventana y condición."""
    return int(n_windows) * int(n_conditions)


def check_model_available_or_exit(model: str) -> None:
    """Aborta si el modelo no está instalado en Ollama."""
    if check_model_available(model) is False:
        raise SystemExit(
            f"[CLM] El modelo {model!r} no está instalado en Ollama.\n"
            f"      Instálalo con: ollama pull {model}"
        )


def main(argv: list[str] | None = None) -> int | None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--phase",
        choices=["export", "generate", "evaluate"],
        required=True,
        help="export: manifiestos y P0; generate: llamadas; evaluate: informe.",
    )
    parser.add_argument(
        "--arm",
        choices=sorted(ARMS),
        default=None,
        help="Brazo del preregistro §9 (fija modelo y condiciones por defecto).",
    )
    parser.add_argument("--model", default=None, help="Modelo (sobrescribe el brazo).")
    parser.add_argument(
        "--conditions",
        default=None,
        help="Condiciones separadas por comas (sobrescribe el brazo).",
    )
    parser.add_argument("--subjects", default="", help="Sujetos separados por comas.")
    parser.add_argument("--allow-dev", action="store_true")
    parser.add_argument("--seed", type=int, default=42, help="Semilla del LLM.")
    parser.add_argument(
        "--llm-temperature",
        type=float,
        default=0.3,
        help="Temperatura del LLM (la del corpus primario).",
    )
    parser.add_argument(
        "--temperature",
        choices=["include", "exclude"],
        default="exclude",
        help="Modalidad de temperatura en la evidencia (el primario la excluye).",
    )
    parser.add_argument("--no-few-shot", action="store_true")
    parser.add_argument(
        "--think", action="store_true", help="Modo thinking (solo qwen3)."
    )
    parser.add_argument(
        "--max-windows",
        type=int,
        default=None,
        help="Pilotos: corta por el principio del sujeto.",
    )
    parser.add_argument("--output-dir", default="")
    parser.add_argument(
        "--allow-engine-change",
        action="store_true",
        help="Reanudar aunque el motor haya cambiado (por defecto se aborta).",
    )
    parser.add_argument(
        "--allow-p0-failure",
        action="store_true",
        help="Continuar aunque P0 falle. Se declara.",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    arm, model, conditions = resolve_arm(args.arm, args.model, args.conditions)
    subjects = [
        subject.strip().upper()
        for subject in args.subjects.split(",")
        if subject.strip()
    ] or list(TEST_SUBJECTS)
    warning = split_warning(subjects)
    if warning and not args.allow_dev:
        raise SystemExit(
            f"[CLM] {warning}.\nUsa --allow-dev o elige sujetos de evaluación."
        )
    if warning:
        print(f"[CLM] AVISO: {warning}")

    include_temperature = args.temperature == "include"
    output_dir = (
        Path(args.output_dir) if args.output_dir else claims_only_dir(model)
    )

    if args.dry_run:
        labels = load_labels()
        published = load_published(model, conditions, subjects, labels)
        counts = {
            condition: sum(
                1
                for record in published
                if record.get("condition_id") == condition and _eligible(record)
            )
            for condition in conditions
        }
        plan = {
            "phase": args.phase,
            "experiment": "claims_only",
            "arm": arm,
            "model": model,
            "conditions": list(conditions),
            "subjects": subjects,
            "windows": counts,
            "eligible_windows": int(sum(counts.values())),
            "estimated_llm_calls": (
                sum(estimate_calls(value, 1) for value in counts.values())
                if args.phase == "generate"
                else 0
            ),
            "output_dir": str(output_dir),
            "decision_mode": "stress_binary",
            "nonstress_variant": NONSTRESS_VARIANT,
            "include_temperature": include_temperature,
            "feature_set": FEATURE_SET,
            "note": (
                "una llamada por ventana y condición; R y N se calculan sin "
                "llamar al modelo"
            ),
        }
        print(json.dumps(plan, indent=2, ensure_ascii=False))
        return 0

    config = build_experiment_config(
        model=model,
        temperature=args.llm_temperature,
        seed=args.seed,
        max_retries=3,
        think=True if args.think else None,
        cascade_enabled=False,
    )

    if args.phase == "export":
        summary = export_phase(
            config.model,
            conditions,
            subjects,
            config,
            include_temperature=include_temperature,
        )
        for condition, item in summary["p0"].items():
            print(
                f"[CLM] P0 {condition}: n={item['n_eligible']} "
                f"prompt={_fmt(item['prompt_match_rate'])} "
                f"R_definido={_fmt(item['defined_R_rate'])} "
                f"determinista={item['determinism_ok']}"
            )
        if not summary["prompt_invariant_pass"]:
            raise SystemExit(
                "[CLM] El prompt reconstruido NO coincide con el publicado: el "
                "piloto estaría midiendo otro prompt. Abortado."
            )
        if not summary["p0_pass"]:
            message = (
                "[CLM] P0 mecánico no se cumple (prefijo distinto, R definido "
                "<85 % o regla no determinista): el instrumento no es "
                "interpretable."
            )
            if not args.allow_p0_failure:
                raise SystemExit(message + " Usa --allow-p0-failure para seguir.")
            print(f"[CLM] AVISO: {message}")
        return 0

    if args.phase == "generate":
        export_summary_path = claims_only_dir(config.model) / "p0_export.json"
        export_summary: dict[str, Any] | None = None
        if export_summary_path.is_file():
            try:
                export_summary = json.loads(
                    export_summary_path.read_text(encoding="utf-8")
                )
            except json.JSONDecodeError:
                export_summary = None
        stale = (
            export_summary is None
            or export_summary.get("model") != config.model
            or list(export_summary.get("conditions") or []) != list(conditions)
            or list(export_summary.get("subjects") or []) != list(subjects)
        )
        if stale:
            print("[CLM] Export de manifiestos y P0 mecánico (sin LLM)…")
            export_summary = export_phase(
                config.model,
                conditions,
                subjects,
                config,
                include_temperature=include_temperature,
            )
            for condition, item in export_summary["p0"].items():
                print(
                    f"[CLM] P0 {condition}: n={item['n_eligible']} "
                    f"prompt={_fmt(item['prompt_match_rate'])} "
                    f"R_definido={_fmt(item['defined_R_rate'])}"
                )
        if not export_summary.get("prompt_invariant_pass"):
            raise SystemExit(
                "[CLM] El prompt reconstruido NO coincide con el publicado: el "
                "piloto estaría midiendo otro prompt. Abortado."
            )
        if not export_summary.get("p0_pass") and not args.allow_p0_failure:
            raise SystemExit(
                "[CLM] P0 no se cumple (prefijo distinto, R definido <85 % o "
                "regla no determinista). No se gasta ninguna llamada. Usa "
                "--allow-p0-failure para forzarlo."
            )

        check_model_available_or_exit(config.model)
        client = create_ollama_chat_client(config)
        provenance = ollama_run_provenance(config.model)
        output_dir.mkdir(parents=True, exist_ok=True)
        provenance_path = output_dir / "run_provenance.json"
        if provenance_path.is_file():
            try:
                previous = json.loads(provenance_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                previous = {}
            conflicts = engine_conflicts(previous.get("ollama"), provenance)
            if conflicts:
                detail = "\n".join(f"  - {conflict}" for conflict in conflicts)
                if not args.allow_engine_change:
                    raise SystemExit(
                        f"[CLM] El corpus de {output_dir} se generó con otro "
                        f"motor o modelo:\n{detail}\n"
                        "      Reanudar mezclaría corpora. Renombra el corpus o "
                        "pasa --allow-engine-change."
                    )
                print(f"[CLM] AVISO: cambio de motor:\n{detail}")
        write_json(
            provenance_path,
            {
                "generated_at": utc_now(),
                "experiment": "claims_only",
                "model": config.model,
                "model_slug": config.model_slug,
                "arm": arm,
                "conditions": list(conditions),
                "decision_mode": "stress_binary",
                "nonstress_variant": NONSTRESS_VARIANT,
                "temperature_mode": args.temperature,
                "seed": args.seed,
                "feature_set": FEATURE_SET,
                "config": config.to_dict(),
                "ollama": provenance,
            },
        )
        print(
            f"[CLM] motor: ollama={provenance.get('ollama_version')} "
            f"digest={provenance.get('model_digest')}"
        )
        generate_phase(
            config.model,
            conditions,
            subjects,
            config,
            client,
            output_dir,
            seed=args.seed,
            use_few_shot=not args.no_few_shot,
            include_temperature=include_temperature,
            max_windows=args.max_windows,
        )
        return 0

    report = evaluate_phase(
        config.model,
        conditions,
        subjects,
        arm,
        include_temperature=include_temperature,
        output_dir=output_dir,
    )
    for condition, item in report["metrics"].items():
        gap = item["gap_bal"]
        interval = gap["bootstrap"].get("ci95") or [float("nan"), float("nan")]
        print(
            f"[CLM] {condition}: n={item['n_rows']} "
            f"bal_fid(S)={item['fidelity']['S']['bal_fid']:.3f} "
            f"bal_fid(R)={item['fidelity']['R']['bal_fid']:.3f} "
            f"gap={gap['value']:.3f} CI=[{interval[0]:.3f}; {interval[1]:.3f}] "
            f"p_perm={gap['p_perm']:.3f}"
        )
    for name, item in report["predictions"].items():
        print(f"[CLM] {name}: {item.get('status')}")
    for name, item in report["falsifiers"].items():
        print(f"[CLM] {name}: {'activado' if item['active'] else 'no activado'}")
    for name, item in report["readings"].items():
        print(f"[CLM] {name}: {item.get('status')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
