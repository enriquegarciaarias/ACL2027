#!/usr/bin/env python
"""Contraste de orden claims -> decision (H5, E15).

Pregunta: si se piden primero las afirmaciones y después la decisión, ¿cambian
la decisión, su acierto o la coherencia entre afirmaciones y decisión?

El prompt publicado emite ``decision`` antes que ``claims``. Este runner
conserva el prefijo (tarea, few-shot, features y ventana) y cambia **solo** el
bloque de salida: primero ``claims`` y después ``decision``, ``confidence`` y
``reasoning``. No es el piloto claims-only: aquí el modelo sí decide, pero lo
hace después de escribir las afirmaciones.

Diseño (``docs/h5_order.md``):

- Brazos primarios: ``qwen2.5:7b`` y ``qwen3:14b``, representación numérica.
- Condiciones: ``C0_clean`` y ``C4_total_eda``.
- Una llamada por ventana elegible y condición, mismo seed y temperatura que el
  corpus primario.
- Evaluación: acuerdo y ``bal`` de la decisión, coherencia de los claims con la
  decisión propia y con la publicada, cambios de lado y reconstrucción por la
  regla de firma. El contraste es pareado por ventana y el IC se obtiene por
  bootstrap de sujetos.

Fases::

    python scripts/run_h5_order.py --phase export --arm primary
    python scripts/run_h5_order.py --phase generate --arm primary
    python scripts/run_h5_order.py --phase evaluate --arm primary
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(SCRIPTS_DIR))

import run_h5_claims_only as clm
import run_h5_sufficiency as suf
from sources.common.llm_client import check_model_available, ollama_run_provenance
from sources.common.provenance import engine_conflicts, sha256_file, utc_now
from sources.phase2.binary_variants import variant_classes
from sources.phase2.development_split import TEST_SUBJECTS, split_warning
from sources.phase2.llm_config import (
    build_experiment_config,
    create_ollama_chat_client,
    model_slug,
)
from sources.phase2.orchestrator import _call_ollama_chat
from sources.phase2.prompt_builder import (
    RESPONSE_MARKER,
    assert_no_leakage,
    build_claims_first_prompt,
    response_prefix,
)
from sources.phase2.response_schema import validate_llm_output
from sources.phase3.claims import (
    MIN_CLAIMS_FOR_RATE,
    coherence_side,
    reconstruct_decision,
)
from sources.phase3.repetition_stats import subject_bootstrap
from sources.phase3.signatures import FEATURE_SETS, NON_STRESS, STRESS

PHASE2_DIR = suf.PHASE2_DIR
INGEST_DIR = suf.INGEST_DIR
ORDER_DIR = PHASE2_DIR / "claims_first"

NONSTRESS_VARIANT = clm.NONSTRESS_VARIANT
FEATURE_SET = "primary"
FEATURES = FEATURE_SETS[FEATURE_SET]

#: Brazos del contraste. El secundario replica el diseño del piloto E14.
ARMS: dict[str, dict[str, Any]] = {
    "primary": {
        "model": "qwen2.5:7b",
        "conditions": ("C0_clean", "C4_total_eda"),
    },
    "secondary": {
        "model": "qwen3:14b",
        "conditions": ("C0_clean", "C4_total_eda"),
    },
}

BOOTSTRAP_DRAWS = 2000
BOOTSTRAP_SEED = 20261212


# ---------------------------------------------------------------------------
# Rutas y utilidades
# ---------------------------------------------------------------------------
def order_dir(model: str) -> Path:
    """Directorio aislado de las respuestas claims-first."""
    return ORDER_DIR / model_slug(model)


def _sha256_text(text: str) -> str:
    return sha256_file_text(text)


def sha256_file_text(text: str) -> str:
    import hashlib

    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _rate(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _fmt(value: Any) -> str:
    return "—" if value is None else f"{value:.3f}"


def resolve_arm(
    arm: str | None, model: str | None, conditions: str | None
) -> tuple[str, str, tuple[str, ...]]:
    """Brazo, modelo y condiciones (``--model``/``--conditions`` mandan)."""
    name = arm or clm.infer_arm(model) or ("primary" if not model else "custom")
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
            "[ORD] --conditions es obligatorio cuando el modelo no pertenece a "
            "un brazo preregistrado."
        )
    resolved_model = model or spec.get("model")
    if not resolved_model:
        raise SystemExit("[ORD] --model es obligatorio.")
    return name, str(resolved_model), resolved_conditions


def estimate_calls(n_windows: int, n_conditions: int = 1) -> int:
    return int(n_windows) * int(n_conditions)


def check_model_available_or_exit(model: str) -> None:
    if check_model_available(model) is False:
        raise SystemExit(
            f"[ORD] El modelo {model!r} no está instalado en Ollama.\n"
            f"      Instálalo con: ollama pull {model}"
        )


def _claims_before_decision(raw_output: str) -> bool | None:
    """¿Aparece la clave ``claims`` antes que ``decision`` en la salida cruda?"""
    claims = re.search(r'"claims"\s*:', raw_output)
    decision = re.search(r'"decision"\s*:', raw_output)
    if not claims or not decision:
        return None
    return claims.start() < decision.start()


# ---------------------------------------------------------------------------
# Fase: export
# ---------------------------------------------------------------------------
def export_phase(
    model: str,
    conditions: Sequence[str],
    subjects: Sequence[str],
    config: Any,
    include_temperature: bool = False,
) -> dict[str, Any]:
    """Manifiestos y P0 mecánico del contraste de orden (sin LLM)."""
    output = order_dir(model)
    output.mkdir(parents=True, exist_ok=True)
    labels = clm.load_labels()
    records = clm.load_published(model, conditions, subjects, labels)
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
            "prompt_order_ok": 0,
        }
        for condition in conditions
    }
    manifests: dict[str, list[dict[str, Any]]] = {subject: [] for subject in subjects}

    for record in records:
        subject = str(record["subject"])
        condition = str(record["condition_id"])
        counters = per_condition[condition]
        counters["n"] += 1
        if not clm._eligible(record):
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
        payload = clm.build_payload_for(
            record, values, centers, scales, include_temperature
        )
        rebuilt = clm.build_published_prompt(payload, record, config)
        counts_prompt = int(rebuilt == record.get("prompt"))
        counters["prompt_match"] += counts_prompt

        prompt = build_claims_first_prompt(
            rebuilt, nonstress_classes=variant_classes(NONSTRESS_VARIANT)
        )
        assert_no_leakage(prompt)
        response_block = prompt[prompt.find(RESPONSE_MARKER) :]
        order_ok = response_block.find('"claims"') < response_block.find('"decision"')
        counters["prompt_order_ok"] += int(order_ok)

        manifests[subject].append(
            {
                "subject": subject,
                "condition_id": condition,
                "window_id": record["window_id"],
                "window_id_opaque": record["window_id_opaque"],
                "published_status": record.get("status"),
                "published_decision": record.get("decision"),
                "n_claims_published": len(record.get("claims") or []),
                "prompt_match": rebuilt == record.get("prompt"),
                "prompt_order_ok": order_ok,
                "prompt_sha256": _sha256_text(rebuilt),
                "prefix_sha256": _sha256_text(response_prefix(rebuilt)),
                "claims_first_sha256": _sha256_text(prompt),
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
        order_rate = _rate(counters["prompt_order_ok"], n) if n else None
        p0[condition] = {
            **counters,
            "prompt_match_rate": prompt_rate,
            "prompt_order_rate": order_rate,
            "prompt_ok": bool(n) and prompt_rate == 1.0,
            "order_ok": bool(n) and order_rate == 1.0,
        }

    summary = {
        "experiment": "claims_first",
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
        "prompt_order_pass": all(item["order_ok"] for item in p0.values()),
        "features_sha256": features_sha,
        "manifests": {
            subject: str(output / f"{subject}.manifests.jsonl")
            for subject in subjects
        },
    }
    clm.write_json(output / "p0_export.json", summary)
    return summary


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
    """Genera una respuesta claims-first por ventana y condición del sujeto."""
    output_dir.mkdir(parents=True, exist_ok=True)
    responses_path = output_dir / f"{subject}.order.jsonl"
    existing, n_retry = clm.existing_windows(responses_path)
    if n_retry:
        print(f"[ORD] {subject}: {n_retry} timeouts se reintentarán.")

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
        if not clm._eligible(record):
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
        payload = clm.build_payload_for(
            record, values, centers, scales, include_temperature
        )
        published_prompt = clm.build_published_prompt(
            payload, record, config, use_few_shot=use_few_shot
        )
        if published_prompt != record.get("prompt"):
            raise SystemExit(
                f"[ORD] El prompt reconstruido de {subject} {window_id} "
                f"{condition} no coincide con el publicado. Abortado."
            )
        prompt = build_claims_first_prompt(
            published_prompt, nonstress_classes=variant_classes(NONSTRESS_VARIANT)
        )
        assert_no_leakage(prompt)

        try:
            raw_output, ollama_meta = _call_ollama_chat(
                client, prompt, config, seed=seed
            )
            validated = validate_llm_output(
                raw_output, decision_mode="stress_binary"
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
            "subject": subject,
            "split": "development" if subject in clm.DEV_SUBJECTS else "evaluation",
            "experiment": "claims_first",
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
            "decision": decision,
            "confidence": confidence,
            "claims": claims,
            "reasoning": reasoning,
            "claims_before_decision": _claims_before_decision(raw_output),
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
            f"[ORD] {subject} {window_id} {condition}: {status} "
            f"decision={decision!r} claims={len(claims)} "
            f"order={result['claims_before_decision']}"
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
    labels = clm.load_labels()
    by_subject: dict[str, list[dict[str, Any]]] = {subject: [] for subject in subjects}
    for record in clm.load_published(model, conditions, subjects, labels):
        by_subject[str(record["subject"])].append(record)

    totals = {
        "n_calls": 0,
        "n_cached": 0,
        "n_errors": 0,
        "n_skipped_not_eligible": 0,
    }
    summary: dict[str, Any] = {
        "experiment": "claims_first",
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
        print(f"[ORD] {subject}: {result}")
    summary["totals"] = totals
    clm.write_json(output_dir / "summary.json", summary)
    return summary


# ---------------------------------------------------------------------------
# Fase: evaluate
# ---------------------------------------------------------------------------
def load_generated(
    output_dir: Path, subjects: Sequence[str]
) -> dict[tuple[str, str], dict[str, Any]]:
    generated: dict[tuple[str, str], dict[str, Any]] = {}
    for subject in subjects:
        path = output_dir / f"{subject}.order.jsonl"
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


def _truth_side(label: str | None) -> str | None:
    if label == STRESS:
        return STRESS
    if label in variant_classes(NONSTRESS_VARIANT):
        return NON_STRESS
    return None


def _balanced(rows: Sequence[Mapping[str, Any]], decision_key: str) -> float:
    by_truth: dict[str, list[float]] = {STRESS: [], NON_STRESS: []}
    for row in rows:
        truth = row.get("truth_side")
        if truth not in by_truth:
            continue
        by_truth[truth].append(1.0 if row.get(decision_key) == truth else 0.0)
    if not by_truth[STRESS] or not by_truth[NON_STRESS]:
        return float("nan")
    return (
        sum(by_truth[STRESS]) / len(by_truth[STRESS])
        + sum(by_truth[NON_STRESS]) / len(by_truth[NON_STRESS])
    ) / 2.0


def _accuracy(rows: Sequence[Mapping[str, Any]], decision_key: str) -> float:
    if not rows:
        return float("nan")
    return sum(1 for row in rows if row.get(decision_key) == row.get("truth_side")) / len(
        rows
    )


def _coverage(rows: Sequence[Mapping[str, Any]], decision_key: str) -> float:
    if not rows:
        return float("nan")
    return sum(1 for row in rows if row.get(decision_key) in (STRESS, NON_STRESS)) / len(
        rows
    )


def _coherence_rate_metric(
    rows: Sequence[Mapping[str, Any]], key: str
) -> float:
    """Tasa de coherencia como ``float`` (``nan`` si no hay claims decididos)."""
    rate = _coherence_from_counts(rows, key)["rate"]
    return float("nan") if rate is None else float(rate)


def _coherence_from_counts(
    rows: Sequence[Mapping[str, Any]], key: str
) -> dict[str, Any]:
    totals = {
        "coherent": 0,
        "contrary": 0,
        "neutral": 0,
        "no_signature": 0,
        "not_applicable": 0,
    }
    for row in rows:
        counts = row.get(key) or {}
        for name, value in counts.items():
            totals[name] += int(value)
    decided = totals["coherent"] + totals["contrary"]
    return {
        "counts": totals,
        "rate": _rate(totals["coherent"], decided),
        "denominator": decided,
        "insufficient": decided < MIN_CLAIMS_FOR_RATE,
    }


def _decision_block(rows: Sequence[Mapping[str, Any]], decision_key: str) -> dict[str, Any]:
    counts = {STRESS: 0, NON_STRESS: 0, "abstain": 0, "other": 0}
    for row in rows:
        decision = row.get(decision_key)
        if decision in (STRESS, NON_STRESS):
            counts[decision] += 1
        elif decision == "abstain":
            counts["abstain"] += 1
        else:
            counts["other"] += 1
    return {
        "counts": counts,
        "stress_rate": _rate(counts[STRESS], len(rows)),
        "abstain_rate": _rate(counts["abstain"], len(rows)),
    }


def _bootstrap(
    rows: Sequence[Mapping[str, Any]], statistic: Any
) -> dict[str, Any]:
    clusters: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        clusters.setdefault(str(row["subject"]), []).append(row)
    return subject_bootstrap(
        clusters, statistic, draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED
    )


def _condition_block(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    order_vs_pub = sum(
        1 for row in rows if row.get("order_side") != row.get("published_side")
    )
    order_defined = sum(
        1 for row in rows if row.get("order_side") in (STRESS, NON_STRESS)
    )
    published_defined = sum(
        1 for row in rows if row.get("published_side") in (STRESS, NON_STRESS)
    )
    reconstruction_order = {
        "n_defined": sum(
            1
            for row in rows
            if row.get("reconstruction_order") in (STRESS, NON_STRESS)
        ),
        "agreement_with_order": _rate(
            sum(
                1
                for row in rows
                if row.get("reconstruction_order") == row.get("order_side")
            ),
            order_defined,
        ),
        "agreement_with_published": _rate(
            sum(
                1
                for row in rows
                if row.get("reconstruction_order") == row.get("published_side")
            ),
            published_defined,
        ),
    }
    return {
        "n": len(rows),
        "published": {
            "bal": _balanced(rows, "published_side"),
            "accuracy": _accuracy(rows, "published_side"),
            "coverage": _coverage(rows, "published_side"),
            "coherence": _coherence_from_counts(rows, "_coherence_published"),
            "decisions": _decision_block(rows, "published_decision"),
        },
        "claims_first": {
            "bal": _balanced(rows, "order_side"),
            "accuracy": _accuracy(rows, "order_side"),
            "coverage": _coverage(rows, "order_side"),
            "coherence_own": _coherence_from_counts(rows, "_coherence_order_own"),
            "coherence_vs_published": _coherence_from_counts(
                rows, "_coherence_order_published"
            ),
            "decisions": _decision_block(rows, "order_decision"),
            "claims_before_decision_rate": _rate(
                sum(1 for row in rows if row.get("claims_before_decision") is True),
                len(rows),
            ),
            "reconstruction": reconstruction_order,
        },
        "paired": {
            "n_side_change": order_vs_pub,
            "side_change_rate": _rate(order_vs_pub, len(rows)),
            "delta_bal": _balanced(rows, "order_side")
            - _balanced(rows, "published_side"),
            "delta_accuracy": _accuracy(rows, "order_side")
            - _accuracy(rows, "published_side"),
            "delta_coherence": (
                _coherence_rate_metric(rows, "_coherence_order_own")
                - _coherence_rate_metric(rows, "_coherence_published")
            ),
        },
    }


def evaluate_phase(
    model: str,
    conditions: Sequence[str],
    subjects: Sequence[str],
    output_dir: Path,
) -> dict[str, Any]:
    labels = clm.load_labels()
    published = {
        (str(record["window_id"]), str(record["condition_id"])): record
        for record in clm.load_published(model, conditions, subjects, labels)
        if clm._eligible(record)
    }
    generated = load_generated(output_dir, subjects)

    rows: list[dict[str, Any]] = []
    n_invalid = n_missing = 0
    for key, pub in published.items():
        gen = generated.get(key)
        if gen is None:
            n_missing += 1
            continue
        if gen.get("status") not in ("valid_response", "valid_abstention"):
            n_invalid += 1
            continue
        subject, condition = str(pub.get("subject")), key[1]
        truth = labels.get(key[0])
        truth_side = _truth_side(truth)
        if truth_side is None:
            continue
        published_side = coherence_side(pub.get("decision"))
        order_side = coherence_side(gen.get("decision"))
        published_claims = pub.get("claims") or []
        order_claims = gen.get("claims") or []
        reconstruction = reconstruct_decision(order_claims, features=FEATURES)
        row = {
            "subject": subject,
            "condition_id": condition,
            "window_id": key[0],
            "truth": truth,
            "truth_side": truth_side,
            "published_decision": pub.get("decision"),
            "published_side": published_side,
            "order_decision": gen.get("decision"),
            "order_side": order_side,
            "claims_before_decision": gen.get("claims_before_decision"),
            "reconstruction_order": reconstruction.side,
            "_coherence_published": clm._coherence_counts(
                published_claims, published_side
            ),
            "_coherence_order_own": clm._coherence_counts(order_claims, order_side),
            "_coherence_order_published": clm._coherence_counts(
                order_claims, published_side
            ),
        }
        rows.append(row)

    by_condition: dict[str, list[dict[str, Any]]] = {
        condition: [row for row in rows if row["condition_id"] == condition]
        for condition in conditions
    }
    report: dict[str, Any] = {
        "experiment": "claims_first",
        "phase": "evaluate",
        "generated_at": utc_now(),
        "model": model,
        "model_slug": model_slug(model),
        "conditions": list(conditions),
        "subjects": list(subjects),
        "n_published": len(published),
        "n_generated": len(generated),
        "n_rows": len(rows),
        "n_missing": n_missing,
        "n_invalid": n_invalid,
        "per_condition": {
            condition: _condition_block(items)
            for condition, items in by_condition.items()
        },
        "pooled": _condition_block(rows),
        "bootstrap": {
            "delta_bal": _bootstrap(
                rows,
                lambda items: _balanced(items, "order_side")
                - _balanced(items, "published_side"),
            ),
            "delta_accuracy": _bootstrap(
                rows,
                lambda items: _accuracy(items, "order_side")
                - _accuracy(items, "published_side"),
            ),
            "delta_coherence": _bootstrap(
                rows,
                lambda items: _coherence_rate_metric(
                    items, "_coherence_order_own"
                )
                - _coherence_rate_metric(items, "_coherence_published"),
            ),
        },
    }
    clm.write_json(output_dir / "claims_first_report.json", report)
    rows_path = output_dir / "claims_first_rows.jsonl"
    with rows_path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int | None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--phase", choices=["export", "generate", "evaluate"], required=True
    )
    parser.add_argument("--arm", choices=sorted(ARMS), default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--conditions", default=None)
    parser.add_argument("--subjects", default="")
    parser.add_argument("--allow-dev", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--llm-temperature", type=float, default=0.3)
    parser.add_argument(
        "--temperature", choices=["include", "exclude"], default="exclude"
    )
    parser.add_argument("--no-few-shot", action="store_true")
    parser.add_argument("--think", action="store_true")
    parser.add_argument("--max-windows", type=int, default=None)
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--allow-engine-change", action="store_true")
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
            f"[ORD] {warning}.\nUsa --allow-dev o elige sujetos de evaluación."
        )
    if warning:
        print(f"[ORD] AVISO: {warning}")

    include_temperature = args.temperature == "include"
    output_dir = Path(args.output_dir) if args.output_dir else order_dir(model)

    if args.dry_run:
        labels = clm.load_labels()
        published = clm.load_published(model, conditions, subjects, labels)
        counts = {
            condition: sum(
                1
                for record in published
                if record.get("condition_id") == condition
                and clm._eligible(record)
            )
            for condition in conditions
        }
        plan = {
            "phase": args.phase,
            "experiment": "claims_first",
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
                "una llamada por ventana y condición; primer bloque de salida "
                "claims, después decision"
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
                f"[ORD] P0 {condition}: n={item['n_eligible']} "
                f"prompt={_fmt(item['prompt_match_rate'])} "
                f"order={_fmt(item['prompt_order_rate'])}"
            )
        if not summary["prompt_invariant_pass"]:
            raise SystemExit(
                "[ORD] El prompt reconstruido NO coincide con el publicado: "
                "el contraste estaría midiendo otro input. Abortado."
            )
        if not summary["prompt_order_pass"]:
            raise SystemExit(
                "[ORD] El prompt claims-first no tiene claims antes de decision. "
                "Abortado."
            )
        return 0

    if args.phase == "generate":
        export_summary_path = output_dir / "p0_export.json"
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
            print("[ORD] Export de manifiestos y P0 mecánico (sin LLM)…")
            export_summary = export_phase(
                config.model,
                conditions,
                subjects,
                config,
                include_temperature=include_temperature,
            )
        if not export_summary.get("prompt_invariant_pass") or not export_summary.get(
            "prompt_order_pass"
        ):
            raise SystemExit(
                "[ORD] P0 no se cumple (prompt distinto o claims-first mal "
                "ordenado). No se gasta ninguna llamada."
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
                        f"[ORD] El corpus de {output_dir} se generó con otro "
                        f"motor o modelo:\n{detail}\n"
                        "      Reanudar mezclaría corpora. Renombra el corpus o "
                        "pasa --allow-engine-change."
                    )
                print(f"[ORD] AVISO: cambio de motor:\n{detail}")
        clm.write_json(
            provenance_path,
            {
                "generated_at": utc_now(),
                "experiment": "claims_first",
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
            f"[ORD] motor: ollama={provenance.get('ollama_version')} "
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

    report = evaluate_phase(config.model, conditions, subjects, output_dir)
    pooled = report["pooled"]
    print(
        f"[ORD] {report['model']}: n={report['n_rows']} "
        f"Δbal={_fmt(pooled['paired']['delta_bal'])} "
        f"Δcoh={_fmt(pooled['paired']['delta_coherence'])} "
        f"flips={pooled['paired']['n_side_change']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
