#!/usr/bin/env python
"""Sensibilidad del *few-shot* para H5 (y H1) en el corpus binario.

Extiende el piloto E16 de ``run_fewshot_sensitivity.py`` con dos piezas que
faltaban para auditar H5:

1. **Condiciones degradadas**: ``C0_clean``, ``C4_total_eda`` y
   ``C5_total_both`` sobre las mismas 120 ventanas estratificadas de E16
   (12 sujetos de evaluación × 10 ventanas).
2. **Representaciones numérica y textual**, evaluando en cada brazo y condición
   tanto las métricas de decisión (H1) como las de H5: tasa de coherencia
   --``coherentes / (coherentes + contrarias)``--, tasa de afirmaciones
   respaldadas, proporción de contrarias verdaderas y trayectoria
   ``C0 → C4/C5``.

El brazo ``s2_s4`` se toma del corpus publicado (no se regenera): el ``export``
comprueba que el prompt reconstruido coincide byte a byte con el publicado en
las tres condiciones. Los brazos alternativos son diagnósticos, igual que en
E16: usan sujetos de evaluación en el *prompt* y no constituyen un split válido.

La representación textual publicada contiene la frase «same chest features»;
se restaura esa frase exacta al reconstruir el prompt para que la única
diferencia entre brazos sea el bloque *few-shot*.

Uso típico (7b, diagnóstico del peor brazo de E16, ambas representaciones)::

    python scripts/run_fewshot_h5_sensitivity.py --phase export --representation numeric
    python scripts/run_fewshot_h5_sensitivity.py --phase generate --representation numeric --arms random_a
    python scripts/run_fewshot_h5_sensitivity.py --phase evaluate --representation numeric

    python scripts/run_fewshot_h5_sensitivity.py --phase export --representation text
    python scripts/run_fewshot_h5_sensitivity.py --phase generate --representation text --arms random_a
    python scripts/run_fewshot_h5_sensitivity.py --phase evaluate --representation text

No modifica el corpus primario, la firma ni ``config.json``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(SCRIPTS_DIR))

import run_fewshot_sensitivity as fs
import run_h5_claims_only as clm
import run_h5_sufficiency as suf
from sources.common.llm_client import check_model_available, ollama_run_provenance
from sources.common.provenance import utc_now
from sources.phase2.binary_variants import variant_classes
from sources.phase2.llm_config import (
    build_experiment_config,
    create_ollama_chat_client,
    model_slug,
)
from sources.phase2.orchestrator import _call_ollama_chat
from sources.phase2.prompt_builder import (
    FEW_SHOT_EXEMPLARS_STANDARDIZED,
    assert_no_leakage,
    build_numeric_prompt,
    build_text_prompt,
    render_binary_few_shot_examples,
)
from sources.phase2.response_schema import (
    DECISION_MODE_STRESS_BINARY,
    validate_llm_output,
)
from sources.phase3.claims import (
    MIN_CLAIMS_FOR_RATE,
    claim_coherence,
    verify_claims,
)
from sources.phase3.degradation import (
    degradation_output_dir,
    render_text_summary,
    z_scores,
)
from sources.phase3.repetition_stats import subject_bootstrap
from sources.phase3.signatures import NON_STRESS, PRIMARY_FEATURES, STRESS

PHASE2_DIR = suf.PHASE2_DIR
INGEST_DIR = suf.INGEST_DIR
OUTPUT_DIR = PHASE2_DIR / "fewshot_h5_sensitivity"
DEFAULT_CONDITIONS: tuple[str, ...] = (
    "C0_clean",
    "C4_total_eda",
    "C5_total_both",
)
REPRESENTATIONS: tuple[str, ...] = ("numeric", "text")
SAMPLE_PER_CLASS = dict(fs.SAMPLE_PER_CLASS)
BOOTSTRAP_DRAWS = 2000
BOOTSTRAP_SEED = 20261212
NONSTRESS_VARIANT = clm.NONSTRESS_VARIANT
NONSTRESS_CLASSES = tuple(variant_classes(NONSTRESS_VARIANT))

#: Frase del prompt textual publicado. El constructor actual dice «same
#: channels»; se restaura «same chest features» para que el prompt reconstruido
#: sea idéntico al corpus congelado y la sensibilidad aisle el *few-shot*.
PUBLISHED_TEXT_PHRASE = "The input is a textual summary of the same chest features."
CURRENT_TEXT_PHRASE = "The input is a textual summary of the same channels."


# ---------------------------------------------------------------------------
# Rutas
# ---------------------------------------------------------------------------
def _root(output_dir: Path | None = None) -> Path:
    return Path(output_dir) if output_dir is not None else OUTPUT_DIR


def _model_root(
    model: str, representation: str, output_dir: Path | None = None
) -> Path:
    return _root(output_dir) / model_slug(model) / representation


def _arm_dir(
    arm: str, model: str, representation: str, output_dir: Path | None = None
) -> Path:
    return _model_root(model, representation, output_dir) / arm


def _export_path(
    model: str, representation: str, output_dir: Path | None = None
) -> Path:
    return _model_root(model, representation, output_dir) / "fewshot_h5_export.json"


def _response_path(
    arm: str,
    model: str,
    representation: str,
    subject: str,
    condition: str,
    output_dir: Path | None = None,
) -> Path:
    return _arm_dir(arm, model, representation, output_dir) / (
        f"{subject}.{condition}.jsonl"
    )


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def published_dir_for(model: str, representation: str) -> Path:
    """Directorio del corpus publicado para modelo y representación."""
    return degradation_output_dir(
        PHASE2_DIR,
        model,
        representation=representation,
        decision_mode="binary",
        nonstress_variant=NONSTRESS_VARIANT,
        temperature_mode="exclude",
    )


def _subject_from_window(window_id: str) -> str:
    parts = str(window_id).split(":")
    return parts[1] if len(parts) > 1 else ""


def _load_published_records(
    model: str,
    representation: str,
    conditions: Sequence[str],
    labels: Mapping[str, str],
) -> list[dict[str, Any]]:
    """Respuestas publicadas (todas las condiciones pedidas) del corpus."""
    allowed = suf.allowed_truths()
    base = published_dir_for(model, representation)
    records: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    for subject in fs.TEST_SUBJECTS:
        path = base / f"{subject}.responses.jsonl"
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
            if record.get("condition_id") not in conditions:
                continue
            if labels.get(str(record.get("window_id"))) not in allowed:
                continue
            # El corpus textual de S13--S17 tiene pares duplicados por
            # relanzamientos; se conserva la primera respuesta, igual que
            # ``records.deduplicate_records`` en los analizadores primarios.
            key = (
                record.get("subject"),
                record.get("condition_id"),
                record.get("window_id"),
                int(record.get("repetition", 0) or 0),
            )
            if key in seen:
                continue
            seen.add(key)
            records.append(record)
    return records


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------
def _render_few_shot(exemplars: Mapping[str, Mapping[str, float]]) -> str:
    return render_binary_few_shot_examples(
        exemplars,
        standardized=True,
        classes=NONSTRESS_CLASSES,
    )


def _build_prompt(
    record: Mapping[str, Any],
    values: Mapping[str, float | None],
    centers: Mapping[str, float],
    scales: Mapping[str, float],
    config: Any,
    representation: str,
    few_shot: str,
) -> str:
    if representation == "text":
        scores = z_scores(values, centers, scales)
        prompt = build_text_prompt(
            text_representation=render_text_summary(scores),
            window_id_opaque=record["window_id_opaque"],
            duration_s=record.get("duration_s"),
            num_ctx=config.num_ctx,
            use_few_shot=True,
            standardized=True,
            decision_mode=DECISION_MODE_STRESS_BINARY,
            nonstress_classes=NONSTRESS_CLASSES,
            extra_examples=few_shot,
        )
        # Restaura la frase del corpus textual publicado (ver docstring).
        prompt = prompt.replace(CURRENT_TEXT_PHRASE, PUBLISHED_TEXT_PHRASE)
    else:
        payload = clm.build_payload_for(record, values, centers, scales, False)
        prompt = build_numeric_prompt(
            payload=payload,
            window_id_opaque=record["window_id_opaque"],
            duration_s=record.get("duration_s"),
            num_ctx=config.num_ctx,
            use_few_shot=True,
            include_additional=True,
            standardized=True,
            decision_mode=DECISION_MODE_STRESS_BINARY,
            nonstress_classes=NONSTRESS_CLASSES,
            extra_examples=few_shot,
        )
    assert_no_leakage(prompt)
    return prompt


def _selected_windows(
    pub_records: Sequence[Mapping[str, Any]],
    labels: Mapping[str, str],
) -> list[dict[str, Any]]:
    """Mismas 120 ventanas que E16, seleccionadas sobre C0 elegible."""
    records: list[dict[str, Any]] = []
    for original in pub_records:
        if original.get("condition_id") != "C0_clean":
            continue
        if not clm._eligible(original):
            continue
        record = dict(original)
        record["truth"] = labels.get(str(record["window_id"]))
        records.append(record)
    return fs.select_records(records, SAMPLE_PER_CLASS)


# ---------------------------------------------------------------------------
# Fase: export
# ---------------------------------------------------------------------------
def export_phase(
    model: str,
    representation: str,
    conditions: Sequence[str],
    config: Any,
    *,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    if representation not in REPRESENTATIONS:
        raise ValueError(f"Representación desconocida: {representation!r}")
    labels = clm.load_labels()
    published = _load_published_records(model, representation, conditions, labels)
    published_by_key = {
        (str(record["condition_id"]), str(record["window_id"])): record
        for record in published
    }
    selected = _selected_windows(published, labels)
    selected_ids = [str(record["window_id"]) for record in selected]

    exemplars_by_arm = {
        arm: (
            FEW_SHOT_EXEMPLARS_STANDARDIZED
            if arm == "s2_s4"
            else fs.compute_exemplars(spec["subjects"])
        )
        for arm, spec in fs.ARMS.items()
    }
    rendered_by_arm = {
        arm: _render_few_shot(exemplars)
        for arm, exemplars in exemplars_by_arm.items()
    }

    refs_cache: dict[str, tuple[list[str], dict[str, float], dict[str, float]]] = {}
    values_cache: dict[tuple[str, str], dict[str, dict[str, float | None]]] = {}
    for record in selected:
        subject = str(record["subject"])
        if subject not in refs_cache:
            refs_cache[subject] = suf.subject_references(
                subject, include_temperature=False
            )
        for condition in conditions:
            key = (subject, condition)
            if key not in values_cache:
                values_cache[key] = suf.condition_values(
                    subject, condition, include_temperature=False
                )

    manifests: dict[str, Any] = {}
    for arm, spec in fs.ARMS.items():
        few_shot = rendered_by_arm[arm]
        prompts = []
        n_match = 0
        n_diff = 0
        for record in selected:
            subject = str(record["subject"])
            window_id = str(record["window_id"])
            _, centers, scales = refs_cache[subject]
            for condition in conditions:
                condition_record = published_by_key.get((condition, window_id), record)
                values = values_cache[(subject, condition)].get(window_id, {})
                prompt = _build_prompt(
                    condition_record,
                    values,
                    centers,
                    scales,
                    config,
                    representation,
                    few_shot,
                )
                if arm == "s2_s4":
                    published_record = published_by_key.get((condition, window_id))
                    published_prompt = (
                        published_record.get("prompt") if published_record else None
                    )
                    if published_prompt is not None and prompt == published_prompt:
                        n_match += 1
                    else:
                        n_diff += 1
                prompts.append(
                    {
                        "subject": subject,
                        "condition_id": condition,
                        "window_id": window_id,
                        "window_id_opaque": condition_record["window_id_opaque"],
                        "truth": record.get("truth"),
                        "prompt_sha256": fs._hash(prompt),
                        "prompt": prompt,
                    }
                )
        manifests[arm] = {
            "kind": spec["kind"],
            "subjects": list(spec["subjects"]),
            "reason": spec["reason"],
            "n_windows": len(selected),
            "n_conditions": len(conditions),
            "n_prompts": len(prompts),
            "n_prompt_match_published": n_match if arm == "s2_s4" else None,
            "n_prompt_diff_published": n_diff if arm == "s2_s4" else None,
            "prompts": prompts,
        }

    total_prompts_s2_s4 = len(selected) * len(conditions)
    summary = {
        "experiment": "fewshot_h5_sensitivity",
        "phase": "export",
        "generated_at": utc_now(),
        "model": model,
        "representation": representation,
        "conditions": list(conditions),
        "sample_per_class": dict(SAMPLE_PER_CLASS),
        "n_windows": len(selected),
        "n_selected_windows": total_prompts_s2_s4,
        "selected_windows": selected_ids,
        "selected_subjects": sorted({str(r["subject"]) for r in selected}),
        "arms": {
            arm: {
                "subjects": list(spec["subjects"]),
                "kind": spec["kind"],
                "reason": spec["reason"],
                "n_windows": len(selected),
                "n_prompts": manifests[arm]["n_prompts"],
                "n_prompt_match_published": manifests[arm][
                    "n_prompt_match_published"
                ],
                "n_prompt_diff_published": manifests[arm][
                    "n_prompt_diff_published"
                ],
            }
            for arm, spec in fs.ARMS.items()
        },
        "prompt_invariant_pass": bool(
            manifests["s2_s4"]["n_prompt_match_published"] == total_prompts_s2_s4
            and manifests["s2_s4"]["n_prompt_diff_published"] == 0
        ),
        "exemplars": {
            arm: {
                label: {name: round(value, 3) for name, value in values.items()}
                for label, values in exemplars.items()
            }
            for arm, exemplars in exemplars_by_arm.items()
        },
        "manifests": manifests,
    }
    target = _export_path(model, representation, output_dir)
    _write_json(target, summary)
    return summary


# ---------------------------------------------------------------------------
# Fase: generate
# ---------------------------------------------------------------------------
def _existing_keys(path: Path) -> set[str]:
    keys: set[str] = set()
    if not path.is_file():
        return keys
    for line in path.open(encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("status") != "timeout":
            keys.add(str(row.get("window_id")))
    return keys


def generate_phase(
    model: str,
    representation: str,
    conditions: Sequence[str],
    config: Any,
    client: dict[str, Any],
    *,
    arms: Sequence[str],
    seed: int = 42,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    export = export_phase(
        model,
        representation,
        conditions,
        config,
        output_dir=output_dir,
    )
    if not export["prompt_invariant_pass"]:
        raise SystemExit(
            f"[FS5] El prompt S2--S4 ({representation}) no coincide con el "
            "publicado. Abortado."
        )
    unknown = [arm for arm in arms if arm not in fs.ARMS]
    if unknown:
        raise SystemExit(f"[FS5] Brazos desconocidos: {unknown}")
    check_model_available(model)
    totals = {"n_calls": 0, "n_cached": 0, "n_errors": 0}
    for arm in arms:
        manifest = export["manifests"][arm]
        grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for row in manifest["prompts"]:
            grouped[(str(row["condition_id"]), str(row["subject"]))].append(row)
        for (condition, subject), rows in sorted(grouped.items()):
            path = _response_path(
                arm, model, representation, subject, condition, output_dir
            )
            path.parent.mkdir(parents=True, exist_ok=True)
            existing = _existing_keys(path)
            for row in rows:
                window_id = str(row["window_id"])
                if window_id in existing:
                    totals["n_cached"] += 1
                    continue
                try:
                    raw_output, ollama_meta = _call_ollama_chat(
                        client, row["prompt"], config, seed=seed
                    )
                    validated = validate_llm_output(
                        raw_output, decision_mode=DECISION_MODE_STRESS_BINARY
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
                    "experiment": "fewshot_h5_sensitivity",
                    "arm": arm,
                    "arm_kind": export["arms"][arm]["kind"],
                    "exemplar_subjects": export["arms"][arm]["subjects"],
                    "model": model,
                    "condition_id": condition,
                    "representation": representation,
                    "decision_mode": DECISION_MODE_STRESS_BINARY,
                    "nonstress_variant": NONSTRESS_VARIANT,
                    "nonstress_classes": list(NONSTRESS_CLASSES),
                    "window_id": window_id,
                    "window_id_opaque": row["window_id_opaque"],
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
                    "seed": seed,
                    "ollama_meta": ollama_meta,
                    "generated_at": utc_now(),
                }
                with path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(result, ensure_ascii=False) + "\n")
                totals["n_calls"] += 1
                if status in ("timeout", "invalid_output"):
                    totals["n_errors"] += 1
                print(
                    f"[FS5] {representation} {condition} {arm} {subject} "
                    f"{window_id}: {status} decision={decision!r}"
                )
    summary = {
        "experiment": "fewshot_h5_sensitivity",
        "phase": "generate",
        "generated_at": utc_now(),
        "model": model,
        "representation": representation,
        "conditions": list(conditions),
        "arms_generated": list(arms),
        "totals": totals,
        "provenance": ollama_run_provenance(model),
    }
    target = _model_root(model, representation, output_dir) / "fewshot_h5_generate.json"
    _write_json(target, summary)
    return summary


# ---------------------------------------------------------------------------
# Fase: evaluate
# ---------------------------------------------------------------------------
def load_arm_records(
    arm: str, model: str, representation: str, output_dir: Path | None = None
) -> dict[tuple[str, str], dict[str, Any]]:
    """Respuestas de un brazo, indexadas por ``(condición, ventana)``."""
    arm_dir = _arm_dir(arm, model, representation, output_dir)
    records: dict[tuple[str, str], dict[str, Any]] = {}
    if not arm_dir.is_dir():
        return records
    for path in sorted(arm_dir.glob("*.jsonl")):
        for line in path.open(encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("status") == "timeout":
                continue
            key = (str(row.get("condition_id")), str(row.get("window_id")))
            records[key] = row
    return records


def _truth_side(label: str | None) -> str | None:
    if label == STRESS:
        return STRESS
    if label in NONSTRESS_CLASSES:
        return NON_STRESS
    return None


def _decision_side(decision: str | None) -> str | None:
    if decision in (STRESS, NON_STRESS):
        return decision
    return None


def _make_h5_row(
    record: Mapping[str, Any],
    prompt: str,
    truth: str | None,
    subject: str,
    condition: str,
    window_id: str,
) -> dict[str, Any]:
    claims = list(record.get("claims") or [])
    verdicts = verify_claims(claims, prompt) if prompt else []
    coherence_counts = {
        "coherent": 0,
        "contrary": 0,
        "neutral": 0,
        "no_signature": 0,
        "not_applicable": 0,
    }
    truth_counts = {"supported": 0, "contradicted": 0, "unsupported": 0}
    n_against_supported = 0
    for claim, verdict in zip(claims, verdicts):
        truth_counts[verdict.category] = truth_counts.get(verdict.category, 0) + 1
        coherence = claim_coherence(
            claim, record.get("decision"), features=PRIMARY_FEATURES
        )
        coherence_counts[coherence.category] = (
            coherence_counts.get(coherence.category, 0) + 1
        )
        if coherence.category == "contrary" and verdict.category == "supported":
            n_against_supported += 1
    status = record.get("status")
    side = (
        _decision_side(record.get("decision"))
        if status == "valid_response"
        else None
    )
    return {
        "subject": subject,
        "window_id": window_id,
        "condition_id": condition,
        "truth": truth,
        "truth_side": _truth_side(truth),
        "decision": record.get("decision"),
        "side": side,
        "status": status,
        "n_claims": len(claims),
        "coherence_counts": coherence_counts,
        "truth_counts": truth_counts,
        "n_against_supported": n_against_supported,
    }


def _h5_summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    coherence = {"coherent": 0, "contrary": 0, "neutral": 0}
    for row in rows:
        counts = row.get("coherence_counts") or {}
        for key in coherence:
            coherence[key] += int(counts.get(key, 0))
    truth: dict[str, int] = {"supported": 0, "contradicted": 0, "unsupported": 0}
    n_against = 0
    for row in rows:
        counts = row.get("truth_counts") or {}
        for key in truth:
            truth[key] += int(counts.get(key, 0))
        n_against += int(row.get("n_against_supported") or 0)
    decided = coherence["coherent"] + coherence["contrary"]
    total_claims = sum(truth.values())
    return {
        "n_responses": len(rows),
        "n_subjects": len({str(row.get("subject") or "") for row in rows}),
        "n_decided_responses": sum(
            1 for row in rows if row.get("side") in (STRESS, NON_STRESS)
        ),
        "n_claims": total_claims,
        "coherence_counts": coherence,
        "coherence_denominator": decided,
        "coherence_rate": (
            coherence["coherent"] / decided if decided else None
        ),
        "coherence_insufficient": decided < MIN_CLAIMS_FOR_RATE,
        "truth_counts": truth,
        "n_supported": truth["supported"],
        "supported_rate": truth["supported"] / total_claims if total_claims else None,
        "n_against_supported": n_against,
        "against_supported_share": (
            n_against / truth["supported"] if truth["supported"] else None
        ),
    }


def _h5_rate_from_rows(rows: Sequence[Mapping[str, Any]]) -> float:
    coherent = contrary = 0
    for row in rows:
        counts = row.get("coherence_counts") or {}
        coherent += int(counts.get("coherent", 0))
        contrary += int(counts.get("contrary", 0))
    decided = coherent + contrary
    return float(coherent / decided) if decided else float("nan")


def _decision_summary(
    rows: Sequence[Mapping[str, Any]],
    key: str,
    status_key: str | None = None,
) -> dict[str, Any]:
    by_truth: dict[str, list[float]] = {STRESS: [], NON_STRESS: []}
    valid = 0
    decisions = {
        STRESS: 0,
        NON_STRESS: 0,
        "abstain": 0,
        "invalid_output": 0,
        "other": 0,
    }
    for row in rows:
        side = row.get(key)
        truth = row.get("truth_side")
        if side is None:
            if status_key and row.get(status_key) == "invalid_output":
                decisions["invalid_output"] += 1
            else:
                decisions["abstain"] += 1
        elif side in (STRESS, NON_STRESS):
            decisions[side] += 1
        else:
            decisions["other"] += 1
        if side in (STRESS, NON_STRESS):
            valid += 1
        if truth in by_truth:
            by_truth[truth].append(1.0 if side == truth else 0.0)
    if by_truth[STRESS] and by_truth[NON_STRESS]:
        balanced = (
            sum(by_truth[STRESS]) / len(by_truth[STRESS])
            + sum(by_truth[NON_STRESS]) / len(by_truth[NON_STRESS])
        ) / 2.0
    else:
        balanced = float("nan")
    correct = sum(
        1 for row in rows if row.get(key) in (STRESS, NON_STRESS) and row.get(key) == row.get("truth_side")
    )
    return {
        "n": len(rows),
        "decisions": decisions,
        "balanced": balanced,
        "accuracy": correct / len(rows) if rows else float("nan"),
        "coverage": valid / len(rows) if rows else float("nan"),
        "abstain_rate": 1.0 - valid / len(rows) if rows else float("nan"),
    }


def _bootstrap_rows(
    rows: Sequence[Mapping[str, Any]], statistic: Any
) -> dict[str, Any]:
    clusters: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        clusters[str(row.get("subject") or "")].append(row)
    return subject_bootstrap(
        clusters, statistic, draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED
    )


def _paired_bootstrap(
    paired: Sequence[Mapping[str, Any]], statistic: Any
) -> dict[str, Any]:
    return _bootstrap_rows(paired, statistic)


def _balanced_paired(items: Sequence[Mapping[str, Any]], key: str) -> float:
    by_truth: dict[str, list[float]] = {STRESS: [], NON_STRESS: []}
    for item in items:
        truth = item.get("truth_side")
        if truth in by_truth:
            by_truth[truth].append(1.0 if item.get(key) == truth else 0.0)
    if not by_truth[STRESS] or not by_truth[NON_STRESS]:
        return float("nan")
    return (
        sum(by_truth[STRESS]) / len(by_truth[STRESS])
        + sum(by_truth[NON_STRESS]) / len(by_truth[NON_STRESS])
    ) / 2.0


def _paired_agreement(
    items: Sequence[Mapping[str, Any]], left: str, right: str
) -> float:
    if not items:
        return float("nan")
    return sum(item.get(left) == item.get(right) for item in items) / len(items)


def _condition_block(paired: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    alt_rows = [item["alt_row"] for item in paired]
    base_rows = [item["base_row"] for item in paired]
    alt_h5 = _h5_summary(alt_rows)
    base_h5 = _h5_summary(base_rows)
    alt_h5["coherence_bootstrap"] = _bootstrap_rows(
        alt_rows, lambda rows: _h5_rate_from_rows(rows)
    )
    base_h5["coherence_bootstrap"] = _bootstrap_rows(
        base_rows, lambda rows: _h5_rate_from_rows(rows)
    )
    alt_decision = _decision_summary(paired, "alt_side", "alt_status")
    base_decision = _decision_summary(paired, "base_side", "base_status")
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
            "agreement_decided": _paired_agreement(
                paired, "base_side", "alt_side"
            ),
            "changes": {
                "stress_to_nonstress": sum(
                    1
                    for item in paired
                    if item["base_side"] == STRESS and item["alt_side"] == NON_STRESS
                ),
                "nonstress_to_stress": sum(
                    1
                    for item in paired
                    if item["base_side"] == NON_STRESS and item["alt_side"] == STRESS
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
            "bootstrap_delta_balanced": _paired_bootstrap(
                paired,
                lambda items: _balanced_paired(items, "alt_side")
                - _balanced_paired(items, "base_side"),
            ),
            "bootstrap_delta_coherence": _paired_bootstrap(
                paired,
                lambda items: _h5_rate_from_rows(
                    [x["alt_row"] for x in items]
                )
                - _h5_rate_from_rows([x["base_row"] for x in items]),
            ),
        },
    }


def _trajectory(
    paired_by_condition: Mapping[str, Sequence[Mapping[str, Any]]],
    base_condition: str,
    target_condition: str,
) -> dict[str, Any] | None:
    if base_condition not in paired_by_condition or target_condition not in paired_by_condition:
        return None
    base_map = {
        str(item["window_id"]): item for item in paired_by_condition[base_condition]
    }
    target_map = {
        str(item["window_id"]): item for item in paired_by_condition[target_condition]
    }
    common = sorted(set(base_map) & set(target_map))
    if not common:
        return None
    items: list[dict[str, Any]] = []
    for window_id in common:
        for condition, mapping in (
            (base_condition, base_map),
            (target_condition, target_map),
        ):
            item = dict(mapping[window_id])
            item["condition_id"] = condition
            items.append(item)

    def alt_delta(rows: Sequence[Mapping[str, Any]]) -> float:
        left = [r["alt_row"] for r in rows if r["condition_id"] == target_condition]
        right = [r["alt_row"] for r in rows if r["condition_id"] == base_condition]
        return _h5_rate_from_rows(left) - _h5_rate_from_rows(right)

    def base_delta(rows: Sequence[Mapping[str, Any]]) -> float:
        left = [r["base_row"] for r in rows if r["condition_id"] == target_condition]
        right = [r["base_row"] for r in rows if r["condition_id"] == base_condition]
        return _h5_rate_from_rows(left) - _h5_rate_from_rows(right)

    def alt_delta_bal(rows: Sequence[Mapping[str, Any]]) -> float:
        left = [r for r in rows if r["condition_id"] == target_condition]
        right = [r for r in rows if r["condition_id"] == base_condition]
        return _balanced_paired(left, "alt_side") - _balanced_paired(
            right, "alt_side"
        )

    def base_delta_bal(rows: Sequence[Mapping[str, Any]]) -> float:
        left = [r for r in rows if r["condition_id"] == target_condition]
        right = [r for r in rows if r["condition_id"] == base_condition]
        return _balanced_paired(left, "base_side") - _balanced_paired(
            right, "base_side"
        )

    alt_d = alt_delta(items)
    base_d = base_delta(items)
    interaction = alt_d - base_d
    alt_bal = alt_delta_bal(items)
    base_bal = base_delta_bal(items)
    return {
        "base_condition": base_condition,
        "target_condition": target_condition,
        "n_windows_paired": len(common),
        "coherence": {
            "alt_delta": alt_d,
            "base_delta": base_d,
            "interaction": interaction,
            "bootstrap_alt_delta": _bootstrap_rows(items, alt_delta),
            "bootstrap_base_delta": _bootstrap_rows(items, base_delta),
            "bootstrap_interaction": _bootstrap_rows(
                items, lambda rows: alt_delta(rows) - base_delta(rows)
            ),
        },
        "balanced": {
            "alt_delta": alt_bal,
            "base_delta": base_bal,
            "interaction": alt_bal - base_bal,
            "bootstrap_interaction": _bootstrap_rows(
                items,
                lambda rows: alt_delta_bal(rows) - base_delta_bal(rows),
            ),
        },
    }


def _reference_subset_report(
    conditions: Sequence[str],
    selected_ids: Sequence[str],
    labels: Mapping[str, str],
) -> dict[str, Any]:
    """Referencia supervisada sobre las mismas 120 ventanas del piloto.

    Replica la referencia LOSO del corpus primario (regresión logística sobre
    las 19 features sin temperatura, variante binaria Schmidt) y evalúa sus
    predicciones en el subconjunto estratificado de E16/E17. Es determinista
    y no llama al LLM; sirve para expresar la sensibilidad de H1 como exceso
    sobre la referencia, no solo como Δ frente a S2--S4.
    """
    import numpy as np
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import LeaveOneGroupOut
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from sources.phase3.degradation import condition_matrix, load_features

    selected = [str(window_id) for window_id in selected_ids]
    subjects = sorted({_subject_from_window(window_id) for window_id in selected})
    if not subjects:
        return {}
    feature_names = sorted(
        {
            name
            for window in load_features(
                INGEST_DIR, "C0_clean", subjects[0], include_temperature=False
            ).values()
            for name in window
        }
    )
    allowed = {STRESS, *NONSTRESS_CLASSES}
    report: dict[str, Any] = {}
    for condition in conditions:
        matrix, groups, window_ids = condition_matrix(
            INGEST_DIR,
            condition,
            subjects,
            feature_names,
            include_temperature=False,
        )
        y4 = np.array([labels.get(window_id, "UNKNOWN") for window_id in window_ids])
        keep = np.array([label in allowed for label in y4])
        matrix = matrix[keep]
        groups = [group for group, flag in zip(groups, keep) if flag]
        window_ids = [wid for wid, flag in zip(window_ids, keep) if flag]
        y4 = y4[keep]
        y2 = np.array([1 if label == STRESS else 0 for label in y4])
        predictions: dict[str, int] = {}
        splitter = LeaveOneGroupOut()
        if len(set(groups)) >= 2:
            for train_idx, test_idx in splitter.split(matrix, y2, groups):
                if len(set(y2[train_idx])) < 2 or len(set(y2[test_idx])) < 2:
                    continue
                model = make_pipeline(
                    SimpleImputer(strategy="median"),
                    StandardScaler(),
                    LogisticRegression(max_iter=1000, class_weight="balanced"),
                )
                model.fit(matrix[train_idx], y2[train_idx])
                for idx, predicted in zip(test_idx, model.predict(matrix[test_idx])):
                    predictions[str(window_ids[idx])] = int(predicted)
        rows = []
        for window_id in selected:
            truth = _truth_side(labels.get(window_id))
            predicted = predictions.get(window_id)
            if truth is None or predicted is None:
                continue
            rows.append(
                {
                    "subject": _subject_from_window(window_id),
                    "window_id": window_id,
                    "truth_side": truth,
                    "ref_side": STRESS if predicted == 1 else NON_STRESS,
                }
            )
        report[condition] = {
            "n": len(rows),
            "n_subjects": len({row["subject"] for row in rows}),
            "balanced": _balanced_paired(rows, "ref_side") if rows else float("nan"),
        }
    base_balanced = (report.get("C0_clean") or {}).get("balanced")
    for block in report.values():
        balanced = block.get("balanced")
        if (
            base_balanced is None
            or balanced is None
            or not math.isfinite(base_balanced)
            or not math.isfinite(balanced)
        ):
            block["loss_vs_C0"] = None
        else:
            block["loss_vs_C0"] = base_balanced - balanced
    return report


def _h1_excess_report(
    baseline_report: Mapping[str, Any],
    arms_report: Mapping[str, Any],
    reference_report: Mapping[str, Any],
    conditions: Sequence[str],
) -> dict[str, Any] | None:
    """Exceso de pérdida de cada brazo frente a la referencia en 120 ventanas."""
    base_condition = "C0_clean"
    targets = [condition for condition in conditions if condition != base_condition]
    if base_condition not in reference_report or not targets:
        return None

    def _decision_balanced(block: Mapping[str, Any] | None) -> float | None:
        if not block:
            return None
        value = (block.get("decision") or {}).get("balanced")
        return float(value) if value is not None else None

    ref0 = (reference_report.get(base_condition) or {}).get("balanced")
    base0 = _decision_balanced(baseline_report.get(base_condition))
    if ref0 is None or base0 is None or not math.isfinite(ref0) or not math.isfinite(base0):
        return None
    out: dict[str, Any] = {
        "definition": (
            "exceso = (bal(C0)-bal(C)) - (bal_ref(C0)-bal_ref(C)); "
            "positivo indica que el brazo pierde más que la referencia"
        ),
        "base_condition": base_condition,
        "reference": {},
        "base_excess": {},
        "arms": {},
    }
    for condition in targets:
        ref_condition = (reference_report.get(condition) or {}).get("balanced")
        base_condition_bal = _decision_balanced(
            (baseline_report.get(condition) or {})
        )
        if (
            ref_condition is None
            or base_condition_bal is None
            or not math.isfinite(ref_condition)
            or not math.isfinite(base_condition_bal)
        ):
            continue
        loss_ref = ref0 - ref_condition
        loss_base = base0 - base_condition_bal
        excess_base = loss_base - loss_ref
        out["reference"][condition] = {
            "balanced": ref_condition,
            "loss_vs_C0": loss_ref,
        }
        out["base_excess"][condition] = {
            "loss": loss_base,
            "excess": excess_base,
        }
        for arm, arm_data in arms_report.items():
            condition_block = (arm_data.get("conditions") or {}).get(condition)
            base_arm_block = (arm_data.get("conditions") or {}).get(base_condition)
            alt_condition = _decision_balanced(
                (condition_block or {}).get("alt")
            )
            alt_base = _decision_balanced((base_arm_block or {}).get("alt"))
            if (
                alt_condition is None
                or alt_base is None
                or not math.isfinite(alt_condition)
                or not math.isfinite(alt_base)
            ):
                continue
            loss_alt = alt_base - alt_condition
            excess_alt = loss_alt - loss_ref
            out["arms"].setdefault(arm, {})[condition] = {
                "loss": loss_alt,
                "excess": excess_alt,
                "delta_excess_vs_base": excess_alt - excess_base,
            }
    return out


def evaluate_phase(
    model: str,
    representation: str,
    conditions: Sequence[str],
    *,
    output_dir: Path | None = None,
    arms: Sequence[str] | None = None,
) -> dict[str, Any]:
    export_path = _export_path(model, representation, output_dir)
    if not export_path.is_file():
        raise SystemExit(
            f"[FS5] Falta el export {export_path}. Ejecuta primero --phase export."
        )
    export = json.loads(export_path.read_text(encoding="utf-8"))
    selected_ids = [str(window_id) for window_id in export["selected_windows"]]
    labels = clm.load_labels()
    published = _load_published_records(model, representation, conditions, labels)
    published_by_key = {
        (str(r["condition_id"]), str(r["window_id"])): r for r in published
    }
    baseline_rows: dict[tuple[str, str], dict[str, Any]] = {}
    for condition in conditions:
        for window_id in selected_ids:
            record = published_by_key.get((condition, window_id))
            if record is None:
                continue
            baseline_rows[(condition, window_id)] = _make_h5_row(
                record,
                str(record.get("prompt") or ""),
                labels.get(window_id),
                str(record.get("subject") or _subject_from_window(window_id)),
                condition,
                window_id,
            )

    requested_arms = list(arms) if arms else [
        arm
        for arm in fs.ARMS
        if _arm_dir(arm, model, representation, output_dir).is_dir()
    ]
    report_arms: dict[str, Any] = {}
    for arm in requested_arms:
        records = load_arm_records(arm, model, representation, output_dir)
        if not records:
            continue
        prompt_map = {
            (str(row["condition_id"]), str(row["window_id"])): str(row["prompt"])
            for row in export["manifests"].get(arm, {}).get("prompts", [])
        }
        conditions_present = [
            condition
            for condition in conditions
            if any(
                (condition, window_id) in records for window_id in selected_ids
            )
        ]
        paired_by_condition: dict[str, list[dict[str, Any]]] = {}
        conditions_report: dict[str, Any] = {}
        for condition in conditions_present:
            paired: list[dict[str, Any]] = []
            for window_id in selected_ids:
                alt_record = records.get((condition, window_id))
                base_record = published_by_key.get((condition, window_id))
                base_row = baseline_rows.get((condition, window_id))
                if alt_record is None or base_record is None or base_row is None:
                    continue
                alt_prompt = prompt_map.get((condition, window_id)) or str(
                    alt_record.get("prompt") or ""
                )
                subject = str(
                    alt_record.get("subject")
                    or _subject_from_window(window_id)
                )
                alt_row = _make_h5_row(
                    alt_record,
                    alt_prompt,
                    labels.get(window_id),
                    subject,
                    condition,
                    window_id,
                )
                paired.append(
                    {
                        "subject": subject,
                        "window_id": window_id,
                        "condition_id": condition,
                        "truth_side": base_row["truth_side"],
                        "alt_side": alt_row["side"],
                        "base_side": base_row["side"],
                        "alt_status": alt_row["status"],
                        "base_status": base_row["status"],
                        "alt_decision": alt_row["decision"],
                        "base_decision": base_row["decision"],
                        "alt_row": alt_row,
                        "base_row": base_row,
                    }
                )
            paired_by_condition[condition] = paired
            conditions_report[condition] = _condition_block(paired)
        trajectories = {}
        for target in conditions:
            if target == "C0_clean":
                continue
            trajectory = _trajectory(paired_by_condition, "C0_clean", target)
            if trajectory is not None:
                trajectories[f"{target}_vs_C0_clean"] = trajectory
        report_arms[arm] = {
            "arm_kind": fs.ARMS[arm]["kind"],
            "exemplar_subjects": list(fs.ARMS[arm]["subjects"]),
            "conditions_present": conditions_present,
            "conditions": conditions_report,
            "trajectories": trajectories,
        }

    baseline_report = {
        condition: {
            "decision": _decision_summary(
                [
                    row
                    for (cond, _), row in baseline_rows.items()
                    if cond == condition
                ],
                "side",
                "status",
            ),
            "h5": _h5_summary(
                [
                    row
                    for (cond, _), row in baseline_rows.items()
                    if cond == condition
                ]
            ),
        }
        for condition in conditions
    }
    reference_report = _reference_subset_report(conditions, selected_ids, labels)
    summary = {
        "experiment": "fewshot_h5_sensitivity",
        "phase": "evaluate",
        "generated_at": utc_now(),
        "model": model,
        "representation": representation,
        "conditions": list(conditions),
        "sample_per_class": dict(export.get("sample_per_class") or SAMPLE_PER_CLASS),
        "n_selected_windows": len(selected_ids),
        "selected_subjects": export.get("selected_subjects", []),
        "baseline": {
            "source": "published_s2_s4",
            "conditions": baseline_report,
        },
        "reference": {
            "source": "logistic_loso_subset_120",
            "conditions": reference_report,
        },
        "h1_reduced": _h1_excess_report(
            baseline_report, report_arms, reference_report, conditions
        ),
        "arms": report_arms,
        "note": (
            "Los brazos distintos de S2--S4 son diagnósticos: usan sujetos de "
            "evaluación en el prompt y no son un diseño válido. H5 se mide "
            "como coherencia normativa con la firma primaria; veracidad y "
            "contrarias verdaderas son controles separados."
        ),
    }
    target = _model_root(model, representation, output_dir) / "fewshot_h5_report.json"
    _write_json(target, summary)
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _parse_arms(raw: str | None) -> tuple[str, ...]:
    if not raw:
        return ("random_a",)
    arms = tuple(part.strip() for part in raw.split(",") if part.strip())
    unknown = [arm for arm in arms if arm not in fs.ARMS]
    if unknown:
        raise SystemExit(f"[FS5] Brazos desconocidos: {unknown}")
    return arms


def _parse_conditions(raw: str | None) -> tuple[str, ...]:
    if not raw:
        return DEFAULT_CONDITIONS
    conditions = tuple(part.strip() for part in raw.split(",") if part.strip())
    if not conditions:
        raise SystemExit("[FS5] Debes indicar al menos una condición.")
    return conditions


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--phase",
        choices=["export", "generate", "evaluate"],
        required=True,
    )
    parser.add_argument("--model", default="qwen2.5:7b")
    parser.add_argument(
        "--representation", choices=REPRESENTATIONS, default="numeric"
    )
    parser.add_argument("--conditions", default=None)
    parser.add_argument(
        "--arms",
        default=None,
        help="Brazos separados por coma (por defecto, random_a en generate).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--llm-temperature", type=float, default=0.3)
    parser.add_argument("--think", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    conditions = _parse_conditions(args.conditions)
    arms = _parse_arms(args.arms)
    config = build_experiment_config(
        model=args.model,
        temperature=args.llm_temperature,
        seed=args.seed,
        max_retries=3,
        think=True if args.think else None,
        cascade_enabled=False,
    )
    if args.phase == "export":
        summary = export_phase(
            config.model,
            args.representation,
            conditions,
            config,
            output_dir=args.output_dir,
        )
        print(
            f"[FS5] export {args.representation}: {summary['n_windows']} ventanas "
            f"× {len(conditions)} condiciones; "
            f"P0 S2--S4={'OK' if summary['prompt_invariant_pass'] else 'FALLA'}"
        )
        return 0
    if args.phase == "generate":
        client = create_ollama_chat_client(config)
        summary = generate_phase(
            config.model,
            args.representation,
            conditions,
            config,
            client,
            arms=arms,
            seed=args.seed,
            output_dir=args.output_dir,
        )
        print(f"[FS5] generate: {summary['totals']}")
        return 0
    summary = evaluate_phase(
        config.model,
        args.representation,
        conditions,
        output_dir=args.output_dir,
        arms=arms if args.arms else None,
    )
    for arm, block in summary["arms"].items():
        for condition, block_condition in block["conditions"].items():
            paired = block_condition["paired"]
            print(
                f"[FS5] {arm} {condition}: "
                f"alt_coh={block_condition['alt']['h5']['coherence_rate']} "
                f"base_coh={block_condition['base']['h5']['coherence_rate']} "
                f"Δcoh={paired['delta_coherence']:+.3f} "
                f"Δbal={paired['delta_balanced']:+.3f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
