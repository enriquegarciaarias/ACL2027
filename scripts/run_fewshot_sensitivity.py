#!/usr/bin/env python
"""Sensibilidad del *few-shot* a la elección de sujetos de desarrollo.

Motivación (revisión externa, 2026-12-12): el prompt incluye tres ejemplos
resueltos, uno por clase, calculados con las medianas de S2--S4. Tres ejemplos
pueden no estabilizar la política del modelo y el paper no reportaba qué
cambiaría con otros sujetos. Este runner hace dos cosas, separadas:

1. **Auditoría de los estadísticos** (``export``, sin LLM): recalcula los
   ejemplares con todos los triples posibles de sujetos (455) y con dos
   triples aleatorios fijos, y comprueba que el prompt publicado se reconstruye
   byte a byte para el brazo S2--S4.
2. **Piloto de decisiones** (``generate``/``evaluate``): repite una muestra
   estratificada de ventanas de evaluación con cada conjunto de ejemplares y
   mide acuerdo, cambio de ``balanced accuracy``, cobertura y abstención.

Los brazos con sujetos de evaluación (S5--S7 y los aleatorios) **no son un
diseño válido**: introducen estadísticos de evaluación en el prompt. Se usan
solo como perturbación de sensibilidad, tal como pide el revisor, y se marcan
como ``diagnostic`` en todas las salidas. El brazo S2--S4 es el único que
reproduce el prompt publicado.

Fases::

    python scripts/run_fewshot_sensitivity.py --phase export
    python scripts/run_fewshot_sensitivity.py --phase generate --limit 120
    python scripts/run_fewshot_sensitivity.py --phase evaluate

El piloto no cambia el veredicto de H1/H5 ni el corpus primario. No toca
``config.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(SCRIPTS_DIR))

import numpy as np

import run_h5_claims_only as clm
import run_h5_order as order
import run_h5_sufficiency as suf
from sources.common.llm_client import check_model_available, ollama_run_provenance
from sources.common.provenance import utc_now
from sources.phase2.binary_variants import variant_classes
from sources.phase2.development_split import ALL_SUBJECTS, DEV_SUBJECTS, TEST_SUBJECTS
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
    render_binary_few_shot_examples,
)
from sources.phase2.response_schema import DECISION_MODE_STRESS_BINARY, validate_llm_output
from sources.phase3.degradation import z_scores
from sources.phase3.repetition_stats import subject_bootstrap
from sources.phase3.signatures import NON_STRESS, STRESS

PHASE2_DIR = suf.PHASE2_DIR
OUTPUT_DIR = PHASE2_DIR / "fewshot_sensitivity"
CONDITION = "C0_clean"
NONSTRESS_VARIANT = clm.NONSTRESS_VARIANT
NONSTRESS_CLASSES = tuple(variant_classes(NONSTRESS_VARIANT))

#: Cinco features que aparecen en los ejemplos del prompt.
EXEMPLAR_FEATURES: tuple[str, ...] = (
    "ecg_hr_bpm",
    "ecg_rmssd_ms",
    "eda_mean_us",
    "eda_scr_count",
    "resp_rate_bpm",
)

#: Brazos de sensibilidad. El primero reproduce el prompt publicado; los demás
#: son diagnósticos y se marcan como tales.
RANDOM_SEED = 20261212
_RANDOM = random.Random(RANDOM_SEED)
_RANDOM_TRIPLES = [
    tuple(sorted(_RANDOM.sample(sorted(ALL_SUBJECTS), 3))) for _ in range(2)
]
ARMS: dict[str, dict[str, Any]] = {
    "s2_s4": {
        "subjects": tuple(DEV_SUBJECTS),
        "kind": "published",
        "reason": "prompt publicado (S2--S4)",
    },
    "s5_s7": {
        "subjects": ("S5", "S6", "S7"),
        "kind": "diagnostic",
        "reason": "todos los ejemplares vienen de evaluación",
    },
    "random_a": {
        "subjects": _RANDOM_TRIPLES[0],
        "kind": "diagnostic",
        "reason": "triple aleatorio fijo de los 15 sujetos",
    },
    "random_b": {
        "subjects": _RANDOM_TRIPLES[1],
        "kind": "diagnostic",
        "reason": "segundo triple aleatorio fijo de los 15 sujetos",
    },
}

#: Muestra por sujeto: 4 estrés, 4 baseline y 2 amusement = 10.
SAMPLE_PER_CLASS = {"stress": 4, "baseline": 4, "amusement": 2}
BOOTSTRAP_DRAWS = 2000
BOOTSTRAP_SEED = 20261212


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------
def _hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _fmt(value: Any) -> str:
    return "—" if value is None else f"{value:.3f}"


def _arm_dir(arm: str, model: str, output_dir: Path | None = None) -> Path:
    base = output_dir or OUTPUT_DIR
    return base / model_slug(model) / arm


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


@lru_cache(maxsize=None)
def compute_exemplars(subjects: Sequence[str]) -> dict[str, dict[str, float]]:
    """Medianas por clase en z intra-sujeto para un triple de sujetos.

    Se usa la misma referencia que el prompt: mediana e IQR de las ventanas
    limpias ``C0`` de cada sujeto, con recorte a ±3. Después se agregan
    las ventanas de los sujetos del triple y se toma la mediana por clase.
    La función está cacheada porque la auditoría recorre los 455 triples.
    """
    labels = suf.load_labels()
    by_class: dict[str, dict[str, list[float]]] = {
        label: {name: [] for name in EXEMPLAR_FEATURES}
        for label in ("baseline", "stress", "amusement", "meditation")
    }
    for subject in subjects:
        clean = suf.condition_values(subject, CONDITION, include_temperature=False)
        _, centers, scales = suf.subject_references(subject, include_temperature=False)
        for window_id, values in clean.items():
            label = labels.get(window_id)
            if label not in by_class:
                continue
            scores = z_scores(values, centers, scales)
            for name in EXEMPLAR_FEATURES:
                value = scores.get(name)
                if value is not None and math.isfinite(float(value)):
                    by_class[label][name].append(float(value))
    exemplars: dict[str, dict[str, float]] = {}
    for label, features in by_class.items():
        exemplars[label] = {}
        for name, values in features.items():
            exemplars[label][name] = (
                float(np.median(values)) if values else float("nan")
            )
    return exemplars


def exemplar_audit() -> dict[str, Any]:
    """Sensibilidad de los estadísticos a todos los triples posibles."""
    from itertools import combinations

    base = compute_exemplars(DEV_SUBJECTS)
    triples = list(combinations(sorted(ALL_SUBJECTS), 3))
    audit: dict[str, Any] = {
        "n_triples": len(triples),
        "features": list(EXEMPLAR_FEATURES),
        "published": {
            label: {name: round(value, 3) for name, value in values.items()}
            for label, values in base.items()
        },
        "range_by_class_feature": {},
        "stress_separation": {},
    }
    values_by_key: dict[tuple[str, str], list[float]] = defaultdict(list)
    for triple in triples:
        exemplars = compute_exemplars(triple)
        for label in ("baseline", "stress", "amusement"):
            for name in EXEMPLAR_FEATURES:
                value = exemplars[label][name]
                if math.isfinite(value):
                    values_by_key[(label, name)].append(value)
    for (label, name), values in sorted(values_by_key.items()):
        array = np.asarray(values, dtype=float)
        audit["range_by_class_feature"][f"{label}.{name}"] = {
            "min": float(array.min()),
            "p05": float(np.percentile(array, 5)),
            "median": float(np.median(array)),
            "p95": float(np.percentile(array, 95)),
            "max": float(array.max()),
        }
    for name in ("ecg_hr_bpm", "eda_mean_us", "eda_scr_count"):
        separations: list[float] = []
        for triple in triples:
            exemplars = compute_exemplars(triple)
            separations.append(
                exemplars["stress"][name]
                - max(exemplars["baseline"][name], exemplars["amusement"][name])
            )
        array = np.asarray(separations, dtype=float)
        audit["stress_separation"][name] = {
            "min": float(array.min()),
            "p05": float(np.percentile(array, 5)),
            "median": float(np.median(array)),
            "p95": float(np.percentile(array, 95)),
            "max": float(array.max()),
            "n_nonpositive": int(np.sum(array <= 0)),
            "n": int(array.size),
        }
    audit["arms"] = {
        arm: {"subjects": list(spec["subjects"]), "kind": spec["kind"]}
        for arm, spec in ARMS.items()
    }
    return audit


def select_records(
    records: Sequence[Mapping[str, Any]], per_class: Mapping[str, int]
) -> list[dict[str, Any]]:
    """Muestra determinista por sujeto y clase, ordenada por hash.

    Se ordena por ``sha256(subject|window)`` para no elegir siempre las primeras
    ventanas de cada condición, que estarían sesgadas hacia el inicio del bloque.
    """
    grouped: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[(str(record["subject"]), str(record.get("truth")))].append(record)
    selected: list[dict[str, Any]] = []
    for (subject, truth), items in sorted(grouped.items()):
        wanted = int(per_class.get(truth, 0))
        ranked = sorted(items, key=lambda row: _hash(f"{subject}|{row['window_id']}"))
        selected.extend(dict(row) for row in ranked[:wanted])
    return sorted(selected, key=lambda row: (row["subject"], row["window_id"]))


def build_prompt_for_arm(
    payload: Mapping[str, Any],
    record: Mapping[str, Any],
    config: Any,
    arm: str,
    exemplars: Mapping[str, Mapping[str, float]],
) -> str:
    """Prompt idéntico al publicado salvo el bloque de ejemplos."""
    if arm == "s2_s4":
        few_shot = render_binary_few_shot_examples(
            FEW_SHOT_EXEMPLARS_STANDARDIZED,
            standardized=True,
            classes=NONSTRESS_CLASSES,
        )
    else:
        few_shot = render_binary_few_shot_examples(
            exemplars,
            standardized=True,
            classes=NONSTRESS_CLASSES,
        )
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


# ---------------------------------------------------------------------------
# Fase: export
# ---------------------------------------------------------------------------
def export_phase(
    model: str,
    config: Any,
    *,
    per_class: Mapping[str, int],
    output_dir: Path | None = None,
) -> dict[str, Any]:
    labels = clm.load_labels()
    records = clm.load_published(model, (CONDITION,), TEST_SUBJECTS, labels)
    records = [record for record in records if clm._eligible(record)]
    for record in records:
        record["truth"] = labels.get(str(record["window_id"]))
    selected = select_records(records, per_class)
    exemplars_by_arm = {
        arm: (
            FEW_SHOT_EXEMPLARS_STANDARDIZED
            if arm == "s2_s4"
            else compute_exemplars(spec["subjects"])
        )
        for arm, spec in ARMS.items()
    }
    cache: dict[tuple[str, str], dict[str, Any]] = {}
    for record in selected:
        subject = str(record["subject"])
        key = (subject, CONDITION)
        if key not in cache:
            _, centers, scales = suf.subject_references(subject, include_temperature=False)
            cache[key] = suf.condition_values(subject, CONDITION, include_temperature=False)
        values = cache[key].get(str(record["window_id"]), {})
        _, centers, scales = suf.subject_references(subject, include_temperature=False)
        payload = clm.build_payload_for(record, values, centers, scales, False)
        record["payload_sha256"] = _hash(json.dumps(payload, sort_keys=True))

    manifests: dict[str, Any] = {}
    for arm, spec in ARMS.items():
        prompts = []
        n_match = 0
        n_diff = 0
        for record in selected:
            subject = str(record["subject"])
            key = (subject, CONDITION)
            values = cache[key].get(str(record["window_id"]), {})
            _, centers, scales = suf.subject_references(subject, include_temperature=False)
            payload = clm.build_payload_for(record, values, centers, scales, False)
            prompt = build_prompt_for_arm(
                payload, record, config, arm, exemplars_by_arm[arm]
            )
            published = clm.build_published_prompt(payload, record, config, use_few_shot=True)
            if arm == "s2_s4":
                n_match += int(prompt == published)
                n_diff += int(prompt != published)
            prompts.append(
                {
                    "subject": subject,
                    "window_id": record["window_id"],
                    "window_id_opaque": record["window_id_opaque"],
                    "truth": record.get("truth"),
                    "prompt_sha256": _hash(prompt),
                    "prompt": prompt,
                }
            )
        manifests[arm] = {
            "kind": spec["kind"],
            "subjects": list(spec["subjects"]),
            "reason": spec["reason"],
            "n_windows": len(prompts),
            "n_prompt_match_published": n_match if arm == "s2_s4" else None,
            "n_prompt_diff_published": n_diff if arm == "s2_s4" else None,
            "prompts": prompts,
        }

    summary = {
        "experiment": "fewshot_sensitivity",
        "phase": "export",
        "generated_at": utc_now(),
        "model": model,
        "condition": CONDITION,
        "sample_per_class": dict(per_class),
        "n_windows": len(selected),
        "arms": {
            arm: {
                "subjects": list(spec["subjects"]),
                "kind": spec["kind"],
                "reason": spec["reason"],
                "n_windows": len(manifests[arm]["prompts"]),
                "n_prompt_match_published": manifests[arm]["n_prompt_match_published"],
                "estimated_calls": len(manifests[arm]["prompts"]),
            }
            for arm, spec in ARMS.items()
        },
        "exemplars": {
            arm: {
                label: {name: round(value, 3) for name, value in values.items()}
                for label, values in exemplars.items()
            }
            for arm, exemplars in exemplars_by_arm.items()
        },
        "prompt_invariant_pass": bool(
            manifests["s2_s4"]["n_prompt_match_published"] == len(selected)
        ),
        "manifests": manifests,
        "total_estimated_calls": len(selected) * len(ARMS),
    }
    target = output_dir or _arm_dir("_export", model).parent
    _write_json(target / "fewshot_export.json", summary)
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
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if record.get("status") != "timeout":
            keys.add(str(record.get("window_id")))
    return keys


def generate_phase(
    model: str,
    config: Any,
    client: dict[str, Any],
    *,
    per_class: Mapping[str, int],
    seed: int,
    output_dir: Path | None = None,
    max_windows: int | None = None,
) -> dict[str, Any]:
    export = export_phase(
        model, config, per_class=per_class, output_dir=output_dir
    )
    if not export["prompt_invariant_pass"]:
        raise SystemExit(
            "[FS] El prompt S2--S4 no coincide con el publicado. Abortado."
        )
    check_model_available(model)
    totals = {"n_calls": 0, "n_cached": 0, "n_errors": 0}
    for arm, manifest in export["manifests"].items():
        arm_dir = _arm_dir(arm, model, output_dir)
        arm_dir.mkdir(parents=True, exist_ok=True)
        by_subject: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for prompt_row in manifest["prompts"]:
            by_subject[prompt_row["subject"]].append(prompt_row)
        for subject, rows in sorted(by_subject.items()):
            path = arm_dir / f"{subject}.jsonl"
            existing = _existing_keys(path)
            processed = 0
            for row in rows:
                if max_windows is not None and processed >= max_windows:
                    break
                if row["window_id"] in existing:
                    totals["n_cached"] += 1
                    continue
                processed += 1
                prompt = row["prompt"]
                try:
                    raw_output, ollama_meta = _call_ollama_chat(
                        client, prompt, config, seed=seed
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
                    "experiment": "fewshot_sensitivity",
                    "arm": arm,
                    "arm_kind": export["arms"][arm]["kind"],
                    "exemplar_subjects": export["arms"][arm]["subjects"],
                    "model": model,
                    "condition_id": CONDITION,
                    "representation": "numeric",
                    "decision_mode": DECISION_MODE_STRESS_BINARY,
                    "nonstress_variant": NONSTRESS_VARIANT,
                    "window_id": row["window_id"],
                    "window_id_opaque": row["window_id_opaque"],
                    "truth": row["truth"],
                    "status": status,
                    "decision": decision,
                    "confidence": confidence,
                    "claims": claims,
                    "reasoning": reasoning,
                    "error_message": error,
                    "raw_output": raw_output,
                    "prompt_sha256": row["prompt_sha256"],
                    "ollama_meta": ollama_meta,
                    "generated_at": utc_now(),
                }
                with path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(result, ensure_ascii=False) + "\n")
                totals["n_calls"] += 1
                if status in ("timeout", "invalid_output"):
                    totals["n_errors"] += 1
                print(
                    f"[FS] {arm} {subject} {row['window_id']}: {status} "
                    f"decision={decision!r}"
                )
    summary = {
        "experiment": "fewshot_sensitivity",
        "phase": "generate",
        "generated_at": utc_now(),
        "model": model,
        "condition": CONDITION,
        "arms": export["arms"],
        "totals": totals,
        "provenance": ollama_run_provenance(model),
    }
    target = output_dir or OUTPUT_DIR / model_slug(model)
    _write_json(target / "fewshot_generate.json", summary)
    return summary


# ---------------------------------------------------------------------------
# Fase: evaluate
# ---------------------------------------------------------------------------
def load_arm(
    arm: str, model: str, output_dir: Path | None = None
) -> dict[str, dict[str, Any]]:
    arm_dir = _arm_dir(arm, model, output_dir)
    records: dict[str, dict[str, Any]] = {}
    for path in sorted(arm_dir.glob("*.jsonl")):
        for line in path.open(encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            records[str(row["window_id"])] = row
    return records


def _side(decision: str | None) -> str | None:
    if decision in (STRESS, NON_STRESS):
        return decision
    return None


def _balanced(rows: Sequence[Mapping[str, Any]], key: str) -> float:
    by_truth: dict[str, list[float]] = {STRESS: [], NON_STRESS: []}
    for row in rows:
        truth = row.get("truth_side")
        if truth in by_truth:
            by_truth[truth].append(1.0 if row.get(key) == truth else 0.0)
    if not by_truth[STRESS] or not by_truth[NON_STRESS]:
        return float("nan")
    return (
        sum(by_truth[STRESS]) / len(by_truth[STRESS])
        + sum(by_truth[NON_STRESS]) / len(by_truth[NON_STRESS])
    ) / 2.0


def _coverage(rows: Sequence[Mapping[str, Any]], key: str) -> float:
    if not rows:
        return float("nan")
    return sum(row.get(key) in (STRESS, NON_STRESS) for row in rows) / len(rows)


def _agreement(rows: Sequence[Mapping[str, Any]], left: str, right: str) -> float:
    if not rows:
        return float("nan")
    return sum(row.get(left) == row.get(right) for row in rows) / len(rows)


def _mean(rows: Sequence[Mapping[str, Any]], key: str) -> float:
    if not rows:
        return float("nan")
    return sum(float(row.get(key) or 0) for row in rows) / len(rows)


def _bootstrap(
    rows: Sequence[Mapping[str, Any]], statistic: Any
) -> dict[str, Any]:
    clusters: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        clusters[str(row["subject"])].append(row)
    return subject_bootstrap(
        clusters, statistic, draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED
    )


def evaluate_phase(
    model: str,
    *,
    per_class: Mapping[str, int],
    output_dir: Path | None = None,
) -> dict[str, Any]:
    labels = clm.load_labels()
    published = {
        str(record["window_id"]): record.get("decision")
        for record in clm.load_published(model, (CONDITION,), TEST_SUBJECTS, labels)
        if clm._eligible(record)
    }
    base = load_arm("s2_s4", model, output_dir)
    if not base:
        raise SystemExit("[FS] No hay respuestas del brazo S2--S4.")
    reports: dict[str, Any] = {}
    for arm in ARMS:
        if arm == "s2_s4":
            continue
        alt = load_arm(arm, model, output_dir)
        rows: list[dict[str, Any]] = []
        for window_id, base_row in base.items():
            alt_row = alt.get(window_id)
            if alt_row is None:
                continue
            truth = labels.get(window_id) or base_row.get("truth")
            truth_side = order._truth_side(truth)
            if truth_side is None:
                continue
            published_decision = published.get(window_id)
            rows.append(
                {
                    "subject": base_row.get("subject") or window_id.split(":")[1],
                    "window_id": window_id,
                    "truth": truth,
                    "truth_side": truth_side,
                    "published_decision": published_decision,
                    "base_decision": base_row.get("decision"),
                    "base_side": _side(base_row.get("decision")),
                    "base_n_claims": len(base_row.get("claims") or []),
                    "alt_decision": alt_row.get("decision"),
                    "alt_side": _side(alt_row.get("decision")),
                    "alt_n_claims": len(alt_row.get("claims") or []),
                    "published_side": _side(published_decision),
                    "base_status": base_row.get("status"),
                    "alt_status": alt_row.get("status"),
                }
            )
        published_rows = [
            row for row in rows if row["published_decision"] is not None
        ]
        reported = {
            "arm": arm,
            "arm_kind": ARMS[arm]["kind"],
            "exemplar_subjects": list(ARMS[arm]["subjects"]),
            "n_paired": len(rows),
            "base": {
                "balanced": _balanced(rows, "base_side"),
                "coverage": _coverage(rows, "base_side"),
                "abstain_rate": 1.0 - _coverage(rows, "base_side"),
            },
            "alt": {
                "balanced": _balanced(rows, "alt_side"),
                "coverage": _coverage(rows, "alt_side"),
                "abstain_rate": 1.0 - _coverage(rows, "alt_side"),
            },
            "agreement_all": _agreement(rows, "base_decision", "alt_decision"),
            "agreement_decided": (
                sum(
                    1
                    for row in rows
                    if row["base_side"] in (STRESS, NON_STRESS)
                    and row["alt_side"] in (STRESS, NON_STRESS)
                    and row["base_side"] == row["alt_side"]
                )
                / max(
                    1,
                    sum(
                        1
                        for row in rows
                        if row["base_side"] in (STRESS, NON_STRESS)
                        and row["alt_side"] in (STRESS, NON_STRESS)
                    ),
                )
            ),
            "base_vs_published_agreement": _agreement(
                published_rows, "base_decision", "published_decision"
            ),
            "alt_vs_published_agreement": _agreement(
                published_rows, "alt_decision", "published_decision"
            ),
            "n_with_published": sum(
                1 for row in rows if row["published_decision"] is not None
            ),
            "base_mean_claims": _mean(rows, "base_n_claims"),
            "alt_mean_claims": _mean(rows, "alt_n_claims"),
            "delta_mean_claims": _mean(rows, "alt_n_claims")
            - _mean(rows, "base_n_claims"),
            "changes": {
                "stress_to_nonstress": sum(
                    1
                    for row in rows
                    if row["base_side"] == STRESS and row["alt_side"] == NON_STRESS
                ),
                "nonstress_to_stress": sum(
                    1
                    for row in rows
                    if row["base_side"] == NON_STRESS and row["alt_side"] == STRESS
                ),
                "decided_to_abstain": sum(
                    1
                    for row in rows
                    if row["base_side"] in (STRESS, NON_STRESS)
                    and row["alt_side"] is None
                ),
                "abstain_to_decided": sum(
                    1
                    for row in rows
                    if row["base_side"] is None
                    and row["alt_side"] in (STRESS, NON_STRESS)
                ),
            },
            "delta_balanced": _balanced(rows, "alt_side")
            - _balanced(rows, "base_side"),
            "delta_coverage": _coverage(rows, "alt_side")
            - _coverage(rows, "base_side"),
            "bootstrap_delta_balanced": _bootstrap(
                rows,
                lambda items: _balanced(items, "alt_side")
                - _balanced(items, "base_side"),
            ),
            "bootstrap_delta_coverage": _bootstrap(
                rows,
                lambda items: _coverage(items, "alt_side")
                - _coverage(items, "base_side"),
            ),
        }
        reports[arm] = reported

    summary = {
        "experiment": "fewshot_sensitivity",
        "phase": "evaluate",
        "generated_at": utc_now(),
        "model": model,
        "condition": CONDITION,
        "sample_per_class": dict(per_class),
        "base_arm": "s2_s4",
        "base_kind": ARMS["s2_s4"]["kind"],
        "arms": reports,
        "note": (
            "Los brazos distintos de S2--S4 son diagnósticos: usan sujetos de "
            "evaluación en el prompt y no son un diseño válido."
        ),
    }
    target = output_dir or OUTPUT_DIR / model_slug(model)
    _write_json(target / "fewshot_report.json", summary)
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--phase", choices=["export", "generate", "evaluate", "audit"], required=True
    )
    parser.add_argument("--model", default="qwen2.5:7b")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--llm-temperature", type=float, default=0.3)
    parser.add_argument("--think", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.phase == "audit":
        audit = exemplar_audit()
        target = args.output_dir or OUTPUT_DIR
        _write_json(target / "fewshot_exemplar_audit.json", audit)
        print(
            f"[FS] auditoría: {audit['n_triples']} triples; "
            f"separación de estrés en HR "
            f"{_fmt(audit['stress_separation']['ecg_hr_bpm']['min'])}--"
            f"{_fmt(audit['stress_separation']['ecg_hr_bpm']['max'])}"
        )
        return 0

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
            config.model, config, per_class=SAMPLE_PER_CLASS, output_dir=args.output_dir
        )
        print(
            f"[FS] export: {summary['n_windows']} ventanas × "
            f"{len(ARMS)} brazos = {summary['total_estimated_calls']} llamadas; "
            f"P0 S2--S4={'OK' if summary['prompt_invariant_pass'] else 'FALLA'}"
        )
        for arm, block in summary["arms"].items():
            print(
                f"  {arm}: {block['subjects']} ({block['kind']}) · "
                f"{block['n_windows']} ventanas"
            )
        return 0

    if args.phase == "generate":
        client = create_ollama_chat_client(config)
        summary = generate_phase(
            config.model,
            config,
            client,
            per_class=SAMPLE_PER_CLASS,
            seed=args.seed,
            output_dir=args.output_dir,
            max_windows=args.limit,
        )
        print(f"[FS] generate: {summary['totals']}")
        return 0

    summary = evaluate_phase(
        config.model, per_class=SAMPLE_PER_CLASS, output_dir=args.output_dir
    )
    for arm, block in summary["arms"].items():
        print(
            f"[FS] {arm}: acuerdo={_fmt(block['agreement_decided'])} "
            f"Δbal={block['delta_balanced']:+.3f} "
            f"Δcobertura={block['delta_coverage']:+.3f} "
            f"Δclaims={block['delta_mean_claims']:+.2f} "
            f"ICbal={block['bootstrap_delta_balanced'].get('ci95')} "
            f"pub={_fmt(block['base_vs_published_agreement'])}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
