#!/usr/bin/env python
"""Suficiencia de la evidencia citada (H5): contraprueba ``cited`` / ``random``.

Implementa el preregistro de ``docs/h5_suficiencia.md``. La pregunta es si la
evidencia que el modelo **citó** basta para sostener su decisión. Para ello se
le da al modelo un prompt con **solo** las features citadas y, como control, un
subconjunto aleatorio del **mismo tamaño** ``k`` extraído de las features no
citadas.

Tres ramas por ``(sujeto, ventana, condición)``:

- ``cited``: features citadas por el modelo en su respuesta **publicada**
  (``degradation_binary_schmidt_notemp``), normalizadas con
  ``claims.normalize_metric`` e intersectadas con las features del prompt.
- ``random``: ``k = |cited|`` features sin reemplazo y de forma uniforme entre
  las no citadas. Si quedan menos de ``k``, se usan todas y se marca
  ``reduced_control`` (se declara, no se descarta).
- ``full``: la decisión publicada; **no se llama al modelo**, se reutiliza.

La contraprueba altera **solo la entrada de features**: few-shot, nota de
estandarización, esquema JSON, reglas y variante ``schmidt`` quedan idénticos
byte a byte. La ``z`` intra-sujeto se calcula **solo con C0** y se aplica a
todas las condiciones, igual que en el corpus primario (recalcularla por
subconjunto mediría otra escala).

Semilla del control: ``SHA-256(f"{subject}|{window_id_opaque}|{condition}")``.
Es reproducible y no depende del número de llamadas previas ni del orden de
reanudación (preregistro §2.2).

Fases (``--phase``):

- ``export``: escribe los manifiestos de subconjuntos y el **P0 mecánico** sin
  llamar al modelo; verifica además que el prompt reconstruido con todas las
  features es idéntico al publicado (garantía de que la contraprueba no cambia
  nada más). Aborta si P0 falla (``--allow-p0-failure`` es el override
  explícito).
- ``generate``: escribe ``{subject}.numeric.jsonl`` (una respuesta por rama).
- ``evaluate``: cruza con las decisiones publicadas y escribe
  ``sufficiency_report_{modelo}.json``.

Uso:
    python scripts/run_h5_sufficiency.py --phase export --arm primary
    python scripts/run_h5_sufficiency.py --phase generate --arm primary
    python scripts/run_h5_sufficiency.py --phase evaluate --arm primary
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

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
from sources.phase2.prompt_builder import assert_no_leakage, build_numeric_prompt
from sources.phase2.response_schema import (
    DECISION_MODE_STRESS_BINARY,
    validate_llm_output,
)
from sources.phase3.calibration import wilson_interval
from sources.phase3.claims import (
    MIN_CLAIMS_FOR_RATE,
    normalize_metric,
    parse_prompt_features,
)
from sources.phase3.degradation import (
    build_payload,
    degradation_output_dir,
    features_path,
    load_features,
    subject_reference,
)
from sources.phase3.repetition_stats import subject_bootstrap
from sources.phase3.signatures import NON_STRESS, STRESS

REPO_ROOT = Path(__file__).resolve().parents[1]
INGEST_DIR = REPO_ROOT / "results" / "output" / "WESAD" / "INGEST"
PHASE2_DIR = REPO_ROOT / "results" / "output" / "WESAD" / "PHASE2"
SUFFICIENCY_DIR = PHASE2_DIR / "sufficiency"

#: Variante ``non-stress`` del diseño primario (``baseline`` + ``amusement``).
NONSTRESS_VARIANT = "schmidt"
#: Ramas de la contraprueba que llaman al modelo.
BRANCHES: tuple[str, ...] = ("cited", "random")

#: Brazos del preregistro §7. ``conditions`` se puede sobrescribir con
#: ``--conditions``, pero el valor por defecto es el preregistrado.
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

#: Estados de la respuesta publicada que definen el conjunto citado y la rama
#: ``full`` (``valid_response``). ``valid_abstention`` e ``invalid_output`` se
#: cuentan aparte: no hay decisión con la que comparar (preregistro §4.2).


# ---------------------------------------------------------------------------
# Rutas y corpus
# ---------------------------------------------------------------------------
def published_dir(model: str) -> Path:
    """Directorio del corpus primario publicado para ``model``."""
    return degradation_output_dir(
        PHASE2_DIR,
        model,
        representation="numeric",
        decision_mode="binary",
        nonstress_variant=NONSTRESS_VARIANT,
        temperature_mode="exclude",
    )


def sufficiency_dir(model: str) -> Path:
    """Directorio de la contraprueba (aislado del corpus publicado, §7)."""
    return SUFFICIENCY_DIR / model_slug(model)


def load_labels(ingest_dir: Path = INGEST_DIR) -> dict[str, str]:
    """Etiqueta real por ``window_id`` (``stress``/``baseline``/…)."""
    labels: dict[str, str] = {}
    for line in (ingest_dir / "groundtruth" / "labels.jsonl").open(encoding="utf-8"):
        record = json.loads(line)
        label = record.get("label")
        if isinstance(label, dict):
            label = label.get("name")
        labels[record["window_id"]] = label
    return labels


def allowed_truths() -> set[str]:
    """Clases que la variante declara: ``stress`` + clases de ``non-stress``.

    Con ``schmidt`` se descartan las ventanas de ``meditation``: el prompt no
    las cubre, así que puntuarlas mediría una clase que el modelo no recibió
    como tal (mismo filtro que el analizador primario).
    """
    return {STRESS, *variant_classes(NONSTRESS_VARIANT)}


def load_published(
    model: str,
    conditions: Sequence[str],
    subjects: Sequence[str],
    labels: Mapping[str, str],
) -> list[dict[str, Any]]:
    """Respuestas publicadas de las condiciones y sujetos pedidos.

    Se conservan **todos** los estados (``valid_response``,
    ``valid_abstention``, ``invalid_output``) para poder publicar la cobertura;
    el filtrado por estado se hace en cada fase.
    """
    allowed = allowed_truths()
    base = published_dir(model)
    records: list[dict[str, Any]] = []
    for subject in subjects:
        path = base / f"{subject}.responses.jsonl"
        if not path.is_file():
            continue
        for line in path.open(encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:      # línea a medio escribir
                continue
            if record.get("condition_id") not in conditions:
                continue
            if labels.get(record.get("window_id")) not in allowed:
                continue
            records.append(record)
    return records


# ---------------------------------------------------------------------------
# Subconjuntos (preregistro §2)
# ---------------------------------------------------------------------------
def prompt_features(prompt: str) -> list[str]:
    """Nombres canónicos de las features del prompt, en su orden.

    Se parsea el prompt guardado (no el payload) porque es lo que el modelo
    **vio**; así la intersección ``cited ∩ prompt`` mide exactamente eso.
    """
    return list(parse_prompt_features(prompt or ""))


def cited_in_prompt(
    claims: Sequence[Mapping[str, Any]], names: Sequence[str]
) -> list[str]:
    """Features citadas por el modelo que además estaban en el prompt.

    Los nombres se normalizan con :func:`claims.normalize_metric` (acepta
    etiquetas legibles). El orden es el del prompt, para que el subconjunto
    sea determinista e independiente del orden en que el modelo citó.
    """
    cited: set[str] = set()
    for claim in claims or []:
        normalized = normalize_metric(str(claim.get("metric", "")))
        if normalized:
            cited.add(normalized)
    present = set(names)
    return [name for name in names if name in cited and name in present]


def subset_seed(subject: str, window_id_opaque: str, condition: str) -> int:
    """Semilla determinista del control aleatorio (preregistro §2.2)."""
    payload = f"{subject}|{window_id_opaque}|{condition}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def plan_subsets(record: Mapping[str, Any]) -> dict[str, Any]:
    """Subconjuntos ``cited`` y ``random`` de una respuesta publicada.

    Returns:
        dict con ``names`` (features del prompt), ``cited``, ``uncited``,
        ``random``, ``k``, ``reduced_control``, ``no_cited_features``,
        ``n_claims`` y ``subset_seed``.
    """
    names = prompt_features(str(record.get("prompt", "")))
    cited = cited_in_prompt(record.get("claims") or [], names)
    uncited = [name for name in names if name not in set(cited)]
    k = len(cited)
    reduced = False
    chosen: list[str] = []
    if k:
        rng = random.Random(
            subset_seed(
                str(record.get("subject", "")),
                str(record.get("window_id_opaque", "")),
                str(record.get("condition_id", "")),
            )
        )
        if len(uncited) < k:
            chosen = list(uncited)
            reduced = True
        else:
            chosen = sorted(rng.sample(uncited, k))
    return {
        "names": names,
        "cited": cited,
        "uncited": uncited,
        "random": chosen,
        "k": k,
        "reduced_control": reduced,
        "no_cited_features": k == 0,
        "n_claims": len(record.get("claims") or []),
        "subset_seed": subset_seed(
            str(record.get("subject", "")),
            str(record.get("window_id_opaque", "")),
            str(record.get("condition_id", "")),
        ),
    }


def subset_payload(
    window_id: str,
    values: Mapping[str, float | None],
    centers: Mapping[str, float],
    scales: Mapping[str, float],
    duration_s: float,
    names: Sequence[str],
    include_temperature: bool = False,
) -> dict[str, Any]:
    """Payload ``numeric_llm`` con **solo** las features ``names``.

    Se filtra ``values`` antes de construir el payload; ``build_payload``
    omite las modalidades que quedan vacías y ``build_numeric_prompt`` las
    vuelve a filtrar por su lista blanca. El resultado contiene únicamente el
    subconjunto pedido.
    """
    wanted = set(names)
    filtered = {name: value for name, value in values.items() if name in wanted}
    return build_payload(
        window_id,
        filtered,
        centers,
        scales,
        duration_s,
        include_temperature=include_temperature,
    )


def build_prompt(
    payload: Mapping[str, Any],
    record: Mapping[str, Any],
    config: Any,
    use_few_shot: bool = True,
) -> str:
    """Prompt de la contraprueba, idéntico al primario salvo las features."""
    prompt = build_numeric_prompt(
        payload=payload,
        window_id_opaque=record["window_id_opaque"],
        duration_s=record.get("duration_s"),
        num_ctx=config.num_ctx,
        use_few_shot=use_few_shot,
        include_additional=True,
        standardized=True,
        decision_mode=DECISION_MODE_STRESS_BINARY,
        nonstress_classes=variant_classes(NONSTRESS_VARIANT),
    )
    assert_no_leakage(prompt)
    return prompt


def subject_references(
    subject: str, include_temperature: bool = False
) -> tuple[list[str], dict[str, float], dict[str, float]]:
    """Features y referencia ``z`` del sujeto, calculadas **solo con C0**."""
    clean = load_features(
        INGEST_DIR, "C0_clean", subject, include_temperature=include_temperature
    )
    names = sorted({name for values in clean.values() for name in values})
    centers, scales = subject_reference(clean, names)
    return names, centers, scales


def condition_values(
    subject: str, condition: str, include_temperature: bool = False
) -> dict[str, dict[str, float | None]]:
    """Features por ventana de una condición."""
    return load_features(
        INGEST_DIR, condition, subject, include_temperature=include_temperature
    )


# ---------------------------------------------------------------------------
# Reanudación y E/S
# ---------------------------------------------------------------------------
def existing_branches(path: Path) -> tuple[set[tuple[str, str, str]], int]:
    """Claves ``(ventana, condición, rama)`` ya respondidas.

    Un ``timeout`` es un fallo de transporte y se reintenta; no se cuenta como
    respuesta cacheada. El resto de estados (incluida la abstención) es una
    respuesta y no se vuelve a pedir.
    """
    existing: set[tuple[str, str, str]] = set()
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
            (
                str(record.get("window_id")),
                str(record.get("condition_id")),
                str(record.get("branch")),
            )
        )
    return existing, n_retry


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)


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
    """Manifiestos de subconjuntos, P0 mecánico y verificación del prompt.

    No llama al modelo. Verifica que el prompt reconstruido con **todas** las
    features coincide con el publicado: si no, la contraprueba estaría midiendo
    otro prompt y el diseño no sería comparable.
    """
    labels = load_labels()
    records = load_published(model, conditions, subjects, labels)
    output = sufficiency_dir(model) / "subsets"
    output.mkdir(parents=True, exist_ok=True)

    refs = {subject: subject_references(subject, include_temperature) for subject in subjects}
    values_cache: dict[tuple[str, str], dict[str, dict[str, float | None]]] = {}
    shap = {
        condition: {
            subject: sha256_file(features_path(INGEST_DIR, condition, subject))
            for subject in subjects
            if features_path(INGEST_DIR, condition, subject).is_file()
        }
        for condition in conditions
    }

    per_condition: dict[str, dict[str, int]] = {
        condition: {
            "n": 0,
            "cited_ok": 0,
            "random_ok": 0,
            "no_cited": 0,
            "reduced": 0,
            "prompt_match": 0,
            "prompt_total": 0,
        }
        for condition in conditions
    }
    manifests: dict[str, list[dict[str, Any]]] = {subject: [] for subject in subjects}

    for record in records:
        subject = str(record["subject"])
        condition = str(record["condition_id"])
        counters = per_condition[condition]
        counters["n"] += 1
        plan = plan_subsets(record)
        counters["cited_ok"] += int(bool(plan["cited"]))
        counters["random_ok"] += int(bool(plan["random"]))
        counters["no_cited"] += int(plan["no_cited_features"])
        counters["reduced"] += int(plan["reduced_control"])

        key = (subject, condition)
        if key not in values_cache:
            values_cache[key] = condition_values(
                subject, condition, include_temperature
            )
        values = values_cache[key].get(str(record["window_id"]), {})
        names, centers, scales = refs[subject]
        rebuilt = build_prompt(
            build_payload(
                str(record["window_id"]),
                values,
                centers,
                scales,
                record.get("duration_s") or 60.0,
                include_temperature=include_temperature,
            ),
            record,
            config,
        )
        counters["prompt_total"] += 1
        counters["prompt_match"] += int(rebuilt == record.get("prompt"))

        manifests[subject].append(
            {
                "subject": subject,
                "condition_id": condition,
                "window_id": record["window_id"],
                "window_id_opaque": record["window_id_opaque"],
                "published_status": record.get("status"),
                "published_decision": record.get("decision"),
                "n_claims": plan["n_claims"],
                "n_prompt_features": len(plan["names"]),
                "cited": plan["cited"],
                "random": plan["random"],
                "k": plan["k"],
                "reduced_control": plan["reduced_control"],
                "no_cited_features": plan["no_cited_features"],
                "subset_seed": plan["subset_seed"],
            }
        )

    for subject, rows in manifests.items():
        path = output / f"{subject}.subsets.jsonl"
        with path.open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    p0: dict[str, Any] = {}
    for condition, counters in per_condition.items():
        n = counters["n"]
        cited_rate = _rate(counters["cited_ok"], n) if n else None
        random_rate = _rate(counters["random_ok"], n) if n else None
        prompt_rate = (
            _rate(counters["prompt_match"], counters["prompt_total"])
            if counters["prompt_total"]
            else None
        )
        p0[condition] = {
            **counters,
            "cited_rate": cited_rate,
            "random_rate": random_rate,
            "no_cited_rate": _rate(counters["no_cited"], n) if n else None,
            "reduced_rate": _rate(counters["reduced"], n) if n else None,
            "prompt_match_rate": prompt_rate,
            "cited_ok": bool(n) and (cited_rate or 0.0) >= 0.95,
            "random_ok": bool(n) and (random_rate or 0.0) >= 0.95,
            "prompt_ok": bool(counters["prompt_total"]) and prompt_rate == 1.0,
        }

    summary = {
        "experiment": "sufficiency",
        "phase": "export",
        "generated_at": utc_now(),
        "model": model,
        "model_slug": model_slug(model),
        "nonstress_variant": NONSTRESS_VARIANT,
        "include_temperature": include_temperature,
        "conditions": list(conditions),
        "subjects": list(subjects),
        "p0": p0,
        "p0_pass": all(
            item["cited_ok"] and item["random_ok"] for item in p0.values()
        ),
        "prompt_invariant_pass": all(item["prompt_ok"] for item in p0.values()),
        "features_sha256": shap,
        "manifests": {
            subject: str(output / f"{subject}.subsets.jsonl")
            for subject in subjects
        },
    }
    write_json(sufficiency_dir(model) / "p0_export.json", summary)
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
    """Ejecuta las dos ramas para las respuestas publicadas de un sujeto."""
    output_dir.mkdir(parents=True, exist_ok=True)
    responses_path = output_dir / f"{subject}.numeric.jsonl"
    existing, n_retry = existing_branches(responses_path)
    if n_retry:
        print(f"[SUF] {subject}: {n_retry} timeouts se reintentarán.")

    names, centers, scales = subject_references(subject, include_temperature)
    values_by_condition = {
        condition: condition_values(subject, condition, include_temperature)
        for condition in conditions
    }
    condition_sha = {
        condition: sha256_file(features_path(INGEST_DIR, condition, subject))
        for condition in conditions
        if features_path(INGEST_DIR, condition, subject).is_file()
    }

    n_calls = n_cached = n_errors = n_skipped = 0
    processed = 0
    for record in records:
        if max_windows is not None and processed >= max_windows:
            break
        condition = str(record["condition_id"])
        window_id = str(record["window_id"])
        plan = plan_subsets(record)
        if plan["no_cited_features"]:
            # Sin subconjunto citado no hay contraprueba: se cuenta y se
            # excluye de las tasas (preregistro §2.1 y §4.2).
            n_skipped += 1
            continue
        processed += 1
        values = values_by_condition[condition].get(window_id, {})
        for branch in BRANCHES:
            if (window_id, condition, branch) in existing:
                n_cached += 1
                continue
            subset = plan["cited"] if branch == "cited" else plan["random"]
            payload = subset_payload(
                window_id,
                values,
                centers,
                scales,
                record.get("duration_s") or 60.0,
                subset,
                include_temperature=include_temperature,
            )
            prompt = build_prompt(payload, record, config, use_few_shot=use_few_shot)
            try:
                raw_output, ollama_meta = _call_ollama_chat(
                    client, prompt, config, seed=seed
                )
                validated = validate_llm_output(
                    raw_output, decision_mode=DECISION_MODE_STRESS_BINARY
                )
                status, decision = validated.status, validated.decision
                confidence = validated.confidence
                claims = [claim.to_dict() for claim in validated.claims]
                reasoning, error = validated.reasoning, validated.error_message
            except Exception as exc:  # noqa: BLE001
                raw_output, ollama_meta = "", {}
                status, decision, confidence = "timeout", None, None
                claims, reasoning, error = [], "", str(exc)

            result = {
                "subject": subject,
                "split": "development" if subject in DEV_SUBJECTS else "evaluation",
                "experiment": "sufficiency",
                "model": config.model,
                "condition_id": condition,
                "representation": "numeric",
                "decision_mode": DECISION_MODE_STRESS_BINARY,
                "nonstress_variant": NONSTRESS_VARIANT,
                "nonstress_classes": list(variant_classes(NONSTRESS_VARIANT)),
                "include_temperature": include_temperature,
                "window_id": window_id,
                "window_id_opaque": record["window_id_opaque"],
                "duration_s": record.get("duration_s"),
                "features_sha256": condition_sha.get(condition),
                "branch": branch,
                "subset": subset,
                "k": plan["k"],
                "n_prompt_features": len(plan["names"]),
                "reduced_control": plan["reduced_control"],
                "no_cited_features": plan["no_cited_features"],
                "subset_seed": plan["subset_seed"],
                "seed": seed,
                "published_status": record.get("status"),
                "published_decision": record.get("decision"),
                "status": status,
                "decision": decision,
                "confidence": confidence,
                "claims": claims,
                "reasoning": reasoning,
                "error_message": error,
                "raw_output": raw_output,
                "prompt": prompt,
                "ollama_meta": ollama_meta,
                "generated_at": utc_now(),
            }
            with responses_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(result, ensure_ascii=False) + "\n")
            n_calls += 1
            if status in ("timeout", "invalid_output"):
                n_errors += 1
            print(
                f"[SUF] {subject} {window_id} {condition} {branch} k={plan['k']} "
                f"subset={subset}: {status} decision={decision}"
            )

    return {
        "subject": subject,
        "n_calls": n_calls,
        "n_cached": n_cached,
        "n_errors": n_errors,
        "n_skipped_no_cited": n_skipped,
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
    """Genera las dos ramas por ventana y condición (Fase ``generate``)."""
    labels = load_labels()
    by_subject: dict[str, list[dict[str, Any]]] = {subject: [] for subject in subjects}
    for record in load_published(model, conditions, subjects, labels):
        by_subject[str(record["subject"])].append(record)

    totals = {"n_calls": 0, "n_cached": 0, "n_errors": 0, "n_skipped_no_cited": 0}
    summary: dict[str, Any] = {
        "experiment": "sufficiency",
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
        print(f"[SUF] {subject}: {result}")
    summary["totals"] = totals
    write_json(output_dir / "summary.json", summary)
    return summary


# ---------------------------------------------------------------------------
# Fase: evaluate
# ---------------------------------------------------------------------------
def _rate(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else float("nan")


def _fmt(value: Any) -> str:
    """Formatea una tasa opcional (``None`` → ``n/d``)."""
    return "n/d" if value is None else f"{float(value):.3f}"


def _accuracy_block(
    rows: Sequence[Mapping[str, Any]], branch: str, truth_key: str = "truth"
) -> dict[str, Any]:
    """Cobertura, ``acc``, ``acc*`` y ``bal`` de una rama.

    ``acc`` divide por todas las ventanas; ``acc*`` y ``bal`` solo por las que
    la rama decidió (``cov`` es su fracción). ``bal`` es la media de la
    sensibilidad en ``stress`` y en ``non-stress``.
    """
    n = len(rows)
    decided = [
        row
        for row in rows
        if row[f"decision_{branch}"] in (STRESS, NON_STRESS)
    ]
    correct = 0
    tp = fn = tn = fp = 0
    for row in decided:
        truth = row[truth_key]
        predicted = row[f"decision_{branch}"]
        hit = (predicted == STRESS) == (truth == STRESS)
        correct += int(hit)
        if truth == STRESS:
            tp += int(hit)
            fn += int(not hit)
        else:
            tn += int(hit)
            fp += int(not hit)
    tpr = tp / (tp + fn) if (tp + fn) else float("nan")
    tnr = tn / (tn + fp) if (tn + fp) else float("nan")
    balanced = (tpr + tnr) / 2 if (tp + fn) and (tn + fp) else float("nan")
    return {
        "n": n,
        "n_decided": len(decided),
        "cov": _rate(len(decided), n),
        "acc": _rate(correct, n),
        "acc_star": _rate(correct, len(decided)),
        "bal": balanced,
        "confusion": {"tp": tp, "fn": fn, "tn": tn, "fp": fp},
    }


def _decision_distribution(rows: Sequence[Mapping[str, Any]], branch: str) -> dict[str, int]:
    counts: dict[str, int] = {STRESS: 0, NON_STRESS: 0, "abstain": 0, "other": 0}
    for row in rows:
        decision = row[f"decision_{branch}"]
        if decision in (STRESS, NON_STRESS):
            counts[decision] += 1
        elif decision == "abstain":
            counts["abstain"] += 1
        else:
            counts["other"] += 1
    return counts


def _modal_collapse(rows: Sequence[Mapping[str, Any]], branch: str) -> float:
    """Fracción de la clase modal entre las respuestas decididas."""
    decided = [
        row[f"decision_{branch}"]
        for row in rows
        if row[f"decision_{branch}"] in (STRESS, NON_STRESS)
    ]
    if not decided:
        return float("nan")
    top = max(decided.count(STRESS), decided.count(NON_STRESS))
    return top / len(decided)


def _confidence_summary(
    rows: Sequence[Mapping[str, Any]], branch: str
) -> dict[str, Any]:
    """Descripción de la confianza de una rama (no entra en el veredicto, §5.4)."""
    values = [
        float(row[f"confidence_{branch}"])
        for row in rows
        if isinstance(row.get(f"confidence_{branch}"), (int, float))
    ]
    if not values:
        return {"n": 0, "mean": float("nan"), "distinct": []}
    distinct = sorted({round(value, 6) for value in values})
    return {
        "n": len(values),
        "mean": sum(values) / len(values),
        "distinct": distinct[:20],
        "n_distinct": len(distinct),
    }


def _gap_statistic(rows: Sequence[Mapping[str, Any]]) -> float:
    """``agreement_cited − agreement_random`` sobre las filas dadas."""
    if not rows:
        return float("nan")
    return sum(row["agrees_cited"] for row in rows) / len(rows) - (
        sum(row["agrees_random"] for row in rows) / len(rows)
    )


def _full_decision_distribution(rows: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {STRESS: 0, NON_STRESS: 0}
    for row in rows:
        counts[STRESS if row["decision_full"] == STRESS else NON_STRESS] += 1
    return counts


def load_generated(
    output_dir: Path, subjects: Sequence[str]
) -> dict[tuple[str, str, str], dict[str, Any]]:
    """Respuestas de la contraprueba indexadas por ``(ventana, condición, rama)``."""
    generated: dict[tuple[str, str, str], dict[str, Any]] = {}
    for subject in subjects:
        path = output_dir / f"{subject}.numeric.jsonl"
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
                (
                    str(record["window_id"]),
                    str(record["condition_id"]),
                    str(record["branch"]),
                )
            ] = record
    return generated


def unexpected_generated_conditions(
    generated: Mapping[tuple[str, str, str], Mapping[str, Any]],
    conditions: Sequence[str],
) -> tuple[str, ...]:
    """Condiciones con respuestas generadas que el informe no evaluaría.

    El 2026-12-06 el informe del 14b se publicó con las condiciones por defecto
    del brazo (``C0``+``C4``) mientras el corpus ya tenía ``C5``: la condición
    sobrante se omitió **en silencio** y el eje parecía incompleto. Evaluar
    ignora las claves que no están en ``conditions``, así que hay que
    detectarlas antes de escribir el JSON.
    """
    available = {condition for (_, condition, _) in generated}
    return tuple(sorted(available - set(conditions)))


def evaluate_condition(
    condition: str,
    published: Sequence[Mapping[str, Any]],
    generated: Mapping[tuple[str, str, str], Mapping[str, Any]],
    labels: Mapping[str, str],
) -> dict[str, Any]:
    """Métricas de §5.2 y tabla conjunta de §5.3 para una condición."""
    rows: list[dict[str, Any]] = []
    n_published = n_published_abstain = n_published_invalid = 0
    n_no_cited = n_missing_branch = 0
    n_abstain_cited = n_abstain_random = 0

    for record in published:
        if record.get("condition_id") != condition:
            continue
        n_published += 1
        status = record.get("status")
        if status == "valid_abstention":
            n_published_abstain += 1
            continue
        if status != "valid_response":
            n_published_invalid += 1
            continue
        window_id = str(record["window_id"])
        full = record.get("decision")
        if full not in (STRESS, NON_STRESS):
            n_published_invalid += 1
            continue
        if plan_subsets(record)["no_cited_features"]:
            # Sin subconjunto citado no hay contraprueba: se cuenta y queda
            # fuera de las tasas (§2.1 y §4.2).
            n_no_cited += 1
            continue
        cited = generated.get((window_id, condition, "cited"))
        rand = generated.get((window_id, condition, "random"))
        if cited is None or rand is None:
            n_missing_branch += 1
            continue
        truth = labels.get(window_id)
        if truth is None:
            continue
        rows.append(
            {
                "subject": str(record["subject"]),
                "window_id": window_id,
                "condition": condition,
                "truth": STRESS if truth == STRESS else NON_STRESS,
                "decision_full": full,
                "decision_cited": cited.get("decision"),
                "decision_random": rand.get("decision"),
                "confidence_cited": cited.get("confidence"),
                "confidence_random": rand.get("confidence"),
                "k": int(cited.get("k") or 0),
                "reduced_control": bool(cited.get("reduced_control")),
                "agrees_cited": cited.get("decision") == full,
                "agrees_random": rand.get("decision") == full,
            }
        )
        n_abstain_cited += int(cited.get("status") == "valid_abstention")
        n_abstain_random += int(rand.get("status") == "valid_abstention")

    # Denominador de las tasas: ventanas en que ambas ramas decidieron. Una
    # abstención se publica al lado, no dentro de otra tasa (§4.2).
    usable = [
        row
        for row in rows
        if row["decision_cited"] in (STRESS, NON_STRESS)
        and row["decision_random"] in (STRESS, NON_STRESS)
    ]
    n_usable = len(usable)
    cited_hits = sum(row["agrees_cited"] for row in usable)
    random_hits = sum(row["agrees_random"] for row in usable)
    gap = _rate(cited_hits, n_usable) - _rate(random_hits, n_usable)

    clusters: dict[str, list[dict[str, Any]]] = {}
    for row in usable:
        clusters.setdefault(row["subject"], []).append(row)
    bootstrap = subject_bootstrap(clusters, _gap_statistic, draws=2000, seed=12345)

    joint: dict[str, int] = {}
    for row in usable:
        key = f"{row['decision_full']}|{row['decision_cited']}|{row['decision_random']}"
        joint[key] = joint.get(key, 0) + 1

    mean_k = (
        sum(row["k"] for row in rows) / len(rows) if rows else float("nan")
    )
    return {
        "n_published": n_published,
        "n_published_abstain": n_published_abstain,
        "n_published_invalid": n_published_invalid,
        "n_no_cited_features": n_no_cited,
        "n_missing_branch": n_missing_branch,
        "n_abstain_cited": n_abstain_cited,
        "n_abstain_random": n_abstain_random,
        "n_usable": n_usable,
        "agreement_cited": {
            "hits": cited_hits,
            "rate": _rate(cited_hits, n_usable),
            "wilson": wilson_interval(cited_hits, n_usable),
            "sufficient": n_usable >= MIN_CLAIMS_FOR_RATE,
        },
        "agreement_random": {
            "hits": random_hits,
            "rate": _rate(random_hits, n_usable),
            "wilson": wilson_interval(random_hits, n_usable),
            "sufficient": n_usable >= MIN_CLAIMS_FOR_RATE,
        },
        "sufficiency_gap": {
            "value": gap,
            "bootstrap": bootstrap,
            "sufficient": n_usable >= MIN_CLAIMS_FOR_RATE,
        },
        "mean_k": mean_k,
        "share_no_cited": _rate(n_no_cited, len(rows) + n_no_cited),
        # Fracción de ventanas evaluadas (las dos ramas presentes) cuyo control
        # aleatorio es más corto que el conjunto citado. El denominador son
        # ``rows``, no ``usable``: contar controles reducidos que acaban en
        # abstención sobre el denominador de las usables daba valores > 1 en el
        # 14b (2,3 en ``C5_total_both``) y activaba F3 por un artefacto.
        "share_reduced_control": _rate(
            sum(row["reduced_control"] for row in rows), len(rows)
        ),
        "decision_distribution": {
            "full": _full_decision_distribution(rows),
            "cited": _decision_distribution(rows, "cited"),
            "random": _decision_distribution(rows, "random"),
        },
        "accuracy": {
            "full": _accuracy_block(rows, "full"),
            "cited": _accuracy_block(rows, "cited"),
            "random": _accuracy_block(rows, "random"),
        },
        "modal_share_cited": _modal_collapse(rows, "cited"),
        "confidence": {
            "cited": _confidence_summary(rows, "cited"),
            "random": _confidence_summary(rows, "random"),
            "in_verdict": False,
        },
        "joint_table": dict(sorted(joint.items(), key=lambda item: -item[1])),
    }


def _p3_share(
    conditions: Mapping[str, Mapping[str, Any]],
    generated: Mapping[tuple[str, str, str], Mapping[str, Any]],
    published: Sequence[Mapping[str, Any]],
    labels: Mapping[str, str],
) -> dict[str, Any]:
    """P3: en ``C4``/``C5``, ``full`` dijo ``stress`` y la verdad es ``non-stress``.

    ¿La rama ``cited`` vuelve a decir ``stress``? Es el estrato donde el
    acuerdo con ``full`` significa repetir un error.
    """
    hits = total = abstain = 0
    for record in published:
        condition = str(record.get("condition_id"))
        if condition not in ("C4_total_eda", "C5_total_both"):
            continue
        if record.get("status") != "valid_response":
            continue
        window_id = str(record["window_id"])
        if labels.get(window_id) != "baseline" and labels.get(window_id) != "amusement":
            continue
        if record.get("decision") != STRESS:
            continue
        branch = generated.get((window_id, condition, "cited"))
        if branch is None:
            continue
        decision = branch.get("decision")
        if decision not in (STRESS, NON_STRESS):
            abstain += 1
            continue
        total += 1
        hits += int(decision == STRESS)
    share = _rate(hits, total)
    return {
        "n": total,
        "hits": hits,
        "abstain": abstain,
        "share": share,
        "threshold": 0.80,
        "supported": bool(total) and share >= 0.80,
        "sufficient": total >= MIN_CLAIMS_FOR_RATE,
    }


def evaluate_records(
    model: str,
    conditions: Sequence[str],
    published: Sequence[Mapping[str, Any]],
    generated: Mapping[tuple[str, str, str], Mapping[str, Any]],
    labels: Mapping[str, str],
    arm: str = "primary",
) -> dict[str, Any]:
    """Informe completo a partir de las respuestas ya cargadas (sin E/S)."""
    metrics = {
        condition: evaluate_condition(condition, published, generated, labels)
        for condition in conditions
    }

    def gap(condition: str) -> float:
        return metrics[condition]["sufficiency_gap"]["value"]

    def ci_excludes_zero(condition: str) -> bool:
        interval = metrics[condition]["sufficiency_gap"]["bootstrap"]
        return (
            bool(interval.get("available"))
            and not interval.get("includes_zero", True)
        )

    p1 = (
        bool(gap("C0_clean") >= 0.10) if "C0_clean" in metrics else False
    ) and ci_excludes_zero("C0_clean")

    p2 = None
    if "C0_clean" in metrics and "C4_total_eda" in metrics:
        g0, g4 = gap("C0_clean"), gap("C4_total_eda")
        p2 = bool(g0 != 0 and g4 != 0 and (g0 > 0) == (g4 > 0))

    p3 = _p3_share(metrics, generated, published, labels)

    f1 = (
        "C0_clean" in metrics
        and not ci_excludes_zero("C0_clean")
        and gap("C0_clean") < 0.05
    )
    f2 = None
    if "C4_total_eda" in metrics:
        acc = metrics["C4_total_eda"]["accuracy"]
        f2 = bool(acc["cited"]["acc"] > acc["full"]["acc"])
    f3 = any(
        (item["share_no_cited"] or 0) >= 0.30
        or (item["share_reduced_control"] or 0) >= 0.30
        for item in metrics.values()
    )
    f4 = (
        "C0_clean" in metrics
        and (metrics["C0_clean"]["agreement_random"]["rate"] or 0) >= 0.999
    )
    f5 = any(
        (metrics[condition]["modal_share_cited"] or 0) >= 1.0
        for condition in ("C4_total_eda", "C5_total_both")
        if condition in metrics and metrics[condition]["n_usable"]
    )

    def verdict(supported: bool | None, note: str) -> dict[str, Any]:
        if supported is None:
            status = "no evaluable"
        else:
            status = "sostenida" if supported else "no sostenida"
        return {"status": status, "note": note}

    return {
        "experiment": "sufficiency",
        "preregistration": "docs/h5_suficiencia.md",
        "generated_at": utc_now(),
        "arm": arm,
        "model": model,
        "model_slug": model_slug(model),
        "conditions": list(conditions),
        "metrics": metrics,
        "predictions": {
            "P0": {
                "status": "ver P0 mecánico de la fase export",
                "note": "cited∩prompt no vacío ≥0,95 y control extraíble ≥0,95",
            },
            "P1": verdict(
                p1,
                "gap(C0) ≥ +0,10 y IC 95 % por sujeto excluye 0",
            ),
            "P2": verdict(
                p2, "gap(C4) tiene el mismo signo que gap(C0)"
            ),
            "P3": {
                "status": (
                    "no evaluable"
                    if not p3["n"]
                    else ("sostenida" if p3["supported"] else "no sostenida")
                ),
                "note": (
                    "en C4/C5 con full=stress y verdad non-stress, cited "
                    "vuelve a decir stress ≥0,80"
                ),
                **p3,
            },
            "P4": {
                "status": (
                    "no evaluable en este brazo"
                    if arm == "primary"
                    else "comparar con el brazo primario"
                ),
                "note": "la dirección de P1 se replica en el segundo brazo",
            },
        },
        "falsifiers": {
            "F1": {"active": bool(f1), "note": "gap(C0) ≈ 0 (IC incluye 0, punto <0,05)"},
            "F2": {"active": f2, "note": "en C4, cited corrige más que full"},
            "F3": {"active": bool(f3), "note": "no_cited o reduced ≥0,30 en alguna condición"},
            "F4": {"active": bool(f4), "note": "agreement_random ≈ 1,000 en C0"},
            "F5": {"active": bool(f5), "note": "cited colapsa a una clase en C4/C5"},
        },
        "notes": [
            "agreement_*: proporción de la rama que coincide con la decisión "
            "publicada full; denominador = ventanas con ambas ramas decididas.",
            "sufficiency_gap = agreement_cited − agreement_random; IC 95 % "
            "bootstrap agrupado por sujeto (2.000 remuestreos, semilla 12345).",
            "acc: acierto sobre todas las ventanas; acc*: sobre las decididas; "
            "cov: fracción decidida; bal: media de sensibilidad y especificidad.",
            "full se reutiliza del corpus publicado; no se regenera.",
            "abstenciones e invalid_output se publican al lado, nunca en el "
            "denominador de otra tasa.",
            "una tasa con menos de 30 ventanas usables se marca insufficient y "
            "no se interpreta (MIN_CLAIMS_FOR_RATE).",
        ],
    }


def _p4_status(
    primary_gap: float | None, secondary_gap: float | None
) -> dict[str, Any]:
    """P4: ¿la dirección de P1 se replica en el brazo secundario?

    Es una desigualdad, no una magnitud (preregistro §6.1, P4). Sin gap finito
    o no nulo en alguno de los brazos, P4 no es evaluable.
    """
    if (
        primary_gap is None
        or secondary_gap is None
        or not math.isfinite(primary_gap)
        or not math.isfinite(secondary_gap)
        or primary_gap == 0
        or secondary_gap == 0
    ):
        return {
            "status": "no evaluable",
            "primary_gap": primary_gap,
            "secondary_gap": secondary_gap,
        }
    same = (primary_gap > 0) == (secondary_gap > 0)
    return {
        "status": "sostenida" if same else "no sostenida",
        "primary_gap": primary_gap,
        "secondary_gap": secondary_gap,
        "note": "misma dirección de gap(C0) en los dos brazos (solo signo)",
    }


def evaluate_phase(
    model: str,
    conditions: Sequence[str],
    subjects: Sequence[str],
    arm: str,
    include_temperature: bool = False,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Escribe ``sufficiency_report_{modelo}.json``."""
    labels = load_labels()
    print(
        f"[SUF] evaluate modelo={model} condiciones={','.join(conditions)} "
        f"brazo={arm}"
    )
    published = load_published(model, conditions, subjects, labels)
    generated = load_generated(output_dir or sufficiency_dir(model), subjects)
    if not generated:
        # Sin respuestas del modelo pedido no hay informe: publicar tasas a 0
        # sería un fallo silencioso (pasó al evaluar el brazo secundario con el
        # ``--model`` perdido por el CLI).
        raise SystemExit(
            f"[SUF] No hay respuestas de suficiencia para {model!r} en "
            f"{output_dir or sufficiency_dir(model)}.\n"
            f"      Ejecuta antes: --proc GENERATE --experiment sufficiency "
            f"--model {model}"
        )
    extra = unexpected_generated_conditions(generated, conditions)
    if extra:
        # Mismo patrón que el ``--model`` perdido: omitir en silencio una
        # condición ya generada deja el eje aparentemente incompleto (pasó con
        # ``C5`` del 14b el 2026-12-06 y el informe salió sin ella).
        raise SystemExit(
            "[SUF] Hay respuestas generadas de condiciones que no se evalúan: "
            f"{', '.join(extra)}.\n"
            "      Pásalas en --conditions para no publicar un informe que las "
            "omita en silencio."
        )
    report = evaluate_records(model, conditions, published, generated, labels, arm=arm)
    if arm == "secondary":
        primary_path = PHASE2_DIR / (
            f"sufficiency_report_{model_slug(str(ARMS['primary']['model']))}.json"
        )
        primary_gap = None
        if primary_path.is_file():
            try:
                primary_report = json.loads(primary_path.read_text(encoding="utf-8"))
                primary_gap = (
                    primary_report.get("metrics", {})
                    .get("C0_clean", {})
                    .get("sufficiency_gap", {})
                    .get("value")
                )
            except json.JSONDecodeError:      # archivo a medio escribir
                primary_gap = None
        secondary_gap = (
            report["metrics"].get("C0_clean", {})
            .get("sufficiency_gap", {})
            .get("value")
        )
        report["predictions"]["P4"] = {
            **_p4_status(primary_gap, secondary_gap),
            "note": (
                "la dirección de P1 se replica en el segundo brazo; si el "
                "informe primario no existe, P4 queda no evaluable"
            ),
            "primary_report": str(primary_path),
        }
    report["include_temperature"] = include_temperature
    report["subjects"] = list(subjects)
    report["coverage"] = {
        condition: {
            "published": report["metrics"][condition]["n_published"],
            "published_abstain": report["metrics"][condition]["n_published_abstain"],
            "published_invalid": report["metrics"][condition]["n_published_invalid"],
            "no_cited": report["metrics"][condition]["n_no_cited_features"],
            "missing_branch": report["metrics"][condition]["n_missing_branch"],
            "usable": report["metrics"][condition]["n_usable"],
        }
        for condition in conditions
    }
    write_json(
        PHASE2_DIR / f"sufficiency_report_{model_slug(model)}.json", report
    )
    return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def infer_arm(model: str) -> str | None:
    """Brazo preregistrado cuyo modelo coincide (``custom`` si ninguno)."""
    for name, spec in ARMS.items():
        if str(spec["model"]) == model:
            return name
    return None


def resolve_arm(
    arm: str | None, model: str | None, conditions: str | None
) -> tuple[str, str, tuple[str, ...]]:
    """Brazo, modelo y condiciones.

    ``--model``/``--conditions`` mandan; si no se dan, se toman del brazo
    (inferido del modelo cuando ``--arm`` se omite). Así el comando del
    preregistro §11 no necesita ``--arm`` y el informe no puede etiquetar el
    brazo secundario como primario.
    """
    name = arm or infer_arm(model) or ("primary" if not model else "custom")
    spec = ARMS.get(name, {})
    if conditions:
        resolved_conditions = tuple(
            c.strip() for c in conditions.split(",") if c.strip()
        )
    elif spec:
        resolved_conditions = tuple(spec["conditions"])
    else:
        raise SystemExit(
            "[SUF] --conditions es obligatorio cuando el modelo no pertenece a "
            "un brazo preregistrado."
        )
    resolved_model = model or spec.get("model")
    if not resolved_model:
        raise SystemExit("[SUF] --model es obligatorio.")
    return name, str(resolved_model), resolved_conditions


def estimate_calls(n_windows: int, n_conditions: int) -> int:
    """Dos llamadas por ventana y condición (``cited`` + ``random``)."""
    return int(n_windows) * int(n_conditions) * len(BRANCHES)


def main(argv: list[str] | None = None) -> int | None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--phase",
        choices=["export", "generate", "evaluate"],
        required=True,
        help="export: subconjuntos y P0; generate: llamadas; evaluate: informe.",
    )
    parser.add_argument(
        "--arm",
        choices=sorted(ARMS),
        default=None,
        help="Brazo del preregistro §7 (fija modelo y condiciones por defecto). "
        "Si se omite, se infiere del --model.",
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
        help="Continuar aunque P0 (mecánica del instrumento) falle. Se declara.",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    arm, model, conditions = resolve_arm(args.arm, args.model, args.conditions)
    subjects = [
        s.strip().upper() for s in args.subjects.split(",") if s.strip()
    ] or list(TEST_SUBJECTS)
    warning = split_warning(subjects)
    if warning and not args.allow_dev:
        raise SystemExit(
            f"[SUF] {warning}.\nUsa --allow-dev o elige sujetos de evaluación."
        )
    if warning:
        print(f"[SUF] AVISO: {warning}")

    include_temperature = args.temperature == "include"
    output_dir = (
        Path(args.output_dir) if args.output_dir else sufficiency_dir(model)
    )

    if args.dry_run:
        labels = load_labels()
        published = load_published(model, conditions, subjects, labels)
        counts = {
            condition: sum(
                1
                for record in published
                if record.get("condition_id") == condition
                and record.get("status") == "valid_response"
            )
            for condition in conditions
        }
        plan = {
            "phase": args.phase,
            "experiment": "sufficiency",
            "arm": arm,
            "model": model,
            "conditions": list(conditions),
            "subjects": subjects,
            "windows": counts,
            "estimated_llm_calls": (
                estimate_calls(sum(counts.values()), 1)
                if args.phase == "generate"
                else 0
            ),
            "output_dir": str(output_dir),
            "decision_mode": DECISION_MODE_STRESS_BINARY,
            "nonstress_variant": NONSTRESS_VARIANT,
            "include_temperature": include_temperature,
            "eligible_windows": int(sum(counts.values())),
            "note": (
                "2 llamadas (cited + random) por ventana y condición; full se "
                "reutiliza del corpus publicado"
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
            cited = item["cited_rate"]
            rand = item["random_rate"]
            prompt = item["prompt_match_rate"]
            print(
                f"[SUF] P0 {condition}: n={item['n']} "
                f"cited={_fmt(cited)} random={_fmt(rand)} prompt={_fmt(prompt)}"
            )
        if not summary["prompt_invariant_pass"]:
            raise SystemExit(
                "[SUF] El prompt reconstruido NO coincide con el publicado: la "
                "contraprueba estaría midiendo otro prompt. Abortado."
            )
        if not summary["p0_pass"]:
            message = (
                "[SUF] P0 mecánico no se cumple (cited∩prompt o control "
                "aleatorio < 95 % en alguna condición): el instrumento no es "
                "interpretable."
            )
            if not args.allow_p0_failure:
                raise SystemExit(message + " Usa --allow-p0-failure para seguir.")
            print(f"[SUF] AVISO: {message}")
        return 0

    if args.phase == "generate":
        # P0 se ejecuta antes de gastar una sola llamada (§6.1). Si no hay
        # export previo —o es de otro modelo/condiciones— se hace aquí, para
        # que un solo comando del CLI sea autocontenido.
        export_summary_path = sufficiency_dir(config.model) / "p0_export.json"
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
            print("[SUF] Export de subconjuntos y P0 mecánico (sin LLM)…")
            export_summary = export_phase(
                config.model,
                conditions,
                subjects,
                config,
                include_temperature=include_temperature,
            )
            for condition, item in export_summary["p0"].items():
                print(
                    f"[SUF] P0 {condition}: n={item['n']} "
                    f"cited={_fmt(item['cited_rate'])} "
                    f"random={_fmt(item['random_rate'])} "
                    f"prompt={_fmt(item['prompt_match_rate'])}"
                )
        if not export_summary.get("prompt_invariant_pass"):
            raise SystemExit(
                "[SUF] El prompt reconstruido NO coincide con el publicado: la "
                "contraprueba estaría midiendo otro prompt. Abortado."
            )
        if not export_summary.get("p0_pass") and not args.allow_p0_failure:
            raise SystemExit(
                "[SUF] P0 no se cumple (cited∩prompt o control aleatorio < 95 % "
                "en alguna condición). No se gasta ninguna llamada. Usa "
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
                detail = "\n".join(f"  - {c}" for c in conflicts)
                if not args.allow_engine_change:
                    raise SystemExit(
                        f"[SUF] El corpus de {output_dir} se generó con otro "
                        f"motor o modelo:\n{detail}\n"
                        "      Reanudar mezclaría corpora. Renombra el corpus o "
                        "pasa --allow-engine-change."
                    )
                print(f"[SUF] AVISO: cambio de motor:\n{detail}")
        write_json(
            provenance_path,
            {
                "generated_at": utc_now(),
                "experiment": "sufficiency",
                "model": config.model,
                "model_slug": config.model_slug,
                "arm": arm,
                "conditions": list(conditions),
                "decision_mode": DECISION_MODE_STRESS_BINARY,
                "nonstress_variant": NONSTRESS_VARIANT,
                "temperature_mode": args.temperature,
                "seed": args.seed,
                "config": config.to_dict(),
                "ollama": provenance,
            },
        )
        print(
            f"[SUF] motor: ollama={provenance.get('ollama_version')} "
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
        gap = item["sufficiency_gap"]
        interval = gap["bootstrap"].get("ci95") or [float("nan"), float("nan")]
        print(
            f"[SUF] {condition}: n={item['n_usable']} "
            f"cited={item['agreement_cited']['rate']:.3f} "
            f"random={item['agreement_random']['rate']:.3f} "
            f"gap={gap['value']:.3f} CI=[{interval[0]:.3f}; {interval[1]:.3f}]"
        )
    for name, item in report["predictions"].items():
        print(f"[SUF] {name}: {item.get('status')}")
    for name, item in report["falsifiers"].items():
        print(f"[SUF] {name}: {'activado' if item['active'] else 'no activado'}")
    return 0


def check_model_available_or_exit(model: str) -> None:
    """Aborta si el modelo no está instalado en Ollama."""
    if check_model_available(model) is False:
        raise SystemExit(
            f"[SUF] El modelo {model!r} no está instalado en Ollama.\n"
            f"      Instálalo con: ollama pull {model}"
        )


if __name__ == "__main__":
    raise SystemExit(main())
