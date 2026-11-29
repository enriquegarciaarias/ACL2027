"""Estadísticos de varianza de muestreo, compartidos por los analizadores.

Pregunta que responden: si se envía **el mismo prompt** ``R`` veces cambiando
solo la semilla, ¿cuánto cambia la respuesta y cuánto hace falta para que la
métrica agregada sea estable?

Este módulo no sabe de datasets ni de tareas: trabaja sobre registros con
``window_id_opaque``, ``repetition``, ``status``, ``decision`` y ``confidence``,
y recibe una función de métricas (``metric_fn``) que traduce una lista de
registros votados a ``{accuracy, balanced_accuracy, ...}``. Así lo usan el
barrido de WESAD, DREAMT y PhysioNet sin duplicar la estadística.

Qué mide, por condición:

1. **Estabilidad por ventana** — proporción modal, entropía y número de
   decisiones distintas.
2. **Dispersión de la confianza** — desviación típica intra-ventana y valores
   distintos. Un modelo que solo emite dos valores de confianza no puede ordenar
   ventanas; promediar repeticiones crea resolución aunque la decisión no cambie.
3. **Variabilidad de la métrica con una pasada** — su desviación típica es el
   error de muestreo de un experimento de una pasada.
4. **Convergencia por votación mayoritaria** — ``k = 1..R`` repeticiones
   agregadas por voto (empate → ``abstain``).
5. **Extrapolación** — ``k`` necesario para bajar el error de muestreo de 1, 2 o
   3 puntos, con la ley ``sd_k ≈ sd_1 / sqrt(k)``.
"""

from __future__ import annotations

import math
from collections import Counter
from itertools import combinations
from typing import Any, Callable, Mapping, Sequence

import numpy as np

#: Estados que aportan una decisión (un ``timeout`` o un ``invalid_output`` no).
USABLE_STATUSES: tuple[str, ...] = ("valid_response", "valid_abstention")
#: Umbrales de error de muestreo (en fracción) para extrapolar ``k``.
DEFAULT_TARGETS: tuple[float, ...] = (0.01, 0.02, 0.03)

#: ``metric_fn(voted, labels) -> {nombre: valor}``.
MetricFn = Callable[[Sequence[Mapping[str, Any]], Mapping[str, str]], dict[str, float]]


def vote(decisions: Sequence[str]) -> str:
    """Voto mayoritario; empate → ``abstain`` (criterio conservador)."""
    counts = Counter(decisions)
    top = max(counts.values())
    winners = [decision for decision, count in counts.items() if count == top]
    return winners[0] if len(winners) == 1 else "abstain"


def window_stability(
    records: Sequence[Mapping[str, Any]],
    id_field: str = "window_id_opaque",
) -> dict[str, Any]:
    """Estadísticos de una ventana a lo largo de sus repeticiones."""
    usable = [r for r in records if r.get("status") in USABLE_STATUSES]
    decisions = [str(r.get("decision")) for r in usable]
    confidences = [
        float(r["confidence"]) for r in usable if r.get("confidence") is not None
    ]
    counts = Counter(decisions)
    n = len(decisions)
    modal_share = max(counts.values()) / n if n else 0.0
    entropy = -sum(
        (count / n) * math.log2(count / n) for count in counts.values()
    ) if n else 0.0
    return {
        "window_id_opaque": (
            records[0].get(id_field) or records[0].get("window_id_opaque", "")
        ),
        "n": len(records),
        "n_usable": n,
        "n_invalid": len(records) - n,
        "decisions": dict(counts),
        "modal_decision": vote(decisions) if decisions else "",
        "modal_share": modal_share,
        "entropy_bits": entropy,
        "n_distinct_decisions": len(counts),
        "confidence_mean": float(np.mean(confidences)) if confidences else None,
        "confidence_std": float(np.std(confidences)) if confidences else None,
        "confidence_min": float(np.min(confidences)) if confidences else None,
        "confidence_max": float(np.max(confidences)) if confidences else None,
        "confidence_n_distinct": len(set(confidences)),
        "abstain_share": (
            sum(1 for d in decisions if d == "abstain") / n if n else 0.0
        ),
    }


#: Resultado que se asigna a una repetición sin respuesta usable (formato
#: inválido irrecuperable). Permite medir el acuerdo **completo**: si el pipeline
#: está obligado a producir algo, un fallo de formato también es un resultado.
INVALID_OUTCOME = "<invalid>"

#: Categorías del desglose de una ventana a lo largo de sus repeticiones.
OUTCOME_CATEGORIES = (
    "decidida_estable",
    "abstencion_estable",
    "decide_abstiene",
    "etiqueta_inestable",
    "formato",
    "sin_uso",
)


def window_outcome(
    records: Sequence[Mapping[str, Any]],
    repetitions: int | None = None,
) -> str:
    """Categoría de una ventana según lo que hicieron sus repeticiones.

    El acuerdo modal agregado dice *cuánta* inestabilidad hay, no *de qué tipo*.
    Esta clasificación la separa en lo que cambia la lectura de un brazo:

    - ``decidida_estable``: todas las repeticiones usables coinciden en una
      etiqueta (distinta de ``abstain``).
    - ``abstencion_estable``: todas se abstienen.
    - ``decide_abstiene``: la ventana oscila entre decidir y abstenerse.
    - ``etiqueta_inestable``: las repeticiones deciden etiquetas distintas.
    - ``formato``: alguna repetición es inválida irrecuperable (aunque las demás
      coincidan).
    - ``sin_uso``: ninguna repetición dio una respuesta usable.

    Args:
        records: repeticiones de la ventana.
        repetitions: total esperado de repeticiones; si se omite se usa
            ``len(records)``.

    Returns:
        str: una de :data:`OUTCOME_CATEGORIES`.
    """
    usable = [r for r in records if r.get("status") in USABLE_STATUSES]
    expected = int(repetitions) if repetitions else len(records)
    if not usable:
        return "sin_uso"
    if len(usable) < expected:
        return "formato"
    decisions = {str(r.get("decision")) for r in usable}
    if decisions == {"abstain"}:
        return "abstencion_estable"
    if "abstain" in decisions:
        return "decide_abstiene"
    if len(decisions) > 1:
        return "etiqueta_inestable"
    return "decidida_estable"


def full_modal_share(records: Sequence[Mapping[str, Any]]) -> float:
    """Acuerdo modal contando la inválida como un resultado más.

    ``window_stability`` calcula el acuerdo solo sobre las repeticiones usables:
    una ventana con 1 respuesta válida y 2 inválidas aparece como «determinista»
    (acuerdo 1,0). Aquí la inválida compite como resultado, así que esa ventana
    puntúa 1/3 — que es lo que ocurrirá si el sistema tiene que responder.
    """
    outcomes = [
        str(r.get("decision")) if r.get("status") in USABLE_STATUSES else INVALID_OUTCOME
        for r in records
    ]
    if not outcomes:
        return 0.0
    counts = Counter(outcomes)
    return max(counts.values()) / len(outcomes)


def outcome_breakdown(
    windows: Mapping[str, Sequence[Mapping[str, Any]]],
    repetitions: int | None = None,
) -> dict[str, Any]:
    """Reparte las ventanas por categoría y mide el acuerdo completo.

    Args:
        windows: ``id_opaco → repeticiones``.
        repetitions: total esperado de repeticiones por ventana.

    Returns:
        dict con ``counts`` y ``shares`` por categoría (suman 1), ``n_windows``
        y ``mean_modal_share_full`` (acuerdo con la inválida como resultado).
    """
    counts = {category: 0 for category in OUTCOME_CATEGORIES}
    for records in windows.values():
        counts[window_outcome(records, repetitions)] += 1
    total = sum(counts.values()) or 1
    return {
        "n_windows": len(windows),
        "counts": counts,
        "shares": {key: value / total for key, value in counts.items()},
        "mean_modal_share_full": (
            float(np.mean([full_modal_share(records) for records in windows.values()]))
            if windows
            else 0.0
        ),
    }


def summarize_stability(
    stabilities: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Agrega la estabilidad por ventana de una condición.

    El acuerdo se promedia **solo sobre las ventanas que respondieron** (al
    menos una repetición usable). Una ventana con las repeticiones inválidas no
    tiene acuerdo indefinido, no acuerdo cero: incluirla como ``0,0`` —lo que
    hacía esta función— convierte un fallo de formato en «inestabilidad de
    decisión» y hunde el acuerdo de un brazo entero. En `medgemma:4b`/`C3` de
    DREAMT (2026-11-28) eso daba 0,890 cuando **todas** las ventanas que
    respondieron coincidían en las tres semillas. ``n_unanswered`` publica
    cuántas quedan fuera y ``mean_modal_share_all_windows`` conserva la lectura
    antigua, que ya no se usa como criterio de parada.
    """
    if not stabilities:
        return {}
    answered = [s for s in stabilities if int(s.get("n_usable", 0) or 0) > 0]
    conf_stds = [
        s["confidence_std"] for s in answered if s.get("confidence_std") is not None
    ]
    return {
        "n_windows": len(stabilities),
        "n_unanswered": len(stabilities) - len(answered),
        "mean_modal_share": (
            float(np.mean([s["modal_share"] for s in answered])) if answered else None
        ),
        "mean_modal_share_all_windows": float(
            np.mean([s["modal_share"] for s in stabilities])
        ),
        "frac_deterministic": (
            float(np.mean([1.0 if s["modal_share"] == 1.0 else 0.0 for s in answered]))
            if answered
            else None
        ),
        "frac_single_decision": (
            float(
                np.mean(
                    [1.0 if s["n_distinct_decisions"] == 1 else 0.0 for s in answered]
                )
            )
            if answered
            else None
        ),
        "mean_entropy_bits": (
            float(np.mean([s["entropy_bits"] for s in answered])) if answered else None
        ),
        "mean_confidence_std": float(np.mean(conf_stds)) if conf_stds else 0.0,
        "frac_confidence_constant": (
            float(
                np.mean([1.0 if s["confidence_std"] == 0.0 else 0.0 for s in answered])
            )
            if answered
            else None
        ),
        "mean_abstain_share": (
            float(np.mean([s["abstain_share"] for s in answered])) if answered else None
        ),
    }


def aggregate_window(
    records: Sequence[Mapping[str, Any]],
    reps: Sequence[int],
    id_field: str = "window_id_opaque",
) -> dict[str, Any] | None:
    """Voto mayoritario de las repeticiones indicadas y confianza media.

    La confianza agregada es la media de la confianza de las repeticiones que
    votaron la decisión ganadora: promediar réplicas da resolución a un modelo
    que solo emite dos valores distintos.
    """
    by_rep = {int(r.get("repetition", 0) or 0): r for r in records}
    selected = [by_rep[rep] for rep in reps if rep in by_rep]
    usable = [r for r in selected if r.get("status") in USABLE_STATUSES]
    if not usable:
        return None
    decisions = [str(r.get("decision")) for r in usable]
    voted = vote(decisions)
    if voted == "abstain":
        confidence = 0.0
        status = "valid_abstention"
    else:
        agreeing = [
            float(r["confidence"])
            for r in usable
            if r.get("decision") == voted and r.get("confidence") is not None
        ]
        confidence = float(np.mean(agreeing)) if agreeing else 0.0
        status = "valid_response"
    return {
        "window_id_opaque": (
            usable[0].get(id_field) or usable[0].get("window_id_opaque", "")
        ),
        "decision": voted,
        "confidence": confidence,
        "status": status,
    }


def subsets(
    n: int,
    k: int,
    rng: np.random.Generator,
    max_combos: int,
) -> list[tuple[int, ...]]:
    """Combinaciones de tamaño ``k`` (todas si son pocas; si no, aleatorias)."""
    if k < 1 or k > n:
        return []
    total = math.comb(n, k)
    if total <= max_combos:
        return list(combinations(range(n), k))
    seen: set[tuple[int, ...]] = set()
    while len(seen) < max_combos:
        draw = tuple(sorted(int(i) for i in rng.choice(n, size=k, replace=False)))
        seen.add(draw)
    return sorted(seen)


def convergence(
    windows: Mapping[str, Sequence[Mapping[str, Any]]],
    metric_fn: MetricFn,
    reps: Sequence[int],
    rng: np.random.Generator,
    max_combos: int = 400,
) -> list[dict[str, Any]]:
    """Métricas por número de repeticiones agregadas (``k = 1..R``)."""
    rows: list[dict[str, Any]] = []
    for k in range(1, len(reps) + 1):
        acc: list[float] = []
        bal: list[float] = []
        cov: list[float] = []
        abst: list[float] = []
        for subset in subsets(len(reps), k, rng, max_combos):
            chosen = [reps[i] for i in subset]
            voted = [
                aggregated
                for records in windows.values()
                if (aggregated := aggregate_window(records, chosen)) is not None
            ]
            if not voted:
                continue
            metrics = metric_fn(voted, {})
            acc.append(metrics["accuracy"])
            bal.append(metrics["balanced_accuracy"])
            cov.append(metrics["coverage"])
            abst.append(metrics["abstention_rate"])
        if not acc:
            continue
        rows.append(
            {
                "k": k,
                "n_combinations": len(acc),
                "accuracy_mean": float(np.mean(acc)),
                "accuracy_sd": float(np.std(acc)),
                "balanced_mean": float(np.nanmean(bal)),
                "balanced_sd": float(np.nanstd(bal)),
                "coverage_mean": float(np.mean(cov)),
                "abstention_mean": float(np.mean(abst)),
            }
        )
    return rows


def extrapolate(
    sd1: float,
    targets: Sequence[float] = DEFAULT_TARGETS,
) -> dict[str, Any]:
    """``k`` para bajar el error de muestreo de ``sd1`` a cada umbral.

    Supone independencia entre repeticiones y ``sd_k ≈ sd_1 / sqrt(k)``; es una
    cota optimista (si el modelo es determinista, ``sd1 = 0`` y no hace falta
    ninguna repetición).
    """
    if not math.isfinite(sd1) or sd1 <= 0:
        return {
            "sd_single": float(sd1) if math.isfinite(sd1) else None,
            "implied_k": {f"{pct}pp": 1 for pct in (1, 2, 3)},
            "note": "sin varianza de muestreo: las repeticiones no cambiarían la métrica",
        }
    return {
        "sd_single": float(sd1),
        "implied_k": {
            f"{int(round(target * 100))}pp": int(math.ceil((sd1 / target) ** 2))
            for target in targets
        },
    }


def format_metric(value: Any, width: int = 0, spec: str = ".3f") -> str:
    """Formatea una métrica para consola: ``0.0`` se respeta, ``nan`` es ``—``.

    Existe porque el idioma ``valor or nan`` convierte un **0.0 legítimo** en
    indefinido: la cobertura de un brazo que se abstiene al 100 % (texto `C1` de
    DREAMT, 2026-11-28) se imprimía como ``nan`` cuando vale exactamente 0, y el
    número que sostiene la conclusión es precisamente ese 0.

    Args:
        value: métrica (``None``, ``nan`` o número).
        width: ancho mínimo del campo (0 = sin relleno).
        spec: formato de ``format()`` para el número (p. ej. ``".3f"``).

    Returns:
        str: celda lista para imprimir.
    """
    if value is None:
        text = "—"
    else:
        try:
            number = float(value)
        except (TypeError, ValueError):
            text = "—"
        else:
            text = "—" if not math.isfinite(number) else format(number, spec)
    return f"{text:>{width}}" if width else text


def distribution(values: Sequence[float]) -> dict[str, Any]:
    """Media, desviación típica y valores de una muestra."""
    clean = [v for v in values if math.isfinite(v)]
    if not clean:
        return {"mean": None, "sd": None, "values": []}
    return {
        "mean": float(np.mean(clean)),
        "sd": float(np.std(clean)),
        "values": [float(v) for v in clean],
    }


def subject_bootstrap(
    clusters: Mapping[str, Sequence[Any]],
    statistic: Callable[[Sequence[Any]], float],
    *,
    draws: int = 2000,
    seed: int = 12345,
) -> dict[str, Any]:
    """IC 95 % de un estadístico remuestreando **sujetos**, no ventanas.

    La ventana no es la unidad de generalización: las de un mismo sujeto
    comparten registro, electrode y fisiología, así que remuestrear ventanas
    estrecharía el intervalo sin ganar información (el ``n`` efectivo es el
    número de sujetos). Este bootstrap remuestrea **clústeres completos** con
    reemplazo y recalcula el estadístico sobre las ventanas reunidas.

    Se usa para el ΔAUROC de confianza al promediar repeticiones: el piloto de
    WESAD midió +0,064 con 3 sujetos y sin intervalo, y esa es justo la cifra que
    hay que poder citar con él.

    Args:
        clusters: ``{sujeto: [filas]}``; las filas son opacas para este módulo.
        statistic: ``filas -> float``; ``nan`` se descarta del intervalo.
        draws: remuestreos (2000 por defecto, el usado en el resto del proyecto).
        seed: semilla del generador, para que el informe sea reproducible.

    Returns:
        dict: ``available``, ``n_subjects``, ``draws``, ``ci95``, ``median``,
        ``bootstrap_seed``, ``unit`` e ``includes_zero`` (si el 0 está dentro,
        el efecto no se distingue de cero con estos sujetos).
    """
    keys = [key for key, rows in clusters.items() if rows]
    if len(keys) < 2:
        return {
            "available": False,
            "n_subjects": len(keys),
            "reason": (
                "hacen falta al menos 2 sujetos con ventanas para remuestrear "
                "por clúster"
            ),
        }
    rng = np.random.default_rng(seed)
    values: list[float] = []
    for _ in range(max(int(draws), 1)):
        picked = rng.integers(0, len(keys), size=len(keys))
        rows = [row for index in picked for row in clusters[keys[index]]]
        if not rows:
            continue
        value = float(statistic(rows))
        if math.isfinite(value):
            values.append(value)
    if not values:
        return {
            "available": False,
            "n_subjects": len(keys),
            "reason": "el estadístico no es finito en ningún remuestreo",
        }
    low, high = np.percentile(values, [2.5, 97.5])
    return {
        "available": True,
        "n_subjects": len(keys),
        "draws": len(values),
        "ci95": [float(low), float(high)],
        "median": float(np.median(values)),
        "bootstrap_seed": int(seed),
        "unit": "sujeto",
        "includes_zero": bool(low <= 0.0 <= high),
    }
