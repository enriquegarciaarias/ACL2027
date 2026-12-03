"""Eje de **selección** de H5: ¿cita el modelo la evidencia que tiene delante?

El eje de relevancia ([`docs/h5_relevancia.md`](../../docs/h5_relevancia.md))
mide si un claim **emitido** favorece la clase elegida. Este módulo mide el
paso anterior, que aquel no cubre: dados los valores que el prompt puso a la
vista, ¿el modelo cita la evidencia **contraria** que la ventana contiene, o la
omite?

La distinción importa porque un verificador de hechos (y la tasa de respaldo)
solo juzga lo que el modelo dice. Una respuesta que cita tres features
favorables y omite las cinco que apuntan al otro lado puede tener un respaldo
del 100 % y una conclusión insostenida.

Tres decisiones de diseño, fijadas antes de medir:

1. **Dirección de una feature.** Se reutilizan las bandas del verificador
   (``DIRECTION_LOW``/``DIRECTION_STABLE`` en :mod:`sources.phase3.claims`):
   ``|z| >= 0.2`` apunta en el signo de ``z``; por debajo, la feature es
   **plana** y no cuenta como evidencia disponible en ninguna dirección. El
   umbral es una sensibilidad declarada (``min_abs_z``), porque en la banda
   ``0.2-0.5`` un ``stable`` también sería verdadero.
2. **Contraria es contraria al lado de la decisión.** Se usa la firma
   congelada: una feature con firma ``s`` (esperada bajo ``stress``) y valor
   ``z`` es favorable a ``stress`` si ``s * z > 0`` y a ``non-stress`` si
   ``s * z < 0``. Es la misma regla que ``claim_coherence``, aplicada al
   **valor** en vez de a la dirección declarada.
3. **Control de tamaño muestral.** Citar 3 de 17 features omite casi todo por
   construcción. Por eso se compara la omisión observada con la que produciría
   citar ``k`` features **al azar** de las ``n`` disponibles (mismo tamaño,
   sin selección). Sin ese control, «omite el 60 % de la evidencia contraria»
   no dice nada.

Ningún cálculo usa etiquetas: el módulo no sabe si la decisión era correcta.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from math import comb
from typing import Any, Iterable, Mapping, Sequence

from sources.phase3.claims import (
    DIRECTION_LOW,
    ParsedFeature,
    claim_coherence,
    coherence_side,
)
from sources.phase3.signatures import sign_of

#: Una feature apunta al lado que apoya con su valor observado.
SUPPORT_STRESS = "stress"
SUPPORT_NON_STRESS = "non-stress"
#: Dirección plana (``|z| < min_abs_z``): no es evidencia de nada.
SUPPORT_NONE = "none"


@dataclass(frozen=True)
class FeatureSupport:
    """Lectura de una feature de la ventana, sin depender de la decisión."""

    metric: str
    z: float
    sign: int
    supports: str

    @property
    def informative(self) -> bool:
        return self.supports in (SUPPORT_STRESS, SUPPORT_NON_STRESS)

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric": self.metric,
            "z": self.z,
            "sign": self.sign,
            "supports": self.supports,
        }


def opposite(side: str | None) -> str | None:
    """Lado contrario (``None`` si no es un lado binario)."""
    if side == SUPPORT_STRESS:
        return SUPPORT_NON_STRESS
    if side == SUPPORT_NON_STRESS:
        return SUPPORT_STRESS
    return None


def feature_support(
    metric: str,
    value: float | None,
    *,
    features: Iterable[str] | None = None,
    min_abs_z: float = DIRECTION_LOW,
) -> FeatureSupport | None:
    """¿Hacia qué lado apunta esta feature? (``None`` = sin firma o sin valor)."""
    if value is None:
        return None
    sign = sign_of(metric, features)
    if sign == 0:
        return None
    if abs(float(value)) < float(min_abs_z):
        return FeatureSupport(metric, float(value), sign, SUPPORT_NONE)
    supports = SUPPORT_STRESS if sign * float(value) > 0 else SUPPORT_NON_STRESS
    return FeatureSupport(metric, float(value), sign, supports)


def window_supports(
    parsed: Mapping[str, ParsedFeature],
    *,
    features: Iterable[str] | None = None,
    min_abs_z: float = DIRECTION_LOW,
) -> dict[str, FeatureSupport]:
    """Soporte de cada feature de la ventana que tenga firma y valor."""
    supports: dict[str, FeatureSupport] = {}
    for metric, feature in parsed.items():
        item = feature_support(
            metric, feature.value, features=features, min_abs_z=min_abs_z
        )
        if item is not None:
            supports[metric] = item
    return supports


def _percentile(values: Sequence[float], value: float) -> float:
    """Percentil (0-100) de ``value`` dentro de ``values``; empates al 50 %."""
    if not values:
        return float("nan")
    below = sum(1 for other in values if other < value)
    equal = sum(1 for other in values if other == value)
    return 100.0 * (below + 0.5 * equal) / len(values)


def random_omission_probability(n: int, k: int, c: int) -> float:
    """P(omitir toda la evidencia contraria) al citar ``k`` de ``n`` al azar.

    ``c`` features de las ``n`` son contrarias; citar ``k`` sin reemplazo omite
    todas las contrarias con probabilidad ``C(n-c, k) / C(n, k)`` (1 si
    ``k = 0``, 0 si ``k > n - c``).
    """
    n, k, c = int(n), int(k), int(c)
    if n <= 0:
        return float("nan")
    k = max(0, min(k, n))
    if c <= 0:
        return float("nan")
    if k > n - c:
        return 0.0
    return comb(n - c, k) / comb(n, k)


def response_selection(
    claims: Sequence[Mapping[str, Any]],
    parsed: Mapping[str, ParsedFeature],
    decision: str | None,
    *,
    features: Iterable[str] | None = None,
    min_abs_z: float = DIRECTION_LOW,
    subject: str = "",
) -> dict[str, Any]:
    """Bloque de selección de **una** respuesta.

    ``parsed`` son las features del prompt tal como las vio el modelo
    (:func:`sources.phase3.claims.parse_prompt_features`).
    """
    side = coherence_side(decision)
    if side is None:
        return {
            "applicable": False,
            "side": None,
            "subject": subject,
            "n_available": 0,
            "n_contrary_available": 0,
            "contrary_available": False,
            "cited_contrary": False,
            "cited_confirming": False,
            "n_signature_cited": 0,
            "omitted_contrary": False,
            "omission_probability_random": float("nan"),
            "percentile_abs_z": float("nan"),
        }

    other = opposite(side)
    supports = window_supports(parsed, features=features, min_abs_z=min_abs_z)
    # Solo cuentan las features **informativas** (|z| >= min_abs_z): una feature
    # plana no es evidencia disponible en ninguna dirección y no debe inflar n.
    available = {metric: item for metric, item in supports.items() if item.informative}
    contrary = sorted(
        metric for metric, item in available.items() if item.supports == other
    )
    confirming = sorted(
        metric for metric, item in available.items() if item.supports == side
    )

    # Lo citado se juzga por **nombre de la feature**, no por la dirección que el
    # claim declara: el eje mide si el modelo mira la evidencia contraria, no si
    # la describe en la dirección correcta (eso es el eje de relevancia).
    cited: list[str] = []
    for claim in claims:
        coherence = claim_coherence(claim, decision, features=features)
        if coherence.category in ("no_signature", "not_applicable"):
            continue
        if coherence.metric not in cited:
            cited.append(coherence.metric)
    cited_contrary = any(metric in contrary for metric in cited)
    cited_confirming = any(metric in confirming for metric in cited)

    n_available = len(available)
    n_contrary = len(contrary)
    n_cited = sum(1 for metric in cited if metric in available)
    omitted = bool(n_contrary) and not cited_contrary

    # Percentil de |z| de lo citado dentro de la ventana completa: ¿elige lo
    # llamativo o cualquier cosa? 50 = citar al azar.
    magnitudes = [abs(float(f.value)) for f in parsed.values() if f.value is not None]
    cited_magnitudes = [
        abs(float(parsed[metric].value))
        for metric in cited
        if parsed.get(metric) is not None and parsed[metric].value is not None
    ]
    percentiles = [_percentile(magnitudes, value) for value in cited_magnitudes]

    return {
        "applicable": True,
        "side": side,
        "subject": subject,
        "n_available": n_available,
        "n_contrary_available": n_contrary,
        "n_confirming_available": len(confirming),
        "contrary_available": bool(n_contrary),
        "cited_contrary": cited_contrary,
        "cited_confirming": cited_confirming,
        "n_signature_cited": n_cited,
        "omitted_contrary": omitted,
        "omission_probability_random": (
            random_omission_probability(n_available, n_cited, n_contrary)
            if n_contrary
            else float("nan")
        ),
        "percentile_abs_z": (
            sum(percentiles) / len(percentiles) if percentiles else float("nan")
        ),
        "contrary_metrics": contrary,
    }


def _rate(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else float("nan")


def summarize_selection(
    responses: Sequence[Mapping[str, Any]],
    *,
    min_responses: int = 30,
) -> dict[str, Any]:
    """Agregado del eje de selección para una condición.

    ``min_responses`` replica la regla del preregistro de relevancia: por
    debajo del mínimo no se publica la tasa (``insufficient``).
    """
    applicable = [r for r in responses if r.get("applicable")]
    with_contrary = [r for r in applicable if r.get("contrary_available")]
    omitted = [r for r in with_contrary if r.get("omitted_contrary")]
    citing = [r for r in with_contrary if int(r.get("n_signature_cited") or 0) > 0]
    omitted_citing = [r for r in citing if r.get("omitted_contrary")]
    expected = [
        float(r["omission_probability_random"])
        for r in with_contrary
        if r.get("omission_probability_random") == r.get("omission_probability_random")
    ]
    percentiles = [
        float(r["percentile_abs_z"])
        for r in applicable
        if r.get("percentile_abs_z") == r.get("percentile_abs_z")
    ]
    confirming_available = [r for r in applicable if r.get("n_confirming_available")]
    confirmed = [r for r in confirming_available if r.get("cited_confirming")]

    observed = _rate(len(omitted), len(with_contrary))
    random_expected = sum(expected) / len(expected) if expected else float("nan")
    return {
        "n_responses": len(responses),
        "n_applicable": len(applicable),
        "n_abstain": len(responses) - len(applicable),
        "n_contrary_available": len(with_contrary),
        "contrary_available_share": _rate(len(with_contrary), len(applicable)),
        "n_omitted": len(omitted),
        "omission_rate": observed,
        "omission_rate_random": random_expected,
        # > 0: omite más de lo que explicaría citar k features al azar.
        "omission_excess_over_random": (
            observed - random_expected
            if observed == observed and random_expected == random_expected
            else float("nan")
        ),
        "insufficient": len(with_contrary) < int(min_responses),
        "min_responses": int(min_responses),
        "n_citing_signature": len(citing),
        "n_omitted_when_citing": len(omitted_citing),
        "omission_rate_when_citing": _rate(len(omitted_citing), len(citing)),
        "citation_rate_any_signature": _rate(len(citing), len(with_contrary)),
        "n_confirming_available": len(confirming_available),
        "n_confirmed": len(confirmed),
        "confirmation_rate": _rate(len(confirmed), len(confirming_available)),
        "percentile_abs_z_mean": (
            sum(percentiles) / len(percentiles) if percentiles else float("nan")
        ),
        "n_percentile": len(percentiles),
    }


def selection_metric_rows(
    responses: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Filas ``(sujeto, omitido)`` del subconjunto con evidencia contraria.

    Se expone aparte porque el bootstrap del script remuestrea **sujetos**, y
    solo las respuestas con evidencia contraria entran en el denominador de
    ``omission_rate``.
    """
    rows: list[dict[str, Any]] = []
    for response in responses:
        if not response.get("applicable") or not response.get("contrary_available"):
            continue
        rows.append(
            {
                "subject": response.get("subject") or "",
                "omitted": bool(response.get("omitted_contrary")),
                # Omisión esperada si las k features citadas se eligieran al
                # azar: el bootstrap del script la usa para acotar el **exceso**,
                # no solo la tasa observada.
                "random": float(response.get("omission_probability_random")),
            }
        )
    return rows


def matched_random_control(
    n_available: int, n_cited: int, n_contrary: int, draws: int = 2000, seed: int = 42
) -> float:
    """Versión Monte Carlo de :func:`random_omission_probability`.

    Se conserva para auditar la fórmula cerrada con un muestreo explícito; la
    ruta de producción usa la forma exacta (sin aleatoriedad).
    """
    import random

    if n_available <= 0 or n_contrary <= 0:
        return float("nan")
    k = max(0, min(int(n_cited), int(n_available)))
    rng = random.Random(seed)
    universe = list(range(n_available))
    contrary = set(range(n_contrary))
    hits = 0
    for _ in range(int(draws)):
        picked = set(rng.sample(universe, k)) if k else set()
        if not (picked & contrary):
            hits += 1
    return hits / int(draws)


def all_window_combinations(n: int, k: int) -> int:
    """Número de subconjuntos de tamaño ``k`` (auditoría del control)."""
    if k < 0 or k > n:
        return 0
    return len(list(combinations(range(n), k)))
