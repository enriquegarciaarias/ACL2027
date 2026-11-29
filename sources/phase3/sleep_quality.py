"""Indicador de calidad de una ventana de sueño (H6 en la segunda tarea).

DREAMT no tiene un SQI de ingesta (sus features se extraen en
``sources/external/dreamt.py``, fuera del pipeline de WESAD), así que H6
necesitaba un indicador propio. Se define **antes de medir** y con tres piezas
que se pueden calcular sobre lo que el modelo recibe:

1. **Cobertura** — cuántas de las cuatro modalidades de la rama *wearable*
   (ECG, EDA, temperatura, acelerómetro) tienen algún valor disponible. Un
   `not available` en el prompt no es un dato: es ausencia.
2. **Plausibilidad** — los valores disponibles caen en rangos fisiológicos y no
   son señales planas (un cero de EDA es imposible: el mínimo medido es
   ~0,10 µS).
3. **Coherencia** — las features se contradicen entre sí o no: HR frente a
   `60000/RR`, EDA media frente a tónica, `std` frente a `phasic_std`, rango de
   temperatura frente a su `std`, energía del ACC frente a su media y `std`, y
   tasa de SCR frente a su conteo.

El indicador es **ciego al modelo y a la etiqueta**: solo mira la evidencia. El
contraste de H6 (¿añade algo a la confianza?) lo hace
:func:`sources.phase3.quality.incremental_auroc` con CV agrupada por sujeto.

Puntación: ``0,4·cobertura + 0,3·plausibilidad + 0,3·coherencia``, cada término
en ``[0, 1]`` y valiendo 1 cuando no hay nada que comprobar (vacío verdadero).
Se fija aquí, antes de ver ningún resultado, y no se retoca después.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

#: Features por modalidad en la vista LLM (``prompt_builder.SLEEP_FEATURES``).
MODALITY_FEATURES: dict[str, tuple[str, ...]] = {
    "ecg": ("ecg_hr_bpm", "ecg_rr_mean_ms"),
    "eda": (
        "eda_mean_us",
        "eda_std_us",
        "eda_tonic_mean_us",
        "eda_phasic_std_us",
        "eda_scr_count",
        "eda_scr_rate_per_min",
    ),
    "temp": ("temp_mean_degc", "temp_std_degc", "temp_range_degc"),
    "acc": ("acc_mean_g", "acc_std_g", "acc_p95_g", "acc_energy_g2"),
}

#: Rangos fisiológicos/técnicos. Fuera de ellos el valor es imposible y el
#: window no es interpretable aunque el canal «esté».
RANGES: dict[str, tuple[float, float]] = {
    "ecg_hr_bpm": (25.0, 220.0),
    "ecg_rr_mean_ms": (250.0, 2500.0),
    "ecg_sdnn_ms": (0.0, 1000.0),
    "ecg_rmssd_ms": (0.0, 1000.0),
    "eda_mean_us": (0.001, 60.0),
    "eda_std_us": (0.0, 60.0),
    "eda_tonic_mean_us": (0.001, 60.0),
    "eda_phasic_std_us": (0.0, 60.0),
    "eda_scr_count": (0.0, 200.0),
    "eda_scr_rate_per_min": (0.0, 200.0),
    "temp_mean_degc": (15.0, 42.0),
    "temp_std_degc": (0.0, 5.0),
    "temp_range_degc": (0.0, 15.0),
    "acc_mean_g": (0.0, 4.0),
    "acc_std_g": (0.0, 8.0),
    "acc_p95_g": (0.0, 8.0),
    "acc_energy_g2": (0.0, 64.0),
    "acc_motion_fraction": (0.0, 1.0),
}

#: Pesos de la puntuación (fijados antes de medir).
WEIGHTS = {"coverage": 0.4, "plausibility": 0.3, "coherence": 0.3}


def _finite(value: Any) -> bool:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return False
    return number == number and abs(number) != float("inf")


def coverage(values: Mapping[str, Any]) -> tuple[float, dict[str, bool]]:
    """Fracción de modalidades con al menos un valor disponible."""
    present = {
        modality: any(_finite(values.get(name)) for name in names)
        for modality, names in MODALITY_FEATURES.items()
    }
    return sum(present.values()) / len(present), present


def plausibility(values: Mapping[str, Any]) -> tuple[float, list[str]]:
    """Fracción de rangos que se cumplen; devuelve las violaciones."""
    violations: list[str] = []
    checked = 0
    for name, (low, high) in RANGES.items():
        value = values.get(name)
        if not _finite(value):
            continue
        checked += 1
        if not (low <= float(value) <= high):
            violations.append(name)
    return (1.0 - len(violations) / checked) if checked else 1.0, violations


def coherence(values: Mapping[str, Any]) -> tuple[float, list[str]]:
    """Fracción de comprobaciones cruzadas que pasan."""
    checks: list[tuple[str, bool]] = []

    hr, rr = values.get("ecg_hr_bpm"), values.get("ecg_rr_mean_ms")
    if _finite(hr) and _finite(rr) and float(rr) > 0:
        expected = 60000.0 / float(rr)
        checks.append(("ecg_hr_vs_rr", abs(float(hr) - expected) <= max(5.0, 0.1 * expected)))

    mean, tonic = values.get("eda_mean_us"), values.get("eda_tonic_mean_us")
    if _finite(mean) and _finite(tonic):
        scale = max(abs(float(mean)), abs(float(tonic)), 1e-9)
        checks.append(("eda_mean_vs_tonic", abs(float(mean) - float(tonic)) <= 0.2 * scale))

    std, phasic = values.get("eda_std_us"), values.get("eda_phasic_std_us")
    if _finite(std) and _finite(phasic):
        checks.append(("eda_std_ge_phasic", float(std) >= float(phasic) - 1e-9))

    spread, temp_std = values.get("temp_range_degc"), values.get("temp_std_degc")
    if _finite(spread) and _finite(temp_std):
        checks.append(
            ("temp_range_vs_std", float(spread) >= float(temp_std) - 1e-9)
        )

    energy, acc_mean = values.get("acc_energy_g2"), values.get("acc_mean_g")
    acc_std = values.get("acc_std_g")
    if _finite(energy) and _finite(acc_mean) and _finite(acc_std):
        expected = float(acc_mean) ** 2 + float(acc_std) ** 2
        checks.append(
            ("acc_energy_vs_moments", abs(float(energy) - expected) <= 0.35 * max(expected, 1e-9))
        )

    count, rate = values.get("eda_scr_count"), values.get("eda_scr_rate_per_min")
    if _finite(count) and _finite(rate):
        checks.append(
            ("eda_scr_rate_vs_count", abs(float(rate) - float(count)) <= 0.5)
        )

    if not checks:
        return 1.0, []
    failed = [name for name, ok in checks if not ok]
    return 1.0 - len(failed) / len(checks), failed


def sleep_quality(values: Mapping[str, Any]) -> dict[str, Any]:
    """Calidad de una ventana: cobertura, plausibilidad, coherencia y score.

    Args:
        values: ``{feature: valor o None}`` tal como los ve el modelo (los
            ``not available`` llegan como ``None``).

    Returns:
        dict: ``score`` en ``[0, 1]`` y sus tres componentes, más los nombres de
        las comprobaciones violadas (para poder auditar, no solo puntuar).
    """
    cover, present = coverage(values)
    plaus, violations = plausibility(values)
    coher, failed_checks = coherence(values)
    score = (
        WEIGHTS["coverage"] * cover
        + WEIGHTS["plausibility"] * plaus
        + WEIGHTS["coherence"] * coher
    )
    return {
        "score": float(score),
        "coverage": float(cover),
        "plausibility": float(plaus),
        "coherence": float(coher),
        "modalities": present,
        "range_violations": violations,
        "coherence_failures": failed_checks,
    }


def quality_by_condition(
    per_condition: Mapping[str, Mapping[str, Mapping[str, Any]]],
) -> dict[str, dict[str, dict[str, Any]]]:
    """Aplica :func:`sleep_quality` a ``{condición: {ventana: valores}}``."""
    return {
        condition: {
            window: sleep_quality(values) for window, values in windows.items()
        }
        for condition, windows in per_condition.items()
    }
