"""Constructor de prompts para el LLM (Fase 2).

Construye prompts en inglés a partir de las representaciones LLM filtradas
(vistas ``numeric_llm`` y ``text_llm`` generadas en Fase 1).

Invariantes anti-leakage:
- Nunca se incluyen etiquetas (label), tiempos absolutos, IDs reales de
  ventana o sujeto, SQI, cobertura, flags ni procedencia.
- Solo se incluyen los canales del conjunto mínimo experimental (EDA + HR).
- Nunca se trunca el prompt: si excede ``num_ctx``, se registra como
  exclusión y no se genera el prompt.
"""

from __future__ import annotations

import hashlib
import re
from typing import Any, Iterable, Mapping

from sources.ingestion.represent import LLM_ALLOWED_FEATURES
from sources.phase2.binary_variants import (
    DEFAULT_NONSTRESS_VARIANT,
    heading_for,
    render_rules,
    render_task_note,
    variant_classes,
)
from sources.phase2.response_schema import (
    DECISION_MODE_AFFECTIVE,
    DECISION_MODE_SLEEP4,
    DECISION_MODE_STRESS_BINARY,
    DECISION_MODES,
)

# Conjunto mínimo de canales experimental: EDA + frecuencia cardíaca.
# Features de chest_EDA y chest_ECG que se envían al LLM.
EDA_HR_FEATURES: tuple[str, ...] = (
    # EDA (chest_EDA)
    "eda_mean_us",
    "eda_std_us",
    "eda_slope_us_per_s",
    "eda_tonic_mean_us",
    "eda_phasic_std_us",
    "eda_scr_count",
    "eda_scr_rate_per_min",
    "eda_scr_amplitude_mean_us",
    "eda_scr_amplitude_max_us",
    # HR / cardiovascular (chest_ECG)
    "ecg_hr_bpm",
    "ecg_rr_mean_ms",
    "ecg_sdnn_ms",
    "ecg_rmssd_ms",
    "ecg_n_beats",
)

# Features adicionales para ampliar el conjunto experimental.
# Estas modalidades de pecho pueden ayudar a diferenciar estados que EDA+HR
# no puede distinguir (ej. baseline vs meditation vs amusement).
ADDITIONAL_FEATURES: tuple[str, ...] = (
    # Respiración (chest_Resp)
    "resp_rate_bpm",
    "resp_interval_cv",
    "resp_amplitude_pct",
    "resp_std_pct",
    "resp_n_cycles",
    # Temperatura (chest_Temp)
    "temp_mean_degc",
    "temp_std_degc",
    "temp_slope_degc_per_s",
    "temp_range_degc",
    # Pulsómetro (chest_BVP) — NO incluido: ``bvp`` se extrae de ``wrist_BVP``
    # y pertenece a la vista de muñeca. Se reserva para el experimento de
    # sobre-confianza en medidas derivadas (HR de BVP vs ECG de referencia).
)

# Modalidades de pecho permitidas (excluye muñeca, incluida bvp).
CHEST_MODALITIES: frozenset[str] = frozenset({"ecg", "eda", "resp", "temp"})

# Las features del prompt deben ser un subconjunto de las que contiene la
# representación LLM curada; si no, numeric y text volverían a divergir.
_CURATED_FEATURES = set(EDA_HR_FEATURES) | set(ADDITIONAL_FEATURES)
if not _CURATED_FEATURES <= LLM_ALLOWED_FEATURES:  # pragma: no cover
    raise RuntimeError(
        "features del prompt no incluidas en LLM_ALLOWED_FEATURES: "
        f"{sorted(_CURATED_FEATURES - LLM_ALLOWED_FEATURES)}"
    )

# Expresiones regulares para detectar fugas de información prohibida en el prompt.
LEAKAGE_PATTERNS: dict[str, re.Pattern[str]] = {
    # Fuga de etiqueta real: asignación explícita de una etiqueta a la ventana
    # (ej. "label: stress", "this window is baseline", "true label: meditation").
    # La mera mención de las opciones en el esquema JSON de salida no es fuga.
    "labels": re.compile(
        r"\b(label|state|condition|true label|ground truth)\s*[:=]\s*"
        r"(baseline|stress|amusement|meditation)\b"
        r"|\b(window|this|the subject|the patient)\s+(is|was|are)\s+"
        r"(in\s+)?(a\s+)?(an\s+)?(baseline|stress|amusement|meditation)\b",
        re.IGNORECASE,
    ),
    # Timestamps absolutos y fechas (hora:minuto:segundo, o YYYY-MM-DD).
    # Las duraciones relativas (ej. "60 s" de ventana) son contexto legítimo,
    # no timestamps absolutos.
    "timestamps": re.compile(r"\d{2}:\d{2}:\d{2}|\d{4}-\d{2}-\d{2}"),
    "subject_ids": re.compile(r"\bS\d+\b"),
    "window_ids": re.compile(r"\bwindow_\d+\b|w\d{5,}"),
    "quality_terms": re.compile(
        r"\b(sqi|quality|coverage|flag)\b", re.IGNORECASE
    ),
}

# Ejemplos few-shot para mitigar el sesgo del modelo hacia "stress".
#
# PROVENANCE (corregido 2026-11-09): los valores son **medianas por clase
# calculadas solo con los sujetos de desarrollo** (S2, S3, S4; 138 ventanas),
# nunca con el conjunto de evaluación. Antes usaban las medias de las 705
# ventanas evaluadas, lo que constituía una fuga de estadísticos del conjunto
# de test al prompt. Ver ``docs/split_dev_test.md``.
#
# No se incluyen temperatura ni BVP: la temperatura deriva con el orden del
# protocolo WESAD (confusor) y BVP es una modalidad de muñeca reservada para el
# experimento de medidas derivadas.
from sources.phase2.development_split import (  # noqa: E402
    DEV_CLASS_COUNTS,
    DEV_N_WINDOWS,
    DEV_SUBJECTS,
)

FEW_SHOT_PROVENANCE = {
    "subjects": list(DEV_SUBJECTS),
    "n_windows": DEV_N_WINDOWS,
    "class_counts": dict(DEV_CLASS_COUNTS),
    "statistic": "median per class (rounded)",
    "split_version": "1.0",
}

#: Medianas por clase en unidades absolutas (solo sujetos de desarrollo).
FEW_SHOT_EXEMPLARS: dict[str, dict[str, float]] = {
    "baseline": {
        "ecg_hr_bpm": 58.7,
        "ecg_rmssd_ms": 91.0,
        "eda_mean_us": 1.6,
        "eda_scr_count": 0,
        "resp_rate_bpm": 17.6,
    },
    "stress": {
        "ecg_hr_bpm": 79.5,
        "ecg_rmssd_ms": 40.9,
        "eda_mean_us": 4.3,
        "eda_scr_count": 4,
        "resp_rate_bpm": 13.7,
    },
    "amusement": {
        "ecg_hr_bpm": 61.8,
        "ecg_rmssd_ms": 89.3,
        "eda_mean_us": 1.4,
        "eda_scr_count": 0,
        "resp_rate_bpm": 17.7,
    },
    "meditation": {
        "ecg_hr_bpm": 62.2,
        "ecg_rmssd_ms": 77.4,
        "eda_mean_us": 2.0,
        "eda_scr_count": 0,
        "resp_rate_bpm": 12.8,
    },
}

#: Medianas por clase en z intra-sujeto (solo sujetos de desarrollo).
FEW_SHOT_EXEMPLARS_STANDARDIZED: dict[str, dict[str, float]] = {
    "baseline": {
        "ecg_hr_bpm": -0.1,
        "ecg_rmssd_ms": 0.0,
        "eda_mean_us": -0.1,
        "eda_scr_count": 0.0,
        "resp_rate_bpm": 0.2,
    },
    "stress": {
        "ecg_hr_bpm": 2.1,
        "ecg_rmssd_ms": -1.0,
        "eda_mean_us": 1.3,
        "eda_scr_count": 2.0,
        "resp_rate_bpm": -0.3,
    },
    "amusement": {
        "ecg_hr_bpm": -0.2,
        "ecg_rmssd_ms": 0.5,
        "eda_mean_us": 0.0,
        "eda_scr_count": 0.0,
        "resp_rate_bpm": 0.5,
    },
    "meditation": {
        "ecg_hr_bpm": -0.3,
        "ecg_rmssd_ms": 0.5,
        "eda_mean_us": -0.1,
        "eda_scr_count": 0.0,
        "resp_rate_bpm": -0.8,
    },
}

# Variante para la vista estandarizada por sujeto (E12). Los valores son
# z-scores intra-sujeto: 0 = media de la sesión del sujeto, +1 = 1 DE por
# encima. Los ejemplos son ilustrativos y usan la misma escala.
STANDARDIZED_NOTE = (
    "All feature values are within-subject standardized scores: 0 is the "
    "subject's session reference and +1 is one scale unit above it. Small "
    "deviations (within about ±1) are normal. Use the dominant pattern across "
    "features; abstain only when key features are missing or clearly contradictory."
)

#: Variante para la tarea de sueño: la referencia es la noche completa del
#: sujeto, no una «sesión». El resto del texto se mantiene idéntico para que la
#: representación sea la misma (H3 compara formatos, no redacciones).
SLEEP_STANDARDIZED_NOTE = STANDARDIZED_NOTE.replace(
    "the subject's session reference", "the subject's whole-night reference"
)

STANDARDIZED_RUBRIC = """Physiological decision guidance (use patterns, not fixed thresholds):
- stress: heart rate and EDA/SCR clearly above the subject's reference.
- meditation: respiratory rate clearly below the subject's reference, with heart rate at or below the reference and HRV at or above it.
- amusement: features close to the subject's reference with a slightly elevated respiratory rate.
- baseline: features close to the subject's reference without a consistent activation pattern.
If one pattern clearly applies, classify; if the evidence is contradictory or missing, abstain."""

#: Razonamientos por clase. Deben ser coherentes con los valores de desarrollo.
FEW_SHOT_REASONING: dict[str, str] = {
    "baseline": (
        "Resting heart rate with high HRV and a low SCR count, plus a normal "
        "waking respiratory rate, is consistent with baseline."
    ),
    "stress": (
        "Elevated heart rate and EDA with reduced HRV and several SCR bursts "
        "indicates an acute stress response."
    ),
    "amusement": (
        "Heart rate, EDA and SCR count are close to baseline, with a slightly "
        "higher respiratory rate; these channels do not separate amusement strongly."
    ),
    "meditation": (
        "High HRV together with a markedly lower respiratory rate and minimal "
        "SCR indicates a relaxed, meditative state."
    ),
}

INTER_SUBJECT_NOTE = (
    "Note: feature values vary substantially across subjects; rely on the "
    "joint pattern and relative levels rather than fixed population thresholds."
)


def format_example_value(value: float, standardized: bool) -> str:
    """Formatea un valor de ejemplo (con signo explícito en z-scores)."""
    if not standardized:
        return str(value)
    if value == 0:
        return "0.0"
    return f"{value:+.1f}"


def render_few_shot_examples(
    exemplars: dict[str, dict[str, float]],
    standardized: bool = False,
) -> str:
    """Renderiza los ejemplos few-shot a partir de los valores de desarrollo."""
    unit = "SD" if standardized else ""
    title = (
        "Examples (illustrative within-subject standardized patterns, not fixed thresholds):"
        if standardized
        else "Examples (illustrative patterns, not fixed thresholds):"
    )
    lines = [title, ""]
    for index, (label, values) in enumerate(exemplars.items(), start=1):
        heading = label.capitalize()
        if label == "baseline":
            heading = "Baseline"
        features = ", ".join(
            f"{name}={format_example_value(value, standardized)} {unit}".strip()
            for name, value in values.items()
        )
        lines.append(f"Example {index} - {heading}:")
        lines.append(f"Features: {features}")
        lines.append(f"Decision: {label}")
        lines.append(f"Reasoning: {FEW_SHOT_REASONING[label]}")
        lines.append("")
    return "\n".join(lines).rstrip()


FEW_SHOT_EXAMPLES: str = render_few_shot_examples(FEW_SHOT_EXEMPLARS)
FEW_SHOT_EXAMPLES_STANDARDIZED: str = render_few_shot_examples(
    FEW_SHOT_EXEMPLARS_STANDARDIZED, standardized=True
)



# Comprobación de consistencia explícita para prompts sobre la vista centrada.
# En z-scores intra-sujeto las relaciones aritméticas exactas no se pueden
# recalcular, pero las features ligadas por una misma señal deben estar en
# niveles estandarizados parecidos. Esa comprobación sí es verificable.
CONSISTENCY_RULE_STANDARDIZED: str = """Consistency check (perform before deciding):
The values are within-subject standardized scores, so features driven by the same underlying events must be at similar levels:
- ecg_n_beats and ecg_hr_bpm should be at similar standardized levels.
- eda_scr_count and eda_scr_rate_per_min should be at similar standardized levels.
- eda_mean_us and eda_tonic_mean_us should be at similar standardized levels.
- resp_n_cycles and resp_rate_bpm should be at similar standardized levels.
- eda_scr_amplitude_mean_us should not be at a higher standardized level than eda_scr_amplitude_max_us.
If any of these pairs differs by more than about 1.5 scale units, the window is internally inconsistent: set decision to "abstain" and name the contradicting pair in the reasoning."""


# Variante binaria (P2): endpoint primario ``stress`` vs ``non-stress``.
# Por defecto se reproduce la tarea de Schmidt et al. (2018): ``non-stress``
# agrupa ``baseline`` y ``amusement``. ``meditation`` se excluye porque en el
# diseño original es una fase de de-excitación, no una clase afectiva. Las
# variantes alternativas son sensibilidades declaradas (``binary_variants.py``).
_DEFAULT_NONSTRESS_CLASSES = variant_classes(DEFAULT_NONSTRESS_VARIANT)
BINARY_TASK_NOTE: str = render_task_note(_DEFAULT_NONSTRESS_CLASSES)

#: Razonamientos para el prompt binario (coherentes con los valores de dev).
BINARY_FEW_SHOT_REASONING: dict[str, str] = {
    "stress": (
        "Elevated heart rate and EDA with reduced HRV and several SCR bursts "
        "indicates an acute stress response."
    ),
    "baseline": (
        "Resting heart rate with high HRV and a low SCR count, plus a normal "
        "waking respiratory rate, indicates no stress response."
    ),
    "amusement": (
        "Heart rate, HRV and SCR are close to the baseline pattern, so this "
        "window does not indicate an acute stress response."
    ),
    "meditation": (
        "High HRV together with a markedly lower respiratory rate and minimal "
        "SCR reflects a relaxed state, not stress."
    ),
}


def render_binary_few_shot_examples(
    exemplars: dict[str, dict[str, float]],
    standardized: bool = False,
    classes: tuple[str, ...] | None = None,
) -> str:
    """Renderiza los ejemplos few-shot del prompt binario (solo dev).

    Args:
        exemplars: medianas por clase de los sujetos de desarrollo.
        standardized: si True, formatea los valores como z-scores.
        classes: estados ``non-stress`` que se muestran. Por defecto, la
            variante ``schmidt`` (``baseline`` + ``amusement``); ``meditation``
            queda fuera.
    """
    classes = tuple(classes) if classes is not None else _DEFAULT_NONSTRESS_CLASSES
    unit = "SD" if standardized else ""
    title = (
        "Examples (illustrative within-subject standardized patterns, not fixed thresholds):"
        if standardized
        else "Examples (illustrative patterns, not fixed thresholds):"
    )
    layout = [("stress", "Stress")] + [
        (label, heading_for(label)) for label in classes
    ]
    lines = [title, ""]
    for index, (label, heading) in enumerate(layout, start=1):
        values = exemplars[label]
        features = ", ".join(
            f"{name}={format_example_value(value, standardized)} {unit}".strip()
            for name, value in values.items()
        )
        decision = "stress" if label == "stress" else "non-stress"
        lines.append(f"Example {index} - {heading}:")
        lines.append(f"Features: {features}")
        lines.append(f"Decision: {decision}")
        lines.append(f"Reasoning: {BINARY_FEW_SHOT_REASONING[label]}")
        lines.append("")
    return "\n".join(lines).rstrip()


BINARY_FEW_SHOT_EXAMPLES: str = render_binary_few_shot_examples(FEW_SHOT_EXEMPLARS)
BINARY_FEW_SHOT_EXAMPLES_STANDARDIZED: str = render_binary_few_shot_examples(
    FEW_SHOT_EXEMPLARS_STANDARDIZED, standardized=True
)

BINARY_SCHEMA_DECISION: str = '"stress" | "non-stress" | "abstain"'

BINARY_RULES: tuple[str, ...] = render_rules(_DEFAULT_NONSTRESS_CLASSES)

# Validación externa (P3) con K-EmoCon: arousal y valencia alta vs baja.
AROUSAL_TASK_NOTE: str = (
    "Task: decide whether this 60-second window shows higher (decision "
    "\"high-arousal\") or lower (decision \"low-arousal\") physiological arousal "
    "than the participant's own typical level."
)
AROUSAL_SCHEMA_DECISION: str = '"high-arousal" | "low-arousal" | "abstain"'
AROUSAL_RULES: tuple[str, ...] = (
    '- Use "high-arousal" when activation is above the participant\'s typical level.',
    '- Use "low-arousal" when activation is at or below that level.',
)

VALENCE_TASK_NOTE: str = (
    "Task: decide whether this 60-second window reflects a more positive "
    "(decision \"high-valence\") or more negative (decision \"low-valence\") "
    "affective state than the participant's own typical level."
)
VALENCE_SCHEMA_DECISION: str = '"high-valence" | "low-valence" | "abstain"'
VALENCE_RULES: tuple[str, ...] = (
    '- Use "high-valence" when the pattern is more positive than typical.',
    '- Use "low-valence" when the pattern is more negative than typical.',
)

#: Tareas binarias disponibles fuera del endpoint de estrés.
BINARY_TASKS: dict[str, str] = {
    "stress_binary": BINARY_TASK_NOTE,
    "arousal_binary": AROUSAL_TASK_NOTE,
    "valence_binary": VALENCE_TASK_NOTE,
}
BINARY_SCHEMAS: dict[str, str] = {
    "stress_binary": BINARY_SCHEMA_DECISION,
    "arousal_binary": AROUSAL_SCHEMA_DECISION,
    "valence_binary": VALENCE_SCHEMA_DECISION,
}
BINARY_RULE_SETS: dict[str, tuple[str, ...]] = {
    "stress_binary": BINARY_RULES,
    "arousal_binary": AROUSAL_RULES,
    "valence_binary": VALENCE_RULES,
}

# ---------------------------------------------------------------------------
# Segunda tarea base (DREAMT): estadios de sueño
# ---------------------------------------------------------------------------
# El bloque se redacta en inglés (es el texto que ve el modelo) y no menciona
# el dataset, el sujeto ni la hora de la noche: la tarea se describe por la
# fisiología, no por el protocolo. N3 no aparece en el espacio de decisión
# (preregistro §6), así que el prompt no lo ofrece ni como opción ni como
# distractor.

SLEEP_TASK_NOTE: str = (
    "Task: classify the sleep stage of a 60-second window from wearable "
    "signals (heart rate, skin conductance, skin temperature and wrist "
    "movement). Stages: "
    "wake, n1 (light transition), n2 (stable non-REM), rem (rapid eye movement)."
)

SLEEP_SCHEMA_DECISION: str = '"wake" | "n1" | "n2" | "rem" | "abstain"'

SLEEP_RULES: tuple[str, ...] = (
    '- Use "wake" when movement, heart rate and skin conductance activity are '
    "jointly elevated.",
    '- Use "n2" when movement is minimal and heart rate is below the '
    "night reference.",
    '- Use "rem" when movement is minimal but skin conductance activity is '
    "above the night reference (REM is not a quiet stage for the autonomic "
    "system).",
    '- Use "n1" only when the pattern clearly differs from n2 in the direction '
    "of wake, without reaching the wake pattern.",
    "- Movement is direct evidence in this task, not a confounder: use it.",
    "- If the channels needed to separate the candidate stages are missing or "
    'contradict each other, set decision to "abstain".',
)

#: Features que ve el modelo en esta tarea (18 = 2 ecg + 7 eda + 4 temp + 5 acc).
#:
#: Quedan fuera cinco claves del vocabulario común:
#:
#: * ``ecg_sdnn_ms``, ``ecg_rmssd_ms`` y ``ecg_n_beats``: la rama *wearable* no
#:   permite HRV (desviación D7).
#: * ``eda_scr_amplitude_mean_us`` y ``eda_scr_amplitude_max_us``: están nulas
#:   en el 91 % de las 2.295 ventanas medidas (la EDA de muñeca apenas produce
#:   SCR). Dejarlas dentro enseñaría al modelo que «not available» es el estado
#:   normal y debilitaría la detección de ausencia (H4).
SLEEP_FEATURES: tuple[str, ...] = (
    "ecg_hr_bpm",
    "ecg_rr_mean_ms",
    "eda_mean_us",
    "eda_std_us",
    "eda_slope_us_per_s",
    "eda_tonic_mean_us",
    "eda_phasic_std_us",
    "eda_scr_count",
    "eda_scr_rate_per_min",
    "temp_mean_degc",
    "temp_std_degc",
    "temp_slope_degc_per_s",
    "temp_range_degc",
    "acc_mean_g",
    "acc_std_g",
    "acc_p95_g",
    "acc_energy_g2",
    "acc_motion_fraction",
)

#: Modalidades presentes en la rama *wearable* (sin respiración ni EMG).
SLEEP_MODALITIES: frozenset[str] = frozenset({"ecg", "eda", "temp", "acc"})

#: Razonamientos de los ejemplos de sueño. Se redactan sobre el **patrón**
#: (arriba/abajo de la referencia de la noche) y no sobre cifras concretas,
#: porque los valores se calculan en tiempo de ejecución desde los sujetos de
#: desarrollo y no deben contradecirlos.
SLEEP_FEW_SHOT_REASONING: dict[str, str] = {
    "wake": (
        "Movement well above the night reference together with a heart rate "
        "above it indicates wake."
    ),
    "n1": (
        "Movement and heart rate between those of wake and stable sleep, "
        "without a distinctive autonomic pattern, is consistent with N1."
    ),
    "n2": (
        "Minimal movement with heart rate below the night reference and no "
        "skin conductance activity above it is consistent with stable N2 sleep."
    ),
    "rem": (
        "Minimal movement with skin conductance activity at or above the night "
        "reference, without the heart-rate elevation of wake, is consistent "
        "with REM."
    ),
}


def render_sleep_few_shot_examples(
    exemplars: Mapping[str, Mapping[str, float]],
    reasoning: Mapping[str, str] | None = None,
) -> str:
    """Renderiza ejemplos few-shot de estadios a partir de los sujetos de dev.

    Los valores llegan ya calculados por el runner desde los sujetos de
    desarrollo (``S002``, ``S010``, ``S026``) en la escala z intra-sujeto. No se
    fijan aquí para que no puedan quedar desfasados de los datos ni convertirse
    en una fuga de estadísticos de evaluación.
    """
    order = ("wake", "n1", "n2", "rem")
    labels = {
        "wake": "Wake",
        "n1": "N1 (light transition)",
        "n2": "N2 (stable non-REM)",
        "rem": "REM",
    }
    lines = [
        "Examples (illustrative within-subject standardized patterns, not fixed thresholds):",
        "",
    ]
    index = 0
    for label in order:
        values = exemplars.get(label)
        if not values:
            continue
        index += 1
        features = ", ".join(
            f"{name}={format_example_value(value, True)} SD"
            for name, value in values.items()
        )
        lines.append(f"Example {index} - {labels[label]}:")
        lines.append(f"Features: {features}")
        lines.append(f"Decision: {label}")
        if reasoning and reasoning.get(label):
            lines.append(f"Reasoning: {reasoning[label]}")
        lines.append("")
    return "\n".join(lines).rstrip()

# Rúbrica de confianza graduada (P4). El modelo tiende a saturar la confianza
# en un único valor (85 en 703/705 respuestas del corpus), lo que inutiliza la
# calibración y el umbral selectivo. Esta rúbrica ancla la escala a la fuerza
# de la evidencia y prohíbe explícitamente el valor por defecto.
GRADED_CONFIDENCE_RUBRIC: str = """Confidence guidance (use the whole range; do not default to one fixed value):
- 50-60: the evidence is ambiguous or mixed; the pattern is weak.
- 60-75: moderate; some features support the decision and others do not.
- 75-90: strong; most features agree with the decision.
- 90-100: very strong; nearly all features agree and none contradicts the decision.
Set confidence to the value that best reflects how strongly the features support your decision."""


RHYTHM_TASK_NOTE: str = (
    "Task: classify a single-lead ECG recording into one of four rhythm "
    "classes: \"normal\" (normal sinus rhythm), \"af\" (atrial fibrillation), "
    "\"other-rhythm\" (any other rhythm) or \"noisy\" (the recording is too "
    "noisy to be interpreted). Use \"abstain\" only when the available "
    "features do not allow a decision."
)
RHYTHM_SCHEMA_DECISION: str = (
    '"normal" | "af" | "other-rhythm" | "noisy" | "abstain"'
)
RHYTHM_RULES: tuple[str, ...] = (
    '- Use "noisy" when the tracing cannot support any rhythm interpretation.',
    '- Use "other-rhythm" for rhythms that are neither normal sinus nor AF.',
    "- Base the decision only on the ECG features provided.",
)


RHYTHM_REASONING: dict[str, str] = {
    "normal": "Regular rhythm with heart rate and HRV close to the population reference.",
    "af": "Markedly irregular RR intervals with elevated SDNN/RMSSD suggest atrial fibrillation.",
    "other-rhythm": "Rhythm is neither clearly regular nor typical of atrial fibrillation.",
    "noisy": "The features are inconsistent or dominated by artifact, so the tracing cannot be interpreted.",
}


def render_rhythm_examples(exemplars: Mapping[str, Mapping[str, float]]) -> str:
    """Renderiza ejemplos few-shot de ritmo a partir de valores de desarrollo."""
    lines = ["Examples (illustrative patterns from development recordings, not fixed thresholds):", ""]
    for index, (label, values) in enumerate(exemplars.items(), start=1):
        features = ", ".join(f"{name}={value:+.2f} SD" for name, value in values.items())
        lines.append(f"Example {index} - {label.capitalize()}:")
        lines.append(f"Features: {features}")
        lines.append(f"Decision: {label}")
        lines.append(f"Reasoning: {RHYTHM_REASONING.get(label, '')}")
        lines.append("")
    return "\n".join(lines).rstrip()


def build_rhythm_prompt(
    payload: Mapping[str, Any],
    window_id_opaque: str,
    duration_s: float | None = None,
    num_ctx: int = 32768,
    dataset_note: str | None = None,
    few_shot_examples: str | None = None,
) -> str:
    """Construye el prompt de clasificación de ritmo (PhysioNet 2017).

    Sin few-shot: no hay ejemplos de este dataset y fabricarlos introduciría
    sesgo. Los valores son z poblacionales calculados con registros de
    desarrollo.
    """
    lines: list[str] = []
    lines.append("You are a clinical ECG analysis assistant.")
    lines.append("")
    lines.append(RHYTHM_TASK_NOTE)
    lines.append("")
    if dataset_note:
        lines.append(dataset_note)
        lines.append("")
    lines.append(
        "All feature values are population-standardized scores computed from "
        "development recordings: 0 is the population reference and +1 is one "
        "scale unit above it."
    )
    lines.append("")
    if few_shot_examples:
        lines.append(few_shot_examples)
        lines.append("")
        lines.append("Now classify the following recording based only on its features:")
        lines.append("")
    lines.append("Input features (single-lead ECG):")
    lines.append("")
    for modality, feature_block in payload.get("modalities", {}).items():
        lines.append(f"Modality: {modality.upper()}")
        for name, meta in feature_block.items():
            lines.append(f"  - {_format_numeric_feature(name, meta)}")
        lines.append("")
    lines.append(f"Window ID (opaque): {window_id_opaque}")
    if duration_s is not None:
        lines.append(f"Window duration: {duration_s} s")
    lines.append("")
    lines.append("Respond ONLY with a JSON object containing exactly these keys:")
    lines.append("")
    lines.append("{")
    lines.append(f'  "decision": {RHYTHM_SCHEMA_DECISION},')
    lines.append('  "confidence": <integer 0-100>,')
    lines.append('  "claims": [')
    lines.append('    {"metric": "<feature name>", "channel": "<modality>", "direction": "increase|decrease|stable", "magnitude": "low|medium|high"}')
    lines.append("  ],")
    lines.append('  "reasoning": "<brief explanation>"')
    lines.append("}")
    lines.append("")
    lines.append("Rules:")
    lines.append("- Use only the features provided above. Do not invent data.")
    lines.append('- If the evidence is insufficient, set decision to "abstain".')
    lines.append("- confidence must be an integer between 0 and 100.")
    lines.append("- Each claim must reference a real feature from the input.")
    for rule in RHYTHM_RULES:
        lines.append(rule)
    lines.append("- Respond with valid JSON only. No markdown, no extra text.")

    prompt = "\n".join(lines)
    estimated = estimate_tokens(prompt)
    if estimated > num_ctx:
        raise ValueError(
            f"Prompt excede num_ctx: {estimated} tokens estimados > {num_ctx}. "
            "Exclusión registrada, no se trunca."
        )
    return prompt


def estimate_tokens(text: str) -> int:
    """Estima el número de tokens de un texto (aproximación conservadora).

    Usa ~4 caracteres por token, redondeando hacia arriba. No requiere
    tokenizer externo y sirve para rechazar prompts demasiado largos antes
    de enviar al LLM.
    """
    if not text:
        return 0
    return -(-len(text) // 4)  # ceil division


def filter_eda_hr_modalities(
    modalities: Mapping[str, dict[str, Any]],
    include_additional: bool = False,
    allowed_modalities: Iterable[str] | None = None,
    feature_allowlist: Iterable[str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Filtra un bloque de modalidades para incluir solo EDA + HR.

    Devuelve una copia con solo las features listadas en ``EDA_HR_FEATURES``
    y solo de las modalidades de pecho (``ecg`` y ``eda``). Las modalidades
    de muñeca (``wrist_*``) u otras (``bvp``, ``resp``, ``temp``) se excluyen
    porque no forman parte del conjunto mínimo experimental.

    Si ``include_additional`` es True, también se incluyen las modalidades
    de pecho adicionales (``resp``, ``temp``, ``bvp``) con sus features
    definidas en ``ADDITIONAL_FEATURES``. Esto puede ayudar a diferenciar
    estados que EDA+HR sola no distingue (ej. baseline vs meditation).

    ``allowed_modalities`` y ``feature_allowlist`` sustituyen ambos criterios y
    los usan las tareas de otros datasets. En la tarea de sueño el acelerómetro
    **sí** es evidencia (en WESAD era un confusor de movimiento), así que la
    lista blanca incluye ``acc``.

    Las modalidades que no contienen ninguna feature permitida se omiten.
    """
    if feature_allowlist is not None or allowed_modalities is not None:
        allowed = set(feature_allowlist) if feature_allowlist is not None else None
        modalities_allowed = (
            set(allowed_modalities) if allowed_modalities is not None else None
        )
        filtered: dict[str, dict[str, Any]] = {}
        for modality, feature_block in modalities.items():
            if modalities_allowed is not None and modality not in modalities_allowed:
                continue
            kept = {
                name: meta
                for name, meta in feature_block.items()
                if allowed is None or name in allowed
            }
            if kept:
                filtered[modality] = kept
        return filtered

    allowed = set(EDA_HR_FEATURES)
    if include_additional:
        allowed = allowed | set(ADDITIONAL_FEATURES)
        allowed_modalities = CHEST_MODALITIES
    else:
        allowed_modalities = {"ecg", "eda"}
    filtered: dict[str, dict[str, Any]] = {}
    for modality, feature_block in modalities.items():
        # Excluir modalidades de muñeca y otras no permitidas.
        if modality not in allowed_modalities:
            continue
        kept = {
            name: meta
            for name, meta in feature_block.items()
            if name in allowed
        }
        if kept:
            filtered[modality] = kept
    return filtered


def _format_numeric_feature(name: str, meta: dict[str, Any]) -> str:
    """Formatea una feature numérica como 'label: value unit'."""
    value = meta.get("value")
    unit = meta.get("unit")
    if value is None:
        return f"{name}: not available"
    suffix = f" {unit}" if unit else ""
    return f"{name}: {value}{suffix}"


def build_numeric_prompt(
    payload: Mapping[str, Any],
    window_id_opaque: str,
    duration_s: float | None = None,
    num_ctx: int = 32768,
    use_few_shot: bool = False,
    include_additional: bool = False,
    standardized: bool = False,
    rubric: bool = False,
    consistency_check: bool = False,
    decision_mode: str = "affective",
    graded_confidence: bool = False,
    dataset_note: str | None = None,
    nonstress_classes: tuple[str, ...] | None = None,
    extra_examples: str | None = None,
    allowed_modalities: Iterable[str] | None = None,
    feature_allowlist: Iterable[str] | None = None,
    feature_header: str | None = None,
    modality_titles: Mapping[str, str] | None = None,
) -> str:
    """Construye un prompt en inglés a partir de una representación ``numeric_llm``.

    Incluye solo las features EDA + HR del conjunto mínimo experimental.

    Args:
        payload: payload de la representación ``numeric_llm`` (dict con
            ``modalities``, ``feature_version``, ``window``).
        window_id_opaque: identificador opaco de la ventana (ya generado
            por la vista LLM, nunca el ID real).
        duration_s: duración de la ventana en segundos (opcional, solo para
            contexto, nunca tiempos absolutos).
        num_ctx: tamaño máximo de contexto del modelo en tokens. Si el
            prompt estimado excede este valor, se lanza ``ValueError``.
        use_few_shot: si True, incluye ejemplos few-shot (uno por clase
            afectiva) para mitigar el sesgo del modelo hacia "stress".
        include_additional: si True, incluye modalidades adicionales de pecho
            (resp, temp, bvp) además de EDA+HR.
        standardized: si True, el prompt describe la escala como z-scores
            intra-sujeto (vista E12).
        rubric: si True, añade la rúbrica fisiológica explícita (solo en la
            vista estandarizada; empeoró la calibración en S3).
        consistency_check: si True, añade la comprobación de consistencia
            interna verificable en la escala estandarizada (P1 de Fase 2).
        graded_confidence: si True, añade la rúbrica de confianza graduada
            (P4) para evitar la saturación de la confianza en un valor fijo.
        dataset_note: nota opcional (sin etiquetas) sobre los canales
            disponibles; se usa en datasets externos (P3) cuando faltan
            modalidades respecto a WESAD.
        nonstress_classes: clases de WESAD que forman ``non-stress`` en el
            prompt binario. Por defecto, la variante ``schmidt``
            (``baseline`` + ``amusement``); ``meditation`` queda fuera.
        extra_examples: bloque de ejemplos ya renderizado que sustituye a los
            ejemplos afectivos o binarios. Lo usa la tarea de sueño, cuyos
            ejemplares se calculan en tiempo de ejecución desde los sujetos de
            desarrollo.
        allowed_modalities: modalidades que se muestran al modelo. Sin este
            argumento se aplica el filtro EDA+HR de WESAD; con él se sustituye
            por la lista blanca del dataset externo (p. ej. ``eda`` + ``bvp``
            en UBFC-Phys).
        feature_allowlist: features que se conservan del payload. Se usa junto
            con ``allowed_modalities`` para que la vista del LLM y la lista de
            features del dataset no puedan divergir.
        feature_header: encabezado de la tabla de features. Permite describir
            la evidencia real de un dataset externo (p. ej. «wrist EDA») sin
            cambiar el resto del prompt.
        modality_titles: títulos legibles por modalidad. Sirve para presentar
            ``bvp`` como «PULSE (BVP/PPG)» en lugar de «BVP», sin renombrar la
            clave del payload ni el canal de los claims.

    Returns:
        string del prompt listo para enviar al LLM.

    Raises:
        ValueError: si el prompt estimado excede ``num_ctx`` (exclusión
            registrada, no se trunca).
    """
    sleep = decision_mode == DECISION_MODE_SLEEP4
    if sleep:
        modalities = filter_eda_hr_modalities(
            payload.get("modalities", {}),
            allowed_modalities=SLEEP_MODALITIES,
            feature_allowlist=SLEEP_FEATURES,
        )
    elif feature_allowlist is not None or allowed_modalities is not None:
        # Dataset externo con su propia lista de canales (UBFC-Phys). Se
        # sustituye el filtro de pecho de WESAD, que descartaría la EDA y el
        # BVP de muñeca.
        modalities = filter_eda_hr_modalities(
            payload.get("modalities", {}),
            allowed_modalities=allowed_modalities,
            feature_allowlist=feature_allowlist,
        )
    else:
        modalities = filter_eda_hr_modalities(
            payload.get("modalities", {}), include_additional=include_additional
        )

    if decision_mode not in DECISION_MODES:
        raise ValueError(
            f"decision_mode no válido: {decision_mode}. "
            f"Valores permitidos: {sorted(DECISION_MODES)}"
        )
    binary = decision_mode in BINARY_TASKS
    classes = (
        tuple(nonstress_classes)
        if nonstress_classes is not None
        else _DEFAULT_NONSTRESS_CLASSES
    )

    lines: list[str] = []
    lines.append("You are a physiological signal analysis assistant.")
    lines.append("")
    if sleep:
        lines.append(SLEEP_TASK_NOTE)
        features_header = (
            "Input features (within-subject z-scores; 0 = subject mean, "
            "±1 = 1 standard deviation):"
            if standardized
            else "Input features (wearable channels):"
        )
    elif binary:
        lines.append(
            render_task_note(classes)
            if decision_mode == DECISION_MODE_STRESS_BINARY
            else BINARY_TASKS[decision_mode]
        )
        features_header = (
            "Input features (within-subject z-scores; 0 = subject mean, "
            "±1 = 1 standard deviation):"
            if standardized
            else "Input features (chest channels only):"
        )
    elif standardized:
        lines.append(
            "Task: Classify the affective state of a 60-second window based on "
            "within-subject standardized chest physiological features (z-scores) "
            "covering EDA, heart rate, respiration and skin temperature."
        )
        features_header = (
            "Input features (within-subject z-scores; 0 = subject mean, "
            "±1 = 1 standard deviation):"
        )
    elif include_additional:
        lines.append(
            "Task: Classify the affective state of a 60-second window based on "
            "chest physiological features: electrodermal activity (EDA), heart "
            "rate (HR), respiration, skin temperature and pulse (BVP)."
        )
        features_header = "Input features (chest channels only):"
    else:
        lines.append(
            "Task: Classify the affective state of a 60-second window based on "
            "electrodermal activity (EDA) and heart rate (HR) features."
        )
        features_header = "Input features (EDA + HR only):"
    if feature_header is not None:
        features_header = feature_header
    lines.append("")
    if dataset_note:
        lines.append(dataset_note)
        lines.append("")

    lines.append(
        (SLEEP_STANDARDIZED_NOTE if sleep else STANDARDIZED_NOTE)
        if standardized
        else INTER_SUBJECT_NOTE
    )
    lines.append("")

    if use_few_shot:
        if extra_examples:
            lines.append(extra_examples)
        elif binary and decision_mode == DECISION_MODE_STRESS_BINARY:
            lines.append(
                render_binary_few_shot_examples(
                    FEW_SHOT_EXEMPLARS_STANDARDIZED
                    if standardized
                    else FEW_SHOT_EXEMPLARS,
                    standardized=standardized,
                    classes=classes,
                )
            )
        else:
            lines.append(
                FEW_SHOT_EXAMPLES_STANDARDIZED if standardized else FEW_SHOT_EXAMPLES
            )
        lines.append("")
        lines.append("Now classify this window based only on the features below:")
        lines.append("")

    lines.append(features_header)
    lines.append("")

    for modality, feature_block in modalities.items():
        title = (
            modality_titles.get(modality, modality.upper())
            if modality_titles is not None
            else modality.upper()
        )
        lines.append(f"Modality: {title}")
        for name, meta in feature_block.items():
            lines.append(f"  - {_format_numeric_feature(name, meta)}")
        lines.append("")

    lines.append(f"Window ID (opaque): {window_id_opaque}")
    if duration_s is not None:
        lines.append(f"Window duration: {duration_s} s")
    lines.append("")

    if standardized and rubric:
        lines.append(STANDARDIZED_RUBRIC)
        lines.append("")

    if consistency_check:
        lines.append(CONSISTENCY_RULE_STANDARDIZED)
        lines.append("")

    if graded_confidence:
        lines.append(GRADED_CONFIDENCE_RUBRIC)
        lines.append("")

    lines.append("Respond ONLY with a JSON object containing exactly these keys:")
    lines.append("")
    lines.append("{")
    if binary:
        lines.append(f'  "decision": {BINARY_SCHEMAS[decision_mode]},')
    elif sleep:
        lines.append(f'  "decision": {SLEEP_SCHEMA_DECISION},')
    else:
        lines.append('  "decision": "baseline" | "stress" | "amusement" | "meditation" | "abstain",')
    lines.append('  "confidence": <integer 0-100>,')
    lines.append('  "claims": [')
    lines.append('    {"metric": "<feature name>", "channel": "<modality>", "direction": "increase|decrease|stable", "magnitude": "low|medium|high"}')
    lines.append("  ],")
    lines.append('  "reasoning": "<brief explanation>"')
    lines.append("}")
    lines.append("")
    lines.append("Rules:")
    lines.append("- Use only the features provided above. Do not invent data.")
    lines.append("- If the evidence is insufficient, set decision to \"abstain\".")
    lines.append("- confidence must be an integer between 0 and 100.")
    lines.append("- Each claim must reference a real feature from the input.")
    if binary:
        rules = (
            render_rules(classes)
            if decision_mode == DECISION_MODE_STRESS_BINARY
            else BINARY_RULE_SETS[decision_mode]
        )
        for rule in rules:
            lines.append(rule)
    elif sleep:
        for rule in SLEEP_RULES:
            lines.append(rule)
    else:
        lines.append("- Consider all four classes equally; do not bias toward any particular state.")
    lines.append("- Respond with valid JSON only. No markdown, no extra text.")

    prompt = "\n".join(lines)

    # Verificación de tamaño: nunca truncar, rechazar si excede.
    estimated = estimate_tokens(prompt)
    if estimated > num_ctx:
        raise ValueError(
            f"Prompt excede num_ctx: {estimated} tokens estimados > {num_ctx}. "
            "Exclusión registrada, no se trunca."
        )

    return prompt


#: Línea donde empieza el bloque de salida de los prompts publicados. El
#: piloto de claims-only (E14) sustituye **solo** lo que sigue a esta línea:
#: el prefijo (tarea, few-shot, features y ventana) queda byte a byte.
RESPONSE_MARKER = "Respond ONLY with a JSON object containing exactly these keys:"


def response_prefix(prompt: str) -> str:
    """Prefijo del prompt hasta el bloque de salida (para la verificación P0).

    Devuelve el prompt completo si no contiene el marcador; así la comparación
    de prefijos falla de forma explícita en lugar de comparar cadenas vacías.
    """
    index = prompt.find(RESPONSE_MARKER)
    return prompt if index < 0 else prompt[:index]


def build_claims_only_prompt(
    published_prompt: str,
    *,
    nonstress_classes: tuple[str, ...] | None = None,
) -> str:
    """Prompt del piloto claims-only (E14): mismo input y tarea, sin decisión.

    Toma un prompt publicado ya construido y reemplaza **solo el bloque final**
    de esquema y reglas. El prefijo se conserva exactamente, así que la única
    diferencia es que se piden únicamente ``claims``. La tarea sigue siendo la
    binaria: el modelo lee la ventana y describe la evidencia, pero no emite la
    clase.

    Args:
        published_prompt: prompt del corpus primario, ya renderizado.
        nonstress_classes: clases que forman ``non-stress``; por defecto
            ``baseline`` + ``amusement`` (variante ``schmidt``).

    Returns:
        Prompt con el mismo prefijo y un bloque de salida de solo ``claims``.

    Raises:
        ValueError: si ``published_prompt`` no contiene el marcador de salida.
    """
    index = published_prompt.find(RESPONSE_MARKER)
    if index < 0:
        raise ValueError(
            "El prompt publicado no contiene el bloque de salida esperado "
            f"({RESPONSE_MARKER!r}); no se puede construir el prompt claims-only."
        )
    classes = (
        tuple(nonstress_classes)
        if nonstress_classes is not None
        else _DEFAULT_NONSTRESS_CLASSES
    )
    lines: list[str] = [
        RESPONSE_MARKER,
        "",
        "{",
        '  "claims": [',
        '    {"metric": "<feature name>", "channel": "<modality>", "direction": "increase|decrease|stable", "magnitude": "low|medium|high"}',
        "  ]",
        "}",
        "",
        "Rules:",
        "- Use only the features provided above. Do not invent data.",
        "- Do not output a decision; report only the feature-level claims that describe the evidence.",
        "- If no feature deviates clearly from the reference, return an empty claims list.",
        "- Each claim must reference a real feature from the input.",
        *render_rules(classes),
        "- Respond with valid JSON only. No markdown, no extra text.",
    ]
    return published_prompt[:index] + "\n".join(lines)


def build_claims_first_prompt(
    published_prompt: str,
    *,
    nonstress_classes: tuple[str, ...] | None = None,
) -> str:
    """Prompt del contraste de orden (E15): primero ``claims``, luego ``decision``.

    Toma un prompt publicado ya construido y reemplaza **solo el bloque final**
    de esquema y reglas. El prefijo (tarea, few-shot, features y ventana) se
    conserva byte a byte. A diferencia de ``claims_only``, aquí sí se pide la
    decisión; la manipulación es el **orden**: las afirmaciones se emiten antes
    del token de decisión, de modo que la decisión puede construirse a partir
    de ellas.

    Args:
        published_prompt: prompt del corpus primario, ya renderizado.
        nonstress_classes: clases que forman ``non-stress``; por defecto
            ``baseline`` + ``amusement`` (variante ``schmidt``).

    Returns:
        Prompt con el mismo prefijo y un bloque de salida claims$\to$decisión.

    Raises:
        ValueError: si ``published_prompt`` no contiene el marcador de salida.
    """
    index = published_prompt.find(RESPONSE_MARKER)
    if index < 0:
        raise ValueError(
            "El prompt publicado no contiene el bloque de salida esperado "
            f"({RESPONSE_MARKER!r}); no se puede construir el prompt claims-first."
        )
    classes = (
        tuple(nonstress_classes)
        if nonstress_classes is not None
        else _DEFAULT_NONSTRESS_CLASSES
    )
    lines: list[str] = [
        RESPONSE_MARKER,
        "",
        "{",
        '  "claims": [',
        '    {"metric": "<feature name>", "channel": "<modality>", "direction": "increase|decrease|stable", "magnitude": "low|medium|high"}',
        "  ],",
        f'  "decision": {BINARY_SCHEMA_DECISION},',
        '  "confidence": <integer 0-100>,',
        '  "reasoning": "<brief explanation>"',
        "}",
        "",
        "Rules:",
        "- Write the claims first, describing the evidence feature by feature.",
        "- Only after the claims, choose the decision that follows from them.",
        "- Use only the features provided above. Do not invent data.",
        "- If the evidence is insufficient, set decision to \"abstain\".",
        "- confidence must be an integer between 0 and 100.",
        "- Each claim must reference a real feature from the input.",
        *render_rules(classes),
        "- Respond with valid JSON only. No markdown, no extra text.",
    ]
    return published_prompt[:index] + "\n".join(lines)


def build_text_prompt(
    text_representation: str,
    window_id_opaque: str,
    duration_s: float | None = None,
    num_ctx: int = 32768,
    use_few_shot: bool = False,
    standardized: bool = False,
    rubric: bool = False,
    consistency_check: bool = False,
    decision_mode: str = "affective",
    graded_confidence: bool = False,
    nonstress_classes: tuple[str, ...] | None = None,
    extra_examples: str | None = None,
    dataset_note: str | None = None,
) -> str:
    """Construye un prompt en inglés a partir de una representación ``text_llm``.

    Args:
        text_representation: texto estructurado de la representación ``text_llm``.
        window_id_opaque: identificador opaco de la ventana.
        duration_s: duración de la ventana en segundos (opcional).
        num_ctx: tamaño máximo de contexto del modelo en tokens.
        use_few_shot: si True, incluye ejemplos few-shot (uno por clase
            afectiva) para mitigar el sesgo del modelo hacia "stress".
        standardized: si True, describe la escala como z-scores intra-sujeto.
        rubric: si True, añade la rúbrica fisiológica explícita.
        consistency_check: si True, añade la comprobación de consistencia.
        decision_mode: ``"affective"`` (4 clases) o ``"stress_binary"``.
        graded_confidence: si True, añade la rúbrica de confianza graduada (P4).
        nonstress_classes: clases de WESAD que forman ``non-stress`` en el
            prompt binario (por defecto, ``baseline`` + ``amusement``).

    Returns:
        string del prompt listo para enviar al LLM.

    Raises:
        ValueError: si el prompt estimado excede ``num_ctx`` o el modo no existe.
    """
    if decision_mode not in DECISION_MODES:
        raise ValueError(
            f"decision_mode no válido: {decision_mode}. "
            f"Valores permitidos: {sorted(DECISION_MODES)}"
        )
    binary = decision_mode in BINARY_TASKS
    classes = (
        tuple(nonstress_classes)
        if nonstress_classes is not None
        else _DEFAULT_NONSTRESS_CLASSES
    )
    sleep = decision_mode == DECISION_MODE_SLEEP4

    lines: list[str] = []
    lines.append("You are a physiological signal analysis assistant.")
    lines.append("")
    if sleep:
        lines.append(SLEEP_TASK_NOTE)
    elif binary:
        lines.append(
            render_task_note(classes)
            if decision_mode == DECISION_MODE_STRESS_BINARY
            else BINARY_TASKS[decision_mode]
        )
    else:
        lines.append("Task: Classify the affective state of a 60-second window "
                     "based on the physiological signal summary below.")
    lines.append("")

    if dataset_note:
        lines.append(dataset_note)
        lines.append("")

    lines.append(
        (SLEEP_STANDARDIZED_NOTE if sleep else STANDARDIZED_NOTE)
        if standardized
        else INTER_SUBJECT_NOTE
    )
    lines.append("")

    if use_few_shot:
        if extra_examples:
            lines.append(extra_examples)
        elif binary and decision_mode != DECISION_MODE_STRESS_BINARY:
            use_few_shot = False
        elif binary:
            lines.append(
                render_binary_few_shot_examples(
                    FEW_SHOT_EXEMPLARS_STANDARDIZED
                    if standardized
                    else FEW_SHOT_EXEMPLARS,
                    standardized=standardized,
                    classes=classes,
                )
            )
        else:
            lines.append(
                FEW_SHOT_EXAMPLES_STANDARDIZED if standardized else FEW_SHOT_EXAMPLES
            )
        lines.append("")
        lines.append(
            "Now classify this window based only on the features below. "
            "The input is a textual summary of the same channels."
        )
        lines.append("")

    lines.append("Window ID (opaque): " + window_id_opaque)
    if duration_s is not None:
        lines.append(f"Window duration: {duration_s} s")
    lines.append("")
    lines.append("Signal summary:")
    lines.append(text_representation)
    lines.append("")
    if standardized and rubric:
        lines.append(STANDARDIZED_RUBRIC)
        lines.append("")

    if consistency_check:
        lines.append(
            CONSISTENCY_RULE_STANDARDIZED
            if standardized
            else "Consistency check (perform before deciding): features driven "
            "by the same underlying events must agree (SCR count with SCR rate, "
            "heart rate with beat count, mean EDA with tonic EDA). If they "
            "contradict each other, set decision to \"abstain\"."
        )
        lines.append("")

    if graded_confidence:
        lines.append(GRADED_CONFIDENCE_RUBRIC)
        lines.append("")

    lines.append("Respond ONLY with a JSON object containing exactly these keys:")
    lines.append("")
    lines.append("{")
    if binary:
        lines.append(f'  "decision": {BINARY_SCHEMAS[decision_mode]},')
    elif sleep:
        lines.append(f'  "decision": {SLEEP_SCHEMA_DECISION},')
    else:
        lines.append('  "decision": "baseline" | "stress" | "amusement" | "meditation" | "abstain",')
    lines.append('  "confidence": <integer 0-100>,')
    lines.append('  "claims": [')
    lines.append('    {"metric": "<feature name>", "channel": "<modality>", "direction": "increase|decrease|stable", "magnitude": "low|medium|high"}')
    lines.append("  ],")
    lines.append('  "reasoning": "<brief explanation>"')
    lines.append("}")
    lines.append("")
    lines.append("Rules:")
    lines.append("- Use only the information provided above. Do not invent data.")
    lines.append("- If the evidence is insufficient, set decision to \"abstain\".")
    lines.append("- confidence must be an integer between 0 and 100.")
    lines.append("- Each claim must reference a real feature from the input.")
    if binary:
        rules = (
            render_rules(classes)
            if decision_mode == DECISION_MODE_STRESS_BINARY
            else BINARY_RULE_SETS[decision_mode]
        )
        for rule in rules:
            lines.append(rule)
    elif sleep:
        for rule in SLEEP_RULES:
            lines.append(rule)
    else:
        lines.append("- Consider all four classes equally; do not bias toward any particular state.")
    lines.append("- Respond with valid JSON only. No markdown, no extra text.")

    prompt = "\n".join(lines)

    estimated = estimate_tokens(prompt)
    if estimated > num_ctx:
        raise ValueError(
            f"Prompt excede num_ctx: {estimated} tokens estimados > {num_ctx}. "
            "Exclusión registrada, no se trunca."
        )

    return prompt


def check_prompt_leakage(prompt: str) -> dict[str, list[str]]:
    """Busca patrones de fuga de información prohibida en un prompt.

    Args:
        prompt: string del prompt generado.

    Returns:
        dict con claves por tipo de fuga y listas de coincidencias encontradas.
        Un dict vacío significa que no se detectó fuga.
    """
    leaks: dict[str, list[str]] = {}
    for name, pattern in LEAKAGE_PATTERNS.items():
        matches = pattern.findall(prompt)
        if matches:
            leaks[name] = matches
    return leaks


def assert_no_leakage(prompt: str) -> None:
    """Lanza ``ValueError`` si se detecta cualquier fuga en el prompt."""
    leaks = check_prompt_leakage(prompt)
    if leaks:
        detail = "; ".join(f"{k}: {v[:5]}" for k, v in leaks.items())
        raise ValueError(f"Fuga de información detectada en el prompt: {detail}")
