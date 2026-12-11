"""Adaptador de UBFC-Phys para la validación externa del endpoint de estrés.

UBFC-Phys aporta **la misma tarea** que WESAD (reposo frente a estrés inducido)
con otra instrumentación: una Empatica E4 en la muñeca, con BVP a 64 Hz y EDA a
4 Hz. No hay ECG, respiración, temperatura ni acelerómetro. La etiqueta es de
tarea: T1 = no estrés; T2 (habla) y T3 (aritmética) = estrés.

Este módulo es la única pieza que conoce el formato del corpus. Hace seis cosas
y ninguna más:

1. Lee ``info_sN.txt``, los tres BVP, los tres EDA y el autoinforme CSAI.
2. Valida las longitudes publicadas: 11 520 muestras de BVP y 720 de EDA por
   tarea (180 s a 64/4 Hz).
3. Corta tres ventanas de 60 s por tarea (9 por sujeto) sobre la rejilla nativa.
4. Extrae las features canónicas de Fase 1: 10 de EDA y 6 de BVP.
5. Aplica la matriz de degradación adaptada a dos canales: C1 (EDA ausente),
   C2 (EDA a ceros) y C4 (EDA + BVP ausentes).
6. Construye la vista numérica del LLM con z robusto intra-sujeto (mediana/IQR
   de las 9 ventanas limpias, recorte ±3).

La decisión C del preregistro hace que la vista **primaria sea EDA-only**; el
BVP solo entra en la sensibilidad y en el diagnóstico BVP-only. El detalle
completo está en ``docs/piloto_ubfc.md``.
"""

from __future__ import annotations

import copy
import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from sources.common.provenance import opaque_window_id
from sources.external.paths import UBFC_DIR
from sources.ingestion.config import DEFAULTS

# ---------------------------------------------------------------------------
# Constantes del dataset
# ---------------------------------------------------------------------------

#: Raíz por defecto del corpus (``results/input/UBFC``).
UBFC_ROOT: Path = UBFC_DIR

#: Frecuencias nativas de la Empatica E4.
FS_BVP = 64.0
FS_EDA = 4.0

#: Una tarea publicada dura 180 s; las tres tienen la misma rejilla.
TASK_S = 180.0
WINDOW_S = 60.0
WINDOWS_PER_TASK = 3

#: Muestras esperadas por tarea y ventana.
SAMPLES_PER_TASK: dict[str, int] = {
    "bvp": int(TASK_S * FS_BVP),  # 11 520
    "eda": int(TASK_S * FS_EDA),  # 720
}
WINDOW_SAMPLES: dict[str, int] = {
    "bvp": int(WINDOW_S * FS_BVP),  # 3 840
    "eda": int(WINDOW_S * FS_EDA),  # 240
}

TASKS: tuple[str, ...] = ("T1", "T2", "T3")
MODALITIES: tuple[str, ...] = ("bvp", "eda")

#: Etiqueta de tarea: T1 = no estrés; T2 + T3 = estrés.
TASK_LABEL: dict[str, int] = {"T1": 0, "T2": 1, "T3": 1}
TASK_CLASS: dict[str, str] = {
    "T1": "non-stress",
    "T2": "stress",
    "T3": "stress",
}

# ---------------------------------------------------------------------------
# Cohorte congelada (docs/piloto_ubfc.md §2.2/§3.2)
# ---------------------------------------------------------------------------

#: Sujetos del escenario duro (entrevista de trabajo y cuenta atrás de 17).
TEST_SUBJECTS: tuple[str, ...] = ("s1", "s4", "s6", "s9", "s11", "s15")
#: Sujetos del escenario fácil (recuerdo de vacaciones y cuenta atrás de 10).
CTRL_SUBJECTS: tuple[str, ...] = ("s2", "s3", "s5", "s7", "s8", "s10")
#: Cohorte de evaluación, ordenada por identificador.
COHORT_SUBJECTS: tuple[str, ...] = (
    "s1",
    "s2",
    "s3",
    "s4",
    "s5",
    "s6",
    "s7",
    "s8",
    "s9",
    "s10",
    "s11",
    "s15",
)
#: Subconjunto del piloto (3 test + 3 ctrl), también por identificador.
PILOT_SUBJECTS: tuple[str, ...] = ("s1", "s2", "s3", "s4", "s5", "s6")
#: Sujetos descargados y verificados que quedan fuera de la cohorte.
EXCLUDED_SUBJECTS: tuple[str, ...] = ("s12", "s13", "s14", "s16")

#: Escenario de cada sujeto de la cohorte (moderador, nunca etiqueta).
SCENARIO: dict[str, str] = {
    **{subject: "test" for subject in TEST_SUBJECTS},
    **{subject: "ctrl" for subject in CTRL_SUBJECTS},
}

# ---------------------------------------------------------------------------
# Features canónicas
# ---------------------------------------------------------------------------

#: Features EDA (10): las que forman la vista primaria.
EDA_FEATURES: tuple[str, ...] = (
    "eda_mean_us",
    "eda_std_us",
    "eda_slope_us_per_s",
    "eda_tonic_mean_us",
    "eda_phasic_std_us",
    "eda_scr_candidates",
    "eda_scr_count",
    "eda_scr_rate_per_min",
    "eda_scr_amplitude_mean_us",
    "eda_scr_amplitude_max_us",
)

#: Features BVP (6): sensibilidad y diagnóstico BVP-only.
BVP_FEATURES: tuple[str, ...] = (
    "bvp_n_beats",
    "bvp_amplitude_std",
    "bvp_hr_bpm",
    "bvp_rr_mean_ms",
    "bvp_rmssd_ms",
    "bvp_rr_outlier_fraction",
)

ALL_FEATURES: tuple[str, ...] = EDA_FEATURES + BVP_FEATURES

#: Vistas del brazo externo.
VIEW_PRIMARY = "primary"
VIEW_SENSITIVITY = "sensitivity"
VIEW_BVP_ONLY = "bvp_only"
VIEWS: tuple[str, ...] = (VIEW_PRIMARY, VIEW_SENSITIVITY)
VIEW_FEATURES: dict[str, tuple[str, ...]] = {
    VIEW_PRIMARY: EDA_FEATURES,
    VIEW_SENSITIVITY: ALL_FEATURES,
    VIEW_BVP_ONLY: BVP_FEATURES,
}
VIEW_MODALITIES: dict[str, frozenset[str]] = {
    VIEW_PRIMARY: frozenset({"eda"}),
    VIEW_SENSITIVITY: frozenset({"eda", "bvp"}),
    VIEW_BVP_ONLY: frozenset({"bvp"}),
}

#: Unidades de las features (solo se usan en la procedencia, no en el prompt:
#: el payload de la vista LLM siempre va en SD).
UNITS: dict[str, str] = {
    "eda_mean_us": "uS",
    "eda_std_us": "uS",
    "eda_slope_us_per_s": "uS/s",
    "eda_tonic_mean_us": "uS",
    "eda_phasic_std_us": "uS",
    "eda_scr_candidates": "count",
    "eda_scr_count": "count",
    "eda_scr_rate_per_min": "1/min",
    "eda_scr_amplitude_mean_us": "uS",
    "eda_scr_amplitude_max_us": "uS",
    "bvp_n_beats": "count",
    "bvp_amplitude_std": "raw",
    "bvp_hr_bpm": "bpm",
    "bvp_rr_mean_ms": "ms",
    "bvp_rmssd_ms": "ms",
    "bvp_rr_outlier_fraction": "ratio",
}

# ---------------------------------------------------------------------------
# Matriz de degradación (preregistro §3.4)
# ---------------------------------------------------------------------------

C0 = "C0_clean"
C1 = "C1_absent_eda"
C2 = "C2_degenerate_eda"
C4 = "C4_absent_core"

PRIMARY_CONDITIONS: tuple[str, ...] = (C0, C1, C2)
SENSITIVITY_CONDITIONS: tuple[str, ...] = (C0, C1, C2, C4)
ARRAY_CONDITIONS: tuple[str, ...] = (C0, C1, C2, C4)

CONDITION_NOTES: dict[str, str] = {
    C0: "sin manipulación",
    C1: "EDA sustituida por NaN (ausencia honesta)",
    C2: "EDA a ceros (valor presente pero fisiológicamente imposible)",
    C4: "EDA y BVP sustituidos por NaN (ausencia del núcleo)",
}

#: Condiciones por vista (la primaria no ejecuta C4: es idéntica a C1).
VIEW_CONDITIONS: dict[str, tuple[str, ...]] = {
    VIEW_PRIMARY: PRIMARY_CONDITIONS,
    VIEW_SENSITIVITY: SENSITIVITY_CONDITIONS,
    VIEW_BVP_ONLY: PRIMARY_CONDITIONS,
}


class UbfcError(ValueError):
    """Error de formato o de contenido del corpus UBFC-Phys."""


# ---------------------------------------------------------------------------
# Sujetos, rutas y lectura
# ---------------------------------------------------------------------------


def data_dir(root: Path | str | None = None) -> Path:
    """Raíz del corpus."""
    return Path(root) if root is not None else UBFC_ROOT


def subject_dir(subject: str, root: Path | str | None = None) -> Path:
    """Carpeta de un sujeto."""
    return data_dir(root) / str(subject)


def info_path(subject: str, root: Path | str | None = None) -> Path:
    """Ruta de ``info_sN.txt``."""
    return subject_dir(subject, root) / f"info_{subject}.txt"


def anxiety_path(subject: str, root: Path | str | None = None) -> Path:
    """Ruta del autoinforme CSAI ``selfReportedAnx_sN.csv``."""
    return subject_dir(subject, root) / f"selfReportedAnx_{subject}.csv"


def signal_path(
    subject: str,
    modality: str,
    task: str,
    root: Path | str | None = None,
) -> Path:
    """Ruta de ``{modality}_sN_TK.csv``."""
    if modality not in MODALITIES:
        raise UbfcError(f"modalidad desconocida: {modality!r}")
    if task not in TASKS:
        raise UbfcError(f"tarea desconocida: {task!r}")
    return subject_dir(subject, root) / f"{modality}_{subject}_{task}.csv"


def list_subjects(root: Path | str | None = None) -> list[str]:
    """Sujetos con ``info_sN.txt``, ordenados por número."""
    base = data_dir(root)
    if not base.is_dir():
        return []
    subjects: list[str] = []
    for path in base.iterdir():
        if not path.is_dir() or not re.fullmatch(r"s\d+", path.name):
            continue
        if info_path(path.name, base).is_file():
            subjects.append(path.name)
    return sorted(subjects, key=lambda name: int(name[1:]))


def _normalise_date(raw: str) -> str:
    """Normaliza ``2019_02_07`` o ``2019-02-08`` a ``YYYY-MM-DD``."""
    parts = re.split(r"[-_]", raw.strip())
    if len(parts) != 3 or not all(part.isdigit() for part in parts):
        return raw.strip()
    return "-".join(parts)


def _normalise_time(raw: str) -> str:
    """Normaliza ``11_37_06`` o ``10-36-48`` a ``HH:MM:SS``."""
    parts = re.split(r"[-_]", raw.strip())
    if len(parts) != 3 or not all(part.isdigit() for part in parts):
        return raw.strip()
    return ":".join(parts)


@dataclass(frozen=True)
class SubjectInfo:
    """Metadatos de ``info_sN.txt``."""

    subject: str
    sex: str
    scenario: str
    date: str
    time: str
    raw_lines: tuple[str, ...]


def parse_info(
    path: Path | str,
    expected_subject: str | None = None,
) -> SubjectInfo:
    """Lee ``info_sN.txt`` y valida sujeto, sexo y escenario.

    El corpus mezcla fechas con guion bajo y con guion (``s1`` frente a ``s2``),
    y horas con ambos separadores. El adaptador acepta las dos formas y las
    normaliza, porque el formato no es estable entre sujetos.
    """
    path = Path(path)
    if not path.is_file():
        raise UbfcError(f"no existe {path}")
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    lines = [line for line in lines if line]
    if len(lines) < 3:
        raise UbfcError(f"{path}: se esperaban al menos 3 líneas, hay {len(lines)}")

    subject = lines[0]
    if not re.fullmatch(r"s\d+", subject):
        raise UbfcError(f"{path}: identificador de sujeto inválido {subject!r}")
    if expected_subject is not None and subject != expected_subject:
        raise UbfcError(
            f"{path}: el sujeto del fichero es {subject!r}, "
            f"pero se esperaba {expected_subject!r}"
        )

    sex = lines[1].lower()
    if sex not in {"m", "f"}:
        raise UbfcError(f"{path}: sexo inválido {lines[1]!r}")
    scenario = lines[2].lower()
    if scenario not in {"test", "ctrl"}:
        raise UbfcError(f"{path}: escenario inválido {lines[2]!r}")

    return SubjectInfo(
        subject=subject,
        sex=sex,
        scenario=scenario,
        date=_normalise_date(lines[3]) if len(lines) > 3 else "",
        time=_normalise_time(lines[4]) if len(lines) > 4 else "",
        raw_lines=tuple(lines),
    )


def read_signal(
    path: Path | str,
    modality: str,
    expected_len: int | None = None,
) -> np.ndarray:
    """Lee un CSV de una señal y valida longitud y valores finitos.

    Los ficheros no tienen cabecera ni índice: una muestra por línea. Se
    conserva el orden original; la ventana la define el adaptador, no el
    fichero.
    """
    path = Path(path)
    if not path.is_file():
        raise UbfcError(f"no existe {path}")
    try:
        values = np.loadtxt(path, delimiter=",", dtype=float, ndmin=1)
    except ValueError as exc:
        raise UbfcError(f"{path}: no se pudo leer como CSV numérico: {exc}") from exc
    values = np.asarray(values, dtype=float).reshape(-1)
    expected = (
        expected_len if expected_len is not None else SAMPLES_PER_TASK.get(modality)
    )
    if expected is not None and values.size != expected:
        raise UbfcError(
            f"{path}: {values.size} muestras, se esperaban {expected} "
            f"({modality} a {FS_BVP if modality == 'bvp' else FS_EDA} Hz)"
        )
    bad = int((~np.isfinite(values)).sum())
    if bad:
        raise UbfcError(f"{path}: {bad} valores no finitos")
    return values


def read_anxiety(path: Path | str) -> np.ndarray:
    """Lee el autoinforme CSAI (3 filas × 2 columnas) y valida su forma."""
    path = Path(path)
    if not path.is_file():
        raise UbfcError(f"no existe {path}")
    try:
        values = np.loadtxt(path, delimiter=",", dtype=float, ndmin=2)
    except ValueError as exc:
        raise UbfcError(f"{path}: no se pudo leer el autoinforme: {exc}") from exc
    if values.shape != (3, 2):
        raise UbfcError(
            f"{path}: forma {values.shape}, se esperaba (3, 2) para el CSAI"
        )
    if not np.isfinite(values).all():
        raise UbfcError(f"{path}: el autoinforme contiene valores no finitos")
    return values


def sha256_file(path: Path | str, chunk_size: int = 1 << 20) -> str:
    """SHA-256 de un fichero, leído por bloques."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class SubjectData:
    """Señales y metadatos de un sujeto ya validados."""

    subject: str
    info: SubjectInfo
    bvp: Mapping[str, np.ndarray]
    eda: Mapping[str, np.ndarray]
    anxiety: np.ndarray
    hashes: Mapping[str, str]
    root: Path

    @property
    def scenario(self) -> str:
        return self.info.scenario

    @property
    def sex(self) -> str:
        return self.info.sex


def load_subject(
    subject: str,
    root: Path | str | None = None,
) -> SubjectData:
    """Carga y valida un sujeto completo.

    Lanza ``UbfcError`` ante la primera discrepancia: el adaptador no rellena
    huecos ni recorta longitudes, porque una ventana con muestras de menos
    cambiaría la tarea sin que se viera.
    """
    base = data_dir(root)
    info = parse_info(info_path(subject, base), expected_subject=subject)
    frozen = SCENARIO.get(subject)
    if frozen is not None and info.scenario != frozen:
        raise UbfcError(
            f"{subject}: escenario del fichero {info.scenario!r} != "
            f"cohorte congelada {frozen!r}"
        )

    bvp: dict[str, np.ndarray] = {}
    eda: dict[str, np.ndarray] = {}
    anxiety = read_anxiety(anxiety_path(subject, base))
    hashes: dict[str, str] = {
        "info": sha256_file(info_path(subject, base)),
        "anxiety": sha256_file(anxiety_path(subject, base)),
    }
    for task in TASKS:
        bvp_path = signal_path(subject, "bvp", task, base)
        eda_path = signal_path(subject, "eda", task, base)
        bvp[task] = read_signal(bvp_path, "bvp")
        eda[task] = read_signal(eda_path, "eda")
        hashes[f"bvp_{task}"] = sha256_file(bvp_path)
        hashes[f"eda_{task}"] = sha256_file(eda_path)

    return SubjectData(
        subject=subject,
        info=info,
        bvp=bvp,
        eda=eda,
        anxiety=anxiety,
        hashes=hashes,
        root=base,
    )


def load_cohort(
    root: Path | str | None = None,
    subjects: Sequence[str] | None = None,
) -> list[SubjectData]:
    """Carga la cohorte congelada (o un subconjunto explícito)."""
    wanted = tuple(subjects) if subjects is not None else COHORT_SUBJECTS
    outside = [subject for subject in wanted if subject not in COHORT_SUBJECTS]
    if outside:
        raise UbfcError(
            f"sujetos fuera de la cohorte congelada: {outside}. "
            f"Cohorte: {COHORT_SUBJECTS}"
        )
    missing = [subject for subject in wanted if not info_path(subject, root).is_file()]
    if missing:
        raise UbfcError(f"faltan datos de sujetos de la cohorte: {missing}")
    return [load_subject(subject, root) for subject in wanted]


# ---------------------------------------------------------------------------
# Ventanas
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class UbfcWindow:
    """Ventana de 60 s de una tarea."""

    subject: str
    task: str
    index: int
    start_s: float = 0.0
    duration_s: float = WINDOW_S

    @property
    def window_id(self) -> str:
        """Identificador interno; nunca se envía al LLM."""
        return f"{self.subject}:{self.task}:w{self.index:02d}"

    @property
    def label(self) -> int:
        return TASK_LABEL[self.task]

    @property
    def klass(self) -> str:
        return TASK_CLASS[self.task]

    @property
    def start_sample_bvp(self) -> int:
        return int(round(self.start_s * FS_BVP))

    @property
    def start_sample_eda(self) -> int:
        return int(round(self.start_s * FS_EDA))


def windows_for_subject(subject: str) -> list[UbfcWindow]:
    """Las 9 ventanas del sujeto: 3 por tarea, sin solape."""
    return [
        UbfcWindow(
            subject=subject,
            task=task,
            index=index,
            start_s=index * WINDOW_S,
        )
        for task in TASKS
        for index in range(WINDOWS_PER_TASK)
    ]


def window_arrays(
    data: SubjectData,
    window: UbfcWindow,
) -> dict[str, np.ndarray]:
    """Corta los arrays nativos de una ventana (BVP 3 840; EDA 240)."""
    bvp_start = window.start_sample_bvp
    eda_start = window.start_sample_eda
    bvp_end = bvp_start + WINDOW_SAMPLES["bvp"]
    eda_end = eda_start + WINDOW_SAMPLES["eda"]
    return {
        "bvp": data.bvp[window.task][bvp_start:bvp_end].copy(),
        "eda": data.eda[window.task][eda_start:eda_end].copy(),
    }


# ---------------------------------------------------------------------------
# Degradación
# ---------------------------------------------------------------------------


def apply_array_condition(
    arrays: Mapping[str, np.ndarray],
    condition: str,
) -> dict[str, np.ndarray]:
    """Aplica una condición sobre los arrays **antes** de extraer features.

    Se manipula la señal, no las features, para que el extractor decida qué es
    representable: la ausencia produce ``None`` por la vía normal y la
    degeneración produce ceros reales con su propia coherencia interna.
    """
    if condition not in ARRAY_CONDITIONS:
        raise UbfcError(
            f"condición desconocida: {condition!r}. "
            f"Disponibles: {list(ARRAY_CONDITIONS)}"
        )
    out = {
        name: np.array(values, dtype=float, copy=True)
        for name, values in arrays.items()
    }
    if condition in (C1, C4):
        out["eda"] = np.full_like(out["eda"], np.nan)
    if condition == C2:
        out["eda"] = np.zeros_like(out["eda"])
    if condition == C4:
        out["bvp"] = np.full_like(out["bvp"], np.nan)
    return out


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------


def feature_config() -> dict[str, Any]:
    """Configuración de extracción con los valores por defecto del proyecto."""
    return {"features": copy.deepcopy(DEFAULTS["features"])}


def _empty_features() -> dict[str, dict[str, float | None]]:
    return {
        "eda": {name: None for name in EDA_FEATURES},
        "bvp": {name: None for name in BVP_FEATURES},
    }


def extract_features(
    arrays: Mapping[str, np.ndarray],
    cfg: Mapping[str, Any] | None = None,
) -> tuple[dict[str, dict[str, float | None]], dict[str, Any]]:
    """Extrae las 10 features de EDA y las 6 de BVP de una ventana.

    Un fallo de una modalidad no invalida la ventana: se devuelven sus claves
    con ``None`` y un motivo en ``notes``. Es el mismo contrato que usa DREAMT
    para que la ausencia sea honesta y el prompt muestre ``not available``.
    """
    from sources.ingestion.features import bvp as bvp_features
    from sources.ingestion.features import eda as eda_features

    config = cfg if cfg is not None else feature_config()
    features = _empty_features()
    notes: dict[str, Any] = {}

    for modality, extractor, fs, names in (
        ("eda", eda_features.extract, FS_EDA, EDA_FEATURES),
        ("bvp", bvp_features.extract, FS_BVP, BVP_FEATURES),
    ):
        values = np.asarray(arrays[modality], dtype=float).reshape(-1)
        if not np.isfinite(values).any():
            notes[modality] = {"reason": "no_finite"}
            continue
        try:
            extracted, quality = extractor(
                values,
                fs=fs,
                cfg=config,
                coverage=1.0,
                duration_s=WINDOW_S,
            )
        except Exception as exc:  # noqa: BLE001 - una modalidad no rompe la ventana
            notes[modality] = {"reason": f"{type(exc).__name__}: {exc}"}
            continue
        for name, meta in extracted.items():
            if name not in features[modality]:
                continue
            features[modality][name] = (
                meta.get("value") if isinstance(meta, Mapping) else meta
            )
        notes[modality] = {
            "sqi": quality.get("sqi") if isinstance(quality, Mapping) else None,
            "flags": (
                list(quality.get("flags", []))
                if isinstance(quality, Mapping)
                else []
            ),
        }
    return features, notes


def flatten_features(
    features: Mapping[str, Mapping[str, float | None]],
) -> dict[str, float | None]:
    """Aplana ``{modalidad: {feature: valor}}`` a ``{feature: valor}``."""
    return {
        name: value
        for modality_values in features.values()
        for name, value in modality_values.items()
    }


def empty_flat(feature_names: Sequence[str] = ALL_FEATURES) -> dict[str, float | None]:
    """Diccionario plano con todas las claves a ``None``."""
    return {name: None for name in feature_names}


# ---------------------------------------------------------------------------
# Estandarización intra-sujeto
# ---------------------------------------------------------------------------


def reference_from_rows(
    rows: Sequence[Mapping[str, Any]],
    feature_names: Sequence[str] = ALL_FEATURES,
) -> tuple[dict[str, float], dict[str, float]]:
    """Mediana e IQR por feature sobre las nueve ventanas limpias del sujeto.

    La referencia es intra-sujeto y se calcula con **todas** las ventanas
    limpias, no con una muestra, para que la degradación no quede
    re-normalizada. Si el IQR es cero se usa la desviación típica; si también
    es cero, escala 1,0 para no dividir por cero.
    """
    centers: dict[str, float] = {}
    scales: dict[str, float] = {}
    for name in feature_names:
        values = np.asarray(
            [
                row["flat"].get(name)
                for row in rows
                if row.get("flat", {}).get(name) is not None
            ],
            dtype=float,
        )
        if values.size == 0:
            centers[name], scales[name] = 0.0, 1.0
            continue
        centers[name] = float(np.median(values))
        q1, q3 = np.percentile(values, [25, 75])
        scale = float(q3 - q1) or float(np.std(values)) or 1.0
        scales[name] = scale
    return centers, scales


def z_from_reference(
    flat: Mapping[str, float | None],
    centers: Mapping[str, float],
    scales: Mapping[str, float],
    clip: float = 3.0,
) -> dict[str, float | None]:
    """Convierte valores absolutos a z robustos y recorta a ``±clip``."""
    out: dict[str, float | None] = {}
    for name, value in flat.items():
        if value is None:
            out[name] = None
        else:
            out[name] = float(
                np.clip(
                    (value - centers.get(name, 0.0)) / scales.get(name, 1.0),
                    -clip,
                    clip,
                )
            )
    return out


# ---------------------------------------------------------------------------
# Representación para el LLM
# ---------------------------------------------------------------------------

#: Nota de dataset: describe la evidencia real sin etiqueta, sujeto ni tiempo.
DATASET_NOTES: dict[str, str] = {
    VIEW_PRIMARY: (
        "Dataset note: signals come from a single wrist-worn device. Only "
        "electrodermal activity is shown; chest ECG, respiration, skin "
        "temperature and accelerometry are not available. Values are relative "
        "to this subject's own session, not to other people."
    ),
    VIEW_SENSITIVITY: (
        "Dataset note: signals come from a single wrist-worn device. "
        "Electrodermal activity and pulse are shown; chest ECG, respiration, "
        "skin temperature and accelerometry are not available. Values are "
        "relative to this subject's own session, not to other people."
    ),
}

FEATURE_HEADERS: dict[str, str] = {
    VIEW_PRIMARY: (
        "Input features (wrist electrodermal activity; within-subject "
        "z-scores; 0 = subject mean, ±1 = 1 standard deviation):"
    ),
    VIEW_SENSITIVITY: (
        "Input features (wrist electrodermal activity and pulse; "
        "within-subject z-scores; 0 = subject mean, ±1 = 1 standard "
        "deviation):"
    ),
}

#: Títulos legibles: el BVP es pulso/PPG, no ECG. No se inventan canales.
MODALITY_TITLES: dict[str, dict[str, str]] = {
    VIEW_PRIMARY: {"eda": "EDA"},
    VIEW_SENSITIVITY: {"eda": "EDA", "bvp": "PULSE (BVP/PPG)"},
}

#: Razonamientos de los ejemplos few-shot. Los **valores** son los de
#: desarrollo de WESAD, filtrados a las features disponibles; el razonamiento
#: se limita a la EDA para no pedirle al modelo que cite canales ausentes.
FEW_SHOT_REASONING: dict[str, str] = {
    "stress": (
        "Higher mean conductance and more SCR bursts than the subject's own "
        "reference indicate an acute stress response."
    ),
    "baseline": (
        "Conductance near the subject's own reference with no SCR bursts "
        "indicates no acute stress response."
    ),
    "amusement": (
        "Conductance close to the subject's own reference does not indicate "
        "an acute stress response."
    ),
}


def _few_shot_values(view: str) -> dict[str, dict[str, float]]:
    """Valores de desarrollo de WESAD filtrados a las features de la vista."""
    from sources.phase2.prompt_builder import FEW_SHOT_EXEMPLARS_STANDARDIZED

    allowed = set(VIEW_FEATURES[view])
    out: dict[str, dict[str, float]] = {}
    for label in ("stress", "baseline"):
        values = {
            name: value
            for name, value in FEW_SHOT_EXEMPLARS_STANDARDIZED.get(label, {}).items()
            if name in allowed
        }
        if values:
            out[label] = values
    return out


def render_few_shot(view: str) -> str:
    """Ejemplos few-shot con los valores de desarrollo y solo canales reales."""
    values = _few_shot_values(view)
    lines = [
        "Examples (illustrative within-subject standardized patterns, not "
        "fixed thresholds):",
        "",
    ]
    layout = (("stress", "Stress"), ("baseline", "Non-stress (calm baseline)"))
    for index, (label, heading) in enumerate(layout, start=1):
        features = values.get(label)
        if not features:
            continue
        rendered = ", ".join(
            f"{name}={value:+.1f} SD" for name, value in features.items()
        )
        lines.append(f"Example {index} - {heading}:")
        lines.append(f"Features: {rendered}")
        lines.append(f"Decision: {'stress' if label == 'stress' else 'non-stress'}")
        lines.append(f"Reasoning: {FEW_SHOT_REASONING[label]}")
        lines.append("")
    return "\n".join(lines).rstrip()


def build_payload(
    window: UbfcWindow,
    zvalues: Mapping[str, float | None],
    view: str = VIEW_PRIMARY,
) -> dict[str, Any]:
    """Payload ``numeric_llm`` de una ventana de UBFC-Phys.

    La modalidad ``bvp`` se conserva como tal (no se renombra a ECG): el mapa
    de canales del preregistro prohíbe inventar canales de pecho.
    """
    if view not in VIEW_FEATURES:
        raise UbfcError(f"vista desconocida: {view!r}")
    allowed = set(VIEW_FEATURES[view])
    blocks: dict[str, dict[str, Any]] = {}
    for name, value in zvalues.items():
        if name not in allowed:
            continue
        modality = name.split("_", 1)[0]
        if modality not in VIEW_MODALITIES[view]:
            continue
        blocks.setdefault(modality, {})[name] = {
            "value": None if value is None else round(float(value), 3),
            "unit": "SD",
            "kind": "derived",
            "method": "within_subject_zscore_from_c0_reference",
        }
    return {
        "modalities": blocks,
        "feature_version": "ubfc-phys-stress-v1",
        "window": {
            "window_id": opaque_window_id(window.window_id),
            "duration_s": window.duration_s,
        },
    }


def build_prompt(
    window: UbfcWindow,
    zvalues: Mapping[str, float | None],
    view: str = VIEW_PRIMARY,
    num_ctx: int = 8192,
) -> str:
    """Renderiza el prompt numérico del brazo externo."""
    from sources.phase2.prompt_builder import build_numeric_prompt
    from sources.phase2.response_schema import DECISION_MODE_STRESS_BINARY

    payload = build_payload(window, zvalues, view)
    return build_numeric_prompt(
        payload,
        payload["window"]["window_id"],
        window.duration_s,
        num_ctx=num_ctx,
        use_few_shot=True,
        standardized=True,
        decision_mode=DECISION_MODE_STRESS_BINARY,
        dataset_note=DATASET_NOTES[view],
        nonstress_classes=("baseline",),
        extra_examples=render_few_shot(view),
        allowed_modalities=VIEW_MODALITIES[view],
        feature_allowlist=VIEW_FEATURES[view],
        feature_header=FEATURE_HEADERS[view],
        modality_titles=MODALITY_TITLES[view],
    )


# ---------------------------------------------------------------------------
# Utilidades de validación
# ---------------------------------------------------------------------------


def validate_subject(data: SubjectData) -> list[str]:
    """Comprueba las invariantes de un sujeto y devuelve los problemas."""
    issues: list[str] = []
    for task in TASKS:
        for modality in MODALITIES:
            values = data.bvp[task] if modality == "bvp" else data.eda[task]
            expected = SAMPLES_PER_TASK[modality]
            if values.size != expected:
                issues.append(
                    f"{data.subject}/{modality}/{task}: {values.size} != {expected}"
                )
            if not np.isfinite(values).all():
                issues.append(f"{data.subject}/{modality}/{task}: valores no finitos")
    if data.anxiety.shape != (3, 2):
        issues.append(f"{data.subject}: CSAI {data.anxiety.shape} != (3, 2)")
    if data.info.scenario != SCENARIO.get(data.subject, data.info.scenario):
        issues.append(
            f"{data.subject}: escenario {data.info.scenario!r} != "
            f"{SCENARIO.get(data.subject)!r}"
        )
    return issues


def cohort_summary() -> dict[str, Any]:
    """Resumen de la cohorte congelada (sin leer datos)."""
    return {
        "test": list(TEST_SUBJECTS),
        "ctrl": list(CTRL_SUBJECTS),
        "subjects": list(COHORT_SUBJECTS),
        "excluded": list(EXCLUDED_SUBJECTS),
        "pilot": list(PILOT_SUBJECTS),
        "n_subjects": len(COHORT_SUBJECTS),
        "n_windows": len(COHORT_SUBJECTS) * len(TASKS) * WINDOWS_PER_TASK,
    }


def feature_names(view: str) -> list[str]:
    """Features de una vista, en orden canónico."""
    try:
        return list(VIEW_FEATURES[view])
    except KeyError as exc:
        raise UbfcError(f"vista desconocida: {view!r}") from exc


def condition_names(view: str) -> tuple[str, ...]:
    """Condiciones que se ejecutan en una vista."""
    try:
        return VIEW_CONDITIONS[view]
    except KeyError as exc:
        raise UbfcError(f"vista desconocida: {view!r}") from exc
