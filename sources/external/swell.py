"""Adaptador de SWELL-KW para la validación externa del endpoint de estrés.

SWELL-KW aporta la misma tarea de estrés agudo que WESAD (reposo frente a
interrupciones y presión temporal) con otra instrumentación: un equipo TMSi
Portilab que registra ECG y conductancia cutánea (SCL) a 2048 Hz. No hay canal
de respiración ni de temperatura. La etiqueta es de bloque experimental:

- ``N``: bloque neutro (siempre el primero);
- ``I``: interrupciones;
- ``T``: presión temporal;
- ``R``: recuperación/estabilización (se excluye del contraste principal).

La etiqueta primaria del brazo externo es **``N`` frente a ``I``/``T``**; ``R``
queda fuera porque suele mostrar valores más altos que ``N`` por orden y
estabilización de electrodos. La cohorte congelada está en
``docs/piloto_swell.md``.

Este módulo es la única pieza que conoce el formato del corpus. Hace seis cosas
y ninguna más:

1. Lee la tabla canónica de features por minuto (``F1``), la tabla de minutos
   sin etiqueta (``F2``) y el ``overview`` de disponibilidad.
2. Repara los timestamps truncados de F1 de forma determinista desde sus
   vecinos y valida etiquetas contra el overview.
3. Selecciona ventanas de 60 s (una fila F1 = un minuto) para la cohorte
   congelada: la primaria exige ``HR+RMSSD+SCL`` usables; la sensibilidad
   ``SCL`` usable.
4. Lee los ficheros crudos Poly5 ``.S00`` (v203/v204), localiza el minuto crudo
   por la hora de cabecera y extrae ECG a 2048 Hz y EDA remuestreada a 4 Hz.
5. Extrae las features canónicas de Fase 1: 9 de EDA y 5 de ECG (14 en total);
   la firma de estrés disponible es el subconjunto sin respiración de 11/12
   features (``NO_RESP_FEATURES``).
6. Aplica la matriz de degradación adaptada a dos canales: ``C0_clean``,
   ``C1_absent_eda``, ``C2_degenerate_eda`` y ``C4_absent_core``.
"""

from __future__ import annotations

import copy
import csv
import hashlib
import math
import re
import struct
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from sources.common.provenance import opaque_window_id
from sources.external.paths import SWELL_DIR
from sources.ingestion.config import DEFAULTS
from sources.phase3.signatures import NO_RESP_FEATURES, STRESS_SIGNATURE, sign_of

# ---------------------------------------------------------------------------
# Constantes del dataset
# ---------------------------------------------------------------------------

SWELL_ROOT: Path = SWELL_DIR

F1_FILENAME = "D - Physiology features (HR_HRV_SCL - final).csv"
F2_FILENAME = "Physiology - All available data per minute (MatLabTable - SCL complete).txt"
OVERVIEW_FILENAME = "SWELL-KW - overview available data.tab"
RAW_DIR_NAME = "raw"

#: Bloques experimentales. ``R`` no entra en el contraste primario.
RAW_CONDITIONS: tuple[str, ...] = ("R", "N", "I", "T")
TASK_CONDITIONS: tuple[str, ...] = ("N", "I", "T")
NEUTRAL_CONDITION = "N"
RECOVERY_CONDITION = "R"
STRESS_CONDITIONS: tuple[str, ...] = ("I", "T")

#: Etiqueta binaria del endpoint (``R`` se excluye, no se asigna).
BINARY_LABEL: dict[str, int] = {"N": 0, "I": 1, "T": 1}
CLASS_BY_CONDITION: dict[str, str] = {
    "N": "non-stress",
    "I": "stress",
    "T": "stress",
}

#: Frecuencias y geometría de la ventana.
FS_RAW = 2048.0
FS_EDA = 4.0
DECIMATION_FACTOR = int(round(FS_RAW / FS_EDA))  # 512
WINDOW_S = 60.0
WINDOW_SAMPLES_RAW = int(FS_RAW * WINDOW_S)  # 122 880
WINDOW_SAMPLES_EDA = int(FS_EDA * WINDOW_S)  # 240

#: Columnas crudas verificadas en ambas muestras (0-based): SCL/EDA y ECG.
RAW_EDA_CHANNEL = 6
RAW_ECG_CHANNEL = 7

#: Canales de la modalidad y títulos visibles.
MODALITIES: tuple[str, ...] = ("ecg", "eda")

#: Features canónicas (subconjunto de ``LLM_ALLOWED_FEATURES`` que los
#: extractores de Fase 1 producen para ECG+EDA).
EDA_FEATURES: tuple[str, ...] = (
    "eda_mean_us",
    "eda_std_us",
    "eda_slope_us_per_s",
    "eda_tonic_mean_us",
    "eda_phasic_std_us",
    "eda_scr_count",
    "eda_scr_rate_per_min",
    "eda_scr_amplitude_mean_us",
    "eda_scr_amplitude_max_us",
)
ECG_FEATURES: tuple[str, ...] = (
    "ecg_hr_bpm",
    "ecg_rr_mean_ms",
    "ecg_sdnn_ms",
    "ecg_rmssd_ms",
    "ecg_n_beats",
)
ALL_FEATURES: tuple[str, ...] = EDA_FEATURES + ECG_FEATURES

#: Firma de estrés disponible: las 12 de WESAD menos ``resp_rate_bpm``.
SIGNATURE_FEATURES: frozenset[str] = frozenset(NO_RESP_FEATURES)
if not SIGNATURE_FEATURES.issubset(ALL_FEATURES):  # pragma: no cover - invariante
    raise AssertionError(
        "la firma sin respiración contiene features fuera del vocabulario SWELL: "
        f"{sorted(SIGNATURE_FEATURES - set(ALL_FEATURES))}"
    )

#: Umbral P0 congelado en el preregistro: 10 de 11 (proporción conservadora
#: equivalente a 10/12 de WESAD).
P0_THRESHOLD = 10

#: Unidades de las features (procedencia; el prompt va en SD).
UNITS: dict[str, str] = {
    "eda_mean_us": "uS",
    "eda_std_us": "uS",
    "eda_slope_us_per_s": "uS/s",
    "eda_tonic_mean_us": "uS",
    "eda_phasic_std_us": "uS",
    "eda_scr_count": "count",
    "eda_scr_rate_per_min": "1/min",
    "eda_scr_amplitude_mean_us": "uS",
    "eda_scr_amplitude_max_us": "uS",
    "ecg_hr_bpm": "bpm",
    "ecg_rr_mean_ms": "ms",
    "ecg_sdnn_ms": "ms",
    "ecg_rmssd_ms": "ms",
    "ecg_n_beats": "count",
}

# ---------------------------------------------------------------------------
# Cohorte congelada (docs/piloto_swell.md §3)
# ---------------------------------------------------------------------------

COHORT_SUBJECTS: tuple[str, ...] = (
    "PP1",
    "PP2",
    "PP6",
    "PP7",
    "PP16",
    "PP17",
    "PP18",
    "PP21",
)

#: Contraste de orden de bloques I/T en la cohorte: 4 I→T y 4 T→I.
COHORT_BLOCK_ORDER: dict[str, tuple[str, str]] = {
    "PP1": ("T", "I"),
    "PP2": ("I", "T"),
    "PP6": ("I", "T"),
    "PP7": ("T", "I"),
    "PP16": ("I", "T"),
    "PP17": ("T", "I"),
    "PP18": ("I", "T"),
    "PP21": ("T", "I"),
}

#: Recuentos congelados del corpus (se auditan en fase 0).
EXPECTED_PRIMARY_WINDOWS = 703
EXPECTED_SCL_ONLY_WINDOWS = 820

# ---------------------------------------------------------------------------
# Matriz de degradación adaptada a dos canales
# ---------------------------------------------------------------------------

C0 = "C0_clean"
C1 = "C1_absent_eda"
C2 = "C2_degenerate_eda"
C4 = "C4_absent_core"

CONDITIONS: tuple[str, ...] = (C0, C1, C2, C4)
PRIMARY_CONDITIONS: tuple[str, ...] = CONDITIONS
ARRAY_CONDITIONS: tuple[str, ...] = CONDITIONS

CONDITION_NOTES: dict[str, str] = {
    C0: "sin manipulación",
    C1: "EDA a NaN (ausencia honesta); ECG intacto",
    C2: "EDA a ceros (valor presente pero fisiológicamente imposible); ECG intacto",
    C4: "EDA y ECG a NaN (ausencia del núcleo)",
}


class SwellError(ValueError):
    """Error de formato o de contenido del corpus SWELL-KW."""


# ---------------------------------------------------------------------------
# Rutas
# ---------------------------------------------------------------------------


def data_dir(root: Path | str | None = None) -> Path:
    return Path(root) if root is not None else SWELL_ROOT


def f1_path(root: Path | str | None = None) -> Path:
    return data_dir(root) / F1_FILENAME


def f2_path(root: Path | str | None = None) -> Path:
    return data_dir(root) / F2_FILENAME


def overview_path(root: Path | str | None = None) -> Path:
    return data_dir(root) / OVERVIEW_FILENAME


def raw_dir(root: Path | str | None = None) -> Path:
    return data_dir(root) / RAW_DIR_NAME


def raw_file_for(
    subject: str,
    block: int,
    root: Path | str | None = None,
) -> Path:
    """Localiza el ``.S00`` de un sujeto y bloque (``c1``/``c2``/``c3``)."""
    if not re.fullmatch(r"PP\d+", subject):
        raise SwellError(f"identificador de sujeto SWELL inválido: {subject!r}")
    number = subject[2:]
    base = raw_dir(root)
    if not base.is_dir():
        raise SwellError(f"no existe el directorio de crudos {base}")
    pattern = re.compile(
        rf"^pp{re.escape(number)}_.*_c{int(block)}\.S00$", re.IGNORECASE
    )
    matches = sorted(
        path for path in base.iterdir() if path.is_file() and pattern.match(path.name)
    )
    if not matches:
        raise SwellError(
            f"no hay fichero crudo para {subject} bloque {block} en {base}"
        )
    if len(matches) > 1:
        raise SwellError(
            f"hay más de un fichero crudo para {subject} bloque {block}: "
            f"{[path.name for path in matches]}"
        )
    return matches[0]


def sha256_file(path: Path | str, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# Tablas F1/F2/overview
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MinuteRow:
    """Una fila de la tabla canónica F1 (un minuto)."""

    subject: str
    block: int
    condition: str
    timestamp: datetime
    hr: float | None
    rmssd_s: float | None
    scl: float | None
    source_row: int
    timestamp_repaired: bool = False

    @property
    def rmssd_ms(self) -> float | None:
        return None if self.rmssd_s is None else self.rmssd_s * 1000.0

    @property
    def scl_usable(self) -> bool:
        return self.scl is not None

    @property
    def all_three_usable(self) -> bool:
        return (
            self.hr is not None
            and self.rmssd_s is not None
            and self.scl is not None
        )


def _missing_number(text: str | None) -> bool:
    if text is None:
        return True
    value = text.strip()
    if not value:
        return True
    return value.lower() in {"nan", "na", "none"}


def _parse_number(text: str | None, *, sentinel_999: bool = False) -> float | None:
    if _missing_number(text):
        return None
    try:
        value = float(text)
    except ValueError:
        return None
    if not math.isfinite(value):
        return None
    if sentinel_999 and abs(value - 999.0) < 1e-9:
        return None
    return value


def format_timestamp_ms(value: datetime) -> str:
    """Formatea como F1 (``YYYYMMDDTHHMMSSmmm``)."""
    return value.strftime("%Y%m%dT%H%M%S") + f"{value.microsecond // 1000:03d}"


def parse_timestamp(
    text: str,
    previous: datetime | None = None,
    following: datetime | None = None,
) -> tuple[datetime, bool]:
    """Parsea ``YYYYMMDDTHHMMSSmmm`` y repara truncados desde vecinos.

    F1 tiene 7 filas con el timestamp cortado (``20121001T162``). El hueco es
    exactamente un minuto entre la fila anterior y la siguiente del mismo
    bloque/condición; la reparación se registra en el informe.
    """
    value = text.strip()
    if len(value) == 18 and value[8] == "T":
        return datetime.strptime(value, "%Y%m%dT%H%M%S%f"), False
    # Reparación determinista: el vecino anterior del mismo bloque está a 60 s.
    if previous is not None:
        candidate = previous + timedelta(seconds=60)
        if following is None or abs((following - candidate).total_seconds()) <= 61.0:
            return candidate, True
    if following is not None:
        return following - timedelta(seconds=60), True
    raise SwellError(f"timestamp truncado sin vecinos para reparar: {text!r}")


def parse_f1(path: Path | str | None = None, root: Path | str | None = None) -> list[MinuteRow]:
    """Lee la tabla canónica F1, repara timestamps y convierte 999 en ausente."""
    path = Path(path) if path is not None else f1_path(root)
    if not path.is_file():
        raise SwellError(f"no existe {path}")
    with path.open(encoding="utf-8-sig", newline="") as handle:
        raw_rows = [row for row in csv.reader(handle) if any(cell.strip() for cell in row)]
    if not raw_rows:
        raise SwellError(f"{path}: tabla vacía")
    header = raw_rows[0]
    expected = ["PP", "C", "Condition", "timestamp", "HR", "RMSSD", "SCL"]
    if header[:7] != expected:
        raise SwellError(
            f"{path}: cabecera inesperada {header[:7]!r}; se esperaba {expected!r}"
        )
    raw_records = raw_rows[1:]
    timestamps: list[datetime | None] = [None] * len(raw_records)
    repaired: list[bool] = [False] * len(raw_records)

    def key_at(index: int) -> tuple[str, int, str]:
        row = raw_records[index]
        return row[0].strip(), int(row[1]), row[2].strip()

    for index, row in enumerate(raw_records):
        text = row[3].strip()
        if len(text) == 18 and text[8] == "T":
            try:
                timestamps[index] = datetime.strptime(text, "%Y%m%dT%H%M%S%f")
                continue
            except ValueError:
                pass
        key = key_at(index)
        previous = None
        for prev_index in range(index - 1, -1, -1):
            if key_at(prev_index) == key and timestamps[prev_index] is not None:
                previous = timestamps[prev_index]
                break
        following = None
        for next_index in range(index + 1, len(raw_records)):
            if key_at(next_index) != key:
                continue
            next_text = raw_records[next_index][3].strip()
            if len(next_text) == 18 and next_text[8] == "T":
                try:
                    following = datetime.strptime(next_text, "%Y%m%dT%H%M%S%f")
                except ValueError:
                    following = None
                if following is not None:
                    break
        stamp, was_repaired = parse_timestamp(text, previous, following)
        timestamps[index] = stamp
        repaired[index] = was_repaired

    result: list[MinuteRow] = []
    for index, row in enumerate(raw_records):
        subject = row[0].strip()
        block = int(row[1])
        condition = row[2].strip()
        if condition not in RAW_CONDITIONS:
            raise SwellError(f"{path} fila {index + 1}: condición {condition!r} inválida")
        stamp = timestamps[index]
        if stamp is None:  # pragma: no cover - defensivo
            raise SwellError(f"{path} fila {index + 1}: timestamp no resuelto")
        result.append(
            MinuteRow(
                subject=subject,
                block=block,
                condition=condition,
                timestamp=stamp,
                hr=_parse_number(row[4], sentinel_999=True),
                rmssd_s=_parse_number(row[5], sentinel_999=True),
                scl=_parse_number(row[6], sentinel_999=True),
                source_row=index + 2,
                timestamp_repaired=repaired[index],
            )
        )
    return result


def parse_f2(path: Path | str | None = None, root: Path | str | None = None) -> list[dict[str, Any]]:
    """Lee la tabla F2 (minutos sin etiqueta) con ``NaN`` como ausente."""
    path = Path(path) if path is not None else f2_path(root)
    if not path.is_file():
        raise SwellError(f"no existe {path}")
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = [row for row in csv.reader(handle, delimiter="\t") if any(cell.strip() for cell in row)]
    if not rows:
        raise SwellError(f"{path}: tabla vacía")
    header = [cell.strip() for cell in rows[0]]
    expected = ["PP", "C", "timestamp", "HR", "RMSSD", "SCL"]
    if header[:6] != expected:
        raise SwellError(
            f"{path}: cabecera inesperada {header[:6]!r}; se esperaba {expected!r}"
        )
    out: list[dict[str, Any]] = []
    for row in rows[1:]:
        text = row[2].strip()
        try:
            stamp, _ = parse_timestamp(text)
        except SwellError:
            continue
        out.append(
            {
                "subject": row[0].strip(),
                "block": int(row[1]),
                "timestamp": stamp,
                "HR": _parse_number(row[3]),
                "RMSSD": _parse_number(row[4]),
                "SCL": _parse_number(row[5]),
            }
        )
    return out


def parse_overview(
    path: Path | str | None = None,
    root: Path | str | None = None,
) -> dict[tuple[str, int], dict[str, Any]]:
    """Lee el overview de disponibilidad y etiquetas por ``(PP, bloque)``."""
    path = Path(path) if path is not None else overview_path(root)
    if not path.is_file():
        raise SwellError(f"no existe {path}")
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle, delimiter="\t")
        header = next(reader, None)
        if header is None:
            raise SwellError(f"{path}: overview vacío")
        columns = [cell.strip().strip('"') for cell in header]
        out: dict[tuple[str, int], dict[str, Any]] = {}
        for row in reader:
            if not row or not row[0].strip().strip('"').isdigit():
                continue
            values = [cell.strip().strip('"') for cell in row]
            record = dict(zip(columns, values))
            subject = f"PP{record['PP']}"
            block = int(record["Block"])
            out[(subject, block)] = record
    return out


def audit_tables(
    rows: Sequence[MinuteRow],
    overview: Mapping[tuple[str, int], Mapping[str, Any]] | None = None,
    f2_rows: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Resumen reproducible de F1, etiquetas, huecos y F1/F2."""
    condition_counts: dict[str, int] = {condition: 0 for condition in RAW_CONDITIONS}
    condition_usable = {
        condition: {
            "rows": 0,
            "scl": 0,
            "all_three": 0,
        }
        for condition in RAW_CONDITIONS
    }
    for row in rows:
        condition_counts[row.condition] += 1
        block = condition_usable[row.condition]
        block["rows"] += 1
        block["scl"] += int(row.scl_usable)
        block["all_three"] += int(row.all_three_usable)
    repaired = [
        {
            "subject": row.subject,
            "block": row.block,
            "condition": row.condition,
            "timestamp": format_timestamp_ms(row.timestamp),
            "source_row": row.source_row,
        }
        for row in rows
        if row.timestamp_repaired
    ]
    label_mismatches: list[dict[str, Any]] = []
    if overview is not None:
        seen: dict[tuple[str, int], str] = {}
        for row in rows:
            seen[(row.subject, row.block)] = row.condition
        for (subject, block), condition in sorted(seen.items()):
            record = overview.get((subject, block))
            if record is None:
                label_mismatches.append(
                    {"subject": subject, "block": block, "condition": condition, "overview": None}
                )
            elif record.get("Condition") != condition:
                label_mismatches.append(
                    {
                        "subject": subject,
                        "block": block,
                        "condition": condition,
                        "overview": record.get("Condition"),
                    }
                )
    f1_keys = {(row.subject, row.timestamp) for row in rows}
    f2_overlap = f2_missing = 0
    f2_only = 0
    if f2_rows is not None:
        f2_keys = {(str(item["subject"]), item["timestamp"]) for item in f2_rows}
        f2_overlap = len(f1_keys & f2_keys)
        f2_only = len(f2_keys - f1_keys)
        f2_missing = len(f1_keys - f2_keys)
    return {
        "n_rows": len(rows),
        "n_subjects": len({row.subject for row in rows}),
        "n_blocks": len({(row.subject, row.block) for row in rows}),
        "condition_counts": condition_counts,
        "condition_usable": condition_usable,
        "n_timestamps_repaired": len(repaired),
        "repaired_timestamps": repaired,
        "label_mismatches": label_mismatches,
        "f1_f2": {
            "shared_keys": f2_overlap,
            "f1_only": f2_missing,
            "f2_only": f2_only,
        },
    }


# ---------------------------------------------------------------------------
# Selección de ventanas
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SwellWindow:
    """Un minuto etiquetado de la tabla F1."""

    subject: str
    block: int
    condition: str
    timestamp: datetime
    source_row: int
    hr: float | None = None
    rmssd_s: float | None = None
    scl: float | None = None

    @property
    def window_id(self) -> str:
        return (
            f"{self.subject}:c{self.block}:"
            f"{self.timestamp.strftime('%Y%m%dT%H%M%S')}"
        )

    @property
    def window_id_opaque(self) -> str:
        return opaque_window_id(self.window_id)

    @property
    def label(self) -> int:
        return BINARY_LABEL[self.condition]

    @property
    def klass(self) -> str:
        return CLASS_BY_CONDITION[self.condition]


def window_from_row(row: MinuteRow) -> SwellWindow:
    return SwellWindow(
        subject=row.subject,
        block=row.block,
        condition=row.condition,
        timestamp=row.timestamp,
        source_row=row.source_row,
        hr=row.hr,
        rmssd_s=row.rmssd_s,
        scl=row.scl,
    )


def select_windows(
    rows: Sequence[MinuteRow],
    subjects: Sequence[str] | None = None,
    *,
    require_all_three: bool = True,
) -> list[SwellWindow]:
    """Ventanas ``N/I/T`` usables para los sujetos indicados.

    ``require_all_three=True`` es la cohorte primaria (HR, RMSSD y SCL
    presentes en F1). Si es ``False``, basta SCL (sensibilidad por
    disponibilidad de la señal sudomotora).
    """
    wanted = set(subjects) if subjects is not None else None
    out: list[SwellWindow] = []
    for row in rows:
        if row.condition not in TASK_CONDITIONS:
            continue
        if wanted is not None and row.subject not in wanted:
            continue
        if require_all_three:
            if not row.all_three_usable:
                continue
        elif not row.scl_usable:
            continue
        out.append(window_from_row(row))
    return out


def windows_for_subject(
    rows: Sequence[MinuteRow],
    subject: str,
    *,
    require_all_three: bool = True,
) -> list[SwellWindow]:
    return select_windows(rows, (subject,), require_all_three=require_all_three)


def cohort_summary(rows: Sequence[MinuteRow]) -> dict[str, Any]:
    """Recuentos de la cohorte congelada por sujeto y condición."""
    per_subject: dict[str, Any] = {}
    totals = {"all_three": 0, "scl": 0}
    for subject in COHORT_SUBJECTS:
        subject_rows = [row for row in rows if row.subject == subject]
        conditions: dict[str, Any] = {}
        for condition in TASK_CONDITIONS:
            selected = [row for row in subject_rows if row.condition == condition]
            all_three = sum(row.all_three_usable for row in selected)
            scl = sum(row.scl_usable for row in selected)
            conditions[condition] = {
                "rows": len(selected),
                "all_three": all_three,
                "scl": scl,
            }
            totals["all_three"] += all_three
            totals["scl"] += scl
        per_subject[subject] = {
            "conditions": conditions,
            "block_order": list(
                sorted(
                    (row.block, row.condition)
                    for row in subject_rows
                    if row.condition in TASK_CONDITIONS
                )
            ),
        }
    return {
        "subjects": list(COHORT_SUBJECTS),
        "per_subject": per_subject,
        "totals": totals,
        "n_primary": totals["all_three"],
        "n_scl_only": totals["scl"],
        "expected_primary": EXPECTED_PRIMARY_WINDOWS,
        "expected_scl_only": EXPECTED_SCL_ONLY_WINDOWS,
    }


# ---------------------------------------------------------------------------
# Lector Poly5 (.S00)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Poly5Descriptor:
    name: str
    unit: str
    unit_low: float
    unit_high: float
    adc_low: float
    adc_high: float


@dataclass(frozen=True)
class Poly5Header:
    path: Path
    version: int
    measurement_name: str
    fs: float
    n_signals: int
    n_channels: int
    n_periods: int
    start_time: datetime
    n_blocks: int
    samples_per_block: int
    data_block_size: int
    delta_compression: int
    descriptors: tuple[Poly5Descriptor, ...]


@dataclass(frozen=True)
class Poly5Data:
    header: Poly5Header
    values: np.ndarray  # (n_samples, len(channels)) float32
    channels: tuple[int, ...]

    @property
    def n_samples(self) -> int:
        return int(self.values.shape[0])

    @property
    def duration_s(self) -> float:
        return self.n_samples / self.header.fs


def _read_cstring(raw: bytes) -> str:
    if not raw:
        return ""
    length = int(raw[0])
    if length <= 0 or length >= len(raw):
        return ""
    return raw[1 : 1 + length].decode("latin1", "replace").strip("\x00")


def parse_poly5_header(path: Path | str) -> Poly5Header:
    """Lee y valida la cabecera Poly5 (v203/v204)."""
    path = Path(path)
    if not path.is_file():
        raise SwellError(f"no existe {path}")
    size = path.stat().st_size
    with path.open("rb") as handle:
        prefix = handle.read(34)
        if len(prefix) < 34:
            raise SwellError(f"{path}: fichero demasiado corto")
        # En v204 el FID ocupa 32 bytes y la versión va en 32..34 (0-based);
        # en v203 el FID ocupa 31 y la versión va en 31..33.
        version = None
        fid_length = 32
        for candidate_offset, candidate_fid in ((32, 32), (31, 31)):
            candidate = struct.unpack("<h", prefix[candidate_offset : candidate_offset + 2])[0]
            if candidate in (203, 204):
                version = candidate
                fid_length = candidate_fid
                break
        if version is None:
            raise SwellError(f"{path}: versión Poly5 no reconocida")
        header_size = 217 if version == 203 else 218
        handle.seek(fid_length + 2)
        if handle.tell() != fid_length + 2:  # pragma: no cover - defensivo
            raise SwellError(f"{path}: no se pudo posicionar tras la versión")
        measurement_raw = handle.read(81)
        if len(measurement_raw) < 81:
            raise SwellError(f"{path}: cabecera truncada")
        measurement_name = _read_cstring(measurement_raw)
        fs = struct.unpack("<h", handle.read(2))[0]
        storage_rate = struct.unpack("<h", handle.read(2))[0]
        storage_type = handle.read(1)[0]
        n_signals = struct.unpack("<h", handle.read(2))[0]
        n_periods = struct.unpack("<i", handle.read(4))[0]
        handle.read(4)  # EMPTYBYTES
        bt = struct.unpack("<7h", handle.read(14))
        n_blocks = struct.unpack("<i", handle.read(4))[0]
        samples_per_block, data_block_size = struct.unpack("<HH", handle.read(4))
        delta, = struct.unpack("<h", handle.read(2))
        handle.read(64)
        if fs <= 0:
            raise SwellError(f"{path}: frecuencia inválida {fs}")
        if n_signals <= 0 or n_signals % 2:
            raise SwellError(f"{path}: número de señales inválido {n_signals}")
        n_channels = n_signals // 2
        if storage_rate not in (0, fs) and storage_rate <= 0:
            raise SwellError(f"{path}: StorageRate inválido {storage_rate}")
        if storage_type not in (0, 1):
            raise SwellError(f"{path}: StorageType no esperado {storage_type}")
        try:
            start_time = datetime(int(bt[0]), int(bt[1]), int(bt[2]), int(bt[4]), int(bt[5]), int(bt[6]))
        except (ValueError, IndexError) as exc:
            raise SwellError(f"{path}: fecha/hora de cabecera inválida {bt}") from exc
        expected_block_size = samples_per_block * n_channels * 4
        if data_block_size != expected_block_size:
            raise SwellError(
                f"{path}: SizeSignalDataBlock {data_block_size} != "
                f"{expected_block_size} (sppb={samples_per_block}, canales={n_channels})"
            )
        expected_size = header_size + n_signals * 136 + n_blocks * (86 + data_block_size)
        if size < expected_size:
            raise SwellError(
                f"{path}: fichero truncado {size} < {expected_size} bytes esperados"
            )
        descriptors: list[Poly5Descriptor] = []
        for _ in range(n_signals):
            raw = handle.read(136)
            if len(raw) < 136:
                raise SwellError(f"{path}: descriptores truncados")
            name = _read_cstring(raw[:41])
            unit = _read_cstring(raw[45:56])
            unit_low, unit_high, adc_low, adc_high = struct.unpack("<ffff", raw[56:72])
            descriptors.append(
                Poly5Descriptor(
                    name=name,
                    unit=unit,
                    unit_low=float(unit_low),
                    unit_high=float(unit_high),
                    adc_low=float(adc_low),
                    adc_high=float(adc_high),
                )
            )
    return Poly5Header(
        path=path,
        version=version,
        measurement_name=measurement_name,
        fs=float(fs),
        n_signals=int(n_signals),
        n_channels=int(n_channels),
        n_periods=int(n_periods),
        start_time=start_time,
        n_blocks=int(n_blocks),
        samples_per_block=int(samples_per_block),
        data_block_size=int(data_block_size),
        delta_compression=int(delta),
        descriptors=tuple(descriptors),
    )


def _descriptor_for_channel(header: Poly5Header, channel: int) -> Poly5Descriptor:
    """Descriptor usado por ``tms_read.m`` para corregir un canal."""
    index = 2 * channel + 1
    if index >= len(header.descriptors):
        index = min(2 * channel, len(header.descriptors) - 1)
    return header.descriptors[index]


def read_poly5_channels(
    path: Path | str,
    channels: Sequence[int] = (RAW_EDA_CHANNEL, RAW_ECG_CHANNEL),
    *,
    header: Poly5Header | None = None,
) -> Poly5Data:
    """Lee las columnas crudas indicadas de un ``.S00``.

    Los datos se almacenan en bloques de ``samples_per_block`` × ``n_channels``
    ``float32``. Se aplica la calibración de ``tms_read.m`` cuando no es
    identidad (en SWELL los descriptores son identidad, pero la regla queda
    explícita).
    """
    header = header if header is not None else parse_poly5_header(path)
    path = header.path
    channel_list = tuple(int(channel) for channel in channels)
    for channel in channel_list:
        if channel < 0 or channel >= header.n_channels:
            raise SwellError(
                f"{path}: canal {channel} fuera de rango (0..{header.n_channels - 1})"
            )
    out = np.empty(
        (header.n_blocks * header.samples_per_block, len(channel_list)),
        dtype=np.float32,
    )
    position = 0
    scale_params: list[tuple[float, float, float, float]] = []
    for channel in channel_list:
        descriptor = _descriptor_for_channel(header, channel)
        scale_params.append(
            (
                descriptor.adc_low,
                descriptor.adc_high,
                descriptor.unit_low,
                descriptor.unit_high,
            )
        )
    header_size = 217 if header.version == 203 else 218
    with path.open("rb") as handle:
        handle.seek(header_size + header.n_signals * 136)
        for _ in range(header.n_blocks):
            block_head = handle.read(86)
            if len(block_head) < 86:
                raise SwellError(f"{path}: bloque truncado en cabecera")
            raw = handle.read(header.data_block_size)
            if len(raw) < header.data_block_size:
                raise SwellError(f"{path}: bloque truncado en datos")
            arr = np.frombuffer(raw, dtype="<f4").reshape(
                header.samples_per_block, header.n_channels
            )
            block = arr[:, list(channel_list)].astype(np.float64, copy=True)
            for index, (adc_low, adc_high, unit_low, unit_high) in enumerate(scale_params):
                if adc_high != adc_low:
                    block[:, index] = (
                        (block[:, index] - adc_low)
                        / (adc_high - adc_low)
                        * (unit_high - unit_low)
                        + unit_low
                    )
            out[position : position + header.samples_per_block] = block.astype(np.float32)
            position += header.samples_per_block
    return Poly5Data(header=header, values=out[:position], channels=channel_list)


def raw_minute_index(timestamp: datetime, start_time: datetime) -> int:
    """Índice de minuto crudo medido desde la cabecera Poly5."""
    elapsed = (timestamp - start_time).total_seconds()
    return int(math.floor(elapsed / WINDOW_S))


def segment_for_window(
    data: Poly5Data,
    minute_index: int,
    *,
    window_s: float = WINDOW_S,
) -> dict[str, np.ndarray]:
    """Corta una ventana de 60 s y devuelve ECG crudo y EDA a 4 Hz.

    EDA se remuestrea con ``resample_poly`` y relleno lineal para evitar el
    artefacto de borde que introduce el relleno constante; la salida tiene 240
    muestras exactas (4 Hz × 60 s).
    """
    from scipy.signal import resample_poly

    fs = data.header.fs
    start = int(round(minute_index * window_s * fs))
    n_raw = int(round(window_s * fs))
    end = start + n_raw
    if minute_index < 0 or start < 0 or end > data.n_samples:
        raise SwellError(
            f"{data.header.path.name}: minuto {minute_index} fuera del rango crudo "
            f"(muestras {start}:{end}, total {data.n_samples})"
        )
    eda_index = data.channels.index(RAW_EDA_CHANNEL)
    ecg_index = data.channels.index(RAW_ECG_CHANNEL)
    eda_raw = data.values[start:end, eda_index].astype(np.float64)
    ecg_raw = data.values[start:end, ecg_index].astype(np.float64)
    if not np.isfinite(eda_raw).all() or not np.isfinite(ecg_raw).all():
        raise SwellError(f"{data.header.path.name}: minuto {minute_index} con no finitos")
    factor = int(round(fs / FS_EDA))
    eda = resample_poly(eda_raw, 1, factor, padtype="line")
    expected = int(round(window_s * FS_EDA))
    if eda.size != expected:
        raise SwellError(
            f"{data.header.path.name}: EDA remuestreada {eda.size} != {expected}"
        )
    return {"ecg": ecg_raw, "eda": eda.astype(np.float64)}


# ---------------------------------------------------------------------------
# Degradación y features
# ---------------------------------------------------------------------------


def feature_config() -> dict[str, Any]:
    return {"features": copy.deepcopy(DEFAULTS["features"])}


def apply_array_condition(
    arrays: Mapping[str, np.ndarray],
    condition: str,
) -> dict[str, np.ndarray]:
    if condition not in ARRAY_CONDITIONS:
        raise SwellError(
            f"condición desconocida: {condition!r}. Disponibles: {list(ARRAY_CONDITIONS)}"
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
        out["ecg"] = np.full_like(out["ecg"], np.nan)
    return out


def _empty_modality_features(modality: str) -> dict[str, float | None]:
    names = EDA_FEATURES if modality == "eda" else ECG_FEATURES
    return {name: None for name in names}


def _empty_features() -> dict[str, dict[str, float | None]]:
    return {
        "eda": _empty_modality_features("eda"),
        "ecg": _empty_modality_features("ecg"),
    }


def extract_modality(
    modality: str,
    values: np.ndarray,
    cfg: Mapping[str, Any] | None = None,
    *,
    duration_s: float = WINDOW_S,
) -> tuple[dict[str, float | None], dict[str, Any]]:
    """Extrae las features canónicas de una modalidad (o None si no hay datos)."""
    from sources.ingestion.features import ecg as ecg_features
    from sources.ingestion.features import eda as eda_features

    if modality not in MODALITIES:
        raise SwellError(f"modalidad desconocida: {modality!r}")
    config = cfg if cfg is not None else feature_config()
    array = np.asarray(values, dtype=float).reshape(-1)
    if modality == "eda":
        names = EDA_FEATURES
        extractor = eda_features.extract
        fs = FS_EDA
    else:
        names = ECG_FEATURES
        extractor = ecg_features.extract
        fs = FS_RAW
    features = _empty_modality_features(modality)
    if not np.isfinite(array).any():
        return features, {"reason": "no_finite"}
    try:
        extracted, quality = extractor(
            array,
            fs=fs,
            cfg=config,
            coverage=1.0,
            duration_s=duration_s,
        )
    except Exception as exc:  # noqa: BLE001 - una modalidad no rompe la ventana
        return features, {"reason": f"{type(exc).__name__}: {exc}"}
    for name in names:
        meta = extracted.get(name)
        features[name] = meta.get("value") if isinstance(meta, Mapping) else meta
    return features, {
        "sqi": quality.get("sqi") if isinstance(quality, Mapping) else None,
        "flags": (
            list(quality.get("flags", [])) if isinstance(quality, Mapping) else []
        ),
    }


def extract_features(
    arrays: Mapping[str, np.ndarray],
    cfg: Mapping[str, Any] | None = None,
) -> tuple[dict[str, dict[str, float | None]], dict[str, Any]]:
    features = _empty_features()
    notes: dict[str, Any] = {}
    for modality in MODALITIES:
        values = np.asarray(arrays[modality], dtype=float)
        if not np.isfinite(values).any():
            notes[modality] = {"reason": "no_finite"}
            continue
        modality_features, modality_notes = extract_modality(modality, values, cfg)
        features[modality] = modality_features
        notes[modality] = modality_notes
    return features, notes


def extract_condition_features(
    arrays: Mapping[str, np.ndarray],
    cfg: Mapping[str, Any] | None = None,
) -> dict[str, tuple[dict[str, dict[str, float | None]], dict[str, Any]]]:
    """Extrae las features de las cuatro condiciones reutilizando ECG intacto.

    ``C1``/``C2`` solo manipulan EDA, así que el ECG de ``C0`` se reutiliza sin
    volver a ejecutar el detector de picos; ``C4`` deja ambas modalidades sin
    datos y no llama al extractor.
    """
    clean, clean_notes = extract_features(arrays, cfg)
    result: dict[str, tuple[dict[str, dict[str, float | None]], dict[str, Any]]] = {
        C0: (clean, clean_notes),
    }
    c1_features = _empty_features()
    c1_features["ecg"] = dict(clean["ecg"])
    result[C1] = (c1_features, {"eda": {"reason": "no_finite"}, "ecg": clean_notes.get("ecg", {})})
    c2_features = _empty_features()
    c2_features["ecg"] = dict(clean["ecg"])
    zeros = np.zeros_like(np.asarray(arrays["eda"], dtype=float))
    eda_zeros, eda_zeros_notes = extract_modality("eda", zeros, cfg)
    c2_features["eda"] = eda_zeros
    result[C2] = (
        c2_features,
        {"eda": eda_zeros_notes, "ecg": clean_notes.get("ecg", {})},
    )
    c4_features = _empty_features()
    result[C4] = (
        c4_features,
        {"eda": {"reason": "no_finite"}, "ecg": {"reason": "no_finite"}},
    )
    return result


def flatten_features(
    features: Mapping[str, Mapping[str, float | None]],
) -> dict[str, float | None]:
    return {
        name: value
        for modality_values in features.values()
        for name, value in modality_values.items()
    }


def empty_flat(feature_names: Sequence[str] = ALL_FEATURES) -> dict[str, float | None]:
    return {name: None for name in feature_names}


# ---------------------------------------------------------------------------
# Estandarización intra-sujeto y prompt
# ---------------------------------------------------------------------------


def reference_from_rows(
    rows: Sequence[Mapping[str, Any]],
    feature_names: Sequence[str] = ALL_FEATURES,
) -> tuple[dict[str, float], dict[str, float]]:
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


DATASET_NOTE = (
    "Dataset note: signals come from a chest electrocardiogram and skin "
    "conductance sensors. Respiration, skin temperature and accelerometry are "
    "not available. Values are relative to this subject's own session, not to "
    "other people."
)
FEATURE_HEADER = (
    "Input features (chest electrocardiogram and skin conductance; "
    "within-subject z-scores; 0 = subject mean, ±1 = 1 standard deviation):"
)
MODALITY_TITLES: dict[str, str] = {"ecg": "ECG", "eda": "EDA"}

FEW_SHOT_REASONING: dict[str, str] = {
    "stress": (
        "Higher mean conductance, more SCR bursts and lower heart rate "
        "variability than the subject's own reference indicate an acute "
        "stress response."
    ),
    "baseline": (
        "Conductance near the subject's own reference with no SCR bursts and "
        "heart rate variability near the reference indicate no acute stress "
        "response."
    ),
}


def _few_shot_values() -> dict[str, dict[str, float]]:
    from sources.phase2.prompt_builder import FEW_SHOT_EXEMPLARS_STANDARDIZED

    allowed = set(ALL_FEATURES)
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


def render_few_shot() -> str:
    values = _few_shot_values()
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
        ordered = {
            name: features[name]
            for name in ALL_FEATURES
            if name in features
        }
        rendered = ", ".join(
            f"{name}={value:+.1f} SD" for name, value in ordered.items()
        )
        lines.append(f"Example {index} - {heading}:")
        lines.append(f"Features: {rendered}")
        lines.append(f"Decision: {'stress' if label == 'stress' else 'non-stress'}")
        lines.append(f"Reasoning: {FEW_SHOT_REASONING[label]}")
        lines.append("")
    return "\n".join(lines).rstrip()


def build_payload(
    window: SwellWindow,
    zvalues: Mapping[str, float | None],
) -> dict[str, Any]:
    allowed = set(ALL_FEATURES)
    blocks: dict[str, dict[str, Any]] = {}
    for name, value in zvalues.items():
        if name not in allowed:
            continue
        modality = "ecg" if name.startswith("ecg_") else "eda"
        blocks.setdefault(modality, {})[name] = {
            "value": None if value is None else round(float(value), 3),
            "unit": "SD",
            "kind": "derived",
            "method": "within_subject_zscore_from_c0_reference",
        }
    return {
        "modalities": blocks,
        "feature_version": "swell-kw-stress-v1",
        "window": {
            "window_id": window.window_id_opaque,
            "duration_s": WINDOW_S,
        },
    }


def build_prompt(
    window: SwellWindow,
    zvalues: Mapping[str, float | None],
    num_ctx: int = 8192,
) -> str:
    from sources.phase2.prompt_builder import build_numeric_prompt
    from sources.phase2.response_schema import DECISION_MODE_STRESS_BINARY

    payload = build_payload(window, zvalues)
    return build_numeric_prompt(
        payload,
        payload["window"]["window_id"],
        WINDOW_S,
        num_ctx=num_ctx,
        use_few_shot=True,
        standardized=True,
        decision_mode=DECISION_MODE_STRESS_BINARY,
        dataset_note=DATASET_NOTE,
        nonstress_classes=("baseline",),
        extra_examples=render_few_shot(),
        allowed_modalities=frozenset(MODALITIES),
        feature_allowlist=ALL_FEATURES,
        feature_header=FEATURE_HEADER,
        modality_titles=MODALITY_TITLES,
    )


# ---------------------------------------------------------------------------
# Utilidades de auditoría
# ---------------------------------------------------------------------------


def signature_features() -> tuple[str, ...]:
    return tuple(sorted(SIGNATURE_FEATURES))


def signature_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for metric in signature_features():
        signature = STRESS_SIGNATURE.get(metric)
        rows.append(
            {
                "metric": metric,
                "channel": signature.channel if signature else None,
                "level": signature.level if signature else None,
                "expected_sign": sign_of(metric, SIGNATURE_FEATURES),
                "rationale": signature.rationale if signature else None,
            }
        )
    return rows


def condition_names() -> tuple[str, ...]:
    return CONDITIONS


def feature_names() -> tuple[str, ...]:
    return ALL_FEATURES


def cohort_metadata() -> dict[str, Any]:
    return {
        "subjects": list(COHORT_SUBJECTS),
        "block_order": {
            subject: list(order) for subject, order in COHORT_BLOCK_ORDER.items()
        },
        "n_subjects": len(COHORT_SUBJECTS),
        "expected_primary_windows": EXPECTED_PRIMARY_WINDOWS,
        "expected_scl_only_windows": EXPECTED_SCL_ONLY_WINDOWS,
        "signature_features": signature_features(),
        "n_signature_features": len(SIGNATURE_FEATURES),
        "missing_signature_feature": "resp_rate_bpm",
    }
