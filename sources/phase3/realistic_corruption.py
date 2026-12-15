"""Corrupciones realistas de señal cruda para E19.

Implementa las tres familias del experimento
[``docs/experimento_corrupcion_realista.md``](../../docs/experimento_corrupcion_realista.md):

- ruido aditivo blanco escalado por la dispersión robusta (MAD) del canal
  limpio del sujeto;
- pérdida de muestras en bloques contiguos de 2 s, sin solaparse, con
  relleno por interpolación lineal (sin ``NaN`` residuales);
- deriva lenta de línea base (rampa + oscilación de baja frecuencia).

La corrupción se aplica **solo a la señal cruda** de la ventana, copiando el
array de entrada (nunca se muta la señal limpia), y usa una semilla derivada
de ``(semilla raíz, sujeto, ventana, canal, condición, mecanismo)``. El orden
interno de mecanismos en una condición mixta es ruido → pérdida → deriva.

Este módulo no importa ``neurokit2`` ni módulos de ingesta: solo ``numpy`` y
la biblioteca estándar, para poder probar la matemática en cualquier nodo.
"""

from __future__ import annotations

import hashlib
import math
from typing import Any

import numpy as np

#: Identificadores de las condiciones nuevas de E19.
CONDITION_EDA_NOISE = "R_EDA_noise"
CONDITION_EDA_LOSS = "R_EDA_loss"
CONDITION_EDA_DRIFT = "R_EDA_drift"
CONDITION_BOTH_MIXED = "R_BOTH_mixed"
NEW_CONDITIONS: tuple[str, ...] = (
    CONDITION_EDA_NOISE,
    CONDITION_EDA_LOSS,
    CONDITION_EDA_DRIFT,
    CONDITION_BOTH_MIXED,
)
#: Condiciones que se reportan en E19 (C0 se reutiliza del corpus publicado).
EVALUATION_CONDITIONS: tuple[str, ...] = ("C0_clean",) + NEW_CONDITIONS

#: Canales crudos que se corrompen y su modalidad de features.
CHANNEL_EDA = "chest_EDA"
CHANNEL_RESP = "chest_Resp"
CHANNEL_MODALITY: dict[str, str] = {
    CHANNEL_EDA: "eda",
    CHANNEL_RESP: "resp",
}

#: Semilla raíz preregistrada para la corrupción (la semilla del LLM es otra).
DEFAULT_SEED = 20261215
DEFAULT_ALPHA_GRID: tuple[float, ...] = (0.25, 0.50, 1.00, 2.00)
DEFAULT_LOSS_GRID: tuple[float, ...] = (0.10, 0.20, 0.40)
DEFAULT_BETA_GRID: tuple[float, ...] = (0.50, 1.00, 2.00)
BLOCK_DURATION_S = 2.0
SCALE_FALLBACK = 1e-6


def robust_scale(values: Any) -> float:
    """Escala robusta ``1.4826 · MAD`` de las muestras finitas de un canal.

    Si el MAD es cero se usa la desviación típica; si ambas son nulas o no
    finitas, ``1e-6``. Es la ``s_c`` de la ec. de ruido y deriva del diseño.
    """
    arr = np.asarray(values, dtype=float).reshape(-1)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return SCALE_FALLBACK
    median = float(np.median(finite))
    mad = float(np.median(np.abs(finite - median)))
    scale = 1.4826 * mad
    if not math.isfinite(scale) or scale <= 0.0:
        scale = float(np.std(finite))
    if not math.isfinite(scale) or scale <= 0.0:
        scale = SCALE_FALLBACK
    return float(scale)


def derive_seed(
    root_seed: int,
    subject: str,
    window_id: str,
    channel: str,
    condition: str,
    mechanism: str = "",
) -> int:
    """Semilla uint64 determinista para una corrupción concreta.

    La condición entra como familia final (``R_EDA_noise``, ``R_EDA_loss``,
    ``R_EDA_drift`` o ``R_BOTH_mixed``), de modo que un mismo nivel calibrado
    reproduce exactamente las mismas muestras aleatorias en calibración y en
    la exportación final. El mecanismo separa los flujos de números aleatorios
    (ruido, pérdida y deriva) dentro de una condición mixta.
    """
    payload = (
        f"{int(root_seed)}|{subject}|{window_id}|{channel}|"
        f"{condition}|{mechanism}"
    ).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def add_noise(
    signal: Any,
    alpha: float,
    *,
    scale: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Ruido blanco centrado ``N(0, (alpha*scale)^2)`` sobre una copia."""
    arr = np.asarray(signal, dtype=float).reshape(-1)
    result = arr.copy()
    if result.size == 0 or float(alpha) <= 0.0:
        return result
    result = result + rng.normal(
        0.0, float(alpha) * float(scale), size=result.size
    )
    return result


def block_loss(
    signal: Any,
    fraction: float,
    *,
    fs: float,
    block_s: float = BLOCK_DURATION_S,
    rng: np.random.Generator,
) -> np.ndarray:
    """Pérdida aleatoria de bloques contiguos de ``block_s`` segundos.

    Los bloques se eligen sin solaparse sobre una rejilla alineada al inicio
    de la ventana; hasta cubrir la fracción pedida (redondeo al bloque más
    cercano, con al menos un bloque si ``fraction > 0``). Los tramos perdidos
    se rellenan por interpolación lineal entre los valores finitos vecinos;
    en los bordes se usa el valor finito más cercano. La salida no contiene
    ``NaN`` si la entrada tenía muestras finitas.
    """
    arr = np.asarray(signal, dtype=float).reshape(-1)
    result = arr.copy()
    if result.size == 0 or float(fraction) <= 0.0:
        return result
    block_len = max(1, int(round(float(block_s) * float(fs))))
    total_blocks = result.size // block_len
    if total_blocks <= 0:
        return result
    target_blocks = int(round(float(fraction) * result.size / block_len))
    if target_blocks <= 0:
        target_blocks = 1
    target_blocks = min(target_blocks, total_blocks)
    chosen = rng.choice(total_blocks, size=target_blocks, replace=False)
    for block in chosen:
        start = int(block) * block_len
        result[start : start + block_len] = np.nan

    finite = np.isfinite(result)
    if not finite.any():
        return result
    if int(finite.sum()) == 1:
        result[~finite] = result[finite][0]
        return result
    positions = np.arange(result.size, dtype=float)
    result[~finite] = np.interp(
        positions[~finite], positions[finite], result[finite]
    )
    return result


def drift_signal(
    n_samples: int,
    beta: float,
    *,
    scale: float,
    rng: np.random.Generator,
    fs: float = 700.0,
    duration_s: float | None = None,
) -> np.ndarray:
    """Deriva lenta ``beta*scale*[0.6*r*(2u-1)+0.4*sin(2*pi*u+phi)]``.

    ``u = t / duration_s`` con ``t`` desde 0 hasta menos de la duración de la
    ventana (para 60 s, ``u ∈ [0,1)``). ``r ∈ {-1,+1}`` y ``phi ∈ [0,2π)`` se
    sortean con ``rng``; la amplitud máxima absoluta es ``beta*scale``.
    """
    n = int(n_samples)
    if n <= 0:
        return np.zeros(0, dtype=float)
    if float(beta) <= 0.0:
        return np.zeros(n, dtype=float)
    duration = (
        float(duration_s)
        if duration_s is not None and float(duration_s) > 0.0
        else float(n) / float(fs)
    )
    t = np.arange(n, dtype=float) / float(fs)
    u = t / duration
    sign = -1.0 if int(rng.integers(0, 2)) == 0 else 1.0
    phase = float(rng.uniform(0.0, 2.0 * math.pi))
    shape = 0.6 * sign * (2.0 * u - 1.0) + 0.4 * np.sin(
        2.0 * math.pi * u + phase
    )
    return float(beta) * float(scale) * shape


def apply_drift(
    signal: Any,
    beta: float,
    *,
    scale: float,
    rng: np.random.Generator,
    fs: float = 700.0,
    duration_s: float | None = None,
) -> np.ndarray:
    """Suma la deriva lenta a una copia de la señal."""
    arr = np.asarray(signal, dtype=float).reshape(-1)
    result = arr.copy()
    if result.size == 0 or float(beta) <= 0.0:
        return result
    result = result + drift_signal(
        result.size,
        beta,
        scale=scale,
        rng=rng,
        fs=fs,
        duration_s=duration_s,
    )
    return result


def corrupt_window(
    signal: Any,
    *,
    channel: str,
    subject: str,
    window_id: str,
    condition: str,
    seed: int = DEFAULT_SEED,
    scale: float | None = None,
    fs: float = 700.0,
    duration_s: float | None = None,
    noise: float = 0.0,
    loss: float = 0.0,
    drift: float = 0.0,
) -> np.ndarray:
    """Aplica a una ventana los mecanismos pedidos sin mutar la entrada.

    Args:
        signal: señal cruda de la ventana (1D).
        channel: ``chest_EDA`` o ``chest_Resp`` (entra en la semilla).
        subject: sujeto (entra en la semilla).
        window_id: identificador real de la ventana (entra en la semilla).
        condition: familia final de condición (entra en la semilla).
        seed: semilla raíz de la corrupción.
        scale: escala robusta ``s_c``; si es ``None`` se calcula de ``signal``.
        fs: frecuencia de muestreo del canal.
        duration_s: duración de la ventana (para ``u`` de la deriva).
        noise: ``alpha`` del ruido aditivo (0 lo omite).
        loss: fracción ``p`` de pérdida en bloques (0 lo omite).
        drift: ``beta`` de deriva lenta (0 lo omite).

    Returns:
        Nueva señal ``float64`` corrompida. El array de entrada no se toca.
    """
    arr = np.asarray(signal, dtype=float).reshape(-1)
    result = arr.copy()
    if scale is None:
        scale = robust_scale(result)
    scale_value = float(scale)

    if float(noise) > 0.0:
        rng = np.random.default_rng(
            derive_seed(
                seed, subject, window_id, channel, condition, "noise"
            )
        )
        result = add_noise(result, noise, scale=scale_value, rng=rng)
    if float(loss) > 0.0:
        rng = np.random.default_rng(
            derive_seed(seed, subject, window_id, channel, condition, "loss")
        )
        result = block_loss(result, loss, fs=fs, rng=rng)
    if float(drift) > 0.0:
        rng = np.random.default_rng(
            derive_seed(seed, subject, window_id, channel, condition, "drift")
        )
        result = apply_drift(
            result,
            drift,
            scale=scale_value,
            rng=rng,
            fs=fs,
            duration_s=duration_s,
        )
    return result
