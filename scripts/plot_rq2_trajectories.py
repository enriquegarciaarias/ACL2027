#!/usr/bin/env python3
"""Genera la Figura 1 de RQ2 (trayectorias por brazo) sin llamadas al LLM.

Lee ``coherence_companion_report.json`` de WESAD y dibuja, para cada uno de los
seis brazos, la veracidad ``V``, la coherencia condicionada ``R(c)`` (máscara
de canales disponibles en cada condición), la tasa de decisiones coherentes
``J`` y la cobertura a lo largo de ``C0``, ``C1``, ``C2``, ``C4`` y ``C5``.
La figura sustituye a la tabla de ``J`` en el cuerpo; los IC y denominadores
siguen en S6 y el contraste de cambio con la misma máscara aplicada a ``C0``
se reporta en S6.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPORT = (
    ROOT
    / "results"
    / "output"
    / "WESAD"
    / "PHASE2"
    / "coherence_companion_report.json"
)
DEFAULT_OUTPUT = (
    ROOT / "paper" / "manuscriptV2" / "figures" / "fig_rq2_trajectories.pdf"
)

# La rejilla es 2x3: primera fila numéricos y segunda textuales, de modo que
# cada modelo queda en una columna (num. arriba y text. abajo).
ARM_ORDER: tuple[tuple[str, str], ...] = (
    ("qwen2_5_7b_numeric", "7B num."),
    ("qwen3_14b_numeric", "14B num."),
    ("gemma2_27b_numeric", "Gemma 2 num."),
    ("qwen2_5_7b_text", "7B text."),
    ("qwen3_14b_text", "14B text."),
    ("gemma2_27b_text", "Gemma 2 text."),
)
CONDITION_ORDER: tuple[tuple[str, str], ...] = (
    ("C0_clean", "C0"),
    ("C1_partial_resp", "C1"),
    ("C2_partial_eda", "C2"),
    ("C4_total_eda", "C4"),
    ("C5_total_both", "C5"),
)
SERIES: tuple[tuple[str, str, str, str], ...] = (
    ("V", "Veracidad $V$", "#333333", "o"),
    ("R", "Coherencia $R(c)$", "#1f77b4", "s"),
    ("J", "Decisiones coherentes $J$", "#d62728", "^"),
    ("coverage", "Cobertura", "#ff7f0e", "v"),
)


def extract_series(report: Mapping[str, Any]) -> dict[str, dict[str, list[float]]]:
    """Extrae las cuatro trayectorias por brazo del informe de WESAD."""
    arms = report.get("arms")
    if not isinstance(arms, Mapping):
        raise ValueError("El informe no contiene 'arms'")
    series: dict[str, dict[str, list[float]]] = {}
    for arm_key, label in ARM_ORDER:
        arm = arms.get(arm_key)
        if not isinstance(arm, Mapping):
            raise ValueError(f"Falta el brazo {arm_key} en el informe")
        arm_series: dict[str, list[float]] = {name: [] for name, *_ in SERIES}
        for condition, _ in CONDITION_ORDER:
            block = arm.get(condition)
            if not isinstance(block, Mapping):
                raise ValueError(f"Falta {condition} en {arm_key}")
            conditioned = (block.get("channel_conditioned") or {}).get("strict") or {}
            values = {
                "V": block.get("veracity"),
                "R": conditioned.get("coherence_rate"),
                "J": conditioned.get("joint_index"),
                "coverage": block.get("coverage"),
            }
            for name, value in values.items():
                if value is None:
                    raise ValueError(f"{arm_key}/{condition}: {name} ausente")
                arm_series[name].append(float(value))
        series[label] = arm_series
    return series


def render_figure(
    series: Mapping[str, Mapping[str, list[float]]],
    output: Path,
) -> Path:
    """Dibuja la rejilla 2x3 de brazos y guarda la figura en PDF."""
    plt.rcParams.update(
        {
            "font.size": 7,
            "axes.titlesize": 7.5,
            "axes.labelsize": 7,
            "xtick.labelsize": 6,
            "ytick.labelsize": 6,
            "legend.fontsize": 7,
            "pdf.fonttype": 42,
        }
    )
    labels = [label for _, label in ARM_ORDER]
    x = list(range(len(CONDITION_ORDER)))
    fig, axes = plt.subplots(
        2,
        3,
        figsize=(7.1, 2.25),
        sharex=True,
        sharey=True,
        constrained_layout=False,
    )
    handles = []
    for ax, label in zip(axes.flat, labels):
        arm_series = series[label]
        for name, legend_label, color, marker in SERIES:
            (line,) = ax.plot(
                x,
                arm_series[name],
                label=legend_label,
                color=color,
                marker=marker,
                markersize=2.6,
                linewidth=1.0,
            )
            if label == labels[0]:
                handles.append(line)
        ax.set_title(label, pad=3)
        ax.set_xticks(x)
        ax.set_xticklabels([short for _, short in CONDITION_ORDER])
        ax.set_ylim(0.0, 1.04)
        ax.set_xlim(-0.25, len(x) - 0.75)
        ax.grid(axis="y", color="#cccccc", linewidth=0.4, alpha=0.7)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("Tasa")
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.5, -0.01),
        handlelength=1.8,
        columnspacing=1.2,
    )
    fig.subplots_adjust(
        left=0.07, right=0.995, top=0.92, bottom=0.20, wspace=0.12, hspace=0.30
    )
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, format="pdf")
    plt.close(fig)
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=str(DEFAULT_REPORT))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    args = parser.parse_args(argv)
    report = json.loads(Path(args.input).read_text(encoding="utf-8"))
    series = extract_series(report)
    render_figure(series, Path(args.output))
    print(f"Figura RQ2: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
