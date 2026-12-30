"""Tests de la Figura 1 de RQ2 (trayectorias por brazo, sin LLM)."""

from __future__ import annotations

import pytest

from scripts.plot_rq2_trajectories import (
    ARM_ORDER,
    CONDITION_ORDER,
    extract_series,
    render_figure,
)


def _report():
    arms = {}
    for arm_key, _ in ARM_ORDER:
        arm = {}
        for index, (condition, _) in enumerate(CONDITION_ORDER):
            value = 0.5 + 0.05 * index
            arm[condition] = {
                "veracity": value,
                "coverage": 1.0,
                "channel_conditioned": {
                    "strict": {
                        "coherence_rate": value - 0.02,
                        "joint_index": value - 0.04,
                    }
                },
            }
        arms[arm_key] = arm
    return {"arms": arms}


def test_arm_order_places_numeric_row_above_text_row_by_model_column():
    assert [label for _, label in ARM_ORDER] == [
        "7B num.",
        "14B num.",
        "Gemma 2 num.",
        "7B text.",
        "14B text.",
        "Gemma 2 text.",
    ]


def test_extract_series_reads_conditioned_metrics_for_all_arms():
    series = extract_series(_report())
    assert list(series) == [label for _, label in ARM_ORDER]
    for arm_series in series.values():
        assert len(arm_series["V"]) == len(CONDITION_ORDER)
        assert arm_series["R"][0] == pytest.approx(0.48)
        assert arm_series["J"][-1] == pytest.approx(0.66)
        assert arm_series["coverage"][-1] == 1.0


def test_render_figure_writes_pdf(tmp_path):
    output = tmp_path / "fig_rq2_trajectories.pdf"
    written = render_figure(extract_series(_report()), output)
    assert written == output
    assert output.exists()
    assert output.stat().st_size > 1000
