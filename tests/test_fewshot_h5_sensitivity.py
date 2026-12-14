"""Tests de la sensibilidad few-shot para H5 (sin LLM ni corpus)."""

from __future__ import annotations

import pytest

from scripts.run_fewshot_h5_sensitivity import (
    _balanced_paired,
    _condition_block,
    _decision_summary,
    _h1_excess_report,
    _h5_rate_from_rows,
    _h5_summary,
    _parse_arms,
    _parse_conditions,
    _trajectory,
)


def _h5_row(
    subject: str,
    coherent: int,
    contrary: int,
    supported: int = 0,
    contradicted: int = 0,
    against_supported: int = 0,
) -> dict:
    return {
        "subject": subject,
        "window_id": f"WESAD:{subject}:w00001",
        "condition_id": "C0_clean",
        "truth": "stress",
        "truth_side": "stress",
        "decision": "stress",
        "side": "stress",
        "status": "valid_response",
        "n_claims": coherent + contrary,
        "coherence_counts": {
            "coherent": coherent,
            "contrary": contrary,
            "neutral": 0,
            "no_signature": 0,
            "not_applicable": 0,
        },
        "truth_counts": {
            "supported": supported,
            "contradicted": contradicted,
            "unsupported": 0,
        },
        "n_against_supported": against_supported,
    }


def test_h5_summary_separates_coherence_and_veracity():
    rows = [
        _h5_row("S5", 3, 1, supported=3, contradicted=1, against_supported=1),
        _h5_row("S6", 1, 1, supported=2, contradicted=0, against_supported=0),
    ]
    summary = _h5_summary(rows)
    assert summary["coherence_denominator"] == 6
    assert summary["coherence_rate"] == 4 / 6
    assert summary["supported_rate"] == 5 / 6
    assert summary["against_supported_share"] == 1 / 5
    assert summary["coherence_insufficient"] is True
    assert _h5_rate_from_rows(rows) == 4 / 6


def test_decision_summary_treats_abstention_as_error():
    rows = [
        {"truth_side": "stress", "side": "stress"},
        {"truth_side": "stress", "side": None, "status": "valid_abstention"},
        {"truth_side": "non-stress", "side": "non-stress"},
        {"truth_side": "non-stress", "side": "non-stress"},
        {"truth_side": "non-stress", "side": None, "status": "invalid_output"},
    ]
    summary = _decision_summary(rows, "side", "status")
    assert summary["balanced"] == pytest.approx(7 / 12)
    assert summary["coverage"] == 0.6
    assert summary["accuracy"] == 0.6
    assert summary["decisions"]["abstain"] == 1
    assert summary["decisions"]["invalid_output"] == 1


def test_condition_block_paired_metrics():
    paired = []
    for subject, alt_coherent, base_coherent, truth_side, alt_side in (
        ("S5", 1, 2, "stress", "stress"),
        ("S6", 2, 2, "non-stress", "stress"),
    ):
        alt_row = _h5_row(subject, alt_coherent, 1)
        alt_row["side"] = alt_side
        alt_row["decision"] = alt_side
        base_row = _h5_row(subject, base_coherent, 1)
        base_row["truth_side"] = truth_side
        base_row["side"] = truth_side
        base_row["decision"] = truth_side
        paired.append(
            {
                "subject": subject,
                "window_id": f"WESAD:{subject}:w00001",
                "condition_id": "C0_clean",
                "truth_side": truth_side,
                "alt_side": alt_side,
                "base_side": truth_side,
                "alt_row": alt_row,
                "base_row": base_row,
            }
        )
    block = _condition_block(paired)
    assert block["n_paired"] == 2
    assert block["paired"]["agreement_decided"] == 0.5
    assert block["paired"]["delta_balanced"] == -0.5
    assert block["paired"]["delta_coherence"] == pytest.approx(-1 / 15)
    assert _balanced_paired(paired, "alt_side") == 0.5


def test_trajectory_interaction_is_alt_delta_minus_base_delta():
    paired_by_condition = {
        "C0_clean": [
            {
                "subject": "S5",
                "window_id": "WESAD:S5:w00001",
                "condition_id": "C0_clean",
                "truth_side": "stress",
                "alt_side": "stress",
                "base_side": "stress",
                "alt_row": _h5_row("S5", 1, 1),
                "base_row": _h5_row("S5", 1, 1),
            }
        ],
        "C5_total_both": [
            {
                "subject": "S5",
                "window_id": "WESAD:S5:w00001",
                "condition_id": "C5_total_both",
                "truth_side": "stress",
                "alt_side": "non-stress",
                "base_side": "stress",
                "alt_row": _h5_row("S5", 0, 2),
                "base_row": _h5_row("S5", 2, 1),
            }
        ],
    }
    trajectory = _trajectory(paired_by_condition, "C0_clean", "C5_total_both")
    assert trajectory is not None
    assert trajectory["n_windows_paired"] == 1
    # alt C0 1/2 -> C5 0/2 (-0.5); base C0 1/2 -> C5 2/3 (+1/6)
    assert trajectory["coherence"]["alt_delta"] == -0.5
    assert trajectory["coherence"]["base_delta"] == pytest.approx(1 / 6)
    assert trajectory["coherence"]["interaction"] == pytest.approx(-0.5 - 1 / 6)


def test_cli_parsers():
    assert _parse_conditions(None) == ("C0_clean", "C4_total_eda", "C5_total_both")
    assert _parse_conditions("C0_clean,C5_total_both") == (
        "C0_clean",
        "C5_total_both",
    )
    assert _parse_arms(None) == ("random_a",)
    assert _parse_arms("s5_s7,random_a") == ("s5_s7", "random_a")


def test_h1_excess_is_loss_over_reference():
    baseline = {
        "C0_clean": {"decision": {"balanced": 0.90}},
        "C4_total_eda": {"decision": {"balanced": 0.60}},
        "C5_total_both": {"decision": {"balanced": 0.70}},
    }
    arms = {
        "s5_s7": {
            "conditions": {
                "C0_clean": {"alt": {"decision": {"balanced": 0.80}}},
                "C4_total_eda": {"alt": {"decision": {"balanced": 0.50}}},
                "C5_total_both": {"alt": {"decision": {"balanced": 0.45}}},
            }
        }
    }
    reference = {
        "C0_clean": {"balanced": 0.90},
        "C4_total_eda": {"balanced": 0.88},
        "C5_total_both": {"balanced": 0.89},
    }
    report = _h1_excess_report(
        baseline,
        arms,
        reference,
        ("C0_clean", "C4_total_eda", "C5_total_both"),
    )
    assert report is not None
    # C4: pérdida base 0,30; ref 0,02; exceso base 0,28.
    assert report["base_excess"]["C4_total_eda"]["excess"] == pytest.approx(0.28)
    # C4 alt: pérdida 0,30; exceso 0,28; mismo exceso que base.
    assert report["arms"]["s5_s7"]["C4_total_eda"]["excess"] == pytest.approx(0.28)
    # C5 alt: pérdida 0,35; exceso 0,34; +0,15 sobre base (exceso base 0,19).
    assert report["arms"]["s5_s7"]["C5_total_both"]["excess"] == pytest.approx(0.34)
    assert report["arms"]["s5_s7"]["C5_total_both"][
        "delta_excess_vs_base"
    ] == pytest.approx(0.15)


def test_pipelines_register_fewshot_h5():
    from types import SimpleNamespace

    from sources import pipelines

    assert "fewshot_h5" in pipelines.EXPERIMENTS
    assert pipelines._script_for_generate("fewshot_h5") == (
        "run_fewshot_h5_sensitivity"
    )
    assert pipelines._script_for_evaluate("fewshot_h5") == (
        "run_fewshot_h5_sensitivity"
    )

    args = SimpleNamespace(
        model="qwen3:14b",
        representation="text",
        conditions="",
        arms=None,
        output_dir=None,
        think=False,
        repetitions=1,
    )
    generate = pipelines.build_generate_argv("fewshot_h5", args)
    assert generate[:2] == ["--phase", "generate"]
    assert generate[generate.index("--model") + 1] == "qwen3:14b"
    assert generate[generate.index("--representation") + 1] == "text"

    evaluate = pipelines.build_evaluate_argv("fewshot_h5", args)
    assert evaluate[:2] == ["--phase", "evaluate"]
    assert evaluate[evaluate.index("--model") + 1] == "qwen3:14b"
    assert evaluate[evaluate.index("--representation") + 1] == "text"
    assert pipelines._estimate_calls("fewshot_h5", [], args) == 360

    args_arms = SimpleNamespace(**{**vars(args), "arms": "s5_s7,random_b"})
    generate_arms = pipelines.build_generate_argv("fewshot_h5", args_arms)
    assert generate_arms[generate_arms.index("--arms") + 1] == "s5_s7,random_b"
    assert pipelines._estimate_calls("fewshot_h5", [], args_arms) == 720
    # EVALUATE no filtra por --arms: el runner evalúa todos los brazos presentes.
    evaluate_arms = pipelines.build_evaluate_argv("fewshot_h5", args_arms)
    assert "--arms" not in evaluate_arms
