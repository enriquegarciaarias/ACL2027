"""Tests del piloto de sensibilidad del few-shot.

No llaman al modelo ni leen el corpus: cubren la selección determinista de
ventanas, los brazos fijos y las métricas pareadas.
"""

from __future__ import annotations

from scripts.run_fewshot_sensitivity import (
    ARMS,
    _agreement,
    _balanced,
    _coverage,
    _mean,
    _side,
    select_records,
)


def _record(subject: str, index: int, truth: str) -> dict:
    return {
        "subject": subject,
        "window_id": f"WESAD:{subject}:w{index:05d}",
        "truth": truth,
    }


def test_select_records_is_deterministic_and_respects_per_class():
    records = []
    for subject in ("S5", "S6"):
        for index, truth in enumerate(
            ["stress"] * 6 + ["baseline"] * 6 + ["amusement"] * 4
        ):
            records.append(_record(subject, index, truth))
    first = select_records(records, {"stress": 2, "baseline": 2, "amusement": 1})
    second = select_records(records, {"stress": 2, "baseline": 2, "amusement": 1})
    assert first == second
    assert len(first) == 2 * (2 + 2 + 1)
    for subject in ("S5", "S6"):
        counts = {
            truth: sum(
                1
                for row in first
                if row["subject"] == subject and row["truth"] == truth
            )
            for truth in ("stress", "baseline", "amusement")
        }
        assert counts == {"stress": 2, "baseline": 2, "amusement": 1}


def test_arms_keep_published_arm_and_fixed_random_triples():
    assert ARMS["s2_s4"]["subjects"] == ("S2", "S3", "S4")
    assert ARMS["s2_s4"]["kind"] == "published"
    assert ARMS["s5_s7"]["subjects"] == ("S5", "S6", "S7")
    for arm in ("s5_s7", "random_a", "random_b"):
        assert ARMS[arm]["kind"] == "diagnostic"


def test_side_metrics_with_abstention_as_error():
    rows = [
        {"truth_side": "stress", "alt": "stress", "base": "stress"},
        {"truth_side": "stress", "alt": "non-stress", "base": "stress"},
        {"truth_side": "non-stress", "alt": "non-stress", "base": "non-stress"},
        {"truth_side": "non-stress", "alt": "abstain", "base": "non-stress"},
    ]
    assert _side("abstain") is None
    assert _balanced(rows, "alt") == 0.5
    assert _coverage(rows, "alt") == 0.75
    assert _balanced(rows, "base") == 1.0
    assert _coverage(rows, "base") == 1.0
    assert _agreement(rows, "base", "alt") == 0.5
    assert _mean(
        [{"n": 2}, {"n": 4}], "n"
    ) == 3.0
