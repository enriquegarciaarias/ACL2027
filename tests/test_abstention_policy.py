"""Tests de contrato de las políticas de abstención (T0, sin LLM)."""

from __future__ import annotations

import pytest

from sources.phase2.abstention_policy import (
    ALL_POLICIES,
    BASE_ABSTENTION_RULE,
    META_ABSTENTION_RULE,
    NO_ABSTAIN_RULE,
    POLICY_BASE,
    POLICY_META,
    POLICY_NO_ABSTAIN,
    apply_abstention_policy,
)
from sources.phase2.prompt_builder import build_numeric_prompt


def _prompt() -> str:
    return (
        "Rules:\n"
        f"{BASE_ABSTENTION_RULE}\n"
        "- confidence must be an integer between 0 and 100.\n"
        '- "decision": "stress" | "non-stress" | "abstain"\n'
    )


def test_policy_names_and_rules_are_distinct():
    assert ALL_POLICIES == (POLICY_BASE, POLICY_META, POLICY_NO_ABSTAIN)
    assert len({BASE_ABSTENTION_RULE, META_ABSTENTION_RULE, NO_ABSTAIN_RULE}) == 3


def test_base_returns_prompt_unchanged():
    prompt = _prompt()
    assert apply_abstention_policy(prompt, POLICY_BASE) == prompt


def test_meta_replaces_only_the_abstention_rule():
    prompt = _prompt()
    meta = apply_abstention_policy(prompt, POLICY_META)

    assert BASE_ABSTENTION_RULE not in meta
    assert meta.count(META_ABSTENTION_RULE) == 1
    assert "evidence is insufficient" not in meta
    assert "Missing values are not by themselves a reason to abstain" in meta
    assert "A low-confidence label is still a decision" in meta
    assert '- "decision": "stress" | "non-stress" | "abstain"' in meta
    assert "- confidence must be an integer between 0 and 100." in meta
    assert meta.replace(META_ABSTENTION_RULE, BASE_ABSTENTION_RULE, 1) == prompt


def test_no_abstain_replaces_only_the_abstention_rule():
    prompt = _prompt()
    forced = apply_abstention_policy(prompt, POLICY_NO_ABSTAIN)

    assert BASE_ABSTENTION_RULE not in forced
    assert forced.count(NO_ABSTAIN_RULE) == 1
    assert '- "decision": "stress" | "non-stress" | "abstain"' in forced
    assert forced.replace(NO_ABSTAIN_RULE, BASE_ABSTENTION_RULE, 1) == prompt


def test_unknown_policy_raises():
    with pytest.raises(ValueError, match="política de abstención no válida"):
        apply_abstention_policy(_prompt(), "meta_typo")


def test_prompt_without_primary_rule_raises():
    with pytest.raises(ValueError, match="no contiene la frase primaria"):
        apply_abstention_policy("Rules:\n- do something else\n", POLICY_META)


def test_meta_keeps_binary_schema():
    """En la tarea binaria, meta no elimina ``abstain`` ni cambia las clases."""
    prompt = build_numeric_prompt(
        {},
        "w001",
        60.0,
        32768,
        decision_mode="stress_binary",
    )
    meta = apply_abstention_policy(prompt, POLICY_META)

    assert '"decision": "stress" | "non-stress" | "abstain",' in meta
    assert "acute stress response" in meta
    assert META_ABSTENTION_RULE in meta
    assert BASE_ABSTENTION_RULE not in meta
