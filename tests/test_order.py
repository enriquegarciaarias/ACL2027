"""Tests del contraste de orden claims -> decision (H5, E15).

Cubren lo que no necesita LLM: el prompt conserva el prefijo publicado y pone
``claims`` antes de ``decision``; el validador acepta el JSON en ese orden; y
la evaluación pareada cuenta aciertos, coherencia y cambios de lado.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import run_h5_order as order  # noqa: E402
from sources.phase2.prompt_builder import (  # noqa: E402
    RESPONSE_MARKER,
    build_claims_first_prompt,
    response_prefix,
)
from sources.phase2.response_schema import validate_llm_output  # noqa: E402
from sources.phase3.signatures import NON_STRESS, STRESS  # noqa: E402
from sources.pipelines import (  # noqa: E402
    EXPERIMENTS,
    _script_for_evaluate,
    _script_for_generate,
    build_evaluate_argv,
    build_generate_argv,
)

PUBLISHED_PROMPT = f"""You are a physiological signal analysis assistant.

Input features (within-subject z-scores; 0 = subject mean, ±1 = 1 standard deviation):

Modality: EDA
  - eda_mean_us: 1.0 SD

Window ID (opaque): win_deadbeef

{RESPONSE_MARKER}

{{
  "decision": "stress" | "non-stress" | "abstain",
  "confidence": 0,
  "claims": [],
  "reasoning": "..."
}}

Rules:
- Use only the features provided above.
- Use "stress" only when the pattern indicates an acute stress response.
"""


def test_prompt_keeps_prefix_and_puts_claims_before_decision():
    prompt = build_claims_first_prompt(PUBLISHED_PROMPT)
    assert response_prefix(prompt) == response_prefix(PUBLISHED_PROMPT)
    assert prompt.index('"claims"') < prompt.index('"decision"')
    assert "Write the claims first" in prompt
    assert "Only after the claims" in prompt
    assert prompt.rstrip().endswith("- Respond with valid JSON only. No markdown, no extra text.")


def test_prompt_rejects_missing_response_marker():
    with pytest_raises(ValueError):
        build_claims_first_prompt("prompt sin bloque de salida")


def pytest_raises(exc_type):
    """Pequeño contexto para no depender de pytest en este test aislado."""

    class _Ctx:
        def __enter__(self):
            return self

        def __exit__(self, exc_type_, exc, tb):
            if exc_type_ is None:
                raise AssertionError(f"no se lanzó {exc_type.__name__}")
            return issubclass(exc_type_, exc_type)

    return _Ctx()


def test_validator_accepts_claims_first_json():
    raw = json.dumps(
        {
            "claims": [
                {
                    "metric": "eda_mean_us",
                    "channel": "eda",
                    "direction": "increase",
                    "magnitude": "high",
                }
            ],
            "decision": "stress",
            "confidence": 80,
            "reasoning": "EDA increases.",
        }
    )
    parsed = validate_llm_output(raw, decision_mode="stress_binary")
    assert parsed.status == "valid_response"
    assert parsed.decision == STRESS
    assert len(parsed.claims) == 1


def test_claims_before_decision_detects_order():
    assert order._claims_before_decision('{"claims": [], "decision": "stress"}')
    assert not order._claims_before_decision('{"decision": "stress", "claims": []}')
    assert order._claims_before_decision("sin claves") is None


def _row(subject: str, truth: str, published: str, claims_first: str) -> dict:
    published_side = order.coherence_side(published)
    order_side = order.coherence_side(claims_first)
    return {
        "subject": subject,
        "condition_id": "C4_total_eda",
        "window_id": f"WESAD:{subject}:w00001",
        "truth": truth,
        "truth_side": truth,
        "published_decision": published,
        "published_side": published_side,
        "order_decision": claims_first,
        "order_side": order_side,
        "claims_before_decision": True,
        "reconstruction_order": order_side,
        "_coherence_published": order.clm._coherence_counts(
            [
                {
                    "metric": "eda_mean_us",
                    "channel": "eda",
                    "direction": "increase",
                    "magnitude": "high",
                }
            ],
            published_side,
        ),
        "_coherence_order_own": order.clm._coherence_counts(
            [
                {
                    "metric": "eda_mean_us",
                    "channel": "eda",
                    "direction": "increase",
                    "magnitude": "high",
                }
            ],
            order_side,
        ),
        "_coherence_order_published": order.clm._coherence_counts(
            [
                {
                    "metric": "eda_mean_us",
                    "channel": "eda",
                    "direction": "increase",
                    "magnitude": "high",
                }
            ],
            published_side,
        ),
    }


def test_condition_block_counts_changes_and_delta_accuracy():
    rows = [
        _row("S5", STRESS, STRESS, STRESS),
        _row("S6", NON_STRESS, NON_STRESS, STRESS),
    ]
    block = order._condition_block(rows)
    assert block["n"] == 2
    assert block["paired"]["n_side_change"] == 1
    assert block["published"]["accuracy"] == 1.0
    assert block["claims_first"]["accuracy"] == 0.5
    assert block["paired"]["delta_accuracy"] == -0.5
    assert block["claims_first"]["claims_before_decision_rate"] == 1.0


def test_pipelines_register_order():
    assert "order" in EXPERIMENTS
    assert _script_for_generate("order") == "run_h5_order"
    assert _script_for_evaluate("order") == "run_h5_order"

    class Args:
        model = "qwen2.5:7b"
        conditions = "C0_clean,C4_total_eda"
        subjects = "S5,S6"
        temperature = "exclude"
        max_windows = None
        think = False
        allowDev = False
        allow_engine_change = False
        repetitions = 1
        output = None
        output_dir = None

    generate = build_generate_argv("order", Args())
    assert generate[:2] == ["--phase", "generate"]
    assert generate[generate.index("--conditions") + 1] == "C0_clean,C4_total_eda"

    evaluate = build_evaluate_argv("order", Args())
    assert evaluate[:2] == ["--phase", "evaluate"]


def test_resolve_arm_uses_c0_and_c4():
    _, model, conditions = order.resolve_arm(None, "qwen2.5:7b", None)
    assert model == "qwen2.5:7b"
    assert conditions == ("C0_clean", "C4_total_eda")
    _, model, conditions = order.resolve_arm(None, "qwen3:14b", None)
    assert model == "qwen3:14b"
    assert conditions == ("C0_clean", "C4_total_eda")
