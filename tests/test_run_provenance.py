"""Tests de la procedencia del motor LLM (versión de Ollama y digest del modelo).

El nombre del modelo no identifica el corpus: `qwen2.5:7b` con Ollama 0.40.6 y
con 0.30.7 dio 0 y 28 abstenciones respectivamente con el mismo prompt y la
misma semilla (2026-11-18). Sin registrar versión y digest, un corpus no es
reproducible ni auditable.
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest

from sources.common.llm_client import ollama_run_provenance
from sources.common.provenance import (
    audit_engine_versions,
    engine_from_provenance,
    find_arm_provenance,
)


class _Response:
    def __init__(self, payload, status: int = 200):
        self._payload = payload
        self.status_code = status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        return self._payload


def test_records_version_digest_and_parameters():
    with patch("sources.common.llm_client.requests.get") as get, patch(
        "sources.common.llm_client.requests.post"
    ) as post:
        get.side_effect = [
            _Response({"version": "0.40.6"}),
            _Response(
                {
                    "models": [
                        {"name": "qwen2.5:7b", "digest": "abc123", "size": 4700},
                        {"name": "qwen3:14b", "digest": "def456", "size": 9000},
                    ]
                }
            ),
        ]
        post.return_value = _Response(
            {
                "parameters": "temperature 0.7\ntop_k 40\nrepeat_penalty 1.1",
                "details": {
                    "family": "qwen2",
                    "parameter_size": "7.6B",
                    "quantization_level": "Q4_K_M",
                },
            }
        )

        provenance = ollama_run_provenance("qwen2.5:7b")

    assert provenance["ollama_version"] == "0.40.6"
    assert provenance["model_digest"] == "abc123"
    assert provenance["model_size"] == 4700
    assert "repeat_penalty" in provenance["model_parameters"]
    assert provenance["model_details"]["quantization_level"] == "Q4_K_M"
    assert "errors" not in provenance


def test_picks_the_requested_model_among_several():
    with patch("sources.common.llm_client.requests.get") as get, patch(
        "sources.common.llm_client.requests.post"
    ) as post:
        get.side_effect = [
            _Response({"version": "0.40.6"}),
            _Response(
                {
                    "models": [
                        {"name": "qwen2.5:7b", "digest": "abc123"},
                        {"name": "qwen3:14b", "digest": "def456"},
                    ]
                }
            ),
        ]
        post.return_value = _Response({"parameters": []})

        provenance = ollama_run_provenance("qwen3:14b")

    assert provenance["model_digest"] == "def456"


def test_failures_are_recorded_not_raised():
    """Si Ollama no responde, el corpus puede generarse igual: solo se anota."""

    def boom(*args, **kwargs):
        raise ConnectionError("sin conexión")

    with patch("sources.common.llm_client.requests.get", side_effect=boom), patch(
        "sources.common.llm_client.requests.post", side_effect=boom
    ):
        provenance = ollama_run_provenance("qwen2.5:7b")

    assert provenance["ollama_version"] is None
    assert provenance["model_digest"] is None
    assert provenance["model_parameters"] == {}
    assert len(provenance["errors"]) == 3


def test_missing_model_leaves_digest_empty():
    with patch("sources.common.llm_client.requests.get") as get, patch(
        "sources.common.llm_client.requests.post"
    ) as post:
        get.side_effect = [
            _Response({"version": "0.40.6"}),
            _Response({"models": [{"name": "otro:1b", "digest": "zzz"}]}),
        ]
        post.return_value = _Response({})

        provenance = ollama_run_provenance("qwen2.5:7b")

    assert provenance["model_digest"] is None
    assert provenance["ollama_version"] == "0.40.6"


def test_sweep_writes_run_provenance_before_calling(tmp_path, monkeypatch):
    """El registro se escribe al arrancar: un job cortado también deja la huella."""
    import json
    import sys
    from pathlib import Path

    repo = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repo / "scripts"))
    import run_degradation_sweep as sweep

    out = tmp_path / "salida"
    monkeypatch.setattr(sweep, "ensure_model_available", lambda model: None)
    monkeypatch.setattr(
        sweep,
        "ollama_run_provenance",
        lambda model: {"model": model, "ollama_version": "0.40.6", "model_digest": "abc"},
    )
    monkeypatch.setattr(sweep, "build_experiment_config", lambda **kw: MagicMock(
        model="qwen2.5:7b", model_slug="qwen2_5_7b", think=False, num_ctx=32768,
        to_dict=lambda: {"model": "qwen2.5:7b", "temperature": 0.3},
    ))
    monkeypatch.setattr(sweep, "create_ollama_chat_client", lambda config: {})
    monkeypatch.setattr(sweep, "run_subject", lambda **kw: {"n_calls": 0, "n_cached": 0, "n_errors": 0})

    sweep.main(
        [
            "--subjects", "S5",
            "--conditions", "C5_total_both",
            "--decision-mode", "binary",
            "--repetitions", "3",
            "--output-dir", str(out),
        ]
    )

    provenance = json.loads((out / "run_provenance.json").read_text(encoding="utf-8"))
    assert provenance["ollama"]["ollama_version"] == "0.40.6"
    assert provenance["ollama"]["model_digest"] == "abc"
    assert provenance["repetitions"] == 3
    assert provenance["seeds"] == [42, 43, 44]


# ---------------------------------------------------------------------------
# Auditoría de motor entre brazos de análisis
# ---------------------------------------------------------------------------


def test_engine_from_provenance_reads_flat_and_nested_ollama(tmp_path):
    flat = tmp_path / "flat.json"
    flat.write_text(
        json.dumps({"model": "qwen2.5:7b", "ollama_version": "0.40.6"}),
        encoding="utf-8",
    )
    nested = tmp_path / "nested.json"
    nested.write_text(
        json.dumps({"model": "qwen3:14b", "ollama": {"ollama_version": "0.40.6"}}),
        encoding="utf-8",
    )
    assert engine_from_provenance(flat) == "0.40.6"
    assert engine_from_provenance(nested) == "0.40.6"
    assert engine_from_provenance(tmp_path / "missing.json") is None


def test_find_arm_provenance_prefers_own_model_and_ignores_foreign_legacy(tmp_path):
    (tmp_path / "run_provenance.json").write_text(
        json.dumps({"model": "qwen2.5:7b", "ollama_version": "0.40.6"}),
        encoding="utf-8",
    )
    own = find_arm_provenance(tmp_path, "qwen2.5:7b", slug="qwen2_5_7b")
    assert own == tmp_path / "run_provenance.json"
    assert find_arm_provenance(tmp_path, "medgemma:4b", slug="medgemma_4b") is None

    per_model = tmp_path / "run_provenance_medgemma_4b.json"
    per_model.write_text(
        json.dumps({"model": "medgemma:4b", "ollama_version": "0.40.6"}),
        encoding="utf-8",
    )
    assert find_arm_provenance(tmp_path, "medgemma:4b", slug="medgemma_4b") == per_model


def test_audit_engine_versions_aborts_on_mixed_engines(tmp_path):
    a = tmp_path / "a.json"
    b = tmp_path / "b.json"
    a.write_text(json.dumps({"model": "a", "ollama_version": "0.40.6"}), encoding="utf-8")
    b.write_text(json.dumps({"model": "b", "ollama_version": "0.30.7"}), encoding="utf-8")
    with pytest.raises(SystemExit, match="mezcla de motores"):
        audit_engine_versions({"arm_a": a, "arm_b": b})


def test_audit_engine_versions_requires_provenance_unless_declared(tmp_path):
    a = tmp_path / "a.json"
    a.write_text(json.dumps({"model": "a", "ollama_version": "0.40.6"}), encoding="utf-8")
    with pytest.raises(SystemExit, match="faltan procedencias"):
        audit_engine_versions({"arm_a": a, "arm_b": None})

    audit = audit_engine_versions(
        {"arm_a": a, "arm_b": None}, expected="0.40.6"
    )
    assert audit["expected"] == "0.40.6"
    assert audit["missing"] == ["arm_b"]
    assert audit["homogeneous"] is True
    assert audit["verified"] is False


def test_audit_engine_versions_rejects_a_different_declared_engine(tmp_path):
    a = tmp_path / "a.json"
    a.write_text(json.dumps({"model": "a", "ollama_version": "0.30.7"}), encoding="utf-8")
    with pytest.raises(SystemExit, match="no coincide"):
        audit_engine_versions({"arm_a": a}, expected="0.40.6")
