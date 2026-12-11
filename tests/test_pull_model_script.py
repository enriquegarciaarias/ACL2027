"""Pruebas de ``scripts/pull_model.sh``.

El script es la vía oficial para añadir modelos al store compartido
(``~/data/.ollama/models``). Se prueba sin red: sintaxis, ayuda, validación y
``--dry-run``; el ``pull`` real se hace en el servidor.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "pull_model.sh"


def run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(SCRIPT), *args],
        capture_output=True,
        text=True,
        check=False,
    )


def test_script_exists_and_is_executable() -> None:
    assert SCRIPT.is_file()
    assert os.access(SCRIPT, os.X_OK)


def test_bash_syntax() -> None:
    subprocess.run(["bash", "-n", str(SCRIPT)], check=True)


def test_help() -> None:
    result = run("--help")
    assert result.returncode == 0
    assert "--model" in result.stdout
    assert "medgemma:27b" in result.stdout


def test_missing_model() -> None:
    result = run()
    assert result.returncode == 2
    assert "falta --model" in result.stdout + result.stderr


def test_invalid_model() -> None:
    result = run("--model", "modelo con espacios", "--dry-run")
    assert result.returncode == 2
    assert "no válido" in result.stdout + result.stderr


def test_invalid_port() -> None:
    result = run("--model", "medgemma:27b", "--port", "70000", "--dry-run")
    assert result.returncode == 2
    assert "no válido" in result.stdout + result.stderr


def test_dry_run_does_not_create_store(tmp_path: Path) -> None:
    store = tmp_path / "store"
    result = run(
        "--model", "medgemma:27b",
        "--store", str(store),
        "--dry-run",
    )
    assert result.returncode == 0
    assert "ollama pull medgemma:27b" in result.stdout
    assert not store.exists()


def test_dry_run_accepts_dotted_model(tmp_path: Path) -> None:
    result = run(
        "--model", "qwen2.5:7b",
        "--store", str(tmp_path / "store"),
        "--dry-run",
    )
    assert result.returncode == 0
    assert "ollama pull qwen2.5:7b" in result.stdout


def _fake_manifest(store: Path, name: str, tag: str) -> None:
    manifest = store / "manifests" / "registry.ollama.ai" / "library" / name / tag
    manifest.parent.mkdir(parents=True)
    manifest.write_text("{}", encoding="utf-8")


def test_dry_run_skips_installed_model(tmp_path: Path) -> None:
    store = tmp_path / "store"
    _fake_manifest(store, "medgemma", "27b")

    result = run(
        "--model", "medgemma:27b",
        "--store", str(store),
        "--dry-run",
    )
    assert result.returncode == 0
    assert "ya está instalado" in result.stdout
    assert "ollama pull medgemma:27b" not in result.stdout


def test_dry_run_force_overrides_installed(tmp_path: Path) -> None:
    store = tmp_path / "store"
    _fake_manifest(store, "medgemma", "27b")

    result = run(
        "--model", "medgemma:27b",
        "--store", str(store),
        "--dry-run",
        "--force",
    )
    assert result.returncode == 0
    assert "ollama pull medgemma:27b" in result.stdout
