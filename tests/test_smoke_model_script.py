"""Pruebas de ``scripts/smoke_model.sh``.

Se prueba sin GPU ni red: sintaxis, ayuda, validación y ``--dry-run``. La
petición real se hace en el servidor.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "smoke_model.sh"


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
    assert "--num-ctx" in result.stdout
    assert "medgemma:27b" in result.stdout


def test_missing_model() -> None:
    result = run()
    assert result.returncode == 2
    assert "falta --model" in result.stdout + result.stderr


def test_invalid_model() -> None:
    result = run("--model", "modelo con espacios", "--dry-run")
    assert result.returncode == 2
    assert "no válido" in result.stdout + result.stderr


def test_invalid_num_ctx() -> None:
    result = run("--model", "medgemma:27b", "--num-ctx", "0", "--dry-run")
    assert result.returncode == 2
    assert "--num-ctx" in result.stdout + result.stderr


def test_invalid_num_predict() -> None:
    result = run("--model", "medgemma:27b", "--num-predict", "x", "--dry-run")
    assert result.returncode == 2
    assert "--num-predict" in result.stdout + result.stderr


def test_dry_run_does_not_create_store(tmp_path: Path) -> None:
    store = tmp_path / "store"
    result = run(
        "--model", "medgemma:27b",
        "--store", str(store),
        "--dry-run",
    )
    assert result.returncode == 0
    assert "medgemma:27b" in result.stdout
    assert "num_ctx: 8192" in result.stdout
    assert not store.exists()


def test_dry_run_accepts_custom_context(tmp_path: Path) -> None:
    result = run(
        "--model", "qwen3:14b",
        "--num-ctx", "4096",
        "--num-predict", "64",
        "--store", str(tmp_path / "store"),
        "--dry-run",
    )
    assert result.returncode == 0
    assert "num_ctx: 4096" in result.stdout
    assert "num_predict: 64" in result.stdout
