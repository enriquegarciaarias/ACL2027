"""Despacho homogéneo de fases: ``INGEST`` → ``GENERATE`` → ``EVALUATE``.

El CLI se organiza por **verbos** (qué hace el sistema) y deja el **experimento**
como parámetro:

- ``--proc INGEST``: señal → corpus (features, SQI, representaciones). No
  depende del modelo; se ejecuta una vez por corpus.
- ``--proc GENERATE --experiment {controls,degradation,centering,physionet,
  kemocon}``: construye prompts y genera respuestas del LLM.
- ``--proc EVALUATE --experiment {...}``: mide las respuestas
  (corrección, confianza, claims, certeza, abstención) y, con
  ``--compare-models a,b``, compara modelos.

Este módulo no reimplementa ningún experimento: traduce las banderas de
``processControl.args`` al ``argv`` de los runners y analizadores existentes.
``PHASE2``/``PHASE3`` se mantienen como alias deprecados de ``GENERATE`` y
``EVALUATE`` con el experimento ``controls``.
"""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

from sources.common.common import logger, processControl, writeLog
from sources.phase2.negative_controls import ALL_NEGATIVE_CONTROLS

REPO_ROOT = Path(__file__).resolve().parents[1]

#: Experimentos disponibles en GENERATE y EVALUATE.
EXPERIMENTS: tuple[str, ...] = (
    "controls",
    "degradation",
    "centering",
    "physionet",
    "kemocon",
    "dreamt",
    "ubfc",
    "sufficiency",
    "claims_only",
    "order",
    "fewshot_h5",
    "realistic_corruption",
)
DEFAULT_EXPERIMENT = "controls"

#: Condiciones efectivas del barrido de degradación.
DEGRADATION_CONDITIONS: int = 5
#: Representaciones LLM por defecto en ``controls``.
CONTROLS_REPRESENTATIONS: int = 2

_SCRIPT_CACHE: dict[str, Any] = {}


def _arg(name: str, default: Any = None) -> Any:
    """Lee un argumento de CLI del singleton ``processControl``."""
    args = processControl.args
    if args is None:
        return default
    return getattr(args, name, default)


def experiment_of(args: Mapping[str, Any] | None = None) -> str:
    """Experimento solicitado (``controls`` si no se indica)."""
    if args is None:
        value = _arg("experiment")
    elif isinstance(args, Mapping):
        value = args.get("experiment")
    else:
        value = getattr(args, "experiment", None)
    return str(value or DEFAULT_EXPERIMENT)


def _load_script(name: str):
    """Carga un script de ``scripts/`` como módulo (con caché)."""
    if name in _SCRIPT_CACHE:
        return _SCRIPT_CACHE[name]
    path = REPO_ROOT / "scripts" / f"{name}.py"
    if not path.is_file():
        raise FileNotFoundError(f"No existe el script {path}")
    spec = importlib.util.spec_from_file_location(f"acl2027_{name}", path)
    if spec is None or spec.loader is None:  # pragma: no cover - defensivo
        raise ImportError(f"No se pudo cargar {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    _SCRIPT_CACHE[name] = module
    return module


def _run_script(name: str, argv: Sequence[str]) -> Any:
    """Ejecuta ``main(argv)`` de un script del repositorio.

    Devuelve lo que devuelva ``main`` (los runners nuevos devuelven un código
    de salida; los antiguos, ``None``) para que el llamante pueda abortar si
    una fase previa falló.
    """
    module = _load_script(name)
    return module.main(list(argv))


def external_data_dir(name: str) -> str | None:
    """Ruta configurada en ``params.external.<name>.data_dir`` (si existe).

    Los experimentos externos (physionet, kemocon) leen sus datos de dentro del
    proyecto; esta ruta permite reubicarlos sin tocar código. Vacío = usar el
    valor por defecto del runner (``results/input/EXTERNAL/...``).
    """
    params = getattr(processControl, "parms", None) or {}
    external = (params.get("external") or {}) if isinstance(params, dict) else {}
    entry = external.get(name) or {}
    if not isinstance(entry, dict):
        return None
    value = str(entry.get("data_dir") or "").strip()
    return value or None


def _append_flag(argv: list[str], flag: str, value: Any) -> None:
    """Añade ``flag value`` si el valor está definido."""
    if value in (None, "", 0, False):
        return
    argv.extend([flag, str(value)])


# ---------------------------------------------------------------------------
# GENERATE
# ---------------------------------------------------------------------------
def build_generate_argv(
    experiment: str,
    args: Any,
) -> list[str] | None:
    """``argv`` del script de generación, o ``None`` si corre en proceso.

    ``controls`` se ejecuta en proceso (``orchestrator.run_phase2``); el resto
    se delega a su script.
    """
    if experiment not in EXPERIMENTS:
        raise ValueError(
            f"experimento desconocido: {experiment!r}. "
            f"Disponibles: {', '.join(EXPERIMENTS)}"
        )
    if experiment == "controls":
        return None

    argv: list[str] = []
    _append_flag(argv, "--model", getattr(args, "model", None))
    _append_flag(argv, "--max-windows", getattr(args, "max_windows", None))

    if experiment == "degradation":
        _append_flag(argv, "--representation", getattr(args, "representation", None))
        _append_flag(argv, "--conditions", getattr(args, "conditions", None))
        _append_flag(argv, "--subjects", getattr(args, "subjects", None))
        _append_flag(argv, "--decision-mode", getattr(args, "decision_mode", None))
        _append_flag(
            argv, "--nonstress-variant", getattr(args, "nonstress_variant", None)
        )
        _append_flag(
            argv, "--prompt-policy", getattr(args, "prompt_policy", None)
        )
        _append_flag(argv, "--temperature", getattr(args, "temperature", None))
        _append_flag(argv, "--seed", getattr(args, "seed", None))
        _append_flag(argv, "--output-dir", getattr(args, "output_dir", None))
        _append_flag(argv, "--repetitions", getattr(args, "repetitions", None))
        _append_flag(argv, "--sample-windows", getattr(args, "sample_windows", None))
        if getattr(args, "think", False):
            argv.append("--think")
        if getattr(args, "allowDev", False):
            argv.append("--allow-dev")
        if getattr(args, "allow_engine_change", False):
            argv.append("--allow-engine-change")
    elif experiment == "centering":
        _append_flag(argv, "--conditions", getattr(args, "conditions", None))
        _append_flag(argv, "--subjects", getattr(args, "subjects", None))
        _append_flag(argv, "--tag", getattr(args, "tag", None))
        if getattr(args, "allowDev", False):
            argv.append("--allow-dev")
    elif experiment == "physionet":
        _append_flag(argv, "--data-dir", external_data_dir("physionet"))
        _append_flag(argv, "--per-class", getattr(args, "per_class", None))
        _append_flag(argv, "--max-records", getattr(args, "max_records", None))
        _append_flag(argv, "--tag", getattr(args, "tag", None))
        # ``--eval-split dev`` es la ablación few-shot: se evalúan registros de
        # desarrollo con y sin ejemplo (nunca se publican como resultado).
        _append_flag(argv, "--eval-split", getattr(args, "eval_split", None))
        # ``--model`` debe reenviarse: el plan de ``--dry-run`` ya lo muestra y,
        # sin esto, un ``--model`` explícito se ignoraba en silencio y el corpus
        # quedaba generado con el modelo por defecto del runner.
        _append_flag(
            argv,
            "--model",
            getattr(args, "model", None)
            or ((processControl.defaults or {}).get("llm", {}) or {}).get(
                "primary_model"
            ),
        )
        # Ojo: aquí NO se reenvía ``--temperature``; en el runner de PhysioNet
        # esa bandera es la temperatura de muestreo, no la de la evidencia.
        _append_flag(argv, "--repetitions", getattr(args, "repetitions", None))
        if getattr(args, "few_shot", False):
            argv.append("--few-shot")
        if getattr(args, "allow_engine_change", False):
            argv.append("--allow-engine-change")
    elif experiment == "kemocon":
        _append_flag(argv, "--data-dir", external_data_dir("kemocon"))
        _append_flag(argv, "--task", getattr(args, "task", None))
        _append_flag(argv, "--subjects", getattr(args, "subjects", None))
        _append_flag(argv, "--max-windows", getattr(args, "max_windows", None))
        _append_flag(argv, "--tag", getattr(args, "tag", None))
    elif experiment == "dreamt":
        # ``run_p4_dreamt`` es un runner con fases: la fase se deduce del --proc.
        argv.insert(0, "generate")
        argv.insert(0, "--phase")
        _append_flag(argv, "--data-dir", external_data_dir("dreamt"))
        _append_flag(argv, "--representation", getattr(args, "representation", None))
        _append_flag(argv, "--conditions", getattr(args, "conditions", None))
        _append_flag(argv, "--windows-per-class", getattr(args, "windows_per_class", None))
        _append_flag(argv, "--cohort", getattr(args, "cohort", None))
        _append_flag(argv, "--seed", getattr(args, "seed", None))
        _append_flag(argv, "--subjects", getattr(args, "subjects", None))
        # ``--output-dir`` aísla un humo (p. ej. ``--windows-per-class 1``):
        # sin él, ``prepare`` aborta por deriva de muestreo contra los prompts
        # ya publicados de la cohorte, y ``--force`` los regeneraría encima.
        _append_flag(argv, "--output-dir", getattr(args, "output_dir", None))
        # ``--max-windows`` es el tope de ventanas **por sujeto** y también hay
        # que reenviarlo: sin él, un piloto pensado para 3 ventanas lanzaba las
        # 40 del sujeto (80 llamadas con R=2) y el coste se multiplicaba en
        # silencio.
        _append_flag(argv, "--max-windows", getattr(args, "max_windows", None))
        _append_flag(argv, "--repetitions", getattr(args, "repetitions", None))
        if getattr(args, "think", False):
            argv.append("--think")
        if getattr(args, "force", False):
            argv.append("--force")
        if getattr(args, "allow_engine_change", False):
            argv.append("--allow-engine-change")
    elif experiment == "ubfc":
        # Brazo externo de estrés (docs/piloto_ubfc.md): runner con fases. La
        # vista primaria es EDA-only; ``--views`` permite ejecutar solo la
        # primaria (piloto) sin preparar la sensibilidad.
        argv.insert(0, "generate")
        argv.insert(0, "--phase")
        _append_flag(argv, "--data-dir", external_data_dir("ubfc"))
        _append_flag(argv, "--subjects", getattr(args, "subjects", None))
        _append_flag(argv, "--views", getattr(args, "views", None))
        _append_flag(argv, "--conditions", getattr(args, "conditions", None))
        _append_flag(argv, "--output-dir", getattr(args, "output_dir", None))
        if getattr(args, "think", False):
            argv.append("--think")
        if getattr(args, "force", False):
            argv.append("--force")
        if getattr(args, "allow_engine_change", False):
            argv.append("--allow-engine-change")
    elif experiment == "sufficiency":
        # Contraprueba de H5 (docs/h5_suficiencia.md §10): el runner tiene
        # fases y la fase la fija el verbo del CLI. El brazo se infiere del
        # modelo, así que los comandos del preregistro §11 no lo pasan.
        argv.insert(0, "generate")
        argv.insert(0, "--phase")
        _append_flag(argv, "--conditions", getattr(args, "conditions", None))
        _append_flag(argv, "--subjects", getattr(args, "subjects", None))
        _append_flag(argv, "--temperature", getattr(args, "temperature", None))
        _append_flag(argv, "--max-windows", getattr(args, "max_windows", None))
        if getattr(args, "think", False):
            argv.append("--think")
        if getattr(args, "allowDev", False):
            argv.append("--allow-dev")
        if getattr(args, "allow_engine_change", False):
            argv.append("--allow-engine-change")
    elif experiment == "claims_only":
        # Piloto de claims sin decisión (docs/h5_claims_only.md §7): mismo
        # patrón de fases que la suficiencia. El brazo se infiere del modelo.
        argv.insert(0, "generate")
        argv.insert(0, "--phase")
        _append_flag(argv, "--conditions", getattr(args, "conditions", None))
        _append_flag(argv, "--subjects", getattr(args, "subjects", None))
        _append_flag(argv, "--temperature", getattr(args, "temperature", None))
        _append_flag(argv, "--max-windows", getattr(args, "max_windows", None))
        if getattr(args, "think", False):
            argv.append("--think")
        if getattr(args, "allowDev", False):
            argv.append("--allow-dev")
        if getattr(args, "allow_engine_change", False):
            argv.append("--allow-engine-change")
        if getattr(args, "allow_p0_failure", False):
            argv.append("--allow-p0-failure")
    elif experiment == "order":
        # Contraste de orden claims -> decision (docs/h5_order.md): mismo
        # patrón de fases que claims-only, pero el modelo sí decide y lo hace
        # después de escribir las afirmaciones. ``--max-windows`` ya se añadió
        # en el bloque genérico.
        argv.insert(0, "generate")
        argv.insert(0, "--phase")
        _append_flag(argv, "--conditions", getattr(args, "conditions", None))
        _append_flag(argv, "--subjects", getattr(args, "subjects", None))
        _append_flag(argv, "--temperature", getattr(args, "temperature", None))
        _append_flag(argv, "--output-dir", getattr(args, "output_dir", None))
        if getattr(args, "think", False):
            argv.append("--think")
        if getattr(args, "allowDev", False):
            argv.append("--allow-dev")
        if getattr(args, "allow_engine_change", False):
            argv.append("--allow-engine-change")
    elif experiment == "fewshot_h5":
        # Sensibilidad few-shot de H5 (docs/fewshot_sensitivity.md §7): runner
        # con fases. Por defecto genera ``random_a``; ``--arms`` permite otros
        # diagnósticos de E16 (p. ej. ``s5_s7,random_b``). La evaluación lee
        # todos los brazos presentes para no perder comparaciones anteriores.
        argv.insert(0, "generate")
        argv.insert(0, "--phase")
        _append_flag(argv, "--representation", getattr(args, "representation", None))
        _append_flag(argv, "--conditions", getattr(args, "conditions", None))
        _append_flag(argv, "--arms", getattr(args, "arms", None))
        _append_flag(argv, "--output-dir", getattr(args, "output_dir", None))
        if getattr(args, "think", False):
            argv.append("--think")
    elif experiment == "realistic_corruption":
        # E19: corrupción realista de EDA/respiración
        # (docs/experimento_corrupcion_realista.md). Por defecto genera; las
        # fases sin LLM (calibrate/export) se piden con --phase.
        phase = str(getattr(args, "phase", None) or "generate")
        if phase not in ("calibrate", "export", "generate"):
            phase = "generate"
        argv.insert(0, phase)
        argv.insert(0, "--phase")
        _append_flag(
            argv, "--representation", getattr(args, "representation", None) or "numeric"
        )
        _append_flag(argv, "--output-dir", getattr(args, "output_dir", None))
        if getattr(args, "think", False):
            argv.append("--think")
        if getattr(args, "force", False):
            argv.append("--force")
    return argv


def _script_for_generate(experiment: str) -> str | None:
    return {
        "degradation": "run_degradation_sweep",
        "centering": "run_e12_pilot",
        "physionet": "run_p3_physionet",
        "kemocon": "run_p3_kemocon",
        "dreamt": "run_p4_dreamt",
        "ubfc": "run_p4_ubfc",
        "sufficiency": "run_h5_sufficiency",
        "claims_only": "run_h5_claims_only",
        "order": "run_h5_order",
        "fewshot_h5": "run_fewshot_h5_sensitivity",
        "realistic_corruption": "run_realistic_corruption",
    }.get(experiment)


# ---------------------------------------------------------------------------
# EVALUATE
# ---------------------------------------------------------------------------
def build_external_repetitions_argv(
    experiment: str,
    args: Any,
    repetitions: int,
) -> list[str]:
    """``argv`` del analizador de varianza de muestreo de un dataset externo.

    DREAMT y PhysioNet no comparten la ruta ni el vocabulario de etiquetas de
    WESAD, así que su varianza de muestreo la mide
    ``scripts/analyze_repetitions_external.py`` con la misma estadística.
    """
    argv: list[str] = [
        "--experiment",
        experiment,
        "--repetitions",
        str(int(repetitions)),
    ]
    _append_flag(
        argv,
        "--model",
        getattr(args, "model", None)
        or ((processControl.defaults or {}).get("llm", {}) or {}).get(
            "primary_model"
        ),
    )
    if experiment == "dreamt":
        _append_flag(argv, "--cohort", getattr(args, "cohort", None))
        # ``--base-rep`` elige el corpus de referencia del control de la rep 0:
        # con el publicado (1) se comprueba la reproducibilidad y con otro
        # corpus de repeticiones (R > 1) se contrastan **dos jobs** con la misma
        # semilla. Sin reenviarlo, la bandera se descartaría en silencio.
        base_rep = getattr(args, "base_rep", None)
        if base_rep and int(base_rep) > 1:
            _append_flag(argv, "--base-rep", base_rep)
    else:
        _append_flag(argv, "--tag", getattr(args, "tag", None))
    _append_flag(argv, "--output", getattr(args, "output", None))
    if getattr(args, "recovery", False):
        argv.append("--recovery")
    return argv


def build_evaluate_argv(experiment: str, args: Any) -> list[str]:
    """``argv`` del analizador correspondiente al experimento."""
    if experiment not in EXPERIMENTS:
        raise ValueError(
            f"experimento desconocido: {experiment!r}. "
            f"Disponibles: {', '.join(EXPERIMENTS)}"
        )
    argv: list[str] = []
    output = getattr(args, "output", None)
    repetitions = max(int(getattr(args, "repetitions", None) or 1), 1)
    if repetitions > 1 and experiment in ("dreamt", "physionet"):
        # La varianza de muestreo se mide sobre el corpus ``_rep{R}`` con la
        # estadística compartida; el analizador de la tarea no entiende de
        # réplicas y contaría cada ventana R veces.
        return build_external_repetitions_argv(experiment, args, repetitions)

    if experiment == "controls":
        _append_flag(argv, "--model", getattr(args, "model", None))
        _append_flag(argv, "--subjects", getattr(args, "subjects", None))
        _append_flag(argv, "--output", output)
        if getattr(args, "raw_decisions", False):
            argv.append("--raw-decisions")
    elif experiment == "degradation":
        if int(getattr(args, "repetitions", None) or 1) > 1:
            # La varianza de muestreo se analiza con otro runner y sobre otro
            # corpus (``..._rep{R}``), no con el analizador del barrido.
            return build_repetitions_argv(args, int(getattr(args, "repetitions")))
        if getattr(args, "hierarchy", False):
            _append_flag(argv, "--model", getattr(args, "model", None))
            _append_flag(argv, "--conditions", getattr(args, "conditions", None))
            _append_flag(argv, "--bootstrap", getattr(args, "bootstrap", None))
            _append_flag(argv, "--split", getattr(args, "split", None))
            _append_flag(argv, "--output", output)
            if getattr(args, "from_affective", False):
                argv.append("--from-affective")
            return argv
        if getattr(args, "drift", False):
            _append_flag(argv, "--model", getattr(args, "model", None))
            _append_flag(argv, "--representation", getattr(args, "representation", None))
            _append_flag(argv, "--conditions", getattr(args, "conditions", None))
            _append_flag(argv, "--decision-mode", getattr(args, "decision_mode", None))
            _append_flag(
                argv, "--nonstress-variant", getattr(args, "nonstress_variant", None)
            )
            _append_flag(argv, "--temperature", getattr(args, "temperature", None))
            _append_flag(
                argv, "--base", getattr(args, "base_condition", None)
            )
            _append_flag(argv, "--bootstrap", getattr(args, "bootstrap", None))
            _append_flag(argv, "--output", output)
            return argv
        _append_flag(argv, "--model", getattr(args, "model", None))
        _append_flag(argv, "--representation", getattr(args, "representation", None))
        _append_flag(argv, "--conditions", getattr(args, "conditions", None))
        _append_flag(argv, "--decision-mode", getattr(args, "decision_mode", None))
        _append_flag(argv, "--nonstress-variant", getattr(args, "nonstress_variant", None))
        _append_flag(argv, "--temperature", getattr(args, "temperature", None))
        # Eje de relevancia de H5 (preregistro docs/h5_relevancia.md).
        _append_flag(argv, "--coherence-set", getattr(args, "coherence_set", None))
        _append_flag(argv, "--compare-with", getattr(args, "compare_with", None))
        _append_flag(argv, "--split", getattr(args, "split", None))
        _append_flag(argv, "--output", output)
    elif experiment == "centering":
        # Calibración y predicción selectiva sobre las respuestas E12.
        _append_flag(argv, "--output", output)
    elif experiment == "physionet":
        _append_flag(argv, "--data-dir", external_data_dir("physionet"))
        _append_flag(argv, "--tag", getattr(args, "tag", None))
        _append_flag(argv, "--output", output)
    elif experiment == "kemocon":
        # Sin LLM: referencia features-only y evaluación del piloto existente.
        argv.extend(["--reference", "--reference-only"])
        _append_flag(argv, "--data-dir", external_data_dir("kemocon"))
        _append_flag(argv, "--task", getattr(args, "task", None))
        _append_flag(argv, "--subjects", getattr(args, "subjects", None))
    elif experiment == "dreamt":
        # El runner calcula las métricas; el análisis no reimplementa nada.
        argv.extend(["--phase", "evaluate"])
        _append_flag(
            argv,
            "--model",
            getattr(args, "model", None)
            or ((processControl.defaults or {}).get("llm", {}) or {}).get(
                "primary_model"
            ),
        )
        _append_flag(argv, "--representation", getattr(args, "representation", None))
        _append_flag(argv, "--data-dir", external_data_dir("dreamt"))
        _append_flag(argv, "--conditions", getattr(args, "conditions", None))
        _append_flag(argv, "--cohort", getattr(args, "cohort", None))
        _append_flag(argv, "--subjects", getattr(args, "subjects", None))
        # La evaluación debe leer la misma carpeta que generó el corpus: si el
        # humo se lanzó con ``--output-dir``, sin esto buscaría en la cohorte.
        _append_flag(argv, "--output-dir", getattr(args, "output_dir", None))
        if getattr(args, "reference", False):
            argv.append("--reference")
        if getattr(args, "recovery", False):
            argv.append("--recovery")
    elif experiment == "ubfc":
        # El runner calcula las métricas sobre su corpus ya generado.
        if repetitions > 1:
            raise SystemExit(
                "[EVALUATE] UBFC-Phys no tiene un corpus de repeticiones: el "
                "preregistro es de una pasada por ventana (docs/piloto_ubfc.md §3.5)."
            )
        argv.extend(["--phase", "evaluate"])
        _append_flag(
            argv,
            "--model",
            getattr(args, "model", None)
            or ((processControl.defaults or {}).get("llm", {}) or {}).get(
                "primary_model"
            ),
        )
        _append_flag(argv, "--subjects", getattr(args, "subjects", None))
        _append_flag(argv, "--views", getattr(args, "views", None))
        _append_flag(argv, "--conditions", getattr(args, "conditions", None))
        _append_flag(argv, "--output-dir", getattr(args, "output_dir", None))
        if getattr(args, "reference", False):
            argv.append("--reference")
    elif experiment == "sufficiency":
        # Una pasada por ventana (preregistro §7): las repeticiones son otra
        # campaña y aquí inflarían el denominador con ventanas repetidas.
        if int(getattr(args, "repetitions", None) or 1) > 1:
            raise SystemExit(
                "[EVALUATE] La contraprueba de H5 no admite --repetitions: es "
                "de una pasada por ventana (docs/h5_suficiencia.md §7)."
            )
        # ``--model`` debe reenviarse: el runner infiere el brazo del modelo y,
        # sin esta bandera, ``--model qwen3:14b`` se perdía en silencio y el
        # informe del brazo secundario se calculaba sobre el corpus primario
        # (mismo informe, sin error).
        argv.extend(["--phase", "evaluate"])
        _append_flag(
            argv,
            "--model",
            getattr(args, "model", None)
            or ((processControl.defaults or {}).get("llm", {}) or {}).get(
                "primary_model"
            ),
        )
        _append_flag(argv, "--conditions", getattr(args, "conditions", None))
        _append_flag(argv, "--subjects", getattr(args, "subjects", None))
        _append_flag(argv, "--temperature", getattr(args, "temperature", None))
        _append_flag(argv, "--output-dir", output)
    elif experiment == "claims_only":
        if int(getattr(args, "repetitions", None) or 1) > 1:
            raise SystemExit(
                "[EVALUATE] El piloto claims-only no admite --repetitions: es "
                "de una pasada por ventana (docs/h5_claims_only.md §7)."
            )
        argv.extend(["--phase", "evaluate"])
        _append_flag(
            argv,
            "--model",
            getattr(args, "model", None)
            or ((processControl.defaults or {}).get("llm", {}) or {}).get(
                "primary_model"
            ),
        )
        _append_flag(argv, "--conditions", getattr(args, "conditions", None))
        _append_flag(argv, "--subjects", getattr(args, "subjects", None))
        _append_flag(argv, "--temperature", getattr(args, "temperature", None))
        _append_flag(argv, "--output-dir", output)
    elif experiment == "order":
        if int(getattr(args, "repetitions", None) or 1) > 1:
            raise SystemExit(
                "[EVALUATE] El contraste de orden no admite --repetitions: es "
                "de una pasada por ventana (docs/h5_order.md §4)."
            )
        argv.extend(["--phase", "evaluate"])
        _append_flag(
            argv,
            "--model",
            getattr(args, "model", None)
            or ((processControl.defaults or {}).get("llm", {}) or {}).get(
                "primary_model"
            ),
        )
        _append_flag(argv, "--conditions", getattr(args, "conditions", None))
        _append_flag(argv, "--subjects", getattr(args, "subjects", None))
        _append_flag(argv, "--temperature", getattr(args, "temperature", None))
        _append_flag(argv, "--output-dir", output)
    elif experiment == "fewshot_h5":
        if repetitions > 1:
            raise SystemExit(
                "[EVALUATE] La sensibilidad few-shot de H5 no admite "
                "--repetitions: es de una pasada por ventana "
                "(docs/fewshot_sensitivity.md §7)."
            )
        argv.extend(["--phase", "evaluate"])
        _append_flag(
            argv,
            "--model",
            getattr(args, "model", None)
            or ((processControl.defaults or {}).get("llm", {}) or {}).get(
                "primary_model"
            ),
        )
        _append_flag(argv, "--representation", getattr(args, "representation", None))
        _append_flag(argv, "--conditions", getattr(args, "conditions", None))
        _append_flag(argv, "--output-dir", getattr(args, "output_dir", None))
    elif experiment == "realistic_corruption":
        if repetitions > 1:
            raise SystemExit(
                "[EVALUATE] La corrupción realista de E19 no admite "
                "--repetitions: es de una pasada por ventana "
                "(docs/experimento_corrupcion_realista.md)."
            )
        argv.extend(["--phase", "evaluate"])
        _append_flag(
            argv,
            "--model",
            getattr(args, "model", None)
            or ((processControl.defaults or {}).get("llm", {}) or {}).get(
                "primary_model"
            ),
        )
        _append_flag(
            argv, "--representation", getattr(args, "representation", None) or "numeric"
        )
        _append_flag(argv, "--output-dir", getattr(args, "output_dir", None))
    return argv


def _script_for_evaluate(experiment: str) -> str:
    return {
        "controls": "evaluate_phase3",
        "degradation": "analyze_degradation",
        "centering": "analyze_calibration",
        "physionet": "analyze_p3_physionet",
        "kemocon": "run_p3_kemocon",
        "dreamt": "run_p4_dreamt",
        "ubfc": "run_p4_ubfc",
        "sufficiency": "run_h5_sufficiency",
        "claims_only": "run_h5_claims_only",
        "order": "run_h5_order",
        "fewshot_h5": "run_fewshot_h5_sensitivity",
        "realistic_corruption": "run_realistic_corruption",
    }[experiment]


def repetitions_dir(args: Any, repetitions: int) -> Path:
    """Directorio del corpus de repeticiones (``..._rep{R}/{modelo}``).

    Se resuelve con el mismo helper que el barrido para que la evaluación no
    pueda leer un corpus distinto del que se generó.
    """
    env = processControl.env or {}
    output = env.get("output")
    subject = str(getattr(args, "subject", None) or "default")
    phase2 = Path(output or "results/output") / subject / "PHASE2"
    decision_mode = getattr(args, "decision_mode", None)
    if decision_mode not in ("binary", "affective"):
        decision_mode = None
    from sources.phase3.degradation import resolve_repetitions_dir

    return resolve_repetitions_dir(
        phase2,
        model=str(getattr(args, "model", None) or ""),
        representation=str(getattr(args, "representation", None) or "numeric"),
        decision_mode=decision_mode,
        nonstress_variant=getattr(args, "nonstress_variant", None),
        temperature_mode=getattr(args, "temperature", None),
        repetitions=repetitions,
    )


def build_repetitions_argv(args: Any, repetitions: int) -> list[str]:
    """``argv`` del análisis de varianza de muestreo."""
    directory = repetitions_dir(args, repetitions)
    output = getattr(args, "output", None) or str(
        directory / "repetitions_report.json"
    )
    argv: list[str] = ["--dir", str(directory), "--output", output]
    _append_flag(argv, "--decision-mode", getattr(args, "decision_mode", None))
    _append_flag(argv, "--nonstress-variant", getattr(args, "nonstress_variant", None))
    return argv


def build_compare_argv(args: Any) -> list[str] | None:
    """``argv`` del comparador de modelos, o ``None`` si no se pidió."""
    models = str(getattr(args, "compare_models", "") or "").strip()
    if not models:
        return None
    names = [m.strip() for m in models.split(",") if m.strip()]
    if len(names) < 2:
        raise ValueError(
            "--compare-models necesita al menos dos modelos separados por comas"
        )
    experiment = _arg("experiment") or DEFAULT_EXPERIMENT
    if experiment not in ("controls", "degradation"):
        raise ValueError(
            "--compare-models solo está disponible para los experimentos "
            "'controls' y 'degradation'"
        )
    argv = ["--models", ",".join(names)]
    argv.extend(
        [
            "--mode",
            "phase2" if experiment == "controls" else "degradation",
        ]
    )
    _append_flag(argv, "--representation", getattr(args, "representation", None))
    _append_flag(argv, "--conditions", getattr(args, "conditions", None))
    _append_flag(argv, "--decision-mode", getattr(args, "decision_mode", None))
    if experiment == "degradation":
        _append_flag(
            argv, "--nonstress-variant", getattr(args, "nonstress_variant", None)
        )
        _append_flag(argv, "--temperature", getattr(args, "temperature", None))
    _append_flag(argv, "--output", getattr(args, "output", None))
    return argv


# ---------------------------------------------------------------------------
# Planes para --dry-run
# ---------------------------------------------------------------------------
def _n_windows(subject: str) -> int | None:
    """Número de ventanas del sujeto (``None`` si no se puede leer).

    Las ventanas las produce la Fase 1 (``INGEST``), con independencia de la
    fase que se esté planificando.
    """
    try:
        from sources.common.paths import subject_output_dir

        candidate = (
            subject_output_dir() / "INGEST" / "windows"
            / f"{subject}.windows.jsonl"
        )
    except Exception:  # noqa: BLE001 - entorno no configurado (tests)
        candidate = (
            REPO_ROOT / "results" / "output" / "WESAD" / "INGEST" / "windows"
            / f"{subject}.windows.jsonl"
        )
    if not candidate.is_file():
        return None
    path = candidate
    try:
        with path.open(encoding="utf-8") as fh:
            return sum(1 for line in fh if line.strip())
    except OSError:
        return None


def _subjects_for_plan(args: Any) -> list[str]:
    """Sujetos del plan: ``--subjects`` > ``--subject SX`` > split de evaluación."""
    raw = str(getattr(args, "subjects", None) or "")
    if experiment_of(args) == "ubfc":
        # Los sujetos de UBFC-Phys son minúsculas (``s1``); el split de WESAD
        # (``S1``) no aplica y la cohorte congelada es la del preregistro.
        from sources.external import ubfc

        names = [s.strip().lower() for s in raw.split(",") if s.strip()]
        return names or list(ubfc.COHORT_SUBJECTS)
    subjects = [s.strip().upper() for s in raw.split(",") if s.strip()]
    if subjects:
        return subjects

    if experiment_of(args) == "dreamt":
        # El split de DREAMT es propio (sujetos de 4 dígitos, ver preregistro §7
        # y docs/escala_dreamt.md §2). La cohorte decide el conjunto.
        from scripts.run_p4_dreamt import COHORTS

        return list(COHORTS[str(getattr(args, "cohort", None) or "pilot")])

    single = str(getattr(args, "subject", None) or "").strip().upper()
    if single.startswith("S") and single[1:].isdigit():
        return [single]

    try:
        from sources.phase2.development_split import TEST_SUBJECTS

        return list(TEST_SUBJECTS)
    except Exception:  # noqa: BLE001 - plan best-effort
        return [single or "default"]


def _estimate_calls(experiment: str, subjects: Sequence[str], args: Any) -> int | None:
    """Estimación de llamadas al LLM (``None`` si no es calculable)."""
    if experiment == "dreamt":
        # El número de ventanas no sale de INGEST: se muestrea por clase desde
        # las noches de DREAMT (2 épocas consecutivas puras por ventana).
        per_class = int(getattr(args, "windows_per_class", None) or 5)
        n_classes = 4
        conditions_arg = str(getattr(args, "conditions", "") or "")
        n_conditions = (
            len([c for c in conditions_arg.split(",") if c.strip()])
            if conditions_arg
            else 6
        )
        representation = str(getattr(args, "representation", None) or "both")
        n_views = 2 if representation == "both" else 1
        windows = per_class * n_classes * max(len(subjects), 1)
        cap = getattr(args, "max_windows", None)
        if cap:
            windows = min(windows, int(cap) * max(len(subjects), 1))
        n_reps = max(int(getattr(args, "repetitions", None) or 1), 1)
        return windows * n_conditions * n_views * n_reps

    if experiment == "ubfc":
        # 9 ventanas por sujeto y condiciones por vista (C4 no se ejecuta en la
        # primaria). El piloto es ``--views primary --conditions C0_clean``.
        from sources.external import ubfc

        n_windows = sum(len(ubfc.windows_for_subject(s)) for s in subjects)
        views_arg = str(getattr(args, "views", "") or "")
        views = (
            [v.strip().lower() for v in views_arg.split(",") if v.strip()]
            or list(ubfc.VIEWS)
        )
        requested = [
            c.strip()
            for c in str(getattr(args, "conditions", "") or "").split(",")
            if c.strip()
        ]
        total = 0
        for view in views:
            allowed = ubfc.condition_names(view)
            total += n_windows * (
                len([c for c in requested if c in allowed]) if requested else len(allowed)
            )
        return total

    if experiment == "realistic_corruption":
        # Fases calibrate/export no llaman al LLM; generate/evaluate trabajan
        # sobre las 424 ventanas primarias fijas y las 4 condiciones nuevas.
        phase = str(getattr(args, "phase", None) or "generate")
        if phase in ("calibrate", "export"):
            return 0
        return 424 * 4

    if experiment == "fewshot_h5":
        # Muestra fija E17: 120 ventanas estratificadas por brazo y condición.
        conditions_arg = str(getattr(args, "conditions", "") or "")
        n_conditions = (
            len([c for c in conditions_arg.split(",") if c.strip()])
            if conditions_arg
            else 3
        )
        arms_arg = str(getattr(args, "arms", "") or "")
        n_arms = len([a for a in arms_arg.split(",") if a.strip()]) if arms_arg else 1
        return 120 * n_conditions * n_arms

    if experiment == "order":
        # Una llamada por ventana elegible y condición. No depende del conteo
        # de INGEST: el corpus publicado ya fija el denominador comparado.
        try:
            module = _load_script("run_h5_order")
            model = str(
                getattr(args, "model", None)
                or ((processControl.defaults or {}).get("llm", {}) or {}).get(
                    "primary_model"
                )
                or ""
            )
            _, resolved_model, resolved_conditions = module.resolve_arm(
                None, model, getattr(args, "conditions", None)
            )
            published = module.clm.load_published(
                resolved_model,
                resolved_conditions,
                subjects,
                module.clm.load_labels(),
            )
            counts = {
                condition: sum(
                    1
                    for record in published
                    if record.get("condition_id") == condition
                    and module.clm._eligible(record)
                )
                for condition in resolved_conditions
            }
            return sum(module.estimate_calls(count, 1) for count in counts.values())
        except Exception:  # noqa: BLE001 - plan best-effort
            return None

    counts = [n for n in (_n_windows(s) for s in subjects) if n is not None]
    if not counts and experiment != "physionet":
        return None
    total_windows = sum(counts)
    cap = getattr(args, "max_windows", None)
    if cap:
        total_windows = min(total_windows, cap * len(subjects))
    sampled = getattr(args, "sample_windows", None)
    if sampled:
        total_windows = min(total_windows, int(sampled) * len(subjects))

    conditions_arg = str(getattr(args, "conditions", "") or "")
    n_conditions = (
        len([c for c in conditions_arg.split(",") if c.strip()])
        if conditions_arg
        else None
    )
    if experiment == "controls":
        # ``run_phase2`` permite aislar NC_absent (sin C0), elegir una
        # representación y limitar la muestra. El plan debe reflejarlo para no
        # estimar 5 condiciones y 2 vistas cuando el piloto hace 1 y 1.
        if conditions_arg:
            n_conditions = (
                0
                if conditions_arg.strip().lower() == "none"
                else len([c for c in conditions_arg.split(",") if c.strip()])
            )
        else:
            n_conditions = 1
        nc_arg = str(getattr(args, "negative_controls", "") or "").strip()
        if not nc_arg:
            n_negative = len(ALL_NEGATIVE_CONTROLS)
        elif nc_arg.lower() == "none":
            n_negative = 0
        else:
            n_negative = len([c for c in nc_arg.split(",") if c.strip()])
        reps_arg = str(getattr(args, "representations", "") or "").strip()
        n_representations = (
            len([r for r in reps_arg.split(",") if r.strip()])
            if reps_arg
            else CONTROLS_REPRESENTATIONS
        )
        n_reps = int(
            ((processControl.defaults or {}).get("llm", {}) or {}).get(
                "repetitions", 1
            )
        )
        return (
            total_windows
            * (n_conditions + n_negative)
            * n_representations
            * max(n_reps, 1)
        )
    if experiment == "degradation":
        n_reps = max(int(getattr(args, "repetitions", None) or 1), 1)
        return total_windows * (n_conditions or DEGRADATION_CONDITIONS) * n_reps
    if experiment == "centering":
        return total_windows * (n_conditions or 1)
    if experiment == "sufficiency":
        # Dos ramas que llaman al modelo (cited + random) por ventana y
        # condición; la rama full se reutiliza del corpus publicado. El número
        # de ventanas elegibles no son todas las de INGEST: se excluyen las de
        # `meditation` (fuera de la variante) y las que no tienen respuesta
        # publicada usable, que son exactamente las que definen subconjunto.
        try:
            module = _load_script("run_h5_sufficiency")
            model = str(
                getattr(args, "model", None)
                or ((processControl.defaults or {}).get("llm", {}) or {}).get(
                    "primary_model"
                )
                or ""
            )
            _, resolved_model, resolved_conditions = module.resolve_arm(
                getattr(args, "arm", None), model, getattr(args, "conditions", None)
            )
            published = module.load_published(
                resolved_model,
                resolved_conditions,
                subjects,
                module.load_labels(),
            )
            eligible = sum(
                1 for record in published if record.get("status") == "valid_response"
            )
            return module.estimate_calls(eligible, 1)
        except Exception:  # noqa: BLE001 - plan best-effort
            return total_windows * (n_conditions or 3) * 2
    if experiment == "physionet":
        per_class = int(getattr(args, "per_class", None) or 150)
        n_records = 4 * per_class
        n_reps = max(int(getattr(args, "repetitions", None) or 1), 1)
        max_records = getattr(args, "max_records", None)
        if max_records:
            return min(n_records, int(max_records)) * n_reps
        return int(round(n_records * 0.7)) * n_reps  # split test por defecto
    if experiment == "claims_only":
        # Una llamada por ventana elegible y condición. El denominador no son
        # todas las ventanas de INGEST: se excluyen las de `meditation` y las
        # que no tienen decisión publicada binaria (abstención o inválida), que
        # son exactamente las ventanas que el piloto puede comparar.
        try:
            module = _load_script("run_h5_claims_only")
            model = str(
                getattr(args, "model", None)
                or ((processControl.defaults or {}).get("llm", {}) or {}).get(
                    "primary_model"
                )
                or ""
            )
            _, resolved_model, resolved_conditions = module.resolve_arm(
                None, model, getattr(args, "conditions", None)
            )
            published = module.load_published(
                resolved_model,
                resolved_conditions,
                subjects,
                module.load_labels(),
            )
            counts = {
                condition: sum(
                    1
                    for record in published
                    if record.get("condition_id") == condition
                    and module._eligible(record)
                )
                for condition in resolved_conditions
            }
            return sum(module.estimate_calls(count, 1) for count in counts.values())
        except Exception:  # noqa: BLE001 - plan best-effort
            return total_windows * (n_conditions or 3)
    return None


def _paths_info(experiment: str, args: Any) -> dict[str, Any]:
    """Rutas y comprobaciones de existencia para el plan (``--dry-run``).

    Es el preflight que se puede lanzar en el servidor antes de un barrido:
    detecta config ausente, dataset ausente y rutas de salida.
    """
    env = processControl.env or {}
    cwd = os.path.realpath(os.getcwd())
    from sources.common import environment

    info: dict[str, Any] = {
        "cwd": cwd,
        "config_json": Path(cwd, "config.json").is_file(),
        "results_output": env.get("output"),
    }
    warnings: list[str] = []

    # Entorno de ejecución: el error más común en servidores es lanzar con el
    # Python del sistema en lugar del .venv del proyecto.
    env_snapshot = environment.snapshot()
    info["python"] = env_snapshot["python"]
    info["python_version"] = env_snapshot["version"]
    info["in_venv"] = env_snapshot["in_venv"]
    info["missing_modules"] = env_snapshot["missing_modules"]
    if env_snapshot["missing_modules"]:
        warnings.append(
            "faltan dependencias en el intérprete en uso "
            f"({', '.join(env_snapshot['missing_modules'])}); instala con "
            "python -m pip install -r requirements.txt"
        )
    if not env_snapshot["in_venv"]:
        warnings.append(
            "no se está ejecutando dentro de .venv "
            f"(python={env_snapshot['python']}); activa el entorno del proyecto"
        )

    # Hardware: distingue "no hay GPU" de "hay GPU pero torch no puede usarla".
    from sources.common.paramsManager import gpu_report

    gpu = gpu_report()
    info["gpu"] = {
        "usable": gpu["usable"],
        "device": gpu["device"],
        "mismatch": gpu["mismatch"],
        "torch_build_cuda": gpu["torch"]["build_cuda"],
        "driver": gpu["nvidia_smi"]["driver"],
        "devices": [
            {"name": device["name"], "memory_gb": round(device["memory_gb"], 1)}
            for device in gpu["devices"]
        ],
    }
    if gpu["mismatch"]:
        warnings.append(
            "la GPU existe pero torch no puede usar CUDA ("
            f"wheel CUDA {gpu['torch']['build_cuda'] or 'n/d'}, driver "
            f"{gpu['nvidia_smi']['driver'] or 'desconocido'}); Ollama no se ve "
            "afectado, pero para usar torch revisa el índice de requirements.txt"
        )
    if not info["config_json"]:
        warnings.append(
            "falta config.json en el directorio de trabajo "
            "(cp config_example.json config.json)"
        )

    if experiment in (
        "controls",
        "degradation",
        "centering",
        "sufficiency",
        "claims_only",
        "order",
        "fewshot_h5",
        "realistic_corruption",
    ):
        dataset = str(getattr(args, "subject", None) or "default")
        dataset_dir = Path(env.get("input") or "", dataset)
        info["dataset_dir"] = str(dataset_dir)
        info["dataset_exists"] = dataset_dir.is_dir()
        if not info["dataset_exists"]:
            warnings.append(
                f"no existe el dataset {dataset_dir} "
                "(estructura esperada: results/input/<dataset>/S*/S*.pkl)"
            )
    # Datos de los experimentos externos: deben estar dentro del proyecto.
    if experiment in ("physionet", "kemocon", "dreamt", "ubfc"):
        from sources.external.paths import DEFAULT_DIRS, REQUIRED_FILES

        configured = external_data_dir(experiment)
        base = Path(configured) if configured else DEFAULT_DIRS[experiment]
        target = base / REQUIRED_FILES[experiment]
        info["external_data"] = str(target)
        info["external_data_exists"] = target.exists()
        if not target.exists():
            warnings.append(
                f"no existe el dato externo {target} "
                f"(ver docs/datos_entrada.md; puede fijarse en "
                f"params.external.{experiment}.data_dir)"
            )

    info["warnings"] = warnings
    return info


def _plan(phase: str) -> dict[str, Any]:
    """Plan legible para ``--dry-run``."""
    args = processControl.args
    experiment = experiment_of(args)
    model = getattr(args, "model", None) or (
        ((processControl.defaults or {}).get("llm", {}) or {}).get("primary_model")
    )
    plan: dict[str, Any] = {
        "proc": getattr(args, "proc", None),
        "phase": phase,
        "experiment": experiment,
        "paths": _paths_info(experiment, args),
        "subject": getattr(args, "subject", None),
        # Los sujetos de WESAD no aplican a un dataset externo: mostrarlos aquí
        # haría creer que el experimento se limita a esos doce.
        "subjects": [] if experiment == "physionet" else _subjects_for_plan(args),
        "model": model,
        "representation": getattr(args, "representation", None),
        "conditions": getattr(args, "conditions", None) or None,
        "split": getattr(args, "split", None),
        "decision_mode": getattr(args, "decision_mode", None) or "affective",
        "nonstress_variant": getattr(args, "nonstress_variant", None) or "schmidt",
        "temperature": getattr(args, "temperature", None) or "include",
        "force": bool(getattr(args, "force", False)),
        "allowDev": bool(getattr(args, "allowDev", False)),
        "allow_engine_change": bool(getattr(args, "allow_engine_change", False)),
        "repetitions": max(int(getattr(args, "repetitions", None) or 1), 1),
        "sample_windows": getattr(args, "sample_windows", None),
        "tag": getattr(args, "tag", None) or None,
        "eval_split": getattr(args, "eval_split", None) or None,
    }
    if experiment == "dreamt":
        plan["windows_per_class"] = int(
            getattr(args, "windows_per_class", None) or 5
        )
        plan["phase"] = getattr(args, "phase", None) or phase
    if experiment == "ubfc":
        requested_views = [
            value.strip().lower()
            for value in str(getattr(args, "views", "") or "").split(",")
            if value.strip()
        ]
        plan["views"] = requested_views or ["primary", "sensitivity"]
    if experiment == "claims_only":
        # El runner fija el brazo por modelo y la temperatura de la evidencia
        # en ``exclude`` (el corpus primario). El plan debe mostrarlo resuelto:
        # ``conditions: null`` y ``temperature: include`` harían creer que se
        # van a medir otras condiciones o con temperatura.
        plan["temperature"] = getattr(args, "temperature", None) or "exclude"
        if not getattr(args, "conditions", None):
            try:
                module = _load_script("run_h5_claims_only")
                _, _, resolved_conditions = module.resolve_arm(None, model, None)
                plan["conditions"] = list(resolved_conditions)
            except Exception:  # noqa: BLE001 - plan best-effort
                pass
    if experiment == "order":
        plan["temperature"] = getattr(args, "temperature", None) or "exclude"
        if not getattr(args, "conditions", None):
            try:
                module = _load_script("run_h5_order")
                _, _, resolved_conditions = module.resolve_arm(None, model, None)
                plan["conditions"] = list(resolved_conditions)
            except Exception:  # noqa: BLE001 - plan best-effort
                pass
    if experiment == "fewshot_h5":
        plan["representation"] = getattr(args, "representation", None) or "numeric"
        plan["arms"] = getattr(args, "arms", None) or "random_a"
        if not getattr(args, "conditions", None):
            try:
                module = _load_script("run_fewshot_h5_sensitivity")
                plan["conditions"] = list(module.DEFAULT_CONDITIONS)
            except Exception:  # noqa: BLE001 - plan best-effort
                pass
    if experiment == "realistic_corruption":
        plan["representation"] = getattr(args, "representation", None) or "numeric"
        plan["conditions"] = list(
            (
                "R_EDA_noise",
                "R_EDA_loss",
                "R_EDA_drift",
                "R_BOTH_mixed",
            )
        )
        plan["phase"] = getattr(args, "phase", None) or phase
    if phase == "generate":
        plan["think"] = bool(getattr(args, "think", False))
        plan["estimated_llm_calls"] = _estimate_calls(
            experiment, plan["subjects"], args
        )
        if experiment == "controls":
            plan["runner"] = "sources.phase2.orchestrator.run_phase2"
        else:
            plan["runner"] = f"scripts/{_script_for_generate(experiment)}.py"
    else:
        compare = build_compare_argv(args)
        repetitions = max(int(getattr(args, "repetitions", None) or 1), 1)
        if compare:
            plan["runner"] = "scripts/compare_models.py"
        elif experiment == "degradation" and repetitions > 1:
            plan["runner"] = "scripts/analyze_repetitions.py"
            try:
                plan["dir"] = str(repetitions_dir(args, repetitions))
            except FileNotFoundError as exc:
                plan["dir"] = None
                plan["paths"]["warnings"].append(str(exc).splitlines()[0])
        elif experiment in ("dreamt", "physionet") and repetitions > 1:
            plan["runner"] = "scripts/analyze_repetitions_external.py"
            if experiment == "dreamt":
                # Corpus de referencia del control de la rep 0: 1 = publicado.
                plan["base_rep"] = int(getattr(args, "base_rep", None) or 1)
        elif experiment == "degradation" and getattr(args, "hierarchy", False):
            plan["runner"] = "scripts/analyze_binary_hierarchy.py"
        elif experiment == "degradation" and getattr(args, "drift", False):
            plan["runner"] = "scripts/analyze_drift.py"
        else:
            plan["runner"] = f"scripts/{_script_for_evaluate(experiment)}.py"
        plan["drift"] = bool(getattr(args, "drift", False))
        if plan["drift"]:
            plan["base_condition"] = getattr(args, "base_condition", None) or "C0_clean"
        plan["compare_models"] = getattr(args, "compare_models", "") or None
        plan["hierarchy"] = bool(getattr(args, "hierarchy", False))
        plan["bootstrap"] = getattr(args, "bootstrap", None)
        # En evaluación, sin bandera el analizador deduce el diseño del propio
        # corpus (procedencia de las respuestas), no de un valor por defecto.
        plan["decision_mode"] = getattr(args, "decision_mode", None) or "auto"
        plan["nonstress_variant"] = getattr(args, "nonstress_variant", None) or "auto"
        plan["temperature"] = getattr(args, "temperature", None) or "auto"
        plan["coherence_set"] = getattr(args, "coherence_set", None) or "primary"
        if compare:
            # La evaluación de un modelo suelto no aplica: se comparan varios.
            plan["model"] = None
        plan["output"] = getattr(args, "output", None)
        plan["compare_with"] = getattr(args, "compare_with", None)
    if experiment == "ubfc":
        # El plan genérico de evaluación pone ``auto``; UBFC tiene un único
        # endpoint binario y una sola representación numérica. Se aplica al
        # final para que las ramas anteriores no lo pisen.
        plan["decision_mode"] = "stress_binary"
        plan["temperature"] = None
        plan["nonstress_variant"] = None
        plan["representation"] = "numeric"
    return plan


# ---------------------------------------------------------------------------
# Puntos de entrada
# ---------------------------------------------------------------------------
def _warn_alias(proc: str, replacement: str) -> None:
    """Avisa si se usa un nombre de fase deprecado."""
    if str(proc or "").upper() in ("PHASE2", "PHASE3"):
        writeLog(
            "warning",
            logger,
            f"[CLI] '--proc {proc}' está deprecado: usa '--proc {replacement}' "
            f"(con --experiment cuando corresponda).",
        )


def run_generate() -> None:
    """Fase 2: genera respuestas del LLM para el experimento indicado."""
    args = processControl.args
    _warn_alias(getattr(args, "proc", ""), "GENERATE")
    experiment = experiment_of(args)

    if getattr(args, "dry_run", False):
        print(json.dumps(_plan("generate"), indent=2, ensure_ascii=False))
        return

    if experiment == "controls":
        from sources.phase2.orchestrator import run_phase2

        run_phase2()
        return

    argv = build_generate_argv(experiment, args) or []
    writeLog(
        "info",
        logger,
        f"[GENERATE] experimento={experiment} → "
        f"scripts/{_script_for_generate(experiment)}.py {' '.join(argv)}",
    )

    if experiment == "dreamt":
        # La generación necesita los prompts que construye ``prepare`` (que
        # además ejecuta el pre-chequeo P0 y sale con código 4 si falla).
        rest = [
            value
            for index, value in enumerate(argv)
            if not (index < 2 and value in ("--phase", "generate"))
        ]
        code = _run_script(
            "run_p4_dreamt", ["--phase", "prepare", *rest]
        )
        if isinstance(code, int) and code != 0:
            raise SystemExit(code)
        code = _run_script(
            "run_p4_dreamt", ["--phase", "generate", *rest]
        )
        if isinstance(code, int) and code != 0:
            raise SystemExit(code)
        return

    if experiment == "ubfc":
        # Igual que DREAMT: la generación necesita los prompts de ``prepare``.
        # A diferencia de DREAMT, el muestreo de UBFC es determinista (9
        # ventanas por sujeto), así que en una carpeta nueva se prepara una vez
        # y en las reanudaciones se reutilizan los prompts ya escritos.
        rest = [
            value
            for index, value in enumerate(argv)
            if not (index < 2 and value in ("--phase", "generate"))
        ]
        output_dir = getattr(args, "output_dir", None)
        if not output_dir:
            raise SystemExit(
                "[GENERATE] UBFC-Phys requiere --output-dir para no escribir las "
                "respuestas dentro del artefacto de la fase 0; usa, por ejemplo, "
                "--output-dir results/output/UBFC/PHASE2/pilot."
            )
        prompts_dir = Path(output_dir) / "prompts"
        prompts_ready = (
            prompts_dir.is_dir()
            and any(prompts_dir.glob("*.prompts.jsonl"))
            and not getattr(args, "force", False)
        )
        if not prompts_ready:
            code = _run_script("run_p4_ubfc", ["--phase", "prepare", *rest])
            if isinstance(code, int) and code != 0:
                raise SystemExit(code)
        code = _run_script("run_p4_ubfc", ["--phase", "generate", *rest])
        if isinstance(code, int) and code != 0:
            raise SystemExit(code)
        return

    _run_script(_script_for_generate(experiment), argv)


def run_evaluate() -> None:
    """Fase 3: mide las respuestas y, opcionalmente, compara modelos."""
    args = processControl.args
    _warn_alias(getattr(args, "proc", ""), "EVALUATE")
    experiment = experiment_of(args)
    if getattr(args, "drift", False) and getattr(args, "hierarchy", False):
        raise SystemExit(
            "[EVALUATE] --drift y --hierarchy son análisis distintos del mismo "
            "corpus: ejecuta uno y luego el otro."
        )

    if getattr(args, "dry_run", False):
        print(json.dumps(_plan("evaluate"), indent=2, ensure_ascii=False))
        return

    compare = build_compare_argv(args)
    repetitions = max(int(getattr(args, "repetitions", None) or 1), 1)
    if repetitions > 1 and compare is not None:
        raise SystemExit(
            "[EVALUATE] --compare-models no se combina con --repetitions: "
            "la comparación entre modelos del corpus de repeticiones aún no "
            "está implementada."
        )
    if compare is not None:
        writeLog(
            "info",
            logger,
            f"[EVALUATE] comparación de modelos → "
            f"scripts/compare_models.py {' '.join(compare)}",
        )
        _run_script("compare_models", compare)
        return

    script = _script_for_evaluate(experiment)
    if experiment == "degradation" and repetitions > 1:
        script = "analyze_repetitions"
    elif experiment in ("dreamt", "physionet") and repetitions > 1:
        # Varianza de muestreo de un dataset externo (misma estadística, otra
        # tarea y otras etiquetas).
        script = "analyze_repetitions_external"
    elif experiment == "degradation" and getattr(args, "hierarchy", False):
        script = "analyze_binary_hierarchy"
    elif experiment == "degradation" and getattr(args, "drift", False):
        script = "analyze_drift"
    argv = build_evaluate_argv(experiment, args)
    writeLog(
        "info",
        logger,
        f"[EVALUATE] experimento={experiment} → scripts/{script}.py "
        f"{' '.join(argv)}",
    )
    _run_script(script, argv)
