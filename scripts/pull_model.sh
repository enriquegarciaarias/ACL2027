#!/bin/bash
#SBATCH --job-name=pull_model
#SBATCH --partition=A5000
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --error=/home/egarcia/data/logs/pull_model-%j.err
#SBATCH --output=/home/egarcia/data/logs/pull_model-%j.out
#
# pull_model.sh — descarga un modelo de Ollama en el store compartido.
#
# UBICACIÓN: este fichero es la FUENTE (repo: scripts/pull_model.sh). En el
# servidor se ejecuta la copia DESPLEGADA en ~/data/pull_model.sh. Tras
# editar aquí, hay que desplegar:
#   cp scripts/pull_model.sh ~/data/
#
# Uso:
#   sbatch ~/data/pull_model.sh --model medgemma:27b
#   sbatch ~/data/pull_model.sh --model qwen2.5:7b --force
#   sbatch --time=04:00:00 ~/data/pull_model.sh --model medgemma:27b
#   bash ~/data/pull_model.sh --model medgemma:27b --dry-run
#
# El pull no usa la GPU; se pide una solo para que el job entre en la
# partición A5000, que es la que tiene los nodos con red y el store montado.
#
# El script es idempotente: si el manifiesto ya está en el store, no contacta
# el registro (evita el fallo de DNS con el modelo ya instalado). Usa --force
# para forzar la comprobación/descarga.

set -euo pipefail

# ---------- Ayuda ----------
usage() {
    cat <<EOF
Uso: $(basename "$0") --model TAG [opciones]

Descarga un modelo de Ollama en el store compartido. Pensado para lanzarse
como job de Slurm; no usa la GPU.

Opciones:
  --model TAG        Tag exacto de Ollama (OBLIGATORIO). Ej.: medgemma:27b
  --force            Descarga aunque el manifiesto ya exista.
  --store DIR        Store de Ollama (por defecto: \$HOME/data/.ollama/models).
  --port N           Puerto local de Ollama (por defecto: derivado del job).
  --dry-run          Muestra lo que haría, sin arrancar Ollama.
  -h, --help         Muestra esta ayuda.

Ejemplos:
  sbatch ~/data/pull_model.sh --model medgemma:27b
  sbatch --time=04:00:00 ~/data/pull_model.sh --model medgemma:27b
  bash ~/data/pull_model.sh --model qwen2.5:7b --dry-run
EOF
}

# ---------- Argumentos ----------
MODEL=""
FORCE=0
DRY_RUN=0
STORE="${OLLAMA_MODELS:-$HOME/data/.ollama/models}"
JOB_TAG="${SLURM_JOB_ID:-0}"
JOB_TAG="${JOB_TAG//[^0-9]/}"
DEFAULT_PORT=$(( 11434 + (10#${JOB_TAG:-0} % 1000) ))
PORT="${OLLAMA_PORT:-$DEFAULT_PORT}"

while (( $# > 0 )); do
    case "$1" in
        --model)
            [[ $# -ge 2 && -n "$2" ]] || { echo "[ERROR] --model requiere un tag."; exit 2; }
            MODEL="$2"; shift 2 ;;
        --model=*)
            MODEL="${1#*=}"
            [[ -n "$MODEL" ]] || { echo "[ERROR] --model requiere un tag."; exit 2; }
            shift ;;
        --force)
            FORCE=1; shift ;;
        --store)
            [[ $# -ge 2 && -n "$2" ]] || { echo "[ERROR] --store requiere un directorio."; exit 2; }
            STORE="$2"; shift 2 ;;
        --store=*)
            STORE="${1#*=}"
            [[ -n "$STORE" ]] || { echo "[ERROR] --store requiere un directorio."; exit 2; }
            shift ;;
        --port)
            [[ $# -ge 2 && -n "$2" ]] || { echo "[ERROR] --port requiere un número."; exit 2; }
            PORT="$2"; shift 2 ;;
        --port=*)
            PORT="${1#*=}"
            [[ -n "$PORT" ]] || { echo "[ERROR] --port requiere un número."; exit 2; }
            shift ;;
        --dry-run)
            DRY_RUN=1; shift ;;
        -h|--help)
            usage; exit 0 ;;
        *)
            echo "[ERROR] opción desconocida: $1"
            echo
            usage >&2
            exit 2 ;;
    esac
done

if [[ -z "$MODEL" ]]; then
    echo "[ERROR] falta --model (tag exacto de Ollama)." >&2
    echo >&2
    usage >&2
    exit 2
fi

# Tag de Ollama: letras, dígitos y . _ : / -. Sin espacios ni metacaracteres.
if [[ ! "$MODEL" =~ ^[A-Za-z0-9][A-Za-z0-9._:/-]*$ ]]; then
    echo "[ERROR] --model no válido: '$MODEL'" >&2
    echo "        usa el tag exacto de Ollama (p. ej. medgemma:27b)." >&2
    exit 2
fi

if [[ ! "$PORT" =~ ^[0-9]+$ ]] || (( PORT < 1 || PORT > 65535 )); then
    echo "[ERROR] --port no válido: '$PORT' (1-65535)." >&2
    exit 2
fi

STORE="${STORE/#\~/$HOME}"

# ---------- Manifiesto ----------
# Ruta del manifiesto en el store, sin arrancar Ollama:
#   manifests/<registro>/<namespace>/<modelo>/<tag>
# Para los modelos de la librería, el registro es registry.ollama.ai.
model_is_installed() {
    local model="$1" store="$2"
    local name tag namespace path

    if [[ "$model" == *:* ]]; then
        name="${model%:*}"
        tag="${model##*:}"
    else
        name="$model"
        tag="latest"
    fi

    if [[ "$name" == */* ]]; then
        namespace="${name%/*}"
        name="${name##*/}"
    else
        namespace="library"
    fi

    if [[ "$namespace" == *.* ]]; then
        path="$store/manifests/$namespace/$name/$tag"
    else
        path="$store/manifests/registry.ollama.ai/$namespace/$name/$tag"
    fi

    [[ -f "$path" ]]
}

INSTALLED=0
if model_is_installed "$MODEL" "$STORE"; then
    INSTALLED=1
fi

# ---------- Modo seco ----------
if (( DRY_RUN == 1 )); then
    if (( INSTALLED == 1 )); then
        ESTADO="sí"
    else
        ESTADO="no"
    fi
    echo "[dry-run] modelo: $MODEL"
    echo "[dry-run] store:  $STORE"
    echo "[dry-run] puerto: $PORT"
    echo "[dry-run] ya instalado: $ESTADO"
    if (( INSTALLED == 1 && FORCE == 0 )); then
        echo "[dry-run] ya está instalado; no se descargaría (usa --force para forzar)."
    else
        echo "[dry-run] comando: ollama pull $MODEL"
    fi
    exit 0
fi

# ---------- Ya instalado ----------
if (( INSTALLED == 1 && FORCE == 0 )); then
    echo "[OK] $MODEL ya está instalado en $STORE."
    echo "     No se contacta el registro (usa --force para forzar)."
    exit 0
fi

# ---------- Entorno de Ollama ----------
export PATH="$HOME/data/.local/bin:$PATH"
export LD_LIBRARY_PATH="$HOME/data/.local/lib/ollama:${LD_LIBRARY_PATH:-}"
export OLLAMA_MODELS="$STORE"
export OLLAMA_HOST="127.0.0.1:$PORT"
mkdir -p "$STORE" "$HOME/data/logs"

if ! command -v ollama >/dev/null 2>&1; then
    echo "[ERROR] ollama no está en PATH ($HOME/data/.local/bin)." >&2
    exit 1
fi
if ! command -v curl >/dev/null 2>&1; then
    echo "[ERROR] curl no está en PATH." >&2
    exit 1
fi

OLLAMA_VERSION=$(ollama --version 2>&1 | head -n1 || true)
echo "ollama: $(command -v ollama) ($OLLAMA_VERSION)"

OLLAMA_URL="http://127.0.0.1:$PORT"
OLLAMA_LOG="$HOME/data/logs/ollama_pull_${SLURM_JOB_ID:-$$}.log"
OLLAMA_PID=""
STARTED=0

ollama_up() { curl -s --max-time 5 "$OLLAMA_URL/api/tags" > /dev/null; }

cleanup() {
    if (( STARTED == 1 )) && [[ -n "$OLLAMA_PID" ]] && kill -0 "$OLLAMA_PID" 2>/dev/null; then
        echo "Apagando Ollama (pid $OLLAMA_PID)..."
        command -v pkill >/dev/null 2>&1 && pkill -TERM -P "$OLLAMA_PID" 2>/dev/null || true
        kill -TERM "$OLLAMA_PID" 2>/dev/null || true
        wait "$OLLAMA_PID" 2>/dev/null || true
    fi
}
trap cleanup EXIT INT TERM HUP

if ollama_up; then
    echo "[WARN] ya hay un Ollama respondiendo en $OLLAMA_URL; se reutiliza."
    echo "       No se apagará al terminar este trabajo."
else
    echo "Arrancando Ollama en $OLLAMA_URL (log: $OLLAMA_LOG)..."
    ollama serve > "$OLLAMA_LOG" 2>&1 &
    OLLAMA_PID=$!
    STARTED=1

    READY=0
    for attempt in $(seq 1 24); do
        if ollama_up; then
            READY=1
            echo "Ollama listo (intento $attempt, ~$(( attempt * 5 )) s)."
            break
        fi
        echo "  ... esperando a Ollama ($attempt/24)"
        sleep 5
    done

    if (( READY == 0 )); then
        echo "[ERROR] Ollama no respondió en 120 s." >&2
        echo "--- últimas 20 líneas de $OLLAMA_LOG ---" >&2
        tail -n 20 "$OLLAMA_LOG" 2>/dev/null || echo "  (sin log)" >&2
        exit 1
    fi
fi

# ---------- Pull ----------
echo "=== Descargando $MODEL (store: $STORE) ==="
PULL_EXIT=0
ollama pull "$MODEL" || PULL_EXIT=$?
if (( PULL_EXIT != 0 )); then
    echo "[ERROR] el pull falló con código $PULL_EXIT." >&2
    echo "        revisa el log de Ollama: $OLLAMA_LOG" >&2
    exit "$PULL_EXIT"
fi

# ---------- Verificación ----------
MODEL_REF="$MODEL"
if [[ "$MODEL_REF" != *:* ]]; then
    MODEL_REF="$MODEL:latest"
fi

LIST_OUTPUT=$(ollama list 2>/dev/null || true)
if awk -v ref="$MODEL_REF" 'NR > 1 && $1 == ref { found = 1 } END { exit(found ? 0 : 1) }' <<<"$LIST_OUTPUT"; then
    echo "[OK] $MODEL instalado."
elif model_is_installed "$MODEL" "$STORE"; then
    echo "[OK] $MODEL instalado (manifiesto encontrado en $STORE)."
else
    echo "[ERROR] el pull terminó pero no encuentro $MODEL." >&2
    echo "        revisa 'ollama list' y el log: $OLLAMA_LOG" >&2
    exit 1
fi

if [[ -n "$LIST_OUTPUT" ]]; then
    echo "--- ollama list ---"
    printf '%s\n' "$LIST_OUTPUT"
fi
echo "--- store ---"
du -sh "$STORE" 2>/dev/null || true

echo "=== Pull finalizado a las $(date) ==="
