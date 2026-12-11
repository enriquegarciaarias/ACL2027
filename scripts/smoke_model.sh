#!/bin/bash
#SBATCH --job-name=smoke_model
#SBATCH --partition=A5000
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --error=/home/egarcia/data/logs/smoke_model-%j.err
#SBATCH --output=/home/egarcia/data/logs/smoke_model-%j.out
#
# smoke_model.sh — prueba de encaje y velocidad de un modelo de Ollama.
#
# UBICACIÓN: este fichero es la FUENTE (repo: scripts/smoke_model.sh). En el
# servidor se ejecuta la copia DESPLEGADA en ~/data/smoke_model.sh:
#   cp scripts/smoke_model.sh ~/data/
#
# Uso:
#   ~/data/launch_lsi.sh --proc smoke_model.sh -- --model medgemma:27b
#   sbatch ~/data/smoke_model.sh --model medgemma:27b --num-ctx 8192
#   bash ~/data/smoke_model.sh --model medgemma:27b --dry-run
#
# Lanza una petición corta a /api/generate con el contexto pedido y guarda la
# respuesta, los tiempos y `ollama ps` (para ver si entra 100% en GPU). No toca
# el pipeline ni config.json.

set -euo pipefail

usage() {
    cat <<EOF
Uso: $(basename "$0") --model TAG [opciones]

Prueba de encaje de un modelo de Ollama: una petición corta, tiempos y
\`ollama ps\`. No modifica el pipeline ni config.json.

Opciones:
  --model TAG        Tag exacto de Ollama (OBLIGATORIO).
  --num-ctx N        Contexto (por defecto: 8192).
  --num-predict N    Tokens a generar (por defecto: 128).
  --store DIR        Store de Ollama (por defecto: \$HOME/data/.ollama/models).
  --port N           Puerto local (por defecto: derivado del job).
  --dry-run          Muestra lo que haría, sin arrancar Ollama.
  -h, --help         Muestra esta ayuda.

Ejemplos:
  ~/data/launch_lsi.sh --proc smoke_model.sh -- --model medgemma:27b
  sbatch ~/data/smoke_model.sh --model qwen3:14b --num-ctx 4096
  bash ~/data/smoke_model.sh --model medgemma:27b --dry-run
EOF
}

# ---------- Argumentos ----------
MODEL=""
NUM_CTX=8192
NUM_PREDICT=128
DRY_RUN=0
STORE="${OLLAMA_MODELS:-$HOME/data/.ollama/models}"
JOB="${SLURM_JOB_ID:-0}"
JOB="${JOB//[^0-9]/}"
PORT="${OLLAMA_PORT:-$(( 11434 + (10#${JOB:-0} % 1000) ))}"

while (( $# > 0 )); do
    case "$1" in
        --model)
            [[ $# -ge 2 && -n "$2" ]] || { echo "[ERROR] --model requiere un tag."; exit 2; }
            MODEL="$2"; shift 2 ;;
        --model=*)
            MODEL="${1#*=}"
            [[ -n "$MODEL" ]] || { echo "[ERROR] --model requiere un tag."; exit 2; }
            shift ;;
        --num-ctx)
            [[ $# -ge 2 && -n "$2" ]] || { echo "[ERROR] --num-ctx requiere un número."; exit 2; }
            NUM_CTX="$2"; shift 2 ;;
        --num-ctx=*)
            NUM_CTX="${1#*=}"
            [[ -n "$NUM_CTX" ]] || { echo "[ERROR] --num-ctx requiere un número."; exit 2; }
            shift ;;
        --num-predict)
            [[ $# -ge 2 && -n "$2" ]] || { echo "[ERROR] --num-predict requiere un número."; exit 2; }
            NUM_PREDICT="$2"; shift 2 ;;
        --num-predict=*)
            NUM_PREDICT="${1#*=}"
            [[ -n "$NUM_PREDICT" ]] || { echo "[ERROR] --num-predict requiere un número."; exit 2; }
            shift ;;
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
            echo "[ERROR] opción desconocida: $1" >&2
            echo >&2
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

if [[ ! "$MODEL" =~ ^[A-Za-z0-9][A-Za-z0-9._:/-]*$ ]]; then
    echo "[ERROR] --model no válido: '$MODEL'" >&2
    exit 2
fi

if [[ ! "$NUM_CTX" =~ ^[0-9]+$ ]] || (( NUM_CTX < 1 )); then
    echo "[ERROR] --num-ctx no válido: '$NUM_CTX'." >&2
    exit 2
fi

if [[ ! "$NUM_PREDICT" =~ ^[0-9]+$ ]] || (( NUM_PREDICT < 1 )); then
    echo "[ERROR] --num-predict no válido: '$NUM_PREDICT'." >&2
    exit 2
fi

if [[ ! "$PORT" =~ ^[0-9]+$ ]] || (( PORT < 1 || PORT > 65535 )); then
    echo "[ERROR] --port no válido: '$PORT' (1-65535)." >&2
    exit 2
fi

STORE="${STORE/#\~/$HOME}"

if (( DRY_RUN == 1 )); then
    echo "[dry-run] modelo: $MODEL"
    echo "[dry-run] num_ctx: $NUM_CTX"
    echo "[dry-run] num_predict: $NUM_PREDICT"
    echo "[dry-run] store: $STORE"
    echo "[dry-run] puerto: $PORT"
    exit 0
fi

# ---------- Entorno de Ollama ----------
export PATH="$HOME/data/.local/bin:$PATH"
export LD_LIBRARY_PATH="$HOME/data/.local/lib/ollama:${LD_LIBRARY_PATH:-}"
export OLLAMA_MODELS="$STORE"
export OLLAMA_HOST="127.0.0.1:$PORT"
LOG_DIR="$HOME/data/logs"
mkdir -p "$STORE" "$LOG_DIR"

if ! command -v ollama >/dev/null 2>&1; then
    echo "[ERROR] ollama no está en PATH ($HOME/data/.local/bin)." >&2
    exit 1
fi
if ! command -v curl >/dev/null 2>&1; then
    echo "[ERROR] curl no está en PATH." >&2
    exit 1
fi

OLLAMA_LOG="$LOG_DIR/ollama_smoke_${JOB}.log"
OLLAMA_PID=""

cleanup() {
    if [[ -n "$OLLAMA_PID" ]] && kill -0 "$OLLAMA_PID" 2>/dev/null; then
        echo "Apagando Ollama (pid $OLLAMA_PID)..."
        kill -TERM "$OLLAMA_PID" 2>/dev/null || true
        wait "$OLLAMA_PID" 2>/dev/null || true
    fi
}
trap cleanup EXIT INT TERM HUP

if curl -s --max-time 5 "http://$OLLAMA_HOST/api/tags" > /dev/null; then
    echo "[WARN] ya hay un Ollama en $OLLAMA_HOST; se reutiliza."
else
    echo "Arrancando Ollama en $OLLAMA_HOST (log: $OLLAMA_LOG)..."
    ollama serve > "$OLLAMA_LOG" 2>&1 &
    OLLAMA_PID=$!

    READY=0
    for attempt in $(seq 1 24); do
        if curl -s --max-time 5 "http://$OLLAMA_HOST/api/tags" > /dev/null; then
            READY=1
            echo "Ollama listo (intento $attempt, ~$(( attempt * 5 )) s)."
            break
        fi
        echo "  ... esperando a Ollama ($attempt/24)"
        sleep 5
    done

    if (( READY == 0 )); then
        echo "[ERROR] Ollama no respondió en 120 s." >&2
        tail -n 20 "$OLLAMA_LOG" 2>/dev/null || echo "  (sin log)" >&2
        exit 1
    fi
fi

# ---------- Petición ----------
PAYLOAD="/tmp/smoke_model_${JOB}.json"
cat > "$PAYLOAD" <<JSON
{
  "model": "$MODEL",
  "prompt": "Responde solo con la palabra stress.",
  "stream": false,
  "options": {
    "num_ctx": $NUM_CTX,
    "num_predict": $NUM_PREDICT
  }
}
JSON

URL="http://$OLLAMA_HOST/api/generate"
OUT_JSON="$LOG_DIR/smoke_model_${JOB}.json"
OUT_PS="$LOG_DIR/smoke_model_ps_${JOB}.txt"

echo "=== Probando $MODEL (num_ctx=$NUM_CTX, num_predict=$NUM_PREDICT) ==="
CURL_EXIT=0
curl -s --max-time 1200 "$URL" -d @"$PAYLOAD" > "$OUT_JSON" || CURL_EXIT=$?
if (( CURL_EXIT != 0 )); then
    echo "[ERROR] curl falló con código $CURL_EXIT." >&2
    tail -n 20 "$OLLAMA_LOG" 2>/dev/null || true
    exit "$CURL_EXIT"
fi

ollama ps > "$OUT_PS" 2>&1 || true

# ---------- Resumen ----------
echo "--- respuesta ---"
cat "$OUT_JSON"
echo
echo "--- tiempos ---"
grep -o '"load_duration":[0-9]*' "$OUT_JSON" || true
grep -o '"prompt_eval_count":[0-9]*' "$OUT_JSON" || true
grep -o '"prompt_eval_duration":[0-9]*' "$OUT_JSON" || true
grep -o '"eval_count":[0-9]*' "$OUT_JSON" || true
grep -o '"eval_duration":[0-9]*' "$OUT_JSON" || true
grep -o '"total_duration":[0-9]*' "$OUT_JSON" || true
echo
echo "--- ollama ps ---"
cat "$OUT_PS"
echo
echo "ficheros: $OUT_JSON"
echo "          $OUT_PS"

echo "=== Smoke finalizado a las $(date) ==="
