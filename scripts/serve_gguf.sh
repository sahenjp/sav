#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CLEAN_GGUF_Q8_PATH="$ROOT_DIR/var/gguf/sav-0.8b-q8_0.gguf"
CLEAN_GGUF_Q4KM_PATH="$ROOT_DIR/var/gguf/sav-0.8b-q4_k_m.gguf"
CLEAN_TOKENIZER_DIR="$ROOT_DIR/var/models/sav-0.8b/merged"
V2_GGUF_PATH="$ROOT_DIR/var/gguf_v2/sav-0.8b-v2-q8_0.gguf"
V2_TOKENIZER_DIR="$ROOT_DIR/var/models/sav-0.8b-v2-wise/merged"
V1_GGUF_PATH="$ROOT_DIR/var/gguf_v1/sav-0.8b-v1-q8_0.gguf"
V1_TOKENIZER_DIR="$ROOT_DIR/var/models/sav-0.8b-v1/merged"

if [[ -f "$CLEAN_GGUF_Q8_PATH" && -d "$CLEAN_TOKENIZER_DIR" ]]; then
  DEFAULT_GGUF_PATH="$CLEAN_GGUF_Q8_PATH"
  DEFAULT_TOKENIZER_DIR="$CLEAN_TOKENIZER_DIR"
elif [[ -f "$CLEAN_GGUF_Q4KM_PATH" && -d "$CLEAN_TOKENIZER_DIR" ]]; then
  DEFAULT_GGUF_PATH="$CLEAN_GGUF_Q4KM_PATH"
  DEFAULT_TOKENIZER_DIR="$CLEAN_TOKENIZER_DIR"
elif [[ -f "$V2_GGUF_PATH" && -d "$V2_TOKENIZER_DIR" ]]; then
  DEFAULT_GGUF_PATH="$V2_GGUF_PATH"
  DEFAULT_TOKENIZER_DIR="$V2_TOKENIZER_DIR"
elif [[ -f "$V1_GGUF_PATH" && -d "$V1_TOKENIZER_DIR" ]]; then
  DEFAULT_GGUF_PATH="$V1_GGUF_PATH"
  DEFAULT_TOKENIZER_DIR="$V1_TOKENIZER_DIR"
else
  DEFAULT_GGUF_PATH="$CLEAN_GGUF_Q8_PATH"
  DEFAULT_TOKENIZER_DIR="$CLEAN_TOKENIZER_DIR"
fi

GGUF_PATH="$DEFAULT_GGUF_PATH"
TOKENIZER_DIR="$DEFAULT_TOKENIZER_DIR"
if [[ $# -ge 1 ]]; then
  GGUF_PATH="$1"
fi
if [[ $# -ge 2 ]]; then
  TOKENIZER_DIR="$2"
fi
LLAMA_PORT="${LLAMA_PORT:-8081}"
API_PORT="${API_PORT:-8000}"
NGL="${NGL:-}"
CTX_SIZE="${CTX_SIZE:-8192}"
TWICE_MAX_TOKENS="${TWICE_MAX_TOKENS:-2048}"
TTA_ROTATIONS="${TTA_ROTATIONS:-0}"
TTA_GATE_CONFIDENCE="${TTA_GATE_CONFIDENCE:-}"
SLOTS="${SLOTS:-1}"
READY_TIMEOUT_S="${READY_TIMEOUT_S:-30}"
THREADS="${THREADS:-}"
BATCH_SIZE="${BATCH_SIZE:-}"
UBATCH_SIZE="${UBATCH_SIZE:-}"
FLASH_ATTN="${FLASH_ATTN:-auto}"

if [[ ! -f "$GGUF_PATH" ]]; then
  echo "GGUF file not found: $GGUF_PATH" >&2
  exit 1
fi
if [[ ! -d "$TOKENIZER_DIR" ]]; then
  echo "Tokenizer directory not found: $TOKENIZER_DIR" >&2
  exit 1
fi
if ! [[ "$TWICE_MAX_TOKENS" =~ ^[0-9]+$ ]] || [[ "$TWICE_MAX_TOKENS" -lt 1 ]]; then
  echo "TWICE_MAX_TOKENS must be a positive integer, got: $TWICE_MAX_TOKENS" >&2
  exit 1
fi
if ! [[ "$TTA_ROTATIONS" =~ ^[0-9]+$ ]]; then
  echo "TTA_ROTATIONS must be a non-negative integer, got: $TTA_ROTATIONS" >&2
  exit 1
fi
if [[ -n "$TTA_GATE_CONFIDENCE" ]] && ! [[ "$TTA_GATE_CONFIDENCE" =~ ^(0(\.[0-9]+)?|1(\.0+)?|\.[0-9]+)$ ]]; then
  echo "TTA_GATE_CONFIDENCE must be in [0.0, 1.0], got: $TTA_GATE_CONFIDENCE" >&2
  exit 1
fi
# --- echo-questions begin
ECHO_LONG_QUESTIONS="${ECHO_LONG_QUESTIONS:-1}"
if ! [[ "$ECHO_LONG_QUESTIONS" =~ ^[01]$ ]]; then
  echo "ECHO_LONG_QUESTIONS must be 0 or 1, got: $ECHO_LONG_QUESTIONS" >&2
  exit 1
fi
ECHO_SERVE_ARGS=()
if [[ "$ECHO_LONG_QUESTIONS" == "1" ]]; then
  ECHO_SERVE_ARGS+=(--echo-long-questions)
fi
# --- echo-questions end
if ! [[ "$SLOTS" =~ ^[0-9]+$ ]] || [[ "$SLOTS" -lt 1 ]]; then
  echo "SLOTS must be a positive integer, got: $SLOTS" >&2
  exit 1
fi
if ! [[ "$READY_TIMEOUT_S" =~ ^[0-9]+$ ]] || [[ "$READY_TIMEOUT_S" -lt 1 ]]; then
  echo "READY_TIMEOUT_S must be a positive integer (seconds), got: $READY_TIMEOUT_S" >&2
  exit 1
fi

# ---- llama-server binary resolution (LLAMA_SERVER_BIN > var/bin > PATH) ----
if [[ -n "${LLAMA_SERVER_BIN:-}" ]]; then
  LLAMA_BIN="$LLAMA_SERVER_BIN"
elif [[ -x "$ROOT_DIR/var/bin/llama-server" ]]; then
  LLAMA_BIN="$ROOT_DIR/var/bin/llama-server"
elif [[ -x "$ROOT_DIR/var/bin/llama-server.exe" ]]; then
  LLAMA_BIN="$ROOT_DIR/var/bin/llama-server.exe"
elif command -v llama-server >/dev/null 2>&1; then
  LLAMA_BIN="$(command -v llama-server)"
elif command -v llama-server.exe >/dev/null 2>&1; then
  LLAMA_BIN="$(command -v llama-server.exe)"
else
  echo "llama-server not found: set LLAMA_SERVER_BIN, run ./scripts/setup_llama_server.sh, or add it to PATH" >&2
  exit 1
fi
export LLAMA_SERVER_BIN="$LLAMA_BIN"
LLAMA_BIN_DIR="$(cd "$(dirname "$LLAMA_BIN")" && pwd)"
case "$(uname -s)" in
  Darwin)
    export DYLD_LIBRARY_PATH="$LLAMA_BIN_DIR${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}" ;;
  *)
    export LD_LIBRARY_PATH="$LLAMA_BIN_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ;;
esac

# ---- sav.runtime auto-detection helpers ----
SAV_ENV="$ROOT_DIR/.venv/bin/sav-env"
if [[ ! -x "$SAV_ENV" && -x "$ROOT_DIR/.venv/Scripts/sav-env.exe" ]]; then
  SAV_ENV="$ROOT_DIR/.venv/Scripts/sav-env.exe"
fi
if [[ ! -x "$SAV_ENV" ]] && command -v sav-env >/dev/null 2>&1; then
  SAV_ENV="$(command -v sav-env)"
elif [[ ! -x "$SAV_ENV" ]]; then
  SAV_ENV=""
fi

flag_value() {
  # flag_value <flag> "<flags...>" prints the value that follows <flag>
  local want="$1" args="$2" prev=""
  local token
  for token in $args; do
    if [[ "$prev" == "$want" ]]; then
      printf '%s' "$token"
      return 0
    fi
    prev="$token"
  done
  return 1
}

have_gpu() {
  if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
    return 0
  fi
  if command -v rocm-smi >/dev/null 2>&1 || command -v amd-smi >/dev/null 2>&1; then
    return 0
  fi
  if [[ "$(uname -s)" == "Darwin" && "$(uname -m)" == "arm64" ]]; then
    return 0
  fi
  return 1
}

file_size_mb() {
  local bytes
  bytes="$(wc -c < "$1" | tr -d '[:space:]')"
  echo $(( bytes / 1048576 ))
}

# --- threads-extract begin
resolve_threads() {
  # THREADS: an explicit env value wins; otherwise extract -t from the
  # sav-env --llama-args output (CPU-only hosts get -t <half the cores>).
  if [[ -z "${THREADS:-}" ]]; then
    THREADS="$(flag_value -t "${DETECTED_ARGS:-}" || true)"
  fi
  if [[ -n "${THREADS:-}" ]] && { ! [[ "$THREADS" =~ ^[0-9]+$ ]] || [[ "$THREADS" -lt 1 ]]; }; then
    echo "THREADS must be a positive integer, got: $THREADS" >&2
    return 1
  fi
}
# --- threads-extract end

# ---- NGL / UBATCH_SIZE auto-detection via sav.runtime ----
MODEL_SIZE_MB="$(file_size_mb "$GGUF_PATH")"
DETECTED_ARGS=""
if [[ -z "$NGL" || -z "$UBATCH_SIZE" || -z "$THREADS" ]] && [[ -n "$SAV_ENV" ]]; then
  DETECTED_ARGS="$("$SAV_ENV" --llama-args --model-size-mb "$MODEL_SIZE_MB" --slots "$SLOTS" --ctx-size "$CTX_SIZE" 2>/dev/null || true)"
fi
if [[ -z "$NGL" ]]; then
  NGL="$(flag_value -ngl "$DETECTED_ARGS" || true)"
  if [[ -z "$NGL" ]]; then
    if have_gpu; then NGL="99"; else NGL="0"; fi
  fi
fi
if [[ -z "$UBATCH_SIZE" ]]; then
  UBATCH_SIZE="$(flag_value -ub "$DETECTED_ARGS" || true)"
  if [[ -z "$UBATCH_SIZE" ]]; then
    # Safe default: 1024 for CUDA/Metal/ROCm-class GPUs, 512 otherwise.
    if have_gpu; then UBATCH_SIZE="1024"; else UBATCH_SIZE="512"; fi
  fi
fi
resolve_threads
BATCH_SIZE="${BATCH_SIZE:-2048}"

if ! [[ "$NGL" =~ ^[0-9]+$ ]]; then
  echo "NGL must be a non-negative integer, got: $NGL" >&2
  exit 1
fi
if ! [[ "$UBATCH_SIZE" =~ ^[0-9]+$ ]] || [[ "$UBATCH_SIZE" -lt 1 ]]; then
  echo "UBATCH_SIZE must be a positive integer, got: $UBATCH_SIZE" >&2
  exit 1
fi
if ! [[ "$BATCH_SIZE" =~ ^[0-9]+$ ]] || [[ "$BATCH_SIZE" -lt 1 ]]; then
  echo "BATCH_SIZE must be a positive integer, got: $BATCH_SIZE" >&2
  exit 1
fi
if ! [[ "$FLASH_ATTN" =~ ^(on|off|auto)$ ]]; then
  echo "FLASH_ATTN must be on, off, or auto, got: $FLASH_ATTN" >&2
  exit 1
fi

SERVE_PID=""
LLAMA_PID=""

cleanup() {
  trap - EXIT
  trap '' INT TERM
  if [[ -n "$SERVE_PID" ]]; then
    kill "$SERVE_PID" 2>/dev/null || true
  fi
  if [[ -n "$LLAMA_PID" ]]; then
    kill "$LLAMA_PID" 2>/dev/null || true
  fi
  if [[ -n "$SERVE_PID" ]]; then
    wait "$SERVE_PID" 2>/dev/null || true
  fi
  if [[ -n "$LLAMA_PID" ]]; then
    wait "$LLAMA_PID" 2>/dev/null || true
  fi
}
trap 'cleanup; exit 130' INT
trap 'cleanup; exit 143' TERM
trap cleanup EXIT

LLAMA_THREAD_ARGS=()
if [[ -n "$THREADS" ]]; then
  LLAMA_THREAD_ARGS=(-t "$THREADS")
fi

"$LLAMA_BIN" \
  -m "$GGUF_PATH" \
  --host 127.0.0.1 \
  --port "$LLAMA_PORT" \
  -ngl "$NGL" \
  -c "$CTX_SIZE" \
  -np "$SLOTS" \
  -fa "$FLASH_ATTN" \
  -b "$BATCH_SIZE" \
  -ub "$UBATCH_SIZE" \
  "${LLAMA_THREAD_ARGS[@]}" \
  --log-disable &
LLAMA_PID=$!

READY=0
for ((i = 0; i < READY_TIMEOUT_S * 10; i++)); do
  if ! kill -0 "$LLAMA_PID" 2>/dev/null; then
    echo "llama-server exited before becoming healthy" >&2
    exit 1
  fi
  if curl -sf "http://127.0.0.1:${LLAMA_PORT}/health" >/dev/null 2>&1; then
    READY=1
    break
  fi
  sleep 0.1
done

if [[ "$READY" -ne 1 ]]; then
  echo "llama-server did not become healthy within ${READY_TIMEOUT_S}s" >&2
  exit 1
fi

SAV_SERVE_ARGS=(
  --backend llamacpp
  --llama-url "http://127.0.0.1:${LLAMA_PORT}"
  --tokenizer "$TOKENIZER_DIR"
  --twice-max-tokens "$TWICE_MAX_TOKENS"
  --tta-rotations "$TTA_ROTATIONS"
  --host 127.0.0.1
  --port "$API_PORT"
)
if [[ -n "$TTA_GATE_CONFIDENCE" ]]; then
  SAV_SERVE_ARGS+=(--tta-gate-confidence "$TTA_GATE_CONFIDENCE")
fi
SAV_SERVE_ARGS+=("${ECHO_SERVE_ARGS[@]}")
SAV_SERVE="$ROOT_DIR/.venv/bin/sav-serve"
if [[ ! -x "$SAV_SERVE" && -x "$ROOT_DIR/.venv/Scripts/sav-serve.exe" ]]; then
  SAV_SERVE="$ROOT_DIR/.venv/Scripts/sav-serve.exe"
fi
if [[ ! -x "$SAV_SERVE" ]]; then
  echo "sav-serve not found: expected $ROOT_DIR/.venv/bin/sav-serve or $ROOT_DIR/.venv/Scripts/sav-serve.exe" >&2
  exit 1
fi
"$SAV_SERVE" "${SAV_SERVE_ARGS[@]}" &
SERVE_PID=$!

SERVE_STATUS=0
wait "$SERVE_PID" || SERVE_STATUS=$?
exit "$SERVE_STATUS"
