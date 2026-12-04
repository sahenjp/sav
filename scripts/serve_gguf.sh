#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
V2_GGUF_PATH="$ROOT_DIR/var/gguf_v2/sav-0.8b-v2-q8_0.gguf"
V2_TOKENIZER_DIR="$ROOT_DIR/var/models/sav-0.8b-v2-wise/merged"
V1_GGUF_PATH="$ROOT_DIR/var/gguf_v1/sav-0.8b-v1-q8_0.gguf"
V1_TOKENIZER_DIR="$ROOT_DIR/var/models/sav-0.8b-v1/merged"

if [[ -f "$V2_GGUF_PATH" && -d "$V2_TOKENIZER_DIR" ]]; then
  DEFAULT_GGUF_PATH="$V2_GGUF_PATH"
  DEFAULT_TOKENIZER_DIR="$V2_TOKENIZER_DIR"
else
  DEFAULT_GGUF_PATH="$V1_GGUF_PATH"
  DEFAULT_TOKENIZER_DIR="$V1_TOKENIZER_DIR"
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
NGL="${NGL:-99}"
CTX_SIZE="${CTX_SIZE:-8192}"
TWICE_MAX_TOKENS="${TWICE_MAX_TOKENS:-2048}"
TTA_ROTATIONS="${TTA_ROTATIONS:-0}"
TTA_GATE_CONFIDENCE="${TTA_GATE_CONFIDENCE:-}"
SLOTS="${SLOTS:-1}"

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
if ! [[ "$SLOTS" =~ ^[0-9]+$ ]] || [[ "$SLOTS" -lt 1 ]]; then
  echo "SLOTS must be a positive integer, got: $SLOTS" >&2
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

llama-server \
  -m "$GGUF_PATH" \
  --host 127.0.0.1 \
  --port "$LLAMA_PORT" \
  -ngl "$NGL" \
  -c "$CTX_SIZE" \
  -np "$SLOTS" \
  -fa on \
  --log-disable &
LLAMA_PID=$!

READY=0
for _ in $(seq 1 150); do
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
  echo "llama-server did not become healthy within 15s" >&2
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
"$ROOT_DIR/.venv/bin/sav-serve" "${SAV_SERVE_ARGS[@]}" &
SERVE_PID=$!

SERVE_STATUS=0
wait "$SERVE_PID" || SERVE_STATUS=$?
exit "$SERVE_STATUS"
