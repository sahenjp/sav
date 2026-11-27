#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GGUF_PATH="${1:-$ROOT_DIR/var/gguf_v1/jev-0.8b-v1-q8_0.gguf}"
TOKENIZER_DIR="${2:-$ROOT_DIR/var/models/jev-0.8b-v1/merged}"
LLAMA_PORT="${LLAMA_PORT:-8081}"
API_PORT="${API_PORT:-8000}"
NGL="${NGL:-99}"

if [[ ! -f "$GGUF_PATH" ]]; then
  echo "GGUF file not found: $GGUF_PATH" >&2
  exit 1
fi

llama-server \
  -m "$GGUF_PATH" \
  --host 127.0.0.1 \
  --port "$LLAMA_PORT" \
  -ngl "$NGL" \
  -c 4096 \
  -fa on \
  --log-disable &
LLAMA_PID=$!

cleanup() {
  kill "$LLAMA_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

for _ in $(seq 1 150); do
  if curl -sf "http://127.0.0.1:${LLAMA_PORT}/health" >/dev/null 2>&1; then
    break
  fi
  sleep 0.1
done

exec "$ROOT_DIR/.venv/bin/jev-serve" \
  --backend llamacpp \
  --llama-url "http://127.0.0.1:${LLAMA_PORT}" \
  --tokenizer "$TOKENIZER_DIR" \
  --host 127.0.0.1 \
  --port "$API_PORT"
