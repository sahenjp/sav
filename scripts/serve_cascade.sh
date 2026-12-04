#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# ---- Fast model (System-1): Sav-0.8B v2 Q8_0 ----
FAST_GGUF_PATH="${FAST_GGUF_PATH:-$ROOT_DIR/var/gguf_v2/sav-0.8b-v2-q8_0.gguf}"
if [[ -z "${FAST_TOKENIZER_DIR:-}" ]]; then
  if [[ -d "$ROOT_DIR/var/models/sav-0.8b-v2-wise/merged" ]]; then
    FAST_TOKENIZER_DIR="$ROOT_DIR/var/models/sav-0.8b-v2-wise/merged"
  elif [[ -d "$ROOT_DIR/var/models/sav-0.8b-v2/merged" ]]; then
    FAST_TOKENIZER_DIR="$ROOT_DIR/var/models/sav-0.8b-v2/merged"
  else
    FAST_TOKENIZER_DIR="$ROOT_DIR/var/models/sav-0.8b-v1/merged"
  fi
fi

# ---- Heavy model (System-2): Sav-4B v3 preferred, v2/v1/Sav-2B fallback ----
# Sav-4B Q8_0 is the most accurate local heavy artifact. Q5_K_M is next in the
# default order because it keeps 81.82% JevBench accuracy in a 3.0 GB artifact.
heavy_gguf_custom=0
if [[ -n "${HEAVY_GGUF_PATH+x}" ]]; then
  heavy_gguf_custom=1
fi
if [[ -z "${HEAVY_GGUF_PATH+x}" ]]; then
  heavy_candidates=(
    "$ROOT_DIR/var/gguf_4b_v3/sav-4b-v3-q8_0.gguf"
    "$ROOT_DIR/var/gguf_4b_v3/sav-4b-v3-q5_k_m.gguf"
    "$ROOT_DIR/var/gguf_4b_v3/sav-4b-v3-q6_k.gguf"
    "$ROOT_DIR/var/gguf_4b_v3/sav-4b-v3-q4_k_m.gguf"
    "$ROOT_DIR/var/gguf_4b_v2/sav-4b-v2-q8_0.gguf"
    "$ROOT_DIR/var/gguf_4b_v2/sav-4b-v2-q5_k_m.gguf"
    "$ROOT_DIR/var/gguf_4b_v2/sav-4b-v2-q6_k.gguf"
    "$ROOT_DIR/var/gguf_4b_v2/sav-4b-v2-q4_k_m.gguf"
    "$ROOT_DIR/var/gguf_4b/sav-4b-q8_0.gguf"
    "$ROOT_DIR/var/gguf_4b/sav-4b-q5_k_m.gguf"
    "$ROOT_DIR/var/gguf_4b/sav-4b-q6_k.gguf"
    "$ROOT_DIR/var/gguf_4b/sav-4b-q4_k_m.gguf"
    "$ROOT_DIR/var/gguf_2b/sav-2b-q8_0.gguf"
    "$ROOT_DIR/var/gguf_2b/sav-2b-q6_k.gguf"
    "$ROOT_DIR/var/gguf_2b/sav-2b-q5_k_m.gguf"
    "$ROOT_DIR/var/gguf_2b/sav-2b-q4_k_m.gguf"
  )
  for candidate in "${heavy_candidates[@]}"; do
    if [[ -f "$candidate" ]]; then
      HEAVY_GGUF_PATH="$candidate"
      break
    fi
  done
  if [[ -z "${HEAVY_GGUF_PATH:-}" ]]; then
    HEAVY_GGUF_PATH="$ROOT_DIR/var/gguf_4b/sav-4b-q8_0.gguf"
  fi
fi

infer_heavy_tokenizer_dir() {
  local path_lower
  path_lower="$(printf '%s' "$HEAVY_GGUF_PATH" | tr '[:upper:]' '[:lower:]')"
  if [[ "$path_lower" == *sav-4b-v3* ]]; then
    printf '%s\n' "$ROOT_DIR/var/models/sav-4b-v3/merged"
  elif [[ "$path_lower" == *sav-4b-v2* ]]; then
    printf '%s\n' "$ROOT_DIR/var/models/sav-4b-v2/merged"
  elif [[ "$path_lower" == *sav-4b* ]]; then
    printf '%s\n' "$ROOT_DIR/var/models/sav-4b/merged"
  elif [[ "$path_lower" == *sav-2b* ]]; then
    printf '%s\n' "$ROOT_DIR/var/models/sav-2b/merged"
  elif [[ -d "$ROOT_DIR/var/models/sav-4b-v3/merged" ]]; then
    printf '%s\n' "$ROOT_DIR/var/models/sav-4b-v3/merged"
  elif [[ -d "$ROOT_DIR/var/models/sav-4b-v2/merged" ]]; then
    printf '%s\n' "$ROOT_DIR/var/models/sav-4b-v2/merged"
  elif [[ -d "$ROOT_DIR/var/models/sav-4b/merged" ]]; then
    printf '%s\n' "$ROOT_DIR/var/models/sav-4b/merged"
  else
    printf '%s\n' "$ROOT_DIR/var/models/sav-2b/merged"
  fi
}
if [[ -z "${HEAVY_TOKENIZER_DIR+x}" ]]; then
  if [[ "$heavy_gguf_custom" -eq 1 ]]; then
    heavy_path_lower="$(printf '%s' "$HEAVY_GGUF_PATH" | tr '[:upper:]' '[:lower:]')"
    if [[ "$heavy_path_lower" != *sav-4b-v3* && "$heavy_path_lower" != *sav-4b-v2* && "$heavy_path_lower" != *sav-4b* && "$heavy_path_lower" != *sav-2b* ]]; then
      echo "HEAVY_TOKENIZER_DIR must be set explicitly for custom HEAVY_GGUF_PATH: $HEAVY_GGUF_PATH" >&2
      exit 1
    fi
  fi
  HEAVY_TOKENIZER_DIR="$(infer_heavy_tokenizer_dir)"
fi

FAST_LLAMA_PORT="${FAST_LLAMA_PORT:-8081}"
HEAVY_LLAMA_PORT="${HEAVY_LLAMA_PORT:-8082}"
API_PORT="${API_PORT:-8000}"
CASCADE_THRESHOLD="${CASCADE_THRESHOLD:-0.80}"
NGL="${NGL:-99}"
CTX_SIZE="${CTX_SIZE:-8192}"
HEAVY_CTX_SIZE="${HEAVY_CTX_SIZE:-16384}"
TWICE_MAX_TOKENS="${TWICE_MAX_TOKENS:-6000}"
TTA_ROTATIONS="${TTA_ROTATIONS:-0}"
TTA_GATE_CONFIDENCE="${TTA_GATE_CONFIDENCE:-}"
CASCADE_MAX_FAST_TOKENS="${CASCADE_MAX_FAST_TOKENS:-}"
SLOTS="${SLOTS:-1}"
READY_TIMEOUT_S="${READY_TIMEOUT_S:-30}"

if [[ ! -f "$FAST_GGUF_PATH" ]]; then
  echo "Fast GGUF file not found: $FAST_GGUF_PATH" >&2
  exit 1
fi
if [[ ! -d "$FAST_TOKENIZER_DIR" ]]; then
  echo "Fast tokenizer directory not found: $FAST_TOKENIZER_DIR" >&2
  exit 1
fi
if [[ ! -f "$HEAVY_GGUF_PATH" ]]; then
  echo "Heavy GGUF file not found: $HEAVY_GGUF_PATH" >&2
  echo "Export Sav-4B or Sav-2B GGUF, or set HEAVY_GGUF_PATH." >&2
  exit 1
fi
if [[ ! -d "$HEAVY_TOKENIZER_DIR" ]]; then
  echo "Heavy tokenizer directory not found: $HEAVY_TOKENIZER_DIR" >&2
  exit 1
fi
if [[ "$FAST_LLAMA_PORT" == "$HEAVY_LLAMA_PORT" || "$FAST_LLAMA_PORT" == "$API_PORT" || "$HEAVY_LLAMA_PORT" == "$API_PORT" ]]; then
  echo "FAST_LLAMA_PORT, HEAVY_LLAMA_PORT, and API_PORT must be distinct (got $FAST_LLAMA_PORT, $HEAVY_LLAMA_PORT, $API_PORT)" >&2
  exit 1
fi
if ! [[ "$CASCADE_THRESHOLD" =~ ^(0(\.[0-9]+)?|1(\.0+)?|\.[0-9]+)$ ]]; then
  echo "CASCADE_THRESHOLD must be in [0.0, 1.0], got: $CASCADE_THRESHOLD" >&2
  exit 1
fi
if ! [[ "$READY_TIMEOUT_S" =~ ^[0-9]+$ ]] || [[ "$READY_TIMEOUT_S" -lt 1 ]]; then
  echo "READY_TIMEOUT_S must be a positive integer (seconds), got: $READY_TIMEOUT_S" >&2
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
if [[ -n "$CASCADE_MAX_FAST_TOKENS" ]] && { ! [[ "$CASCADE_MAX_FAST_TOKENS" =~ ^[0-9]+$ ]] || [[ "$CASCADE_MAX_FAST_TOKENS" -lt 1 ]]; }; then
  echo "CASCADE_MAX_FAST_TOKENS must be a positive integer, got: $CASCADE_MAX_FAST_TOKENS" >&2
  exit 1
fi
if ! [[ "$SLOTS" =~ ^[0-9]+$ ]] || [[ "$SLOTS" -lt 1 ]]; then
  echo "SLOTS must be a positive integer, got: $SLOTS" >&2
  exit 1
fi

SERVE_PID=""
FAST_LLAMA_PID=""
HEAVY_LLAMA_PID=""

cleanup() {
  trap - EXIT
  trap '' INT TERM
  if [[ -n "$SERVE_PID" ]]; then
    kill "$SERVE_PID" 2>/dev/null || true
  fi
  if [[ -n "$FAST_LLAMA_PID" ]]; then
    kill "$FAST_LLAMA_PID" 2>/dev/null || true
  fi
  if [[ -n "$HEAVY_LLAMA_PID" ]]; then
    kill "$HEAVY_LLAMA_PID" 2>/dev/null || true
  fi
  if [[ -n "$SERVE_PID" ]]; then
    wait "$SERVE_PID" 2>/dev/null || true
  fi
  if [[ -n "$FAST_LLAMA_PID" ]]; then
    wait "$FAST_LLAMA_PID" 2>/dev/null || true
  fi
  if [[ -n "$HEAVY_LLAMA_PID" ]]; then
    wait "$HEAVY_LLAMA_PID" 2>/dev/null || true
  fi
}
trap 'cleanup; exit 130' INT
trap 'cleanup; exit 143' TERM
trap cleanup EXIT

llama-server \
  -m "$FAST_GGUF_PATH" \
  --host 127.0.0.1 \
  --port "$FAST_LLAMA_PORT" \
  -ngl "$NGL" \
  -c "$CTX_SIZE" \
  -np "$SLOTS" \
  -fa on \
  --log-disable &
FAST_LLAMA_PID=$!

llama-server \
  -m "$HEAVY_GGUF_PATH" \
  --host 127.0.0.1 \
  --port "$HEAVY_LLAMA_PORT" \
  -ngl "$NGL" \
  -c "$HEAVY_CTX_SIZE" \
  -np "$SLOTS" \
  -fa on \
  --log-disable &
HEAVY_LLAMA_PID=$!

wait_healthy() {
  local name="$1" pid="$2" port="$3"
  local max_iters=$((READY_TIMEOUT_S * 10))
  for ((i = 0; i < max_iters; i++)); do
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "$name exited before becoming healthy" >&2
      return 1
    fi
    if curl -sf "http://127.0.0.1:${port}/health" >/dev/null 2>&1; then
      if kill -0 "$pid" 2>/dev/null; then
        return 0
      fi
      echo "$name exited right after becoming healthy" >&2
      return 1
    fi
    sleep 0.1
  done
  echo "$name did not become healthy within ${READY_TIMEOUT_S}s" >&2
  return 1
}

wait_healthy "fast llama-server" "$FAST_LLAMA_PID" "$FAST_LLAMA_PORT"
wait_healthy "heavy llama-server" "$HEAVY_LLAMA_PID" "$HEAVY_LLAMA_PORT"

SAV_SERVE_ARGS=(
  --backend cascade
  --model sav-cascade
  --fast-llama-url "http://127.0.0.1:${FAST_LLAMA_PORT}"
  --fast-tokenizer "$FAST_TOKENIZER_DIR"
  --heavy-llama-url "http://127.0.0.1:${HEAVY_LLAMA_PORT}"
  --heavy-tokenizer "$HEAVY_TOKENIZER_DIR"
  --cascade-threshold "$CASCADE_THRESHOLD"
  --twice-max-tokens "$TWICE_MAX_TOKENS"
  --tta-rotations "$TTA_ROTATIONS"
  --host 127.0.0.1
  --port "$API_PORT"
)
if [[ -n "$TTA_GATE_CONFIDENCE" ]]; then
  SAV_SERVE_ARGS+=(--tta-gate-confidence "$TTA_GATE_CONFIDENCE")
fi
if [[ -n "$CASCADE_MAX_FAST_TOKENS" ]]; then
  SAV_SERVE_ARGS+=(--cascade-max-fast-tokens "$CASCADE_MAX_FAST_TOKENS")
fi
"$ROOT_DIR/.venv/bin/sav-serve" "${SAV_SERVE_ARGS[@]}" &
SERVE_PID=$!

SERVE_STATUS=0
wait "$SERVE_PID" || SERVE_STATUS=$?
exit "$SERVE_STATUS"
