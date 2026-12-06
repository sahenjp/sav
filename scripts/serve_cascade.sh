#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# ---- Fast model (System-1): Sav-0.8B Q8_0 ----
# GGUF and tokenizer are resolved as a PAIR so a partially downloaded Sav-0.8B
# GGUF is never silently served with a legacy tokenizer directory.
CLEAN_GGUF_Q8_PATH="$ROOT_DIR/var/gguf/sav-0.8b-q8_0.gguf"
CLEAN_GGUF_Q4KM_PATH="$ROOT_DIR/var/gguf/sav-0.8b-q4_k_m.gguf"
CLEAN_TOKENIZER_DIR="$ROOT_DIR/var/models/sav-0.8b/merged"
V2_GGUF_PATH="$ROOT_DIR/var/gguf_v2/sav-0.8b-v2-q8_0.gguf"
V2_WISE_TOKENIZER_DIR="$ROOT_DIR/var/models/sav-0.8b-v2-wise/merged"
V2_TOKENIZER_DIR="$ROOT_DIR/var/models/sav-0.8b-v2/merged"
V1_GGUF_PATH="$ROOT_DIR/var/gguf_v1/sav-0.8b-v1-q8_0.gguf"
V1_TOKENIZER_DIR="$ROOT_DIR/var/models/sav-0.8b-v1/merged"

infer_fast_tokenizer_dir() {
  # infer_fast_tokenizer_dir <gguf path>: matching tokenizer dir for the GGUF.
  local path_lower
  path_lower="$(printf '%s' "$1" | tr '[:upper:]' '[:lower:]')"
  if [[ "$path_lower" == *sav-0.8b-v2* ]]; then
    if [[ -d "$V2_WISE_TOKENIZER_DIR" ]]; then
      printf '%s\n' "$V2_WISE_TOKENIZER_DIR"
    else
      printf '%s\n' "$V2_TOKENIZER_DIR"
    fi
  elif [[ "$path_lower" == *sav-0.8b-v1* ]]; then
    printf '%s\n' "$V1_TOKENIZER_DIR"
  else
    printf '%s\n' "$CLEAN_TOKENIZER_DIR"
  fi
}

if [[ -z "${FAST_GGUF_PATH:-}" && -z "${FAST_TOKENIZER_DIR:-}" ]]; then
  if [[ -f "$CLEAN_GGUF_Q8_PATH" && -d "$CLEAN_TOKENIZER_DIR" ]]; then
    FAST_GGUF_PATH="$CLEAN_GGUF_Q8_PATH"
    FAST_TOKENIZER_DIR="$CLEAN_TOKENIZER_DIR"
  elif [[ -f "$CLEAN_GGUF_Q4KM_PATH" && -d "$CLEAN_TOKENIZER_DIR" ]]; then
    FAST_GGUF_PATH="$CLEAN_GGUF_Q4KM_PATH"
    FAST_TOKENIZER_DIR="$CLEAN_TOKENIZER_DIR"
  elif [[ -f "$V2_GGUF_PATH" && -d "$V2_WISE_TOKENIZER_DIR" ]]; then
    FAST_GGUF_PATH="$V2_GGUF_PATH"
    FAST_TOKENIZER_DIR="$V2_WISE_TOKENIZER_DIR"
  elif [[ -f "$V2_GGUF_PATH" && -d "$V2_TOKENIZER_DIR" ]]; then
    FAST_GGUF_PATH="$V2_GGUF_PATH"
    FAST_TOKENIZER_DIR="$V2_TOKENIZER_DIR"
  elif [[ -f "$V1_GGUF_PATH" && -d "$V1_TOKENIZER_DIR" ]]; then
    FAST_GGUF_PATH="$V1_GGUF_PATH"
    FAST_TOKENIZER_DIR="$V1_TOKENIZER_DIR"
  else
    # No complete pair exists: point at the clean paths so the missing-file
    # error names the clean download instead of mixing model generations.
    FAST_GGUF_PATH="$CLEAN_GGUF_Q8_PATH"
    FAST_TOKENIZER_DIR="$CLEAN_TOKENIZER_DIR"
  fi
elif [[ -z "${FAST_TOKENIZER_DIR:-}" ]]; then
  # Explicit GGUF: infer the matching tokenizer directory from the path.
  FAST_TOKENIZER_DIR="$(infer_fast_tokenizer_dir "$FAST_GGUF_PATH")"
elif [[ -z "${FAST_GGUF_PATH:-}" ]]; then
  # Explicit tokenizer: prefer the clean GGUF, then the legacy v2 artifact.
  if [[ -f "$CLEAN_GGUF_Q8_PATH" ]]; then
    FAST_GGUF_PATH="$CLEAN_GGUF_Q8_PATH"
  elif [[ -f "$V2_GGUF_PATH" ]]; then
    FAST_GGUF_PATH="$V2_GGUF_PATH"
  else
    FAST_GGUF_PATH="$CLEAN_GGUF_Q8_PATH"
  fi
fi

# ---- sav.runtime auto-detection helper (sav-env console script) ----
SAV_ENV="$ROOT_DIR/.venv/bin/sav-env"
if [[ ! -x "$SAV_ENV" && -x "$ROOT_DIR/.venv/Scripts/sav-env.exe" ]]; then
  SAV_ENV="$ROOT_DIR/.venv/Scripts/sav-env.exe"
fi
if [[ ! -x "$SAV_ENV" ]] && command -v sav-env >/dev/null 2>&1; then
  SAV_ENV="$(command -v sav-env)"
elif [[ ! -x "$SAV_ENV" ]]; then
  SAV_ENV=""
fi

# ---- Heavy model (System-2): Sav-4B preferred, legacy/Sav-2B fallback ----
# Sav-4B Q8_0 is the most accurate local heavy artifact. Q5_K_M is next in the
# default order because it keeps 81.82% JevBench accuracy in a 3.0 GB artifact.
heavy_gguf_custom=0
if [[ -n "${HEAVY_GGUF_PATH+x}" ]]; then
  heavy_gguf_custom=1
fi
if [[ -z "${HEAVY_GGUF_PATH+x}" ]]; then
  heavy_candidates=(
    "$ROOT_DIR/var/gguf/sav-4b-q8_0.gguf"
    "$ROOT_DIR/var/gguf/sav-4b-q6_k.gguf"
    "$ROOT_DIR/var/gguf/sav-4b-q5_k_m.gguf"
    "$ROOT_DIR/var/gguf/sav-4b-q4_k_m.gguf"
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
  existing_heavy_candidates=()
  for candidate in "${heavy_candidates[@]}"; do
    if [[ -f "$candidate" ]]; then
      existing_heavy_candidates+=("$candidate")
    fi
  done
  # Reserve VRAM for the fast model file plus KV caches and CUDA/Vulkan
  # runtime overhead so the heavy pick never OOMs a busy or small GPU.
  fast_model_mb=0
  if [[ -f "$FAST_GGUF_PATH" ]]; then
    fast_model_mb=$(( $(wc -c < "$FAST_GGUF_PATH" | tr -d '[:space:]') / 1048576 ))
  fi
  HEAVY_VRAM_RESERVE_MB="${HEAVY_VRAM_RESERVE_MB:-$(( fast_model_mb + 1900 ))}"
  HEAVY_GGUF_PATH=""
  if [[ "${#existing_heavy_candidates[@]}" -gt 0 && -n "$SAV_ENV" ]]; then
    HEAVY_GGUF_PATH="$("$SAV_ENV" --pick-gguf "${existing_heavy_candidates[@]}" --reserved-mb "$HEAVY_VRAM_RESERVE_MB" 2>/dev/null || true)"
  fi
  if [[ -z "${HEAVY_GGUF_PATH:-}" ]]; then
    # Fallback: first existing candidate (sav-env unavailable or probe failed).
    if [[ "${#existing_heavy_candidates[@]}" -gt 0 ]]; then
      HEAVY_GGUF_PATH="${existing_heavy_candidates[0]}"
    else
      HEAVY_GGUF_PATH="$ROOT_DIR/var/gguf/sav-4b-q8_0.gguf"
    fi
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
  elif [[ -d "$ROOT_DIR/var/models/sav-4b/merged" ]]; then
    printf '%s\n' "$ROOT_DIR/var/models/sav-4b/merged"
  elif [[ -d "$ROOT_DIR/var/models/sav-4b-v3/merged" ]]; then
    printf '%s\n' "$ROOT_DIR/var/models/sav-4b-v3/merged"
  elif [[ -d "$ROOT_DIR/var/models/sav-4b-v2/merged" ]]; then
    printf '%s\n' "$ROOT_DIR/var/models/sav-4b-v2/merged"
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
NGL="${NGL:-}"
CTX_SIZE="${CTX_SIZE:-8192}"
HEAVY_CTX_SIZE="${HEAVY_CTX_SIZE:-16384}"
TWICE_MAX_TOKENS="${TWICE_MAX_TOKENS:-}"
TTA_ROTATIONS="${TTA_ROTATIONS:-0}"
TTA_GATE_CONFIDENCE="${TTA_GATE_CONFIDENCE:-}"
CASCADE_MAX_FAST_TOKENS="${CASCADE_MAX_FAST_TOKENS:-}"
CASCADE_THRESHOLD="${CASCADE_THRESHOLD:-}"
SLOTS="${SLOTS:-1}"
READY_TIMEOUT_S="${READY_TIMEOUT_S:-30}"
THREADS="${THREADS:-}"
BATCH_SIZE="${BATCH_SIZE:-}"
UBATCH_SIZE="${UBATCH_SIZE:-}"
FLASH_ATTN="${FLASH_ATTN:-auto}"

# --- sav-profile begin
# ---- SAV_PROFILE: accurate | balanced | fast (explicit env vars always win) ----
# Guards test the VALUE (-z "$VAR"), not set-ness: the defaults above define
# these as empty strings, so ${VAR+x} would never trigger and the profile
# would silently do nothing.
if [[ -n "${SAV_PROFILE:-}" ]]; then
  case "$SAV_PROFILE" in
    accurate) ;;
    balanced)
      if [[ -z "${CASCADE_THRESHOLD:-}" ]]; then CASCADE_THRESHOLD="0.92"; fi
      if [[ -z "${CASCADE_MIN_MARGIN:-}" ]]; then CASCADE_MIN_MARGIN="0.85"; fi
      if [[ -z "${CASCADE_MAX_FAST_TOKENS:-}" ]]; then CASCADE_MAX_FAST_TOKENS="256"; fi
      if [[ -z "${TWICE_MAX_TOKENS:-}" ]]; then TWICE_MAX_TOKENS="1536"; fi
      ;;
    fast)
      if [[ -z "${CASCADE_THRESHOLD:-}" ]]; then CASCADE_THRESHOLD="0.85"; fi
      if [[ -z "${CASCADE_MIN_MARGIN:-}" ]]; then CASCADE_MIN_MARGIN="0.75"; fi
      if [[ -z "${CASCADE_MAX_FAST_TOKENS:-}" ]]; then CASCADE_MAX_FAST_TOKENS="384"; fi
      if [[ -z "${TWICE_MAX_TOKENS:-}" ]]; then TWICE_MAX_TOKENS="1536"; fi
      ;;
    *)
      echo "SAV_PROFILE must be one of: accurate, balanced, fast (got: $SAV_PROFILE)" >&2
      exit 1
      ;;
  esac
fi
CASCADE_THRESHOLD="${CASCADE_THRESHOLD:-0.80}"
TWICE_MAX_TOKENS="${TWICE_MAX_TOKENS:-6000}"
# --- sav-profile end

# --- cascade-min-margin begin
CASCADE_MIN_MARGIN="${CASCADE_MIN_MARGIN:-}"
if [[ -n "$CASCADE_MIN_MARGIN" ]] && ! [[ "$CASCADE_MIN_MARGIN" =~ ^(0(\.[0-9]+)?|1(\.0+)?|\.[0-9]+)$ ]]; then
  echo "CASCADE_MIN_MARGIN must be in [0.0, 1.0], got: $CASCADE_MIN_MARGIN" >&2
  exit 1
fi
CASCADE_MARGIN_ARGS=()
if [[ -n "$CASCADE_MIN_MARGIN" ]]; then
  CASCADE_MARGIN_ARGS+=(--cascade-min-margin "$CASCADE_MIN_MARGIN")
fi
# --- cascade-min-margin end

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

# ---- NGL / UBATCH_SIZE auto-detection via sav.runtime (fast+heavy combined drives VRAM) ----
FAST_SIZE_MB="$(file_size_mb "$FAST_GGUF_PATH")"
HEAVY_SIZE_MB="$(file_size_mb "$HEAVY_GGUF_PATH")"
DETECT_MODEL_MB="$(( FAST_SIZE_MB + HEAVY_SIZE_MB ))"
DETECTED_ARGS=""
if [[ -z "$NGL" || -z "$UBATCH_SIZE" || -z "$THREADS" ]] && [[ -n "$SAV_ENV" ]]; then
  DETECTED_ARGS="$("$SAV_ENV" --llama-args --model-size-mb "$DETECT_MODEL_MB" --slots "$SLOTS" --ctx-size "$HEAVY_CTX_SIZE" 2>/dev/null || true)"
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

LLAMA_THREAD_ARGS=()
if [[ -n "$THREADS" ]]; then
  LLAMA_THREAD_ARGS=(-t "$THREADS")
fi

"$LLAMA_BIN" \
  -m "$FAST_GGUF_PATH" \
  --host 127.0.0.1 \
  --port "$FAST_LLAMA_PORT" \
  -ngl "$NGL" \
  -c "$CTX_SIZE" \
  -np "$SLOTS" \
  -fa "$FLASH_ATTN" \
  -b "$BATCH_SIZE" \
  -ub "$UBATCH_SIZE" \
  "${LLAMA_THREAD_ARGS[@]}" \
  --log-disable &
FAST_LLAMA_PID=$!

"$LLAMA_BIN" \
  -m "$HEAVY_GGUF_PATH" \
  --host 127.0.0.1 \
  --port "$HEAVY_LLAMA_PORT" \
  -ngl "$NGL" \
  -c "$HEAVY_CTX_SIZE" \
  -np "$SLOTS" \
  -fa "$FLASH_ATTN" \
  -b "$BATCH_SIZE" \
  -ub "$UBATCH_SIZE" \
  "${LLAMA_THREAD_ARGS[@]}" \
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
SAV_SERVE_ARGS+=("${CASCADE_MARGIN_ARGS[@]}")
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
