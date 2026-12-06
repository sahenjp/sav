#!/usr/bin/env bash
set -euo pipefail

# Download pre-trained Sav GGUF + tokenizer + calibration artifacts from the
# Hugging Face Hub into the paths expected by scripts/serve_gguf.sh and
# scripts/serve_cascade.sh.
#
# Expected Hugging Face repository layout (for --repo-4b / --repo-08b):
#   gguf/<model>-<quant>.gguf
#   merged/tokenizer.json, tokenizer_config.json, chat_template.jinja,
#        calibration.json [, vocab.json, merges.txt]

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

DEFAULT_REPO_4B="sahenjp/Sav-4B"
DEFAULT_REPO_08B="sahenjp/Sav-0.8B"
HF_BASE="${SAV_HF_BASE:-https://huggingface.co}"

MODEL="cascade"
QUANT="auto"
REPO_4B="${SAV_HF_REPO_4B:-$DEFAULT_REPO_4B}"
REPO_08B="${SAV_HF_REPO_08B:-$DEFAULT_REPO_08B}"
REVISION="main"
DRY_RUN=0

AUTH_CFG_ACTIVE=""
cleanup_auth_cfg() {
  if [[ -n "$AUTH_CFG_ACTIVE" ]]; then
    rm -f -- "$AUTH_CFG_ACTIVE"
    AUTH_CFG_ACTIVE=""
  fi
}
trap cleanup_auth_cfg EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# Approximate Sav-4B GGUF artifact sizes in MiB.
Q4_K_M_MB=2686
Q5_K_M_MB=3031
Q6_K_MB=3398
Q8_0_MB=4397
# VRAM headroom kept free for KV caches plus the llama.cpp / CUDA runtime.
RUNTIME_RESERVE_MB=1900
# cascade / all presets must also hold the Sav-0.8B q8_0 fast model.
FAST_08B_Q8_MB=775

usage() {
  cat <<'EOF'
Usage: scripts/download_models.sh [options]

Download pre-trained Sav artifacts (GGUF, tokenizer, calibration) from the
Hugging Face Hub into var/ so scripts/serve_gguf.sh and
scripts/serve_cascade.sh can serve them.

Options:
  --model <m>      Which model to download: 0.8b | 4b | cascade | all
                   (default: cascade; cascade/all fetch 0.8b + 4b)
  --quant <q>     GGUF quantization (default: auto):
                   4b / cascade / all: auto | q8_0 | q6_k | q5_k_m | q4_k_m
                   0.8b:               auto | q8_0 | q4_k_m
  --repo-4b <id>   Hugging Face repo id for Sav-4B
                   (default: env SAV_HF_REPO_4B or sahenjp/Sav-4B)
  --repo-08b <id>  Hugging Face repo id for Sav-0.8B
                   (default: env SAV_HF_REPO_08B or sahenjp/Sav-0.8B)
  --revision <rev> Hugging Face revision (branch/tag), default: main
  --dry-run        Print resolved target files and download URLs without
                   touching the network
  -h, --help       Show this help

Quant selection with --quant auto:
  * 0.8b always downloads q8_0.
  * 4b picks the largest quant that fits free VRAM reported by `sav-env --json`
    (q8_0 -> q6_k -> q5_k_m -> q4_k_m), falling back to q5_k_m when VRAM is
    unknown and q4_k_m when VRAM is tight. cascade/all reserve extra VRAM for
    the 0.8b fast model. An explicit --quant applies to a standalone 0.8b
    download and to the 4b model; cascade keeps the fast model at q8_0.

Environment:
  SAV_HF_REPO_4B / SAV_HF_REPO_08B  Default repo ids (overridden by flags)
  SAV_HF_BASE                       Hugging Face base URL (default: https://huggingface.co)
  HF_TOKEN                          Optional token sent as a Bearer header for
                                    gated/private repos; never printed
  SAV_ENV_BIN                       Path to the sav-env executable used for VRAM
                                    detection (default: .venv/bin/sav-env or PATH)

Files land in:
  var/gguf/sav-0.8b-<quant>.gguf
  var/models/sav-0.8b/merged/{tokenizer.json,tokenizer_config.json,chat_template.jinja,calibration.json}
  var/gguf/sav-4b-<quant>.gguf
  var/models/sav-4b/merged/{tokenizer.json,tokenizer_config.json,vocab.json,merges.txt,chat_template.jinja,calibration.json}
EOF
}

die() {
  echo "error: $*" >&2
  exit 1
}

usage_error() {
  echo "error: $*" >&2
  usage >&2
  exit 2
}

require_value() {
  # require_value <remaining argc> <flag>
  if [[ "$1" -lt 2 ]]; then
    usage_error "missing value for $2"
  fi
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help)
      usage
      exit 0
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --model)
      require_value "$#" "$1"
      MODEL="$2"
      shift 2
      ;;
    --model=*)
      MODEL="${1#*=}"
      shift
      ;;
    --quant)
      require_value "$#" "$1"
      QUANT="$2"
      shift 2
      ;;
    --quant=*)
      QUANT="${1#*=}"
      shift
      ;;
    --repo-4b)
      require_value "$#" "$1"
      REPO_4B="$2"
      shift 2
      ;;
    --repo-4b=*)
      REPO_4B="${1#*=}"
      shift
      ;;
    --repo-08b)
      require_value "$#" "$1"
      REPO_08B="$2"
      shift 2
      ;;
    --repo-08b=*)
      REPO_08B="${1#*=}"
      shift
      ;;
    --revision)
      require_value "$#" "$1"
      REVISION="$2"
      shift 2
      ;;
    --revision=*)
      REVISION="${1#*=}"
      shift
      ;;
    *)
      usage_error "unknown option: $1"
      ;;
  esac
done

case "$MODEL" in
  0.8b|4b|cascade|all) ;;
  *) usage_error "--model must be one of: 0.8b, 4b, cascade, all (got: $MODEL)" ;;
esac
case "$QUANT" in
  auto|q8_0|q6_k|q5_k_m|q4_k_m) ;;
  *) usage_error "--quant must be one of: auto, q8_0, q6_k, q5_k_m, q4_k_m (got: $QUANT)" ;;
esac
# sahenjp/Sav-0.8B publishes only q8_0 and q4_k_m artifacts.
if [[ "$MODEL" == "0.8b" ]]; then
  case "$QUANT" in
    auto|q8_0|q4_k_m) ;;
    *) usage_error "Sav-0.8B only supports --quant auto, q8_0, or q4_k_m (got: $QUANT)" ;;
  esac
fi

WANT_08B=0
WANT_4B=0
case "$MODEL" in
  0.8b) WANT_08B=1 ;;
  4b) WANT_4B=1 ;;
  cascade|all) WANT_08B=1; WANT_4B=1 ;;
esac

vram_free_mb() {
  # Print free VRAM in MiB from `sav-env --json`, or nothing when unavailable.
  local bin="" out
  if [[ -n "${SAV_ENV_BIN:-}" ]]; then
    bin="$SAV_ENV_BIN"
  elif [[ -x "$ROOT_DIR/.venv/bin/sav-env" ]]; then
    bin="$ROOT_DIR/.venv/bin/sav-env"
  elif command -v sav-env >/dev/null 2>&1; then
    bin="$(command -v sav-env)"
  fi
  [[ -z "$bin" ]] && return 0
  out="$("$bin" --json 2>/dev/null || true)"
  [[ -z "$out" ]] && return 0
  printf '%s\n' "$out" | tr -d '[:space:]' \
    | sed -n 's/.*"vram_free_mb":\([0-9][0-9]*\).*/\1/p' | head -n 1
  return 0
}

pick_quant_4b() {
  # pick_quant_4b <free VRAM MiB (empty when unknown)> <extra reserve MiB>
  local free_mb="${1:-}" extra_reserve="${2:-0}"
  if ! [[ "$free_mb" =~ ^[0-9]+$ ]]; then
    free_mb=""
  fi
  if [[ -z "$free_mb" ]]; then
    printf 'q5_k_m\n'
    return 0
  fi
  local reserve=$(( RUNTIME_RESERVE_MB + extra_reserve ))
  if (( free_mb >= Q8_0_MB + reserve )); then
    printf 'q8_0\n'
  elif (( free_mb >= Q6_K_MB + reserve )); then
    printf 'q6_k\n'
  elif (( free_mb >= Q5_K_M_MB + reserve )); then
    printf 'q5_k_m\n'
  else
    printf 'q4_k_m\n'
  fi
  return 0
}

# The cascade / all presets always keep the fast model at q8_0; an explicit
# --quant then applies to the 4b heavy model only. A standalone 0.8b download
# honors an explicit --quant.
QUANT_08B="q8_0"
if [[ "$WANT_08B" -eq 1 && "$WANT_4B" -eq 0 ]]; then
  QUANT_08B="$QUANT"
  if [[ "$QUANT_08B" == "auto" ]]; then
    QUANT_08B="q8_0"
  fi
fi

QUANT_4B="$QUANT"
if [[ "$QUANT_4B" == "auto" ]]; then
  EXTRA_RESERVE_4B=0
  if [[ "$WANT_08B" -eq 1 ]]; then
    EXTRA_RESERVE_4B=$FAST_08B_Q8_MB
  fi
  QUANT_4B="$(pick_quant_4b "$(vram_free_mb)" "$EXTRA_RESERVE_4B")"
fi

download_file() {
  # download_file <url> <target path> <repo id>
  local url="$1" target="$2" repo="$3"
  local exists=""
  if [[ -s "$target" ]]; then
    exists=" (exists)"
  fi
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[dry-run] $url"
    echo "        -> $target$exists"
    return 0
  fi
  if [[ -n "$exists" ]]; then
    echo "skip       $target"
    return 0
  fi
  mkdir -p "$(dirname "$target")"
  local tmp="${target}.tmp"
  local auth_cfg=""
  if [[ -n "${HF_TOKEN:-}" ]]; then
    if [[ "$HF_TOKEN" == *$'\n'* || "$HF_TOKEN" == *$'\r'* ]]; then
      die "HF_TOKEN must not contain newline or carriage-return characters"
    fi
    auth_cfg="$(mktemp)" || die "failed to create temporary curl auth config"
    AUTH_CFG_ACTIVE="$auth_cfg"
    chmod 600 "$auth_cfg" || die "failed to secure temporary curl auth config"
    local escaped_token="$HF_TOKEN"
    escaped_token="${escaped_token//\\/\\\\}"
    escaped_token="${escaped_token//\"/\\\"}"
    printf 'header = "Authorization: Bearer %s"\n' "$escaped_token" > "$auth_cfg"
  fi
  local http_code="" status=0
  if [[ -n "$auth_cfg" ]]; then
    http_code="$(curl -fL --retry 3 -C - -K "$auth_cfg" -o "$tmp" -w '%{http_code}' "$url")" || status=$?
    rm -f -- "$auth_cfg"
    AUTH_CFG_ACTIVE=""
    auth_cfg=""
  else
    http_code="$(curl -fL --retry 3 -C - -o "$tmp" -w '%{http_code}' "$url")" || status=$?
  fi
  if [[ "$http_code" == "416" && -s "$tmp" ]]; then
    # Resume offset already beyond EOF: the .tmp holds the complete artifact.
    mv -f "$tmp" "$target"
    echo "ok         $target"
    return 0
  fi
  if [[ "$http_code" == "404" ]]; then
    rm -f "$tmp"
    echo "error: HTTP 404 Not Found: $url" >&2
    echo "       '$repo' (revision '$REVISION') may not be published yet," >&2
    echo "       or a custom --repo-4b / --repo-08b may be required." >&2
    exit 1
  fi
  if [[ "$status" -ne 0 ]]; then
    echo "error: download failed (curl exit $status, HTTP ${http_code:-unknown}): $url" >&2
    echo "       partial download kept at $tmp; re-run to resume." >&2
    exit 1
  fi
  mv -f "$tmp" "$target"
  echo "ok         $target"
}

TOKENIZER_08B_FILES=(tokenizer.json tokenizer_config.json chat_template.jinja calibration.json)
TOKENIZER_4B_FILES=(tokenizer.json tokenizer_config.json vocab.json merges.txt chat_template.jinja calibration.json)

echo "Sav model downloader"
echo "  model: $MODEL  revision: $REVISION  quant: $QUANT (0.8b: $QUANT_08B, 4b: $QUANT_4B)"

if [[ "$WANT_08B" -eq 1 ]]; then
  echo
  echo "== Sav-0.8B (repo: $REPO_08B) =="
  download_file \
    "$HF_BASE/$REPO_08B/resolve/$REVISION/gguf/sav-0.8b-${QUANT_08B}.gguf" \
    "$ROOT_DIR/var/gguf/sav-0.8b-${QUANT_08B}.gguf" \
    "$REPO_08B"
  local_dir="$ROOT_DIR/var/models/sav-0.8b/merged"
  for f in "${TOKENIZER_08B_FILES[@]}"; do
    download_file "$HF_BASE/$REPO_08B/resolve/$REVISION/merged/$f" "$local_dir/$f" "$REPO_08B"
  done
fi

if [[ "$WANT_4B" -eq 1 ]]; then
  echo
  echo "== Sav-4B (repo: $REPO_4B) =="
  download_file \
    "$HF_BASE/$REPO_4B/resolve/$REVISION/gguf/sav-4b-${QUANT_4B}.gguf" \
    "$ROOT_DIR/var/gguf/sav-4b-${QUANT_4B}.gguf" \
    "$REPO_4B"
  local_dir="$ROOT_DIR/var/models/sav-4b/merged"
  for f in "${TOKENIZER_4B_FILES[@]}"; do
    download_file "$HF_BASE/$REPO_4B/resolve/$REVISION/merged/$f" "$local_dir/$f" "$REPO_4B"
  done
fi

echo
if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "dry-run complete; no files were downloaded"
else
  echo "done"
fi
