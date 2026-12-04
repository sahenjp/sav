#!/usr/bin/env bash
# Download a prebuilt llama.cpp llama-server for this machine (no sudo needed).
#
# Picks the right backend automatically (CUDA / ROCm / Metal / Vulkan / SYCL /
# CPU), downloads the matching official ggml-org/llama.cpp release assets
# (plus the cudart bundle for CUDA), extracts the binaries and shared
# libraries into --dest, and verifies llama-server runs.
#
# Flags:
#   --backend auto|cuda|rocm|sycl|vulkan|metal|cpu   (default: auto)
#   --tag <release_tag>    use a specific llama.cpp release tag
#   --dest <dir>           install directory (default: <repo_root>/var/bin)
#   --dry-run              print the selected asset URLs without downloading
#
# GITHUB_TOKEN is used for the GitHub API request when set.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="$ROOT_DIR/var/bin"
BACKEND="auto"
TAG=""
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage: ./scripts/setup_llama_server.sh [--backend auto|cuda|rocm|sycl|vulkan|metal|cpu]
                                       [--tag <release_tag>] [--dest <dir>] [--dry-run]

Downloads the matching official llama.cpp release binaries into --dest
(default <repo_root>/var/bin) so ./scripts/serve_gguf.sh and
./scripts/serve_cascade.sh pick them up automatically. Never uses sudo.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --backend)
      if [[ $# -lt 2 ]]; then echo "--backend requires a value" >&2; exit 1; fi
      BACKEND="$2"; shift 2 ;;
    --tag)
      if [[ $# -lt 2 ]]; then echo "--tag requires a value" >&2; exit 1; fi
      TAG="$2"; shift 2 ;;
    --dest)
      if [[ $# -lt 2 ]]; then echo "--dest requires a value" >&2; exit 1; fi
      DEST="$2"; shift 2 ;;
    --dry-run)
      DRY_RUN=1; shift ;;
    -h|--help)
      usage; exit 0 ;;
    *)
      echo "Unknown flag: $1" >&2; usage >&2; exit 1 ;;
  esac
done

case "$BACKEND" in
  auto|cuda|rocm|sycl|vulkan|metal|cpu) ;;
  *)
    echo "--backend must be one of: auto, cuda, rocm, sycl, vulkan, metal, cpu (got: $BACKEND)" >&2
    exit 1 ;;
esac

command -v curl >/dev/null 2>&1 || { echo "curl is required" >&2; exit 1; }

PY="$ROOT_DIR/.venv/bin/python"
if [[ ! -x "$PY" && -x "$ROOT_DIR/.venv/Scripts/python.exe" ]]; then
  PY="$ROOT_DIR/.venv/Scripts/python.exe"
fi
if [[ ! -x "$PY" ]]; then
  PY="$(command -v python3 || command -v python || true)"
fi
if [[ -z "$PY" ]]; then
  echo "python3 is required (used for GitHub API JSON parsing and asset selection)" >&2
  exit 1
fi
export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"

SAV_ENV="$ROOT_DIR/.venv/bin/sav-env"
if [[ ! -x "$SAV_ENV" && -x "$ROOT_DIR/.venv/Scripts/sav-env.exe" ]]; then
  SAV_ENV="$ROOT_DIR/.venv/Scripts/sav-env.exe"
fi
if [[ ! -x "$SAV_ENV" ]]; then
  SAV_ENV="$(command -v sav-env || true)"
fi

runtime_cli() {
  if [[ -n "$SAV_ENV" ]]; then
    "$SAV_ENV" "$@"
  else
    "$PY" -m sav.runtime "$@"
  fi
}

# Resolve --backend auto into a concrete backend using sav.runtime detection
# (single source of truth: NVIDIA upgrades to CUDA, installed binaries keep
# their backend, fresh hosts honor gpu_backend_hint / vendor map).
if [[ "$BACKEND" == "auto" ]]; then
  DETECTED_BACKEND="$(runtime_cli --install-backend 2>/dev/null || true)"
  if [[ -z "$DETECTED_BACKEND" ]]; then
    echo "sav.runtime detection unavailable; falling back to --backend cpu" >&2
    BACKEND="cpu"
  else
    BACKEND="$DETECTED_BACKEND"
  fi
fi

echo "llama.cpp backend: $BACKEND"

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

if [[ -n "$TAG" ]]; then
  RELEASES_URL="https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/$TAG"
else
  RELEASES_URL="https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=15"
fi

if [[ -n "${GITHUB_TOKEN:-}" ]]; then
  curl -fsSL -H "Authorization: Bearer $GITHUB_TOKEN" "$RELEASES_URL" -o "$TMP_DIR/releases.json"
else
  curl -fsSL "$RELEASES_URL" -o "$TMP_DIR/releases.json"
fi

# Pick the newest release that actually carries prebuilt binary assets.
if ! "$PY" - "$TMP_DIR/releases.json" "$TMP_DIR/assets.json" <<'PYEOF'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as fh:
    data = json.load(fh)
releases = data if isinstance(data, list) else [data]
for release in releases:
    assets = release.get("assets") or []
    if len(assets) > 5:
        with open(sys.argv[2], "w", encoding="utf-8") as out:
            json.dump(assets, out)
        sys.exit(0)
sys.exit(1)
PYEOF
then
  echo "No llama.cpp release with binary assets was found (try --tag <tag>)" >&2
  exit 1
fi

if ! URLS="$(runtime_cli --select-assets-from "$TMP_DIR/assets.json" --backend "$BACKEND")"; then
  echo "No llama.cpp release assets matched backend '$BACKEND' for this platform." >&2
  exit 1
fi

URL_COUNT="$(printf '%s' "$URLS" | grep -c . || true)"
if [[ -z "$URL_COUNT" || "$URL_COUNT" -lt 1 ]]; then
  echo "No llama.cpp release assets matched backend '$BACKEND' for this platform." >&2
  exit 1
fi

echo "Selected llama.cpp release assets:"
while IFS= read -r url; do
  [[ -n "$url" ]] && echo "  $url"
done <<< "$URLS"

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "(dry run: nothing was downloaded)"
  exit 0
fi

case "$DEST" in
  /*) ;;
  *) DEST="$(pwd)/$DEST" ;;
esac
mkdir -p "$DEST"

# --- extract-archive begin (tests/test_runtime.py executes this block) ---
extract_archive() {
  # Extract a downloaded release archive into outdir. ZIP is detected by the
  # .zip suffix AND by the PK\x03\x04 magic bytes so extensionless Windows
  # .zip downloads never fall through to tar (which silently extracts 0
  # files). unzip is preferred; the pure-Python zipfile module is the
  # fallback so Windows Git Bash without unzip works too.
  local archive="$1" outdir="$2"
  local magic=""
  mkdir -p "$outdir"
  if [[ "$archive" != *.zip ]]; then
    magic="$(head -c 4 "$archive" 2>/dev/null || true)"
  fi
  if [[ "$archive" == *.zip || "$magic" == $'PK\x03\x04' ]]; then
    if command -v unzip >/dev/null 2>&1; then
      unzip -q -o "$archive" -d "$outdir"
    else
      "$PY" -m zipfile -e "$archive" "$outdir"
    fi
  else
    tar -xzf "$archive" -C "$outdir"
  fi
}
# --- extract-archive end ---

INDEX=0
while IFS= read -r url; do
  [[ -z "$url" ]] && continue
  INDEX=$((INDEX + 1))
  # Keep the release asset filename (query string stripped) so the archive
  # suffix (.zip / .tar.gz) survives the download into $TMP_DIR.
  ASSET_NAME="${url%%\?*}"
  ASSET_NAME="${ASSET_NAME##*/}"
  ARCHIVE="$TMP_DIR/${INDEX}_${ASSET_NAME:-asset}"
  EXTRACT_DIR="$TMP_DIR/extract_$INDEX"
  echo "Downloading $url"
  curl -fL --retry 3 --connect-timeout 30 -o "$ARCHIVE" "$url"
  extract_archive "$ARCHIVE" "$EXTRACT_DIR"
done <<< "$URLS"

# Flatten every shared library and executable out of the nested build/bin dirs
# so llama-server and its libggml-*/libcudart libraries sit together. Symlinks
# (-type l) are copied alongside regular files (-type f) so SONAME chains like
# libggml.so.1 -> libggml.so.1.2.0 stay intact in $DEST; dropping them makes
# ld.so resolve against incompatible system libraries and crash llama-server.
# --- flatten-extracted begin (tests/test_runtime.py executes this block) ---
find "$TMP_DIR" -path "$TMP_DIR/extract_*" \( -type f -o -type l \) -print0 |
  while IFS= read -r -d '' src; do
    base="$(basename "$src")"
    case "$base" in
      *.so|*.so.*|*.dylib|*.dll|*.metal)
        rm -f "$DEST/$base"
        if [[ -L "$src" ]]; then
          cp -P "$src" "$DEST/$base"
        else
          cp -f "$src" "$DEST/$base"
        fi
        ;;
      *.exe)
        # Upstream Windows .zip entries carry Unix mode 0o0 (extracted as
        # 0o644), so never gate *.exe on the exec bit; copy unconditionally
        # like the *.dll case and restore the exec bit on regular files.
        rm -f "$DEST/$base"
        if [[ -L "$src" ]]; then
          cp -P "$src" "$DEST/$base"
        else
          cp -f "$src" "$DEST/$base"
          chmod +x "$DEST/$base"
        fi
        ;;
      *)
        # Executables: regular files with an exec bit plus working symlinks.
        # Broken symlinks are skipped, never copied or chmod'ed.
        if [[ -x "$src" ]]; then
          rm -f "$DEST/$base"
          cp -P "$src" "$DEST/$base"
        fi
        ;;
    esac
  done
# --- flatten-extracted end ---

LLAMA_BIN="$DEST/llama-server"
if [[ ! -f "$LLAMA_BIN" && -f "$LLAMA_BIN.exe" ]]; then
  LLAMA_BIN="$LLAMA_BIN.exe"
fi
if [[ ! -f "$LLAMA_BIN" ]]; then
  echo "llama-server was not found in $DEST after extraction" >&2
  exit 1
fi
# chmod +x only on regular files; a symlinked llama-server already has an
# executable target and broken symlinks must not be chmod'ed.
if [[ ! -L "$LLAMA_BIN" ]]; then
  chmod +x "$LLAMA_BIN"
fi

BIN_DIR="$(cd "$(dirname "$LLAMA_BIN")" && pwd)"
case "$(uname -s)" in
  Darwin)
    export DYLD_LIBRARY_PATH="$BIN_DIR${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}" ;;
  *)
    export LD_LIBRARY_PATH="$BIN_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ;;
esac

echo "Verifying $LLAMA_BIN --version"
"$LLAMA_BIN" --version
echo "Verifying $LLAMA_BIN --list-devices"
"$LLAMA_BIN" --list-devices
echo "llama-server installed: $LLAMA_BIN (backend: $BACKEND)"
