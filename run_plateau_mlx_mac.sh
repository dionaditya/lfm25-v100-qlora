#!/usr/bin/env bash
# run_plateau_mlx_mac.sh — 4-bit MLX build of LFM2.5-8B-A1B Plateau for Apple Silicon.
#
# Downloads the merged HF checkpoint (~16.6 GB) + plateau_state.safetensors
# (0.9 GB), streams it into a ~6 GB 4-bit MLX directory, then chats with
# mlx-lm. Conversion runs layer by layer so it fits a 24 GB Mac.
#
#   ./run_plateau_mlx_mac.sh --check
#   ./run_plateau_mlx_mac.sh                         # setup, convert, chat
#   ./run_plateau_mlx_mac.sh --prompt "..."
#   ./run_plateau_mlx_mac.sh --reconvert             # force re-conversion
#
# Layout: ~/models/lfm25-plateau-mlx/{merged,mlx-q4,plateau_state.safetensors}
set -euo pipefail

REPO="${LFM_REPO:-dionaditya/lfm25-8b-a1b-plateau-qlora-beatsprom}"
DIR="${LFM_DIR:-$HOME/models/lfm25-plateau-mlx}"
HERE="$(cd "$(dirname "$0")" && pwd)"
VENV="$HERE/.venv-mlx"
PROMPT=""
RECONVERT=0
CHECK_ONLY=0
BITS="${LFM_BITS:-4}"

while [ $# -gt 0 ]; do
  case "$1" in
    --prompt) PROMPT="${2:?--prompt needs text}"; shift 2 ;;
    --reconvert) RECONVERT=1; shift ;;
    --bits) BITS="${2:?--bits needs a number}"; shift 2 ;;
    --check) CHECK_ONLY=1; shift ;;
    -h|--help) sed -n '2,15p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

info() { printf '==> %s\n' "$*"; }

[ "$(uname -s)" = "Darwin" ] || { echo "This script targets macOS (Apple Silicon)." >&2; exit 2; }

if [ "$CHECK_ONLY" = "1" ]; then
  python3 --version
  /usr/sbin/sysctl -n hw.memsize | awk '{printf "RAM: %.0f GB\n", $1/1073741824}'
  echo "python: $(command -v python3)"
  exit 0
fi

if [ ! -x "$VENV/bin/python" ]; then
  info "creating MLX venv $VENV"
  python3 -m venv "$VENV"
  "$VENV/bin/python" -m pip install -q --upgrade pip
  "$VENV/bin/python" -m pip install -q "mlx[cpu]" mlx-lm safetensors huggingface_hub
fi

MLX_OUT="$DIR/mlx-q$BITS"
if [ "$RECONVERT" = "1" ] && [ -d "$MLX_OUT" ]; then
  info "removing old $MLX_OUT"
  rm -rf "$MLX_OUT"
fi

# ---- download merged weights + plateau state (only what is needed) --------
if [ ! -f "$DIR/merged/model.safetensors.index.json" ] || [ ! -f "$DIR/plateau_state.safetensors" ]; then
  info "downloading merged checkpoint + plateau_state.safetensors (~17.5 GB, resumable)"
  "$VENV/bin/python" - "$REPO" "$DIR" <<'PY'
import sys
from huggingface_hub import snapshot_download
repo, dir_ = sys.argv[1], sys.argv[2]
print(snapshot_download(
    repo,
    local_dir=dir_,
    allow_patterns=[
        "merged/config.json",
        "merged/model*.safetensors",
        "merged/tokenizer.json",
        "merged/tokenizer_config.json",
        "merged/chat_template.jinja",
        "merged/generation_config.json",
        "plateau_state.safetensors",
    ],
))
PY
fi

# ---- stream-convert to 4-bit MLX -------------------------------------------
if [ ! -f "$MLX_OUT/config.json" ]; then
  info "converting to $BITS-bit MLX (layer by layer, ~1-2 GB RAM)"
  "$VENV/bin/python" "$HERE/convert_plateau_mlx.py" \
    --merged-dir "$DIR/merged" \
    --plateau-state "$DIR/plateau_state.safetensors" \
    --out "$MLX_OUT" \
    --bits "$BITS"
  info "converted: $(du -sh "$MLX_OUT" | cut -f1)"
  info "you can delete $DIR/merged and $DIR/plateau_state.safetensors after this to free ~17 GB"
fi

# ---- run --------------------------------------------------------------------
if [ -n "$PROMPT" ]; then
  exec "$VENV/bin/python" "$HERE/run_plateau_mlx.py" --model-dir "$MLX_OUT" --prompt "$PROMPT"
else
  exec "$VENV/bin/python" "$HERE/run_plateau_mlx.py" --model-dir "$MLX_OUT" --chat
fi
