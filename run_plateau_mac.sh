#!/usr/bin/env bash
# run_plateau_mac.sh — run LFM2.5-8B-A1B + Plateau RNN + QLoRA on Apple Silicon.
#
# The Plateau branch is NOT representable in GGUF, so this path uses PyTorch on
# MPS with the merged FP16 weights (~16.6 GB) + plateau_state.pt (0.9 GB).
# Recommended: M-series Mac with >= 24 GB unified memory.
#
#   ./run_plateau_mac.sh --check              prerequisites only
#   ./run_plateau_mac.sh                      setup + interactive chat (MPS)
#   ./run_plateau_mac.sh --prompt "..."       single prompt
#   ./run_plateau_mac.sh --adapter            use 22 MB adapter + base instead of merged
#
# Layout: ~/models/lfm25-plateau/. Override with LFM_DIR=/path.
set -euo pipefail

REPO="${LFM_REPO:-dionaditya/lfm25-8b-a1b-plateau-qlora-beatsprom}"
DIR="${LFM_DIR:-$HOME/models/lfm25-plateau}"
HERE="$(cd "$(dirname "$0")" && pwd)"
VENV="$HERE/.venv"
USE_ADAPTER=0
PROMPT=""
CHECK_ONLY=0

while [ $# -gt 0 ]; do
  case "$1" in
    --prompt) PROMPT="${2:?--prompt needs text}"; shift 2 ;;
    --adapter) USE_ADAPTER=1; shift ;;
    --check) CHECK_ONLY=1; shift ;;
    -h|--help) sed -n '2,15p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

info() { printf '==> %s\n' "$*"; }
warn() { printf '==> WARNING: %s\n' "$*" >&2; }

[ "$(uname -s)" = "Darwin" ] || { echo "This script targets macOS." >&2; exit 2; }

if [ "$CHECK_ONLY" = "1" ]; then
  python3 --version
  /usr/sbin/sysctl -n hw.memsize | awk '{printf "RAM: %.0f GB\n", $1/1073741824}'
  echo "wired_limit_mb: $(/usr/sbin/sysctl -n iogpu.wired_limit_mb 2>/dev/null || echo unknown)"
  command -v python3 || true
  exit 0
fi

if [ ! -x "$VENV/bin/python" ]; then
  info "creating venv $VENV"
  python3 -m venv "$VENV"
  "$VENV/bin/python" -m pip install -q --upgrade pip
  "$VENV/bin/python" -m pip install -q torch "transformers==5.27.1" \
    peft accelerate sentencepiece huggingface_hub
fi

RAM_GB=$(/usr/sbin/sysctl -n hw.memsize | awk '{printf "%d", $1/1073741824}')
WIRED=$(/usr/sbin/sysctl -n iogpu.wired_limit_mb 2>/dev/null || echo 0)
if [ "$RAM_GB" -ge 24 ] && [ "${WIRED:-0}" -le 19000 ]; then
  warn "24 GB Mac: fp16 weights + Plateau need ~19 GB GPU-wired memory."
  warn "Raise it in another terminal before chatting:  sudo sysctl iogpu.wired_limit_mb=20480"
fi

if [ "$USE_ADAPTER" = "1" ]; then
  info "downloading adapter + plateau_state (~950 MB) and base weights (~17 GB) on demand"
  PATTERNS='["adapter_config.json","adapter_model.safetensors","plateau_state.pt","plateau_config.json","tokenizer.json","tokenizer_config.json","chat_template.jinja"]'
  "$VENV/bin/python" - "$REPO" "$DIR" "$PATTERNS" <<'PY'
import json, sys
from huggingface_hub import snapshot_download
repo, dir_, patterns = sys.argv[1], sys.argv[2], json.loads(sys.argv[3])
print(snapshot_download(repo, local_dir=dir_, allow_patterns=patterns))
PY
  MODEL_ARGS=(--adapter-dir "$DIR" --model-id LiquidAI/LFM2.5-8B-A1B)
else
  if [ ! -f "$DIR/merged/plateau_state.pt" ]; then
    info "downloading merged/ from $REPO (~16.6 GB, resumable)"
    "$VENV/bin/python" - "$REPO" "$DIR" <<'PY'
import sys
from huggingface_hub import snapshot_download
repo, dir_ = sys.argv[1], sys.argv[2]
print(snapshot_download(repo, local_dir=dir_, allow_patterns=["merged/*"]))
PY
  fi
  MODEL_ARGS=(--merged-dir "$DIR/merged")
fi

if [ -n "$PROMPT" ]; then
  exec "$VENV/bin/python" "$HERE/chat_plateau.py" --device mps "${MODEL_ARGS[@]}" --prompt "$PROMPT"
else
  exec "$VENV/bin/python" "$HERE/chat_plateau.py" --device mps "${MODEL_ARGS[@]}"
fi
