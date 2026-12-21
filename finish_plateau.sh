#!/usr/bin/env bash
# finish_plateau.sh — runs ON THE GPU BOX inside tmux.
# train -> merge -> HF upload -> verify -> Telegram -> terminate CloudRift.
set -uo pipefail

W="${W:-$HOME/lfm25-v100-qlora}"
LOG="$W/logs/finish_plateau.log"
REPO="${HF_REPO:-dionaditya/lfm25-8b-a1b-plateau-qlora-beatsprom}"
INSTANCE_ID="${INSTANCE_ID:-1ddc6fe2-fd5e-11f1-86c8-6bcbfae675c7}"
KEY_FILE="$HOME/.rift_key"
mkdir -p "$W/logs"

say() { echo "$(date -u +%H:%M:%S) $*" | tee -a "$LOG"; }
tg() { "$W/tg.sh" "$*"; }

[ -s "$HOME/.hf_token" ] || { say "FATAL: ~/.hf_token missing"; exit 2; }
export HF_TOKEN="$(cat "$HOME/.hf_token")"
export HF_HOME="$W/.hf"
cd "$W"

say "=== plateau chain started (pid $$) ==="
TRAIN_STEPS="${TRAIN_STEPS:-400}"
EVAL_STEPS="${EVAL_STEPS:-100}"
SAVE_STEPS="${SAVE_STEPS:-100}"
tg "LFM2.5-8B-A1B Plateau RNN retrain STARTED
base: LiquidAI/LFM2.5-8B-A1B
datasets: 6 beatsprom suites, 6700 rows (6365 train / 335 valid)
V100 SXM3 32GB; ${TRAIN_STEPS} steps (~25 s/step, seq 2048); ETA ~3 h
box: 66.172.10.138 (CloudRift, \$0.278/h)"

# ---- periodic progress reporter -------------------------------------------
(
  while true; do
    sleep 1800
    grep -q "CHAIN_TRAIN_DONE" "$LOG" 2>/dev/null && break
    line=$(tr '\r' '\n' < logs/train.log 2>/dev/null | grep -oE "[0-9]+/[0-9]+ \[[^]]*\]" | tail -1)
    loss=$(tr '\r' '\n' < logs/train.log 2>/dev/null | grep -oE "'loss': '[0-9.]+'" | tail -1)
    vram=$(tr '\r' '\n' < logs/train.log 2>/dev/null | grep -oE "vram step=[0-9]+ alloc=[0-9.]+GiB[^$]*" | tail -1)
    [ -n "$line$loss" ] && tg "PROGRESS $(date -u +%H:%M) UTC
${line:-step ?}
${loss:-loss ?}
${vram:-}"
  done
) &
WATCHER=$!

# ---- 1. train --------------------------------------------------------------
say "starting training (${TRAIN_STEPS} steps, eval every ${EVAL_STEPS})"
OUT_DIR="$W/out/lfm25-qlora" \
MERGED_DIR="$W/out/lfm25-merged" \
MAX_SEQ_LEN=2048 MAX_STEPS="$TRAIN_STEPS" SAVE_STEPS="$SAVE_STEPS" EVAL_STEPS="$EVAL_STEPS" \
LOG_DIR="$W/logs" PLATEAU=1 \
  ./run_v100.sh train > logs/train_run.log 2>&1
train_rc=$?
say "TRAIN_EXIT=$train_rc"
echo "CHAIN_TRAIN_DONE" >> "$LOG"
kill $WATCHER 2>/dev/null || true

tr_loss=$(grep -oE "'train_loss': '[0-9.]+'" logs/train_run.log | tail -1)
eval_loss=$(grep -oE "'eval_loss': '[0-9.]+'" logs/train_run.log | tail -1)
peak=$(grep -oE "peak VRAM: [0-9.]+ GiB" logs/train_run.log | tail -1)
tg "TRAINING FINISHED (rc=$train_rc)
${tr_loss:-no train_loss}
${eval_loss:-no eval_loss}
${peak:-}

Starting merge -> HF upload."
if [ "$train_rc" != "0" ]; then
  say "training failed, not merging/uploading/terminating"
  tg "TRAINING FAILED rc=$train_rc — instance still running for inspection."
  exit "$train_rc"
fi

# ---- 2. merge --------------------------------------------------------------
say "merging adapter -> FP16 on CPU"
PLATEAU=1 MAX_SEQ_LEN=2048 ./run_v100.sh merge > logs/merge_run.log 2>&1
merge_rc=$?
say "MERGE_EXIT=$merge_rc"
if [ "$merge_rc" != "0" ]; then
  tg "MERGE FAILED rc=$merge_rc — instance still running. Adapter is in out/lfm25-qlora."
  exit "$merge_rc"
fi

# ---- 3. upload to HF -------------------------------------------------------
say "uploading to HF: $REPO"
HF_REPO="$REPO" HF_PRIVATE=0 \
ADAPTER_DIR="$W/out/lfm25-qlora" MERGED_DIR="$W/out/lfm25-merged" \
  ./upload_hf.sh > logs/upload_out.log 2>&1
up_rc=$?
say "UPLOAD_EXIT=$up_rc"

# ---- 4. verify on Hub ------------------------------------------------------
ok=0
for i in $(seq 1 10); do
  files=$("$W/.venv/bin/python" - "$REPO" <<'PY'
import json, sys, urllib.request
repo=sys.argv[1]
try:
    d=json.load(urllib.request.urlopen(f"https://huggingface.co/api/models/{repo}", timeout=40))
    print(" ".join(s["rfilename"] for s in d.get("siblings", [])))
except Exception as e:
    print("ERR", e)
PY
)
  if echo "$files" | grep -q "adapter_model.safetensors" && echo "$files" | grep -q "plateau_state.pt"; then
    ok=1
    say "VERIFIED: $(echo $files | wc -w) files on Hub"
    break
  fi
  say "  not visible yet ($i): $(echo "$files" | head -c 160)"
  sleep 30
done

if [ "$ok" = "1" ]; then
  tg "UPLOAD VERIFIED on Hugging Face
https://huggingface.co/$REPO
adapter + plateau_state.pt (+ merged/ if uploaded)
Code: https://github.com/dionaditya/lfm25-v100-qlora
Terminating GPU instance now."
  say "terminating $INSTANCE_ID"
  curl -sS -m 60 -X POST \
    -H "X-API-KEY: $(cat "$KEY_FILE")" -H 'Content-Type: application/json' \
    -d "{\"version\":\"~upcoming\",\"data\":{\"selector\":{\"ById\":[\"$INSTANCE_ID\"]}}}" \
    https://api.cloudrift.ai/api/v1/instances/terminate | head -c 300 | tee -a "$LOG"
  say "TERMINATE REQUEST SENT"
  tg "CLOUDRIFT INSTANCE TERMINATED
$INSTANCE_ID (V100 SXM3 32GB) — billing stopped.
Done."
else
  tg "WARNING: upload NOT verified on $REPO — instance still RUNNING. Check logs on box."
fi
say "=== plateau chain end ==="
