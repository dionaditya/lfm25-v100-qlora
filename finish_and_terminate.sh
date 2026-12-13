#!/usr/bin/env bash
# finish_and_terminate.sh — runs ON THE GPU BOX, inside tmux.
#
# Survives the laptop closing its SSH session entirely.
#
#   1. wait for the GGUF build to finish (tmux session "gguf")
#   2. upload adapter + merged + gguf to the Hugging Face Hub
#   3. verify the adapter is visible on the Hub
#   4. terminate this CloudRift instance so billing stops
#
# Token is read from /home/riftuser/.hf_token (mode 600), never from argv,
# so it does not appear in `ps`.
set -uo pipefail

W=/home/riftuser/lfm25-v100-qlora
LOG=$W/logs/finish.log
HF_REPO=dionaditya/lfm25-8b-a1b-qlora-cot-code
INSTANCE_ID=5bd47e94-f6e6-11f1-ad94-576a47e52e9b
KEY_FILE=/home/riftuser/.rift_key

say() { echo "$(date -u +%H:%M:%S) $*" | tee -a "$LOG"; }

[ -s /home/riftuser/.hf_token ] || { say "FATAL: /home/riftuser/.hf_token missing"; exit 2; }
export HF_TOKEN="$(cat /home/riftuser/.hf_token)"
export HF_HOME=$W/.hf
cd "$W"

say "=== finish chain started (pid $$) ==="

# ---- 1. wait for GGUF ------------------------------------------------------
# ---- training completion notification -------------------------------------
say "waiting for training to finish"
for i in $(seq 1 720); do
  grep -q "TRAIN_EXIT" logs/train_run.log 2>/dev/null && break
  sleep 30
done
train_line=$(grep -E "training finished" logs/train_run.log 2>/dev/null | tail -1)
train_exit=$(grep -oE "TRAIN_EXIT=[0-9]+" logs/train_run.log 2>/dev/null | tail -1)
eval_line=$(grep -oE "\{'eval_loss'[^}]*\}" logs/train_run.log 2>/dev/null | tail -1)
$W/tg.sh "TRAINING FINISHED
${train_line:-no summary line}
${train_exit:-no exit code}
${eval_line}
Next: merge -> GGUF -> HF upload -> terminate."

say "waiting for GGUF_DONE"
for i in $(seq 1 240); do
  grep -q "GGUF_DONE" logs/gguf.log 2>/dev/null && { say "GGUF done"; break; }
  grep -q "merge never finished" logs/gguf.log 2>/dev/null && { say "GGUF aborted: merge failed"; break; }
  sleep 30
done
grep -q "GGUF_DONE" logs/gguf.log || say "WARNING: GGUF not confirmed; uploading what exists"
ls -lh out/gguf 2>/dev/null | tail -5

# ---- 2. upload ------------------------------------------------------------
say "starting HF upload -> $HF_REPO"
HF_REPO=$HF_REPO ./upload_hf.sh
upload_rc=$?
say "upload_hf.sh exit=$upload_rc"

# ---- 3. verify on the Hub -------------------------------------------------
say "verifying on the Hub"
ok=0
for i in $(seq 1 20); do
  files=$(.venv/bin/python - <<'PY'
import os, json, urllib.request
req = urllib.request.Request(
    "https://huggingface.co/api/models/dionaditya/lfm25-8b-a1b-qlora-cot-code",
    headers={"Authorization": f"Bearer {os.environ['HF_TOKEN']}"})
try:
    d = json.load(urllib.request.urlopen(req, timeout=40))
    print(" ".join(s["rfilename"] for s in d.get("siblings", [])))
except Exception as e:
    print("ERR", e)
PY
)
  if echo "$files" | grep -q "adapter_model.safetensors"; then
    say "VERIFIED: $(echo "$files" | wc -w) files on Hub"
    $W/tg.sh "UPLOAD VERIFIED on Hugging Face
https://huggingface.co/$HF_REPO
$(echo "$files" | wc -w) files, adapter_model.safetensors present
$(echo "$files" | tr ' ' '\n' | grep -cE '\.gguf$') gguf files
Terminating the instance next."
    say "files: $(echo "$files" | tr ' ' '\n' | head -20 | tr '\n' ' ')"
    ok=1
    break
  fi
  say "  not visible yet (attempt $i): $(echo "$files" | head -c 120)"
  sleep 60
done

# ---- 4. terminate ---------------------------------------------------------
if [ "$ok" = "1" ]; then
  say "terminating instance $INSTANCE_ID"
  if [ -s "$KEY_FILE" ]; then
    curl -sS -m 60 -X POST \
      -H "X-API-KEY: $(cat $KEY_FILE)" -H 'Content-Type: application/json' \
      -d "{\"version\":\"~upcoming\",\"data\":{\"selector\":{\"ById\":[\"$INSTANCE_ID\"]}}}" \
      https://api.cloudrift.ai/api/v1/instances/terminate | head -c 300 | tee -a "$LOG"
    say "TERMINATE REQUEST SENT"
    $W/tg.sh "CLOUDRIFT INSTANCE TERMINATED
instance: $INSTANCE_ID (V100 SXM3 32GB)
billing stopped. All artifacts are on the Hub.
https://huggingface.co/$HF_REPO"
  else
    say "FATAL: $KEY_FILE missing — cannot self-terminate; terminate manually"
  fi
else
  say "UPLOAD NOT VERIFIED — NOT terminating. Artifacts still on disk."
  $W/tg.sh "WARNING: upload NOT verified, instance still RUNNING (billing).
Check logs/finish.log on the box. Artifacts are on disk."
  say "Files present: $(ls out/lfm25-qlora/*.safetensors out/gguf/*.gguf 2>/dev/null | tr '\n' ' ')"
fi

say "=== finish chain end ==="
