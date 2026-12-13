#!/usr/bin/env bash
# progress_reporter.sh — runs ON THE GPU BOX in tmux.
# Sends a Telegram progress line every 20 minutes until the finish chain ends.
set -uo pipefail
W=/home/riftuser/lfm25-v100-qlora
cd "$W"

for i in $(seq 1 40); do
  if grep -q "=== finish chain end ===" logs/finish.log 2>/dev/null; then
    $W/tg.sh "Finish chain ended. See logs/finish.log"
    exit 0
  fi

  step=$(grep -oE "[0-9]+/682" logs/train_run.log 2>/dev/null | tail -1)
  loss=$(grep -oE "'loss': '[0-9.]+'" logs/train_run.log 2>/dev/null | tail -1 | grep -oE "[0-9.]+")
  gpu=$(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader 2>/dev/null)
  stage=$(tail -1 logs/finish.log 2>/dev/null | cut -c12-)

  $W/tg.sh "PROGRESS $step | loss ${loss:-n/a} | GPU $gpu
stage: ${stage:-starting}"
  sleep 1200
done
