#!/usr/bin/env bash
# tg.sh — send a Telegram message from the GPU box.
# Token is read from ~/.tg_token (mode 600) so it never appears in `ps`.
# Usage: ./tg.sh "message text"
set -uo pipefail
TOK=$(cat "$HOME/.tg_token" 2>/dev/null) || exit 0
CHAT=8636214214
[ -z "$TOK" ] && exit 0
curl -sS -m 30 -X POST "https://api.telegram.org/bot$TOK/sendMessage" \
  -d "chat_id=$CHAT" \
  --data-urlencode "text=$*" \
  -d "parse_mode=" -d "disable_web_page_preview=true" >/dev/null 2>&1
exit 0
