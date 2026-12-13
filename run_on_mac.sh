#!/usr/bin/env bash
# run_on_mac.sh — download and run the LFM2.5-8B-A1B QLoRA fine-tune on macOS.
#
# Artefacts live on a public Hugging Face repo:
#     https://huggingface.co/dionaditya/lfm25-8b-a1b-qlora-cot-code
#
# No token is needed. One is used if present (rate limits, or if the repo is
# ever made private again).
#
# The script checks the toolchain, fetches the smallest useful quant
# (Q4_K_M, 4.9 GiB), verifies its sha256 and its GGUF header, then starts either
# an interactive chat or an [OI]-compatible server. Context defaults to 32k and
# sampling to the LFM2.5 card's recommendation (temp 0.2 / top_k 80 / rep 1.05).
#
#   ./run_on_mac.sh                    # download if needed, then chat
#   ./run_on_mac.sh --serve            # OpenAI-compatible server on :8080
#   ./run_on_mac.sh --check            # prerequisites + what the Hub has, exit
#   ./run_on_mac.sh --wait 300         # poll every 5 min until upload appears
#   ./run_on_mac.sh --quant Q6_K       # another quant, if one was built
#   ./run_on_mac.sh --file ~/x.gguf    # use a GGUF you already have
#   ./run_on_mac.sh --prompt "..."     # single turn, print and exit
#
# Exit codes
#   0 ok · 2 usage · 3 not authorised · 4 not on the Hub yet
#   5 requested quant missing · 6 download/verify failed · 7 missing dependency
set -uo pipefail

REPO="${LFM_REPO:-dionaditya/lfm25-8b-a1b-qlora-cot-code}"
HUB="${LFM_HUB:-https://huggingface.co}"
QUANT="Q4_K_M"
DIR="$HOME/models/lfm25-ft"
PORT=8080
# 32k is the practical ceiling for this adapter: it was trained at 2048 and
# 8k-16k is already extrapolation. The base declares 128k and KV is cheap
# (12 KiB/token here - only 6 of 24 layers are full_attention), but quality
# degrades well before the window does. Raise with --ctx if you must.
CTX=32768
# Sampling defaults from the LFM2.5 model card. llama.cpp ships temp 0.8 /
# top_k 40 / rep 1.0, which sends this reasoning model into long  thinking
# rambles that never reach the answer.
TEMP=0.2
TOP_K=80
REP_PENALTY=1.05
MODE="chat"          # chat | serve | check
WAIT=0
NO_DOWNLOAD=0
YES=0
LOCAL_FILE=""
PROMPT=""

if [ -t 1 ] && [ -z "${NO_COLOR:-}" ]; then
  C_OK=$'\033[32m'; C_ERR=$'\033[31m'; C_WARN=$'\033[33m'; C_DIM=$'\033[2m'; C_END=$'\033[0m'
else
  C_OK=""; C_ERR=""; C_WARN=""; C_DIM=""; C_END=""
fi

info() { printf '%s==>%s %s\n' "$C_OK" "$C_END" "$*"; }
warn() { printf '%s==>%s %s\n' "$C_WARN" "$C_END" "$*" >&2; }
err()  { printf '%s==>%s %s\n' "$C_ERR" "$C_END" "$*" >&2; }
dim()  { printf '%s    %s%s\n' "$C_DIM" "$*" "$C_END"; }

die() {
  local code="$1"; shift
  err "$*"
  exit "$code"
}

usage() {
  sed -n '2,/^set -uo/{/^set -uo/d;p}' "$0" | sed 's/^# \{0,1\}//'
  exit 0
}

# --------------------------------------------------------------------- args --
while [ $# -gt 0 ]; do
  case "$1" in
    --quant|--quantisation)
      [ $# -ge 2 ] || die 2 "--quant needs a value (e.g. Q4_K_M)"
      QUANT="$2"; shift 2 ;;
    --dir)
      [ $# -ge 2 ] || die 2 "--dir needs a path"
      DIR="$2"; shift 2 ;;
    --file)
      [ $# -ge 2 ] || die 2 "--file needs a path"
      LOCAL_FILE="$2"; shift 2 ;;
    --serve)      MODE="serve"; shift ;;
    --check)      MODE="check"; shift ;;
    --wait)
      if [ $# -ge 2 ] && [ "${2#-}" = "$2" ]; then WAIT="$2"; shift 2; else WAIT=60; shift; fi ;;
    --port)
      [ $# -ge 2 ] || die 2 "--port needs a number"
      PORT="$2"; shift 2 ;;
    --ctx)
      [ $# -ge 2 ] || die 2 "--ctx needs a number"
      CTX="$2"; shift 2 ;;
    --prompt)
      [ $# -ge 2 ] || die 2 "--prompt needs text"
      PROMPT="$2"; shift 2 ;;
    --no-download) NO_DOWNLOAD=1; shift ;;
    -y|--yes)      YES=1; shift ;;
    -h|--help)     usage ;;
    *) die 2 "unknown option: $1 (try --help)" ;;
  esac
done

for _v in "$PORT" "$CTX" "$WAIT"; do
  case "$_v" in
    ''|*[!0-9]*) die 2 "numeric value expected, got '$_v'" ;;
  esac
done

# ------------------------------------------------------------------ helpers --
hf_token() {
  if [ -n "${HF_TOKEN:-}" ]; then printf '%s' "$HF_TOKEN"; return 0; fi
  if [ -n "${HUGGING_FACE_HUB_TOKEN:-}" ]; then printf '%s' "$HUGGING_FACE_HUB_TOKEN"; return 0; fi
  local f
  if [ -n "${HF_HOME:-}" ] && [ -s "$HF_HOME/token" ]; then tr -d '\n' < "$HF_HOME/token"; return 0; fi
  for f in "$HOME/.cache/huggingface/token" "$HOME/.huggingface/token"; do
    if [ -s "$f" ]; then tr -d '\n' < "$f"; return 0; fi
  done
  return 0
}

hf_cli() {
  if command -v hf >/dev/null 2>&1; then echo "hf"
  elif command -v huggingface-cli >/dev/null 2>&1; then echo "huggingface-cli"
  else echo ""; fi
}

sha256_of() {
  if command -v shasum >/dev/null 2>&1; then shasum -a 256 "$1" | awk '{print $1}'
  elif command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | awk '{print $1}'
  else echo ""; fi
}

human_size() {
  # bytes -> "5.2 GB" (decimal, like the Hub)
  awk -v b="$1" 'BEGIN{ split("B KB MB GB TB",u," "); i=1;
    while (b>=1000 && i<5) { b/=1000; i++ }
    printf (i==1 ? "%d %s\n" : "%.1f %s\n"), b, u[i] }'
}

gguf_name() {
  case "$1" in
    f16|F16|fp16|FP16) echo "lfm25-ft-f16.gguf" ;;
    *)                 echo "lfm25-ft-$1.gguf" ;;
  esac
}

# ------------------------------------------------------------ api: file list --
API_BODY=""
api_files() {
  # Sets API_FILES (newline separated) and API_CODE (http status).
  local tok tmp code
  tok="$(hf_token)"
  tmp="$(mktemp "${TMPDIR:-/tmp}/lfm_api.XXXXXX")"
  if [ -n "$tok" ]; then
    code="$(curl -sS -o "$tmp" -w '%{http_code}' -m 45 \
      -H "Authorization: Bearer $tok" \
      "$HUB/api/models/$REPO" 2>/dev/null)"
  else
    code="$(curl -sS -o "$tmp" -w '%{http_code}' -m 45 \
      "$HUB/api/models/$REPO" 2>/dev/null)"
  fi
  code="${code:-000}"
  API_CODE="$code"
  if [ "$code" = "200" ]; then
    API_FILES="$(tr ',' '\n' < "$tmp" | grep -o '"rfilename"[[:space:]]*:[[:space:]]*"[^"]*"' \
                 | sed 's/.*"\([^"]*\)"$/\1/')"
  else
    API_FILES=""
  fi
  rm -f "$tmp"
}

ensure_token() {
  local tok cli
  tok="$(hf_token)"
  if [ -n "$tok" ]; then
    export HF_TOKEN="$tok"
    return 0
  fi
  cli="$(hf_cli)"
  if [ "$cli" = "hf" ] && "$cli" auth whoami >/dev/null 2>&1; then
    export HF_TOKEN="$("$cli" auth token 2>/dev/null || true)"
  fi
}

auth_help() {
  err "The Hub refused the request. This repo is public, so a token is not normally needed."
  dim "If you have one, set it:  export HF_TOKEN=hf_..."
  dim "otherwise check connectivity:  curl -sS $HUB/api/models/$REPO"
}

# ------------------------------------------------------------- prerequisites --
check_toolchain() {
  local missing=0
  if [ "$(uname -s)" != "Darwin" ] && [ -z "${LFM_ALLOW_NON_DARWIN:-}" ]; then
    die 7 "this script targets macOS (detected $(uname -s)); set LFM_ALLOW_NON_DARWIN=1 to override"
  fi
  if [ "$(uname -m)" = "x86_64" ]; then
    warn "Intel Mac detected — llama.cpp will run on CPU only, expect a few tok/s."
  fi

  if ! command -v brew >/dev/null 2>&1; then
    err "Homebrew is not installed: https://brew.sh"
    missing=1
  fi
  if ! command -v llama-cli >/dev/null 2>&1; then
    warn "llama.cpp not found on PATH."
    if [ "$YES" = "1" ] || [ "$MODE" = "check" ]; then
      dim "would run: brew install llama.cpp"
    else
      printf '    install it now with brew? [y/N] '
      local a; read -r a || a=""
      case "$a" in
        y|Y|yes|YES) brew install llama.cpp || die 7 "brew install llama.cpp failed" ;;
        *) die 7 "llama.cpp is required: brew install llama.cpp" ;;
      esac
    fi
    missing=1
  fi
  if [ -z "$(hf_cli)" ]; then
    warn "no Hugging Face CLI found (needed only for downloading)."
    dim "brew install huggingface-cli   # or pip install 'huggingface_hub[cli]'"
    missing=1
  fi
  if ! command -v curl >/dev/null 2>&1; then
    err "curl is required but missing."
    missing=1
  fi
  [ "$missing" = "0" ]
}

ram_gb() {
  if command -v sysctl >/dev/null 2>&1 && sysctl -n hw.memsize >/dev/null 2>&1; then
    awk -v b="$(sysctl -n hw.memsize)" 'BEGIN{printf "%d", b/1000000000}'
  elif [ -r /proc/meminfo ]; then
    awk '/MemTotal/{printf "%d", $2*1024/1000000000}' /proc/meminfo
  else
    echo 0
  fi
}

# -------------------------------------------------------------- download/run --
MODEL_PATH=""

download_model() {
  local name="$1" target="$DIR/gguf/$1" url sha_url
  mkdir -p "$DIR/gguf" || die 6 "cannot create $DIR/gguf"

  if [ -s "$target" ]; then
    info "already downloaded: $target ($(human_size "$(wc -c < "$target" | tr -d ' ')"))"
  else
    url="$HUB/$REPO/resolve/main/gguf/$name"
    local cli; cli="$(hf_cli)"
    info "downloading gguf/$name from the Hub"
    if [ -n "$cli" ] && [ "$cli" = "hf" ]; then
      HF_TOKEN="$(hf_token)" "$cli" download "$REPO" "gguf/$name" --local-dir "$DIR" \
        || die 6 "hf download failed for gguf/$name"
    elif [ -n "$cli" ]; then
      HF_TOKEN="$(hf_token)" "$cli" download "$REPO" "gguf/$name" --local-dir "$DIR" \
        || die 6 "huggingface-cli download failed for gguf/$name"
    else
      # curl fallback: no hf CLI on this machine
      if [ -t 2 ]; then _q=""; else _q="-sS"; fi
      curl -fL $_q --retry 5 --retry-delay 5 -C - \
        -H "Authorization: Bearer $(hf_token)" \
        -o "$target.part" "$url" || die 6 "curl download failed: $url"
      mv "$target.part" "$target"
    fi
    [ -s "$target" ] || die 6 "download produced no file at $target"
  fi

  # --- integrity ------------------------------------------------------------
  local magic
  magic="$(head -c 4 "$target" 2>/dev/null)"
  [ "$magic" = "GGUF" ] || die 6 "$target is not a GGUF file (magic='$magic')"

  sha_url="$HUB/$REPO/resolve/main/gguf/$name.sha256"
  local want got
  want="$(curl -fsSL -m 30 -H "Authorization: Bearer $(hf_token)" "$sha_url" 2>/dev/null | awk '{print $1}' | head -1)"
  if [ -n "$want" ]; then
    info "verifying sha256"
    got="$(sha256_of "$target")"
    if [ -z "$got" ]; then
      warn "no shasum/sha256sum available — skipping hash check"
    elif [ "$got" != "$want" ]; then
      err "sha256 mismatch"
      dim "expected $want"
      dim "     got $got"
      rm -f "$target"
      die 6 "corrupt download removed; re-run to fetch again"
    else
      dim "sha256 ok ($got)"
    fi
  else
    warn "no .sha256 published for this file — hash check skipped"
  fi

  MODEL_PATH="$target"
}

# ------------------------------------------------------------------ run it --
probe_help() {
  local h
  h="$(llama-cli --help 2>&1 || true)"
  printf '%s' "$h"
}

# Sampling flags, emitted only for options this llama.cpp build actually has.
# llama.cpp ships temp 0.8 / top_k 40 / rep 1.0; on a reasoning model that
# rambles in  thinking those defaults never reach the answer. Liquid's card
# recommends temp 0.2 / top_k 80 / repetition_penalty 1.05 for LFM2.5.
sampling_flags() {
  local help="$1" out=""
  case "$help" in *"--repeat-penalty"*) out="$out --repeat-penalty $REP_PENALTY" ;; esac
  case "$help" in *"--top-k"*)          out="$out --top-k $TOP_K" ;; esac
  case "$help" in *"--temp,"*|*"--temp "*) out="$out --temp $TEMP" ;; esac
  printf '%s' "$out"
}

run_chat() {
  local help conv="" ngl="" fa="" single="" samp=""
  help="$(probe_help)"
  # llama.cpp renamed the conversation flags: -cnv disappeared, -no-cnv became
  # -st/--single-turn. Probe instead of assuming.
  case "$help" in *"-ngl"*) ngl="-ngl 99" ;; esac
  case "$help" in *"-fa,"*|*"-fa "*) fa="-fa on" ;; esac
  samp="$(sampling_flags "$help")"

  # Single-turn ONLY for --prompt. Applying it to interactive chat makes
  # llama-cli answer once and exit, which is not a chat.
  if [ -n "$PROMPT" ]; then
    case "$help" in *"-no-cnv"*) single="-no-cnv" ;; *"-st,"*) single="-st" ;; esac
  else
    case "$help" in *"-cnv"*) conv="-cnv" ;; esac
  fi

  info "chatting with $(basename "$MODEL_PATH")"
  dim "flags: ${ngl:-} ${fa:-} ${conv:-} ${single:-}"
  dim "sampling: temp $TEMP, top_k $TOP_K, repeat_penalty $REP_PENALTY"
  dim "type /exit or Ctrl+C to stop"
  echo
  # shellcheck disable=SC2086
  if [ -n "$PROMPT" ]; then
    exec llama-cli -m "$MODEL_PATH" -c "$CTX" $ngl $fa $conv $single $samp -p "$PROMPT"
  else
    exec llama-cli -m "$MODEL_PATH" -c "$CTX" $ngl $fa $conv $samp
  fi
}

run_server() {
  local help ngl="" fa="" jinja="" samp=""
  help="$(llama-server --help 2>&1 || true)"
  case "$help" in *"-ngl"*) ngl="-ngl 99" ;; esac
  case "$help" in *"-fa,"*|*"-fa "*) fa="-fa on" ;; esac
  case "$help" in *"--jinja"*) jinja="--jinja" ;; esac
  samp="$(sampling_flags "$help")"

  info "serving on http://127.0.0.1:$PORT  ([OI]-compatible: /v1)"
  dim "stop with ctrl-c"
  dim "sampling: temp $TEMP, top_k $TOP_K, repeat_penalty $REP_PENALTY"
  echo
  dim "curl -s http://127.0.0.1:$PORT/v1/chat/completions \\"
  dim "  -H 'Content-Type: application/json' \\"
  dim "  -d '{\"model\":\"lfm25\",\"messages\":[{\"role\":\"user\",\"content\":\"reverse a string in python\"}]}'"
  echo
  # shellcheck disable=SC2086
  exec llama-server -m "$MODEL_PATH" -c "$CTX" $ngl $fa $jinja $samp \
       --host 127.0.0.1 --port "$PORT"
}

# --------------------------------------------------------------------- main --
echo "${C_DIM}LFM2.5-8B-A1B QLoRA — $REPO${C_END}"

check_toolchain || true

if [ -n "$LOCAL_FILE" ]; then
  [ -s "$LOCAL_FILE" ] || die 5 "no such file: $LOCAL_FILE"
  MODEL_PATH="$LOCAL_FILE"
else
  NAME="$(gguf_name "$QUANT")"
  ensure_token

  while :; do
    api_files
    case "$API_CODE" in
      200) : ;;
      401|403)
        if [ -n "${HF_TOKEN:-}" ]; then
          die 3 "the Hub rejected your token (HTTP $API_CODE) — check 'hf auth whoami'"
        fi
        err "the Hub refused anonymous access (HTTP $API_CODE)."
        dim "this repo is public, so that is unexpected — try again, or set HF_TOKEN."
        die 3 "not authorised (HTTP $API_CODE)" ;;
      404)    ;;
      *)      warn "Hub API returned HTTP $API_CODE; will try the download anyway" ;;
    esac

    if [ "$API_CODE" = "200" ] && [ -n "$API_FILES" ]; then
      if printf '%s\n' "$API_FILES" | grep -qx "gguf/$NAME"; then
        info "Hub has gguf/$NAME"
        break
      fi
      warn "gguf/$NAME is not on the Hub yet."
      if printf '%s\n' "$API_FILES" | grep -q '^gguf/'; then
        dim "available:"
        printf '%s\n' "$API_FILES" | grep '^gguf/' | sed 's/^/      /'
      else
        dim "the repo exists but contains no gguf/ directory yet"
      fi
    else
      warn "repo $REPO is not reachable (HTTP $API_CODE) — the upload has not run yet."
    fi

    if [ "$MODE" = "check" ]; then
      echo
      info "check summary"
      dim "repo        $REPO"
      dim "quant       $QUANT -> gguf/$NAME"
      dim "target      $DIR/gguf/$NAME"
      dim "llama-cli   $(command -v llama-cli || echo 'MISSING')"
      _hf="$(hf_cli)"; dim "hf cli      ${_hf:-MISSING}"
      dim "ram         $(ram_gb) GB"
      exit 4
    fi

    if [ "$WAIT" -gt 0 ] 2>/dev/null; then
      dim "waiting ${WAIT}s for the upload (ctrl-c to stop)"
      sleep "$WAIT"
      continue
    fi

    # Try the F16 fallback before giving up.
    if printf '%s\n' "$API_FILES" | grep -qx "gguf/lfm25-ft-f16.gguf"; then
      echo
      warn "only the F16 GGUF is there ($(human_size 16900000000)). Quantise it locally:"
      dim "llama-quantize $DIR/gguf/lfm25-ft-f16.gguf $DIR/gguf/$NAME $QUANT"
      dim "./run_on_mac.sh --quant f16    # or just run the F16 (needs ~32 GB RAM)"
    fi
    die 4 "gguf/$NAME not available yet — re-run with --wait 300 to poll"
  done

  if [ "$NO_DOWNLOAD" = "1" ]; then
    [ -s "$DIR/gguf/$NAME" ] || die 5 "--no-download given but $DIR/gguf/$NAME is missing"
    MODEL_PATH="$DIR/gguf/$NAME"
    [ "$(head -c 4 "$MODEL_PATH")" = "GGUF" ] || die 6 "$MODEL_PATH is not a GGUF file"
  else
    download_model "$NAME"
  fi

  if [ "$MODE" = "check" ]; then
    info "ready: $MODEL_PATH"
    exit 0
  fi
fi

command -v llama-cli >/dev/null 2>&1 || die 7 "llama-cli not found: brew install llama.cpp"

# crude RAM sanity check — decode needs the weights plus ~1-2 GB of context
need_gb=$(( ($(wc -c < "$MODEL_PATH" | tr -d ' ') + 1000000000) / 1000000000 + 2 ))
have_gb="$(ram_gb)"
if [ "$have_gb" -gt 0 ] && [ "$need_gb" -gt "$have_gb" ]; then
  warn "model needs ~${need_gb} GB resident, this Mac has ${have_gb} GB — expect swapping"
  dim "consider --quant Q4_K_M (5.2 GB) instead"
fi

case "$MODE" in
  serve) run_server ;;
  *)     run_chat ;;
esac
