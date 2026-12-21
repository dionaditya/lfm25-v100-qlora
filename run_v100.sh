#!/usr/bin/env bash
# =============================================================================
#  run_v100.sh — end-to-end QLoRA pipeline for LiquidAI/LFM2.5-8B-A1B
#                on an NVIDIA V100 (SM 7.0) over SSH + tmux
#
#  Target box: V100 SXM3 32GB / 4 vCPU / 83 GB RAM / 650 GB disk
#              (CloudRift v100-5-85-800-generic.1, $0.2784/h)
#
#  WHY 32GB AND NOT 16GB
#    LFM2.5-8B-A1B keeps its 32 experts as one 3-D nn.Parameter per layer
#    (experts.gate_up_proj [32,2*1792,2048], experts.down_proj
#    [32,2048,1792]). bitsandbytes only quantizes nn.Linear, so those
#    7.75B expert params stay fp16 = 14.44 GiB no matter what
#    BitsAndBytesConfig says. On a 16 GB card the 4-bit load dies during
#    the safetensors->module CONVERSION step (torch.cat of the expert
#    tensors OOMs at ~15.5 GiB). 32 GB holds 14.44 GiB of fp16 experts
#    plus 0.73 GiB of 4-bit dense/attn/conv with room for activations.
#
#  Stages
#    doctor   print GPU / driver / disk / RAM facts and sanity-check the box
#    setup    apt deps + python venv + pinned pip install + import/4-bit checks
#    data     build train.jsonl / valid.jsonl from the 18 HF datasets
#    train    QLoRA SFT (fp16, 4-bit NF4, SDPA, paged_adamw_8bit)
#    merge    merge the adapter into an FP16 model on CPU
#    all      setup -> data -> train -> merge
#
#  Typical session (run these on your laptop):
#
#    ssh riftuser@66.172.10.138
#    tmux new -s qlora
#    cd ~/lfm25-v100-qlora && ./run_v100.sh all 2>&1 | tee logs/run_$(date +%F_%H%M).log
#    #   Ctrl-b then d            <- detach; training keeps running
#    #   tmux attach -t qlora     <- re-attach later
#    #   tmux ls                  <- list sessions
#
#  Budget-sized run (fits a ~$2.40 balance, ~4-5 h):
#
#    EPOCHS=1 MAX_SEQ_LEN=2048 LIMIT_SCALE=0.5 ./run_v100.sh all
#
#  Monitoring from a second SSH session:
#
#    watch -n 2 nvidia-smi
#    tail -f ~/lfm25-v100-qlora/logs/train.log
#    grep -E "loss|vram" ~/lfm25-v100-qlora/logs/train.log | tail -40
#    nvidia-smi --query-gpu=utilization.gpu,memory.used,temperature.gpu \
#               --format=csv -l 5
#
#  Copy results back:
#
#    rsync -avP riftuser@66.172.10.138:~/lfm25-v100-qlora/out/ ./out/
# =============================================================================

set -Eeuo pipefail

# --------------------------------------------------------------------------- #
# Configuration (override with environment variables)
# --------------------------------------------------------------------------- #
WORKDIR="${WORKDIR:-$HOME/lfm25-v100-qlora}"
VENV="${VENV:-$WORKDIR/.venv}"
DATA_DIR="${DATA_DIR:-$WORKDIR/data}"
OUT_DIR="${OUT_DIR:-$WORKDIR/out/lfm25-qlora}"
MERGED_DIR="${MERGED_DIR:-$WORKDIR/out/lfm25-merged}"
LOG_DIR="${LOG_DIR:-$WORKDIR/logs}"

MODEL_ID="${MODEL_ID:-LiquidAI/LFM2.5-8B-A1B}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-4096}"       # 6144 is the practical ceiling on 16 GB
MAX_THINK_TOKENS="${MAX_THINK_TOKENS:-384}"
BATCH_SIZE="${BATCH_SIZE:-1}"
GRAD_ACCUM="${GRAD_ACCUM:-8}"
EPOCHS="${EPOCHS:-2}"
LR="${LR:-1.5e-5}"
LORA_R="${LORA_R:-16}"
LORA_ALPHA="${LORA_ALPHA:-32}"
MAX_STEPS="${MAX_STEPS:--1}"             # >0 for a smoke run
LIMIT_SCALE="${LIMIT_SCALE:-1.0}"        # <1 shrinks every dataset (smoke data)
ONLY_KEYS="${ONLY_KEYS:-}"               # space-separated dataset keys (empty = all)
PLATEAU="${PLATEAU:-0}"                  # 1 = graft fp32 Plateau RNN branch + train it
HOLD_BIAS="${HOLD_BIAS:-4.0}"
RESET_BIAS="${RESET_BIAS:--2.0}"
CAND_STD="${CAND_STD:-2e-3}"
H_SCALE_INIT="${H_SCALE_INIT:-0.1}"
SAVE_STEPS="${SAVE_STEPS:-200}"
EVAL_STEPS="${EVAL_STEPS:-200}"
EXTRA_JSONL="${EXTRA_JSONL:-}"

# Torch built for CUDA 12.6 — still ships sm_70 (Volta) kernels.
# Do NOT jump to cu128/cu129 wheels: recent ones drop Volta and the GPU then
# fails with "no kernel image is available for execution on the device".
TORCH_VERSION="${TORCH_VERSION:-2.7.1}"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu126}"
TRANSFORMERS_VERSION="${TRANSFORMERS_VERSION:-5.27.1}"
TRL_VERSION="${TRL_VERSION:-1.20.0}"
PEFT_VERSION="${PEFT_VERSION:-0.22.0}"
BNB_VERSION="${BNB_VERSION:-0.51.0}"
DATASETS_VERSION="${DATASETS_VERSION:-5.2.0}"
ACCELERATE_VERSION="${ACCELERATE_VERSION:-1.16.0}"

export HF_HOME="${HF_HOME:-$WORKDIR/.hf}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export HF_HUB_ENABLE_HF_TRANSFER=0
# LFM2.5's LIV conv layers otherwise try to pull kernels-community/mamba-ssm
# from the Hub, which transformers refuses without trust_remote_code.
export USE_HUB_KERNELS="${USE_HUB_KERNELS:-0}"

mkdir -p "$WORKDIR" "$DATA_DIR" "$LOG_DIR" "$(dirname "$OUT_DIR")"

# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
c_ok()   { printf '\033[32m%s\033[0m\n' "$*"; }
c_warn() { printf '\033[33m%s\033[0m\n' "$*"; }
c_err()  { printf '\033[31m%s\033[0m\n' "$*" >&2; }
step()   { printf '\n\033[1;36m==> %s\033[0m\n' "$*"; }
die()    { c_err "ERROR: $*"; exit 1; }

on_error() {
  local rc=$?
  c_err "FAILED at line ${BASH_LINENO[0]} (exit ${rc}). Full log: ${LOG_DIR}/run.log"
  exit "$rc"
}
trap on_error ERR

usage() {
  sed -n '2,40p' "$0" | sed 's/^# \{0,1\}//'
  cat <<'EOF'

Stages: doctor | setup | data | train | merge | all
Env overrides: WORKDIR DATA_DIR OUT_DIR MERGED_DIR MODEL_ID MAX_SEQ_LEN
               MAX_THINK_TOKENS BATCH_SIZE GRAD_ACCUM EPOCHS LR LORA_R
               LORA_ALPHA MAX_STEPS LIMIT_SCALE EXTRA_JSONL HF_TOKEN
EOF
}

# --------------------------------------------------------------------------- #
# doctor
# --------------------------------------------------------------------------- #
stage_doctor() {
  step "doctor: host facts"
  command -v nvidia-smi >/dev/null || die "nvidia-smi not found — is this a GPU VM?"
  nvidia-smi --query-gpu=index,name,driver_version,memory.total,memory.used \
             --format=csv
  local gpu_name vram
  gpu_name=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
  vram=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
  echo "GPU            : ${gpu_name}"
  echo "VRAM (MiB)     : ${vram}"
  echo "CPU cores      : $(nproc)"
  echo "System RAM     : $(free -g | awk '/^Mem:/{print $2}') GiB"
  echo "Disk free /    : $(df -h / | awk 'NR==2{print $4}')"
  echo "CUDA toolkit   : $(ls -d /usr/local/cuda-* 2>/dev/null | tr '\n' ' ')"
  echo "python3        : $(python3 -V 2>&1)"
  echo "tmux           : $(tmux -V 2>/dev/null || echo MISSING)"

  case "$gpu_name" in
    *V100*) c_ok "V100 detected: FP16 only, no bf16, no FlashAttention-2 (SDPA/eager)." ;;
    *)      c_warn "Not a V100 (${gpu_name}); the fp16/SDPA defaults still work." ;;
  esac
  if [ "$vram" -lt 24000 ]; then
    c_err "VRAM ${vram} MiB is below the 24 GB this model needs."
    c_err "LFM2.5-8B-A1B keeps 7.75B MoE expert params as 3-D nn.Parameter"
    c_err "tensors that bitsandbytes cannot quantize: 14.44 GiB stays fp16."
    c_err "A 16 GB card OOMs during weight CONVERSION, before training starts."
    c_err "Use v100-5-85-800-generic.1 (V100 SXM3 32GB) instead."
    return 1
  fi
  [ -d "$VENV" ] && c_ok "venv present: $VENV" || c_warn "venv missing — run: $0 setup"
  return 0
}

# --------------------------------------------------------------------------- #
# setup
# --------------------------------------------------------------------------- #
stage_setup() {
  step "setup: system packages"
  if ! command -v tmux >/dev/null || ! python3 -c 'import ensurepip' 2>/dev/null; then
    if command -v apt-get >/dev/null; then
      sudo apt-get update -qq
      sudo apt-get install -y -qq tmux python3-venv python3-dev build-essential \
                                   git curl ca-certificates
    else
      die "need tmux + python3-venv; install them manually"
    fi
  fi
  c_ok "system packages ok"

  step "setup: python venv at $VENV"
  if [ ! -x "$VENV/bin/python" ]; then
    python3 -m venv "$VENV" || die "venv creation failed (install python3-venv)"
  fi
  # shellcheck disable=SC1091
  source "$VENV/bin/activate"
  python -V
  python -m pip install --upgrade -q pip wheel setuptools

  step "setup: torch ${TORCH_VERSION} (cu126, sm_70 kernels)"
  python -m pip install -q --index-url "$TORCH_INDEX" \
      "torch==${TORCH_VERSION}" "torchvision==0.22.1"

  step "setup: transformers / trl / peft / bitsandbytes / datasets / accelerate"
  python -m pip install -q \
      "transformers==${TRANSFORMERS_VERSION}" \
      "trl==${TRL_VERSION}" \
      "peft==${PEFT_VERSION}" \
      "bitsandbytes==${BNB_VERSION}" \
      "datasets==${DATASETS_VERSION}" \
      "accelerate==${ACCELERATE_VERSION}" \
      "huggingface_hub>=0.34.0" \
      "safetensors>=0.4.3" \
      "sentencepiece" "protobuf" "pyarrow" "jinja2"

  step "setup: runtime verification"
  python - <<'PY'
import os, sys, torch
print(f"torch            : {torch.__version__}  (cuda {torch.version.cuda})")
print(f"cuda available   : {torch.cuda.is_available()}")
if not torch.cuda.is_available():
    sys.exit("CUDA not available inside torch")
props = torch.cuda.get_device_properties(0)
arch = torch.cuda.get_arch_list()
sm = f"sm_{props.major}{props.minor}"
print(f"device           : {props.name} ({props.total_memory/2**30:.1f} GiB)")
print(f"capability       : SM {props.major}.{props.minor}")
print(f"torch arch list  : {arch}")
if sm not in arch:
    sys.exit(f"FATAL: torch has no {sm} kernel — install the cu126 wheel, not cu128+")
print(f"bf16 supported   : {torch.cuda.is_bf16_supported()}  (V100 has no native bf16; we force fp16)")
a = torch.randn(512, 512, device="cuda", dtype=torch.float16)
b = a @ a
torch.cuda.synchronize()
print(f"fp16 matmul      : ok (sum={b.float().abs().sum().item():.1f})")
import transformers, trl, peft, datasets, bitsandbytes as bnb
print(f"transformers     : {transformers.__version__}")
print(f"trl              : {trl.__version__}")
print(f"peft             : {peft.__version__}")
print(f"datasets         : {datasets.__version__}")
print(f"bitsandbytes     : {bnb.__version__}")
PY

  step "setup: 4-bit NF4 smoke test (needs the model download, ~4.6 GB)"
  if [ "${SKIP_4BIT_TEST:-0}" != "1" ]; then
    python - <<PY
import re, torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from transformers.integrations import moe as _moe

# transformers 5.2x reads memory_clock_rate/memory_bus_width from
# torch.cuda.get_device_properties(); torch 2.7 dropped both, so the MoE
# dispatcher raises AttributeError on the first forward pass.
_props = torch.cuda.get_device_properties(0)
if not (hasattr(_props, "memory_clock_rate") and hasattr(_props, "memory_bus_width")):
    def _cuda_strategy(device, _bw=900e9):
        return _bw, False          # V100 HBM2 ~900 GB/s, no native grouped_mm
    _moe._cuda_strategy = _cuda_strategy
    _moe._DEVICE_STRATEGIES["cuda"] = _cuda_strategy
    print("patched moe._cuda_strategy (torch has no memory_clock_rate)")

mid = "${MODEL_ID}"
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_compute_dtype=torch.float16,
                         bnb_4bit_use_double_quant=True)
tok = AutoTokenizer.from_pretrained(mid)
model = AutoModelForCausalLM.from_pretrained(
    mid, quantization_config=bnb, dtype=torch.float16,
    attn_implementation="sdpa", device_map={"": 0}, low_cpu_mem_usage=True)
model.config._experts_implementation = "eager"
print(f"loaded {type(model).__name__} | 4-bit ok | "
      f"VRAM {torch.cuda.memory_allocated()/2**30:.2f} GiB")
msgs = [{"role": "user", "content": "Say hello in five words."}]
ids = tok.apply_chat_template(msgs, add_generation_prompt=True,
                              return_tensors="pt", return_dict=True).to("cuda")
with torch.no_grad():
    out = model.generate(**ids, max_new_tokens=24, do_sample=False,
                         temperature=None, top_p=None, top_k=None)
print("greedy sample:", repr(tok.decode(out[0][ids["input_ids"].shape[-1]:],
                                         skip_special_tokens=True)[:200]))
print("peak VRAM:", round(torch.cuda.max_memory_allocated()/2**30, 2), "GiB")
# The template uses {%- generation -%} (whitespace control), so match with a regex.
print("generation blocks in template:",
      bool(re.search(r"{%-?\s*generation\s*-?%}", tok.chat_template or "")))
PY
  fi
  c_ok "setup complete"
}

# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
stage_data() {
  step "data: building $DATA_DIR (max-seq-len=${MAX_SEQ_LEN}, think-cap=${MAX_THINK_TOKENS})"
  source "$VENV/bin/activate"
  local extra=()
  if [ -n "$EXTRA_JSONL" ]; then
    # shellcheck disable=SC2206
    extra=(--extra-jsonl $EXTRA_JSONL)
  fi
  cd "$WORKDIR"
  local only=()
  if [ -n "$ONLY_KEYS" ]; then
    # shellcheck disable=SC2206
    only=(--only $ONLY_KEYS)
  fi
  python prepare_v100_data.py \
      --data-dir "$DATA_DIR" \
      --model-id "$MODEL_ID" \
      --max-seq-len "$MAX_SEQ_LEN" \
      --max-think-tokens "$MAX_THINK_TOKENS" \
      --limit-scale "$LIMIT_SCALE" \
      "${only[@]}" "${extra[@]}" 2>&1 | tee "$LOG_DIR/prepare.log"

  step "data: result"
  wc -l "$DATA_DIR/train.jsonl" "$DATA_DIR/valid.jsonl"
  python - <<PY
import json
m = json.load(open("$DATA_DIR/manifest.json"))
print(f"train={m['train_samples']} valid={m['valid_samples']} "
      f"dups={m['duplicates_removed']}")
print("tokens:", m["token_length_stats"])
failed = [k for k, v in m["datasets"].items() if v.get("status") != "ok"]
if failed:
    print("WARNING: datasets that failed to load:", failed)
PY
}

# --------------------------------------------------------------------------- #
# train
# --------------------------------------------------------------------------- #
stage_train() {
  step "train: QLoRA SFT (seq=${MAX_SEQ_LEN}, bs=${BATCH_SIZE}x${GRAD_ACCUM}, "
  source "$VENV/bin/activate"
  cd "$WORKDIR"
  local args=(
    --model-id "$MODEL_ID"
    --data-dir "$DATA_DIR"
    --output-dir "$OUT_DIR"
    --merged-dir "$MERGED_DIR"
    --max-seq-len "$MAX_SEQ_LEN"
    --batch-size "$BATCH_SIZE"
    --grad-accum "$GRAD_ACCUM"
    --epochs "$EPOCHS"
    --lr "$LR"
    --lora-r "$LORA_R"
    --lora-alpha "$LORA_ALPHA"
    --save-steps "$SAVE_STEPS"
    --eval-steps "$EVAL_STEPS"
    --logging-steps 5
  )
  [ "$MAX_STEPS" != "-1" ] && args+=(--max-steps "$MAX_STEPS")
  if [ "$PLATEAU" = "1" ]; then
    args+=(--plateau --hold-bias "$HOLD_BIAS" --reset-bias "$RESET_BIAS"
           --cand-std "$CAND_STD" --h-scale-init "$H_SCALE_INIT")
  fi

  nvidia-smi --query-gpu=memory.used --format=csv,noheader
  python train_v100_qlora.py "${args[@]}" 2>&1 | tee "$LOG_DIR/train.log"
  c_ok "training finished — log: $LOG_DIR/train.log"
}

# --------------------------------------------------------------------------- #
# merge
# --------------------------------------------------------------------------- #
stage_merge() {
  step "merge: adapter -> FP16 safetensors in $MERGED_DIR"
  source "$VENV/bin/activate"
  cd "$WORKDIR"
  python - <<PY 2>&1 | tee "$LOG_DIR/merge.log"
import sys
sys.argv = ["train_v100_qlora.py",
            "--model-id", "$MODEL_ID",
            "--data-dir", "$DATA_DIR",
            "--output-dir", "$OUT_DIR",
            "--merged-dir", "$MERGED_DIR",
            "--max-seq-len", "$MAX_SEQ_LEN",
            "--merge-weights",
            "--verify-generation"] + (["--plateau"] if "${PLATEAU}" == "1" else [])
import train_v100_qlora as t
args = t.parse_args()
tok = t.load_tokenizer(args.model_id, args.hf_token)
t.merge_adapter(args, tok)
t.verify_generation(args, tok)
PY
  step "merge: files"
  ls -lh "$MERGED_DIR" | head -20
  du -sh "$MERGED_DIR"
}

# --------------------------------------------------------------------------- #
# Dispatch
# --------------------------------------------------------------------------- #
main() {
  local stage="${1:-all}"
  local tty_note=""
  [ -t 1 ] || tty_note=" (stdout is not a tty — remember to run inside tmux)"

  case "$stage" in
    doctor) stage_doctor ;;
    setup)  stage_setup ;;
    data)   stage_data ;;
    train)  stage_train ;;
    merge)  stage_merge ;;
    all)    stage_doctor; stage_setup; stage_data; stage_train; stage_merge ;;
    -h|--help|help) usage ;;
    *) usage; die "unknown stage: $stage" ;;
  esac
  c_ok "stage '${stage}' complete${tty_note}"
}

main "$@"
