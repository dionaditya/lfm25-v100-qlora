#!/usr/bin/env bash
# upload_hf.sh — push the trained artifacts to the Hugging Face Hub.
#
# Requires credentials on this box. Either:
#     hf auth login                      (interactive, recommended)
#     export HF_TOKEN=hf_...             (or put it in the venv env)
#
# Usage:
#     HF_REPO=<user>/lfm25-8b-a1b-qlora-cot-code ./upload_hf.sh
#
# Uploads, in order (each is skipped if the local path is missing):
#     adapter  out/lfm25-qlora          -> repo root
#     merged   out/lfm25-merged         -> merged/
#     gguf     out/gguf/*.gguf          -> gguf/
set -Eeuo pipefail

W="${W:-$HOME/lfm25-v100-qlora}"
REPO="${HF_REPO:?set HF_REPO=<username>/<repo-name>}"
if [ -z "${HF_TOKEN:-}" ] && [ -s "$HOME/.hf_token" ]; then
  export HF_TOKEN="$(cat "$HOME/.hf_token")"
fi
VENV="$W/.venv"
LOG="$W/logs/upload_hf.log"

mkdir -p "$W/logs"
exec > >(tee -a "$LOG") 2>&1

echo "== target: https://huggingface.co/$REPO =="
echo "== HF_HOME: ${HF_HOME:-$W/.hf} =="

"$VENV/bin/python" -m pip install -q -U "huggingface_hub[cli]"

echo "== whoami =="
"$VENV/bin/hf" auth whoami || {
  echo "NOT AUTHENTICATED."
  echo "Run one of these on this box, then re-run this script:"
  echo "    $VENV/bin/hf auth login"
  echo "    export HF_TOKEN=hf_..."
  exit 2
}

echo "== create repo (idempotent) =="
# --private is the safe default for a first push. Set HF_PRIVATE=0 to create a
# public repo, and note --exist-ok never flips the visibility of a repo that
# already exists (use the Hub UI or `hf repos` for that).
if [ "${HF_PRIVATE:-1}" = "0" ]; then
  "$VENV/bin/hf" repo create "$REPO" --repo-type model --public --exist-ok
else
  "$VENV/bin/hf" repo create "$REPO" --repo-type model --private --exist-ok
fi

# ---------------------------------------------------------------- model card
CARD=$(mktemp)
cat > "$CARD" <<'MD'
---
base_model: LiquidAI/LFM2.5-8B-A1B
library_name: peft
tags:
  - qlora
  - lora
  - peft
  - plateau
  - rnn
  - recurrent
  - trl
  - sft
  - moe
  - lfm2
  - code
  - chain-of-thought
  - cuda
  - triton
  - ebpf
  - llvm
  - verilog
license: other
license_name: lfm-open-license-v1.0
language:
  - en
---

# LFM2.5-8B-A1B QLoRA + Plateau-gated RNN — autonomous systems code SFT

A LoRA adapter plus a **Plateau-gated recurrent state branch** grafted onto every
short-conv layer of [`LiquidAI/LFM2.5-8B-A1B`](https://huggingface.co/LiquidAI/LFM2.5-8B-A1B),
trained with QLoRA (4-bit NF4) on a single **NVIDIA V100 SXM3 32 GB**.

Training code: <https://github.com/dionaditya/lfm25-v100-qlora>

## Plateau RNN branch

Ported from the LFM3 plateau work (github.com/dionaditya/lfm3-plateau) to
`Lfm2MoeShortConv`. Each of the 18 conv layers gets an fp32 projection producing
`hold`, `reset`, `cand` and a learnable `h_scale`:

    h_t = hold_t * h_{t-1} + (1 - hold_t) * tanh(cand_t + 0.25 * reset_t * h_{t-1})
    y   = C * (conv_out + h_scale * h_seq)

At `h_scale = 0` the layer is numerically identical to the original conv layer.
The branch is saved separately as `plateau_state.pt` (906 MB, fp32) plus
`plateau_config.json`; loading requires `plateau_rnn_lfm25.graft_plateau()` and
`load_plateau_state()` from the training repo (see `load_plateau_model.py`).

## What was trained

| | |
|---|---|
| Base model | `LiquidAI/LFM2.5-8B-A1B` (8.47 B total) |
| Method | QLoRA 4-bit NF4 + LoRA r=16 / alpha=32 + fp32 Plateau branch (18 conv layers, 226.6 M params) |
| Trainable params | see `train_metrics.json` (LoRA 5.70 M + Plateau 226.6 M) |
| Target modules | 66 `nn.Linear` leaves: `out_proj` x24, `in_proj` x18, `q_proj`/`k_proj`/`v_proj` x6 each, `w1`/`w2`/`w3` x2 each |
| Sequence length | 2048 |
| Batch | 1 x grad-accum 8, gradient checkpointing |
| Optimiser | `paged_adamw_8bit`, lr 1.5e-5, cosine, warmup 3 %, `max_grad_norm 0.3` |
| Precision | fp16 (Volta has no native bf16), SDPA attention |
| Train / valid | 6,365 / 335 conversations |

### The MoE experts are frozen

The 32 experts per MoE layer are 3-D `nn.Parameter` tensors that bitsandbytes
cannot quantize and LoRA cannot adapt; they stay fp16 (14.44 GiB). Only the dense
projections and the grafted Plateau branch are trained.

## Data (beatsprom autonomous systems suites, 2026)

| dataset | rows kept | format |
|---|---:|---|
| beatsprom/autonomous-gpu-kernel-triton-cuda-suite-2026 | 2,000 | messages |
| beatsprom/autonomous-linux-kernel-ebpf-xdp-suite | 1,500 | messages |
| beatsprom/autonomous-llvm-mlir-compiler-suite | 1,500 | messages |
| beatsprom/cuda-triton-gpu-kernels-2026 | 800 | DPO -> chosen side, SFT |
| beatsprom/semiconductor-rtl-verilog-chip-design-2026 | 800 | prompt/thought/chosen |
| beatsprom/swe-bench-multi-file-refactoring-sft-dpo-2026 | 100 | prompt/thought/chosen |

Normalised to chat format, assistant-only loss, sequences bounded at 2048 tokens
(think blocks capped at 384). 6,700 unique rows, 0 duplicates; ~10 % of rows are
truncated at the 2048 cap.

## Results

| metric | value |
|---|---|
| final train loss | 0.2521 (400 steps, 8,044 s) |
| eval loss (335 held-out) | 0.1100 (accuracy 97.3 %) |
| peak VRAM | 19.48 GiB |
| throughput | ~20 s/optimizer step at seq 2048, bs 1 x ga 8 |

## Usage

```python
import sys; sys.path.insert(0, "<clone of lfm25-v100-qlora>")
from load_plateau_model import load_plateau_model
model, tok = load_plateau_model(adapter_dir="<this-repo>", load_in_4bit=True)
```

## Files

```
adapter_model.safetensors     LoRA weights
adapter_config.json
plateau_state.pt              Plateau RNN branch (fp32, 906 MB) -- REQUIRED
plateau_config.json
tokenizer.json, tokenizer_config.json, chat_template.jinja
train_metrics.json
merged/                       full FP16 merge + plateau_state.pt, if uploaded
```

## Licence

Base weights: LFM Open License v1.0. Training data: each beatsprom dataset's own
licence (Apache-2.0 for the three autonomous suites). Check both before redistributing.
MD

echo "== upload adapter (repo root) =="
ADAPTER_DIR="${ADAPTER_DIR:-$W/out/lfm25-qlora}"
MERGED_DIR="${MERGED_DIR:-$W/out/lfm25-merged}"
if [ -d "$ADAPTER_DIR" ]; then
  "$VENV/bin/hf" upload "$REPO" "$ADAPTER_DIR" . --repo-type model \
    --exclude "checkpoint-*"
else
  echo "  adapter dir missing, skipped"
fi

echo "== upload model card =="
"$VENV/bin/hf" upload "$REPO" "$CARD" README.md --repo-type model

echo "== upload merged FP16 =="
if [ -d "$MERGED_DIR" ]; then
  "$VENV/bin/hf" upload "$REPO" "$MERGED_DIR" merged --repo-type model
else
  echo "  merged dir missing, skipped"
fi

echo "== upload GGUF =="
if compgen -G "$W/out/gguf/*.gguf" > /dev/null; then
  "$VENV/bin/hf" upload "$REPO" "$W/out/gguf" gguf --repo-type model \
    --include "*.gguf" --include "*.sha256"
else
  echo "  no GGUF files, skipped"
fi

rm -f "$CARD"
echo "== DONE: https://huggingface.co/$REPO =="
"$VENV/bin/hf" api models/"$REPO" 2>/dev/null | head -c 400 || true
