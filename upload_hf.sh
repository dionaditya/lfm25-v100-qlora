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
  - trl
  - sft
  - moe
  - lfm2
  - code
  - chain-of-thought
license: other
license_name: lfm-open-license-v1.0
language:
  - en
---

# LFM2.5-8B-A1B QLoRA — code / CoT / tool-calling SFT

A LoRA adapter for [`LiquidAI/LFM2.5-8B-A1B`](https://huggingface.co/LiquidAI/LFM2.5-8B-A1B),
trained with QLoRA (4-bit NF4) on a single **NVIDIA V100 SXM3 32 GB**.

Training code: <https://github.com/dionaditya/lfm25-v100-qlora>

## What was trained

| | |
|---|---|
| Base model | `LiquidAI/LFM2.5-8B-A1B` (8.47 B total, ~1 B active per token) |
| Method | QLoRA — 4-bit NF4 double-quant base, fp16 compute, LoRA r=16 / alpha=32 |
| Trainable params | 5.70 M / 8.25 B (**0.069 %**) |
| Adapter size | 22.8 MB |
| Target modules | auto-discovered from `nn.Linear` leaves: `out_proj` ×24, `in_proj` ×18, `q_proj`/`k_proj`/`v_proj` ×6 each, `w1`/`w2`/`w3` ×2 each (66 modules) |
| Sequence length | 2048 |
| Batch | 1 × grad-accum 8, gradient checkpointing |
| Optimiser | `paged_adamw_8bit`, lr 1.5e-5, cosine, warmup 3 %, `max_grad_norm 0.3` |
| Precision | fp16 (Volta has no native bf16), SDPA attention |
| Epochs | 1 |
| Train / valid | 5,453 / 287 conversations |

### Important: the MoE experts are frozen

`LFM2.5-8B-A1B` stores each layer's 32 experts as 3-D `nn.Parameter` tensors
(`experts.gate_up_proj [32, 3584, 2048]`, `experts.down_proj [32, 2048, 1792]`).
bitsandbytes only quantizes `nn.Linear`, so those **7.75 B expert params stay fp16
(14.44 GiB)** and receive no LoRA adapters. This adapter shifts style, format and
instruction-following; it does not specialise the experts.

## Data

18 public Hugging Face datasets, normalised to chat format, SHA-256 deduplicated,
`<think>` blocks capped at 384 tokens, sequences bounded at 2048:

code instructions (SmartCode-Fable CoT, react-code-instructions, html-css-js-cot,
CoT_code_instruction, vulcan, WebDev, Next.js, maple, 3dcodeverse),
reasoning (COT-Dataset-Math, CoT-Physics, Supra-Reasoning-CoT, codeforces-cots),
agents and tools (agentic-coding-trajectories, qwen3.5-toolcalling, hermes-agent-NoCOT),
and file-editing commits (commitpackft: TypeScript/JSX/JS/HTML).

Built at `--limit-scale 0.5` (half of each per-dataset cap).

## Results

| metric | value |
|---|---|
| final train loss | see `train_metrics.json` |
| eval loss (287 held-out) | see `train_metrics.json` |
| peak VRAM | 17.50 GiB of 31.7 |
| throughput | 17.5 s/step, 617 tok/s |

## Usage

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import torch

base = "LiquidAI/LFM2.5-8B-A1B"
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_compute_dtype=torch.float16,
                         bnb_4bit_use_double_quant=True)
tok = AutoTokenizer.from_pretrained(base)
model = AutoModelForCausalLM.from_pretrained(
    base, quantization_config=bnb, dtype=torch.float16,
    attn_implementation="sdpa", device_map={"": 0})
model = PeftModel.from_pretrained(model, "<this-repo>")

msgs = [{"role": "user", "content": "Write a Python one-liner that reverses a string."}]
ids = tok.apply_chat_template(msgs, add_generation_prompt=True,
                              return_tensors="pt", return_dict=True).to("cuda")
out = model.generate(**ids, max_new_tokens=256, do_sample=False,
                     temperature=None, top_p=None, top_k=None)
print(tok.decode(out[0][ids["input_ids"].shape[-1]:], skip_special_tokens=True))
```

On Volta you must also disable hub kernels and patch the MoE dispatcher:

```bash
export USE_HUB_KERNELS=0
```

```python
from transformers.integrations import moe as _moe
_moe._cuda_strategy = lambda device, _bw=900e9: (_bw, False)
_moe._DEVICE_STRATEGIES["cuda"] = _moe._cuda_strategy
model.config._experts_implementation = "eager"
```

## Files

```
adapter_model.safetensors     LoRA weights (22.8 MB)
adapter_config.json
tokenizer.json, tokenizer_config.json, chat_template.jinja
train_metrics.json
merged/                       full FP16 model (15.79 GiB), if uploaded
gguf/                         GGUF F16 + Q4_K_M for llama.cpp / MLX, if uploaded
```

## Licence

Base weights: LFM Open License v1.0. Training data: each source dataset's own licence.
Check both before redistributing.
MD

echo "== upload adapter (repo root) =="
if [ -d "$W/out/lfm25-qlora" ]; then
  "$VENV/bin/hf" upload "$REPO" "$W/out/lfm25-qlora" . --repo-type model \
    --exclude "checkpoint-*"
else
  echo "  adapter dir missing, skipped"
fi

echo "== upload model card =="
"$VENV/bin/hf" upload "$REPO" "$CARD" README.md --repo-type model

echo "== upload merged FP16 =="
if [ -d "$W/out/lfm25-merged" ]; then
  "$VENV/bin/hf" upload "$REPO" "$W/out/lfm25-merged" merged --repo-type model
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
