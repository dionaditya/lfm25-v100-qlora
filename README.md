# lfm25-v100-qlora

QLoRA supervised fine-tuning of **`LiquidAI/LFM2.5-8B-A1B`** on a single **NVIDIA V100 (SM 7.0)**, plus dataset construction and FP16 merge/export.

Built and verified on a CloudRift `v100-5-85-800-generic.1` (V100 SXM3 32 GB, 4 vCPU, 83 GB RAM) running Ubuntu 24.04, driver 580.178.04, torch 2.7.1+cu126, transformers 5.27.1, trl 1.20.0, peft 0.22.0, bitsandbytes 0.51.0.

---

## The headline finding: 16 GB is not enough, and it is not a tuning problem

`LFM2.5-8B-A1B` stores each layer's 32 experts as two **3-D `nn.Parameter` tensors**:

```
model.layers.N.feed_forward.experts.gate_up_proj   [32, 3584, 2048]
model.layers.N.feed_forward.experts.down_proj      [32, 2048, 1792]
```

**bitsandbytes only replaces `nn.Linear` modules**, so those 7.75 B expert parameters are invisible to `BitsAndBytesConfig(load_in_4bit=True)` and stay in fp16 at full size:

| bucket | params | GiB fp16 | GiB at 4-bit |
|---|---:|---:|---:|
| `moe_experts` | 7.751 B | **14.44** | not quantizable |
| `conv_LIV` | 0.302 B | 0.56 | 0.15 |
| `embeddings` (tied) | 0.262 B | 0.49 | 0.13 |
| `dense_ffn` (layers 0–1) | 0.088 B | 0.16 | 0.05 |
| `attention` | 0.063 B | 0.12 | 0.03 |
| **total** | **8.47 B** | **15.77** | **15.15 floor** |

On a 16 GB card this fails **inside transformers' weight-CONVERSION step**, while `torch.cat`-ing the per-expert checkpoint tensors:

```
torch.OutOfMemoryError: Tried to allocate 448.00 MiB. GPU 0 has 15.77 GiB of which 237.50 MiB is free.
Error: Concatenate on tensors destined for model.layers.23.feed_forward.experts.gate_up_proj
RuntimeError: We encountered some issues during automatic conversion of the weights.
```

The outer `RuntimeError` hides the OOM in the `CONVERSION` report, which makes it look like a corrupt checkpoint. It is not. No flag fixes it — **use a 32 GB card**.

Corollary: **LoRA cannot adapt the experts either.** Only 66 `nn.Linear` modules (5.70 M params, 0.069 %) receive adapters.

---

## Files

| file | purpose |
|---|---|
| `prepare_v100_data.py` | builds `train.jsonl` / `valid.jsonl` from 18 HF datasets + optional local JSONL |
| `train_v100_qlora.py` | QLoRA SFT (`SFTTrainer` + `SFTConfig`), LoRA target discovery, FP16 merge/export |
| `run_v100.sh` | staged runner: `doctor` → `setup` → `data` → `train` → `merge` |

---

## Quick start

```bash
git clone https://github.com/dionaditya/lfm25-v100-qlora
cd lfm25-v100-qlora

./run_v100.sh doctor     # GPU / driver / disk / RAM facts + VRAM gate
./run_v100.sh setup      # venv, pinned wheels, fp16 matmul test, 4-bit load test
./run_v100.sh data       # 18 datasets -> train.jsonl / valid.jsonl
./run_v100.sh train      # QLoRA SFT
./run_v100.sh merge      # adapter -> full FP16 safetensors
```

Or all of it, inside tmux so it survives a dropped SSH session:

```bash
tmux new -s qlora
./run_v100.sh all 2>&1 | tee logs/run_$(date +%F_%H%M).log
# Ctrl-b d            detach
# tmux attach -t qlora
```

Budget-sized run (about 3 h, ~$0.90 on a $0.28/h box):

```bash
LIMIT_SCALE=0.5 MAX_SEQ_LEN=2048 ./run_v100.sh data
MAX_SEQ_LEN=2048 EPOCHS=1 ./run_v100.sh train
```

Monitoring from a second SSH session:

```bash
watch -n 2 nvidia-smi
tail -f logs/train.log
grep -E "loss|vram" logs/train.log | tail -40
```

---

## Volta (SM 7.0) settings that are not negotiable

- `fp16=True`, `bf16=False`, `tf32=False`. Volta has no native bf16.
  `torch.cuda.is_bf16_supported()` can still return `True` (emulated) — check compute capability instead.
- `attn_implementation="sdpa"` with an automatic `"eager"` retry. FlashAttention-2 requires SM 8.0+.
- `optim="paged_adamw_8bit"`, `gradient_checkpointing=True` with `use_reentrant=False`, `max_grad_norm=0.3`.
- **Verify the torch wheel still ships sm_70.** `2.7.1+cu126` arch list is
  `['sm_50','sm_60','sm_70','sm_75','sm_80','sm_86','sm_90']`. Recent cu128/cu129 wheels can drop
  Volta, which surfaces later as `no kernel image is available for execution on the device`.
  `train_v100_qlora.py` asserts this at startup and exits with a clear message.

---

## Library-version pitfalls this code works around

Each of these was hit on the real box, and each failed *silently* or with a misleading error.

**1. `memory_clock_rate` is gone from torch 2.7.**
`transformers/integrations/moe.py::_cuda_strategy` reads `memory_clock_rate` and `memory_bus_width`
to estimate MoE dispatch cost. torch 2.7 no longer exposes them, so the first forward pass dies:

```
AttributeError: 'torch._C._CudaDeviceProperties' object has no attribute 'memory_clock_rate'
```

Fixed by `patch_moe_bandwidth()`: substitute a constant 900 GB/s (V100 HBM2) and pin
`config._experts_implementation = "eager"`. Guarded on `hasattr(...)` so newer torch skips it.

**2. Hub kernels are refused for the LIV conv layers.**
`causal_conv1d` is requested from `kernels-community/mamba-ssm`, which transformers will not load
without `trust_remote_code`. Set **`USE_HUB_KERNELS=0`**; the reference PyTorch conv is used and
logs "much slower". No prebuilt variant targets SM 7.0 anyway.

**3. `SFTConfig` has no `warmup_ratio`** in trl ≥ 1.20 — `TypeError: unexpected keyword argument`.
Compute `warmup_steps = round(total_steps * ratio)` yourself.

**4. `apply_chat_template(..., tokenize=True)` returns a `BatchEncoding`** in transformers 5.x, so
`len(...)` is **2**, not the token count. Pass `return_dict=False`. This bug silently disabled the
length guard and produced a manifest with `p50 = p90 = p99 = max = 2`.

**5. Generation markers use whitespace control: `{%- generation -%}`.** A literal
`"{% generation %}" in template` test returns `False`, silently disabling `assistant_only_loss`.
Match with `re.search(r"{%-?\s*generation\s*-?%}", template)`.

**6. `datasets` 5.x refuses script-based datasets** — `Dataset scripts are no longer supported, but
found commitpackft.py`. Load the repo's raw JSONL instead:
`load_dataset("json", data_files="hf://datasets/bigcode/commitpackft/data/typescript/data.jsonl", streaming=True)`.

**7. Private/gated repos fail late and confusingly.** A trailing slash raises
`Repo id must use alphanumeric chars...` before any network call (strip it), then a private repo
gives `FileNotFoundError: datasets/<repo>/<file>`. Export `HF_TOKEN` for `angrygiraffe/`.

---

## LoRA target discovery, not a Llama module list

The trainer enumerates `nn.Linear` leaf names from the loaded model, minus `lm_head` / `embed_tokens`.
On LFM2.5-8B-A1B that is **66 modules in 8 leaf names**:

```
out_proj  x24    LIV conv output projections
in_proj   x18    LIV conv input projections
q_proj    x6     k_proj x6     v_proj x6      full-attention layers
w1 x2     w2 x2     w3 x2                     the two dense MLP layers
```

5.70 M trainable parameters, 0.069 % of 8.25 B. A Llama-style list would have missed all 42 conv
projections.

---

## Measured reference (V100 SXM3 32 GB, LFM2.5-8B-A1B, r=16 / alpha=32)

| metric | value |
|---|---|
| seq 2048, bs 1 × grad-accum 8, 4-bit NF4, gradient checkpointing | **17.5 s/step, 617 tok/s** |
| VRAM | 15.19 GiB allocated, **17.50 GiB peak** of 31.7 |
| GPU utilisation | ~53 % — bs 1 under-fills the card |
| tokenize 5,453 rows | ~20 s |
| eval 287 rows | 164 s |
| merge to FP16 on CPU | **36 s, 15.79 GiB** out, ~40 GiB RAM headroom |
| 20-step smoke run | train_loss 1.142, eval_loss 1.323, eval token acc 0.725 |

Budget from the measured number, never from a guess: at 617 tok/s and ~1,350 tokens/sample,
1,450 optimizer steps ≈ 6.8 h.

---

## Dataset builder

18 sources, normalised to `{"messages": [{"role": ..., "content": ...}]}`, deduplicated on the
SHA-256 of the canonical message list, `<think>` blocks capped, length bounded, 95/5 split.

```bash
python prepare_v100_data.py --data-dir ./data --max-seq-len 4096 --max-think-tokens 384
python prepare_v100_data.py --list-datasets
python prepare_v100_data.py --only maple webdev --limit-scale 0.1     # smoke data
python prepare_v100_data.py --extra-jsonl ./mine/a.jsonl ./mine/b.jsonl
```

Length bounding happens twice: estimate per-message tokens and truncate assistant text first (keeping
the system+user head), then **re-render with the real chat template and drop anything still over the
cap before writing**. The manifest records per-dataset keep/fail counts, so a silent loader failure is
visible instead of inferred.

**Caps exist for balance, not laziness.** Removing them entirely yields 2,168,500 rows of which
**92 % is a single source** (2 M rows of Blender `bpy` code), 98 % the top four, and 1,320 h / $367 of
training. Check composition before raising caps, and confirm a dataset is actually larger than its cap
— several sources were already at full size and yielded nothing when the cap doubled.

---

## Outputs

```
out/lfm25-qlora/            adapter_model.safetensors (22.8 MB), tokenizer, train_metrics.json
out/lfm25-qlora/checkpoint-N/
out/lfm25-merged/           full FP16 safetensors, 5 shards, 15.79 GiB
out/gguf/                   lfm25-ft-f16.gguf, lfm25-ft-Q4_K_M.gguf
```

Checkpoints use `save_strategy="steps"`, `save_total_limit=2`. Evaluation runs on `valid.jsonl` with
`assistant_only_loss` when the chat template exposes generation markers.

## Where the artifacts are published

Weights do not belong in git — GitHub caps files at 100 MiB (2 GiB with LFS, 1 GB free LFS storage),
and the FP16 merge is 15.79 GiB. The split:

| artifact | size | where |
|---|---|---|
| adapter + tokenizer | 22.8 MB | **Hugging Face Hub** (also fits plain git) |
| merged FP16 | 15.79 GiB | **Hugging Face Hub** (`merged/`) |
| GGUF F16 / Q4_K_M | 16 GB / 5.1 GB | **Hugging Face Hub** (`gguf/`) |
| code, scripts, docs | small | this repository |

```bash
# pull the whole thing (weights use Xet/LFS, no splitting needed)
hf download dionaditya/lfm25-8b-a1b-qlora-cot-code --local-dir ./lfm25-ft

# or just the adapter
hf download dionaditya/lfm25-8b-a1b-qlora-cot-code adapter_model.safetensors
```

To publish yourself: `HF_REPO=<user>/<repo> ./upload_hf.sh` (needs `hf auth login` on the box;
the script refuses to run unauthenticated).

---

## Running the result on Apple Silicon (Mac M5)

**The fine-tune runs fine on Apple Silicon. Only the training pipeline is CUDA-only.**

### One command

```bash
git clone https://github.com/dionaditya/lfm25-v100-qlora && cd lfm25-v100-qlora

./run_on_mac.sh --check     # tools, token, and what the Hub actually has
./run_on_mac.sh             # download Q4_K_M (5.1 GB), verify sha256, chat
./run_on_mac.sh --serve     # [OI]-compatible server on 127.0.0.1:8080
```

`run_on_mac.sh` needs `brew install llama.cpp` and a Hugging Face token
(`hf auth login`) because the model repo is private. It verifies the GGUF magic and the
published sha256 before running, skips the download when the file is already there, and
prints `--help` with the other options (`--quant`, `--file`, `--wait`, `--prompt`).

The manual equivalent follows.

Both local runtimes support this architecture natively — verified, not assumed:

- `mlx-lm` ships `mlx_lm/models/lfm2_moe/` (`config.py`, `model.py`)
- `llama.cpp` has `LLM_ARCH_LFM2MOE` → `"lfm2moe"` in `src/llama-arch.cpp`
- `gguf` python 0.19.0 declares the `lfm2moe` arch

**Quantize on the GPU box, not on the Mac.** The FP16 merge is 15.79 GiB; converting and
quantizing there means downloading ~5 GB instead of ~16 GB.

```bash
# on the GPU box
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
python -m pip install -r requirements.txt
python convert_hf_to_gguf.py ~/lfm25-v100-qlora/out/lfm25-merged \
    --outfile lfm25-ft-f16.gguf --outtype f16
./build/bin/llama-quantize lfm25-ft-f16.gguf lfm25-ft-Q4_K_M.gguf Q4_K_M

# on the Mac
brew install llama.cpp
llama-cli -m lfm25-ft-Q4_K_M.gguf -p "Write a Python one-liner that reverses a string." -cnv
llama-server -m lfm25-ft-Q4_K_M.gguf --port 8080      # OpenAI-compatible
```

Sizes for 8.47 B params, and whether they fit a 16 GB M5:

| quant | bits | size | 16 GB M5 |
|---|---:|---:|---|
| Q8_0 | 8.5 | 9.00 GB | yes |
| Q6_K | 6.56 | 6.95 GB | yes |
| Q5_K_M | 5.69 | 6.02 GB | yes |
| **Q4_K_M** | 4.85 | **5.13 GB** | yes, comfortable |
| Q3_K_M | 3.91 | 4.14 GB | yes |
| fp16 merge | 16 | 16.94 GB | needs a 32 GB machine |

Decode is bandwidth-bound, so expect roughly **25-35 tok/s** on M5-class unified memory
(~150 GB/s) against the V100's 617 tok/s *training* rate — inference and training are not
comparable numbers.

Alternative: ship only the 22.8 MB adapter and fuse it on the Mac
(`mlx_lm.fuse --model LiquidAI/LFM2.5-8B-A1B --adapter-path ./adapter`), which avoids
downloading the merged weights — but it needs the full FP16 base locally, so the quantized
GGUF path above is lighter end to end.

**Do not try to train with this repo on MPS.** `bitsandbytes` 4-bit training,
`paged_adamw_8bit`, the `sm_70` assertion and the `transformers.integrations.moe` patch are all
CUDA-specific. For LoRA training on a Mac use `mlx-lm`'s own `lora` subcommand — a different
trainer, not a flag.

---

## Licence / provenance

Training data comes from the 18 public Hugging Face datasets listed in
`prepare_v100_data.py::DATASETS`; each carries its own licence. Model weights follow
`LiquidAI/LFM2.5-8B-A1B`'s LFM Open License v1.0. Check both before redistributing a fine-tune.
