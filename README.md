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

**8. `pip install -r llama.cpp/requirements.txt` destroys the training venv.**
This ran at the GGUF stage and downgraded `transformers` 5.27.1 → 4.57.6 while replacing
`torch 2.7.1+cu126` with a CPU wheel. transformers 4.x has no `lfm2_moe` in `CONFIG_MAPPING`, so
the converter died with a misleading tokenizer error:

```
ValueError: Tokenizer class TokenizersBackend does not exist or is not currently imported.
```

and an earlier `WARNING:hf-to-gguf:Failed to load model config ... model type `lfm2_moe` but
Transformers does not recognize this architecture`. The conversion then proceeded with **wrong
arch metadata** (no `max_position_embeddings`, `Unknown RoPE type: default`) before failing.

`convert_hf_to_gguf.py` only needs `gguf`, `numpy`, `sentencepiece`, `protobuf` — all already in
the venv. `build_gguf.sh` now does an import check instead of installing the requirements file.
If you did hit this, restore the training stack before converting:

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cu126 "torch==2.7.1" "torchvision==0.22.1"
python -m pip install "transformers==5.27.1"
```

Re-converting after the fix produced a valid 16.9 GB f16 GGUF (256 tensors) and a working
Q4_K_M that loads in llama.cpp at 17.5 tok/s generation.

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

Final run, 1 epoch, `--limit-scale 0.5`:

| metric | value |
|---|---|
| full run wall clock | **2.92 h**, 682 optimizer steps (**15.4 s/step**, 682/682) |
| peak VRAM | **17.50 GiB** of 31.7 (15.19 GiB allocated) |
| GPU utilisation | ~53 % — bs 1 under-fills the card |
| final train loss | **0.8802** |
| eval loss (287 held-out) | **0.8853**, eval token accuracy 0.7704 |
| tokenize 5,453 rows | ~20 s |
| eval 287 rows | 118 s |
| merge to FP16 on CPU | **36 s, 15.79 GiB** out, ~40 GiB RAM headroom |
| GGUF convert (f16) | ~4 min, 16.9 GB, 256 tensors |
| llama-quantize Q4_K_M | 258 s, 4.9 GiB |
| inference, greedy fp16 on V100 | **13.0–14.1 tok/s** merged, 16.3–16.7 tok/s base |
| inference, Q4_K_M via llama.cpp | 40.8 t/s prompt (12-token prompt, mostly overhead), 17.5 t/s generation |

Budget from the measured number: at 15.4 s/step, 1,450 optimizer steps ≈ 6.2 h.

---

## Smoke test: what the adapter actually changes

Four prompts, greedy decoding (`do_sample=False`), adapter fused into the base with
`merge_and_unload()`, fp16 on the V100, both runs on the identical tokenizer and chat template.
Full outputs in `logs/probe_base.jsonl` / `logs/probe_adapter.jsonl`.

| prompt | base | + adapter | verdict |
|---|---|---|---|
| `Return only JSON: the capital of Japan and its population.` | 270 tok, thinks first, JSON buried after the `think` block | **25 tok, clean JSON, no `think` block** | adapter wins |
| `Write a Python function that returns the second largest number in a list. Handle edge cases.` | still reasoning at the 1600-tok cap, **never emits code** | **emits a correct `O(n)` two-pass function at 1308 tok** | adapter wins |
| `A train travels 120 km in 1.5 h, then 90 km in 1 h. Average speed?` | correct (84 km/h), 307 tok | correct (84 km/h), 481 tok | tie on accuracy, +57 % tokens |
| `Say hello in one word.` | ignores the constraint, thinks past the 120-tok cap | identical failure | no change |

Decode rate: **13.0–14.1 tok/s** merged, 16.3–16.7 tok/s base (V100, fp16, greedy).

### Reading it honestly

The adapter reliably improves **when to stop deliberating and emit the required format**. Both
clear wins are format-compliance wins: JSON-only output and actually producing the code block
instead of thinking indefinitely.

It does **not** increase capability. The arithmetic prompt is answered correctly by both; the
trivia constraint is failed by both. That is consistent with the design: 5.70 M trainable
parameters (0.069 %) on `nn.Linear` modules only, with the 7.75 B expert params frozen. This is a
style/format/stopping-behaviour adapter, not a capability adapter.

It also costs about **+50 % `think` tokens** on reasoning prompts (307 → 481), so pair it with
`repetition_penalty 1.05` and `temp 0.2` rather than llama.cpp's defaults — otherwise the longer
reasoning traces run away inside the `think` block. `run_on_mac.sh` now passes those values.

### Context length: use 8k–16k, declare 32k

The base config declares `max_position_embeddings: 128000`, and KV cache is cheap enough that
memory is not the limit — only 6 of 24 layers are `full_attention` (the other 18 are double-gated
convolutions with `conv_L_cache: 3`), so KV costs **12 KiB/token**:

```
  2,048 tok → 0.02 GiB      32,768 tok → 0.38 GiB
  8,192 tok → 0.09 GiB     128,000 tok → 1.46 GiB
```

Prefill is not the limit either (~2 × 1.5 B active params × n FLOPs; a 32k prompt is ~8 s at a
pessimistic 10 % MFU on a V100).

What limits you is quality. The adapter was trained at `max_seq_len=2048`, so 8k–16k is already
extrapolation, and long-range retrieval is precisely what a 6-attention-layer / 18-conv-layer
hybrid is weakest at. 256k is not reachable by turning up a RoPE scale: RoPE scaling only touches
the 6 attention layers, the conv layers have a fixed 3-token receptive field, no long-context data
was in training, and llama.cpp's `lfm2moe` graph carries no scaling parameters (the converter warns
`Unknown RoPE type: default`).

Practical setting: `-c 32768`. Hermes-style agents compact at 75 % of the declared window, so 32k
gives ~24.5k tokens of real working set while staying near the trained distribution. Going to
128k+ requires long-context fine-tuning with RoPE scaling enabled *during* training (graduated
8k → 16k → 32k), not a runtime flag.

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
| adapter + tokenizer | 21.8 MiB | **Hugging Face Hub**, repo root |
| merged FP16 | 16.1 GiB | **Hugging Face Hub** (`merged/`, 5 shards) |
| GGUF f16 / Q4_K_M | 16.2 GiB / 4.9 GiB | **Hugging Face Hub** (`gguf/`) |
| code, scripts, docs | small | this repository |

Verified on the Hub after upload: 23 files, 37.3 GiB total, `adapter_model.safetensors` present.
The repo is **public** — no token is needed to download, and `run_on_mac.sh` works anonymously.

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
./run_on_mac.sh             # download Q4_K_M (5.2 GB), verify sha256, chat at 32k ctx
./run_on_mac.sh --serve     # [OI]-compatible server on 127.0.0.1:8080
```

`run_on_mac.sh` needs only `brew install llama.cpp` — the model repo is public, so no token is
required (one is used if you have it, for rate limits). It verifies the GGUF magic and the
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
# install ONLY the converter deps into the training venv — see pitfall 8 below
python -m pip install gguf numpy sentencepiece protobuf
python convert_hf_to_gguf.py ~/lfm25-v100-qlora/out/lfm25-merged \
    --outfile lfm25-ft-f16.gguf --outtype f16
./build/bin/llama-quantize lfm25-ft-f16.gguf lfm25-ft-Q4_K_M.gguf Q4_K_M

# on the Mac
brew install llama.cpp
llama-cli -m lfm25-ft-Q4_K_M.gguf -c 32768 \
    --temp 0.2 --top-k 80 --repeat-penalty 1.05 \
    -p "Write a Python one-liner that reverses a string."
llama-server -m lfm25-ft-Q4_K_M.gguf -c 32768 --port 8080      # [OI]-compatible
```

Sizes for 8.47 B params, and whether they fit a 16 GB M5:

| quant | bits | size | 16 GB M5 |
|---|---:|---:|---|
| Q8_0 | 8.5 | 9.00 GB | yes |
| Q6_K | 6.56 | 6.95 GB | yes |
| Q5_K_M | 5.69 | 6.02 GB | yes |
| **Q4_K_M** | 4.85 | **5.16 GB** | yes, comfortable |
| Q3_K_M | 3.91 | 4.14 GB | yes |
| fp16 merge | 16 | 16.94 GB | needs a 32 GB machine |

Decode is bandwidth-bound. **Measured on an Apple Silicon Mac (M-series, Metal, Q4_K_M,
llama.cpp b12774): 111.7 tok/s generation, 118.4 tok/s prompt processing.** That is roughly 8×
the V100's fp16 `transformers` decode (13 tok/s) — different bottleneck entirely, and not
comparable to the V100's training throughput either.

For reference, the same box measured 17.5 tok/s generation for this Q4_K_M through llama.cpp on
the V100, so Metal on Apple Silicon beats a Volta SXM3 for single-stream decode here.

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

---

## Plateau-gated RNN branch (LFM2.5)

Port of `dionaditya/lfm3-plateau` to `Lfm2MoeShortConv`:

- `plateau_rnn_lfm25.py` — grafts an fp32 `hold/reset/cand` Plateau branch + learnable
  `h_scale` onto all 18 conv layers (226.6 M fp32 params); optional Triton scan with
  PyTorch fallback; preserves the quantized `in_proj`/`conv`/`out_proj` modules.
- `train_v100_qlora.py --plateau` — attaches LoRA (excluding `plateau_proj`), keeps the
  Plateau branch trainable, saves `plateau_state.pt` + `plateau_config.json` next to every
  checkpoint, adapter and merged model.
- `load_plateau_model.py` — inference loader for base/merged + adapter + `plateau_state.pt`.
- `prepare_v100_data.py` — registry entries for the six beatsprom 2026 suites
  (`beatsprom_gpu_kernel`, `beatsprom_ebpf_xdp`, `beatsprom_llvm_mlir`,
  `beatsprom_cuda_triton`, `beatsprom_rtl_verilog`, `beatsprom_swe_refactor`).
- `finish_plateau.sh` — unattended chain on the GPU box: train -> merge -> HF upload ->
  verify -> Telegram progress -> CloudRift terminate.

Trained model: https://huggingface.co/dionaditya/lfm25-8b-a1b-plateau-qlora-beatsprom

### Running the Plateau model on a Mac (M5 24 GB)

Two paths:

**A. 4-bit MLX (recommended, ~6 GB RAM).** The Plateau branch is ported to MLX
(`plateau_mlx.py`); the converter streams the merged checkpoint layer by layer
into a 4-bit MLX directory (MoE experts + dense 4-bit, router gate 8-bit,
Plateau branch fp32, embeddings fp16):

```bash
git clone https://github.com/dionaditya/lfm25-v100-qlora && cd lfm25-v100-qlora
./run_plateau_mlx_mac.sh --check
./run_plateau_mlx_mac.sh                    # download merged (16.6 GB) -> convert (~6 GB) -> chat
./run_plateau_mlx_mac.sh --prompt "Write a Triton softmax kernel."
```

Conversion keeps only ~1–2 GB of source weights in RAM at a time, so it fits a
24 GB Mac. After conversion, `~/models/lfm25-plateau-mlx/merged/` and
`plateau_state.safetensors` can be deleted to reclaim ~17 GB. Chat uses
`run_plateau_mlx.py` (mlx-lm `stream_generate`, chat template, temp 0.2 / top-k 80).

**B. Full-fidelity PyTorch MPS (17.5 GB weights).** The Plateau branch is not
representable in GGUF, so the GGUF/`run_on_mac.sh` path above only runs the
earlier non-Plateau fine-tune. The PyTorch path needs the merged FP16 folder +
`plateau_state.pt`:

```bash
./run_plateau_mac.sh --check
sudo sysctl iogpu.wired_limit_mb=20480   # 24 GB M5: leave ~4 GB for macOS
./run_plateau_mac.sh                     # downloads merged/ (~16.6 GB), chats on MPS
./run_plateau_mac.sh --prompt "Write a Triton softmax kernel."
```

Memory: fp16 weights 16.6 GB + Plateau state 0.9 GB (fp32) + KV (12 KiB/token)
+ activations ≈ 19 GB, which fits a 24 GB M5 only with the raised wired limit and
short contexts (2048–4096 tokens; the model was trained at 2048). `bitsandbytes`
4-bit is CUDA-only and is not used. Prompt prefill runs the Plateau fallback as a
Python token loop, so long prompts are slow; decode is interactive.

MLX validation: on a tiny Lfm2Moe model the ported MLX model matches the PyTorch
logits to 2.4e-7 max abs diff, cached decode/chunked prefill matches uncached
logits to 0.0, and a 4-bit conversion loads strict and keeps the same argmax.
