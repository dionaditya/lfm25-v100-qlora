#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
train_v100_qlora.py
===================
QLoRA fine-tuning of ``LiquidAI/LFM2.5-8B-A1B`` on a single NVIDIA V100 SXM2
16GB (SM 7.0), plus optional FP16 merge/export.

V100-specific decisions baked in (no flags needed to get them right):

  * 4-bit NF4 double-quant load with **fp16** compute dtype (Volta has no bf16),
  * ``fp16=True`` / ``bf16=False`` and ``max_grad_norm=0.3`` for FP16 stability,
  * ``attn_implementation="sdpa"`` with an automatic ``"eager"`` fallback,
    because FlashAttention-2 requires SM 8.0+,
  * ``optim="paged_adamw_8bit"`` so optimizer state lives in CPU-backed pages,
  * gradient checkpointing with ``use_reentrant=False``,
  * LoRA target modules **discovered from the model graph** (all ``nn.Linear``
    leaf names, minus ``lm_head`` / ``embed_tokens``) so the hybrid LIV-conv +
    GQA + MoE stack of LFM2.5 is covered without hardcoding Llama names.

The model is ``Lfm2MoeForCausalLM``: 24 layers (13 gated-conv LIV, 5 sliding
window, 6 full attention), 32 experts with 4 active, 128k vocab, tied
embeddings. Total 8.47B params, ~1B active per token.

**VRAM reality check.** ``BitsAndBytesConfig(load_in_4bit=True)`` only
quantizes ``nn.Linear`` modules. LFM2.5 stores each layer's 32 experts as two
3-D ``nn.Parameter`` tensors (``experts.gate_up_proj [32, 3584, 2048]`` and
``experts.down_proj [32, 2048, 1792]``), so those 7.75B expert params stay in
fp16 = **14.44 GiB** regardless of the quantization config. The remaining
0.72B (attention, LIV conv, 2 dense MLPs, embeddings) quantizes to ~0.73 GiB.
Base footprint is therefore ~15.2 GiB, which does not fit a 16 GB card — the
load OOMs inside transformers' weight-CONVERSION step while ``torch.cat``-ing
the per-expert checkpoint tensors. A 32 GB V100 (SXM3) holds it with room for
4096-token activations under gradient checkpointing.

Usage
-----
    python train_v100_qlora.py \
        --data-dir ./data --output-dir ./out/lfm25-qlora \
        --max-seq-len 4096 --epochs 2 --merge-weights

    # 30-step smoke test that proves the whole stack works
    python train_v100_qlora.py --data-dir ./data_smoke --output-dir ./out/smoke \
        --max-seq-len 1024 --max-steps 30 --save-steps 10 --eval-steps 10
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from typing import Any, Dict, List, Optional

import torch

# LFM2.5's chat template writes its markers with whitespace control:
#   {%- generation -%} ... {%- endgeneration -%}
# A literal "{% generation %}" check misses them, which would silently
# disable assistant-only loss.
GEN_MARKER_RE = re.compile(r"{%-?\s*generation\s*-?%}")


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def log(msg: str) -> None:
    print(f"[train] {msg}", flush=True)


def gb(n_bytes: int) -> float:
    return n_bytes / (1024 ** 3)


def patch_moe_bandwidth() -> None:
    """Fix transformers' MoE dispatcher on torch builds without clock info.

    ``transformers.integrations.moe._cuda_strategy`` estimates memory bandwidth
    from ``torch.cuda.get_device_properties().memory_clock_rate`` and
    ``memory_bus_width``. torch 2.7 no longer exposes either attribute, so every
    forward pass through an ``Lfm2MoeExperts`` layer raises
    ``AttributeError: 'torch._C._CudaDeviceProperties' object has no attribute
    'memory_clock_rate'``. Substitute a constant bandwidth; it only shifts the
    batched_mm/grouped_mm crossover, both implementations stay exact.
    """
    try:
        from transformers.integrations import moe as _moe
    except Exception as exc:  # pragma: no cover
        log(f"moe patch skipped ({type(exc).__name__}); not needed on this stack")
        return

    props = torch.cuda.get_device_properties(0)
    if hasattr(props, "memory_clock_rate") and hasattr(props, "memory_bus_width"):
        log("moe bandwidth lookup is intact; no patch needed")
        return

    bandwidth = 900e9  # V100 SXM2/SXM3 HBM2 ≈ 900 GB/s

    def _cuda_strategy(device, _bw: float = bandwidth):
        # Second element: native grouped_mm kernel exists only on Hopper/Blackwell.
        return _bw, False

    _moe._cuda_strategy = _cuda_strategy
    try:
        _moe._DEVICE_STRATEGIES["cuda"] = _cuda_strategy
    except Exception:  # pragma: no cover
        pass
    log(f"patched transformers.integrations.moe._cuda_strategy "
        f"(torch {torch.__version__} exposes no memory_clock_rate; "
        f"assuming {bandwidth / 1e9:.0f} GB/s)")


def force_eager_experts(model: torch.nn.Module) -> None:
    """Pin the MoE expert dispatch to the reference ('eager') implementation.

    SM 7.0 has no native grouped matmul, so 'grouped_mm' loops over the experts
    hit and syncs with the host. 'eager' is the plain autograd path: same math,
    fewer surprises, and it never calls the bandwidth estimator.
    """
    before = getattr(model.config, "_experts_implementation", None)
    try:
        model.config._experts_implementation = "eager"
        log(f"experts implementation: {before} -> eager")
    except Exception as exc:  # pragma: no cover
        log(f"could not force eager experts ({exc}); continuing with {before}")


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="QLoRA SFT for LFM2.5-8B-A1B on a V100 SXM2 16GB.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # model / io
    p.add_argument("--model-id", default="LiquidAI/LFM2.5-8B-A1B")
    p.add_argument("--data-dir", default="./data", help="dir with train.jsonl / valid.jsonl")
    p.add_argument("--output-dir", default="./out/lfm25-qlora", help="adapter + checkpoints")
    p.add_argument("--merged-dir", default="./out/lfm25-merged", help="full merged model dir")
    p.add_argument("--merge-weights", action="store_true",
                   help="after training, merge the adapter into an FP16 model on CPU")
    p.add_argument("--verify-generation", action="store_true",
                   help="after merging, load the merged model in 4-bit and generate a sample")

    # sequence / batching
    p.add_argument("--max-seq-len", type=int, default=4096, choices=range(512, 6145),
                   metavar="{512..6144}", help="training sequence length")
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--packing", action="store_true",
                   help="pack multiple samples per sequence (faster, default off)")

    # optimisation
    p.add_argument("--epochs", type=float, default=2.0)
    p.add_argument("--lr", type=float, default=1.5e-5)
    p.add_argument("--warmup-ratio", type=float, default=0.03)
    p.add_argument("--max-grad-norm", type=float, default=0.3)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--max-steps", type=int, default=-1,
                   help="stop after N optimizer steps (-1 = use --epochs)")

    # lora
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--target-modules", nargs="*", default=None,
                   help="override auto-discovery of nn.Linear leaf names")

    # Plateau-gated RNN branch grafted on the conv layers (port of lfm3-plateau)
    p.add_argument("--plateau", action="store_true",
                   help="graft fp32 Plateau RNN branch onto every conv layer and train it")
    p.add_argument("--hold-bias", type=float, default=4.0)
    p.add_argument("--reset-bias", type=float, default=-2.0)
    p.add_argument("--cand-std", type=float, default=2e-3)
    p.add_argument("--h-scale-init", type=float, default=0.1)

    # bookkeeping
    p.add_argument("--logging-steps", type=int, default=5)
    p.add_argument("--save-steps", type=int, default=200)
    p.add_argument("--eval-steps", type=int, default=200)
    p.add_argument("--save-total-limit", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--hf-token", default=os.environ.get("HF_TOKEN"))
    p.add_argument("--resume", action="store_true",
                   help="resume from the last checkpoint in --output-dir")
    return p.parse_args(argv)


# --------------------------------------------------------------------------- #
# LoRA target discovery
# --------------------------------------------------------------------------- #

EXCLUDE_PATTERNS = ("lm_head", "embed_tokens", "plateau_proj")


def discover_linear_targets(model: torch.nn.Module) -> tuple[List[str], Dict[str, int]]:
    """Return (leaf module names to adapt, histogram of those leaf names)."""
    leaf_names: Dict[str, int] = {}
    excluded: List[str] = []
    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        if any(pat in name for pat in EXCLUDE_PATTERNS):
            excluded.append(name)
            continue
        leaf = name.split(".")[-1]
        leaf_names[leaf] = leaf_names.get(leaf, 0) + 1
    targets = sorted(leaf_names)
    log(f"discovered {sum(leaf_names.values())} nn.Linear modules "
        f"in {len(targets)} distinct leaf names (excluded {len(excluded)}: "
        f"{sorted({n.split('.')[-1] for n in excluded})})")
    for leaf, count in sorted(leaf_names.items(), key=lambda kv: -kv[1]):
        log(f"    {leaf:24} x{count}")
    return targets, leaf_names


def count_matched_modules(model: torch.nn.Module, targets: List[str]) -> int:
    n = 0
    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        if any(pat in name for pat in EXCLUDE_PATTERNS):
            continue
        if any(name.endswith("." + t) for t in targets):
            n += 1
    return n


# --------------------------------------------------------------------------- #
# Callbacks
# --------------------------------------------------------------------------- #

def make_callbacks():
    from transformers import TrainerCallback

    class VramLogger(TrainerCallback):
        """Report allocated / reserved / peak VRAM next to every log line."""

        def on_log(self, args, state, control, logs=None, **kwargs):  # noqa: D102
            if not torch.cuda.is_available():
                return
            alloc = gb(torch.cuda.memory_allocated())
            reserved = gb(torch.cuda.memory_reserved())
            peak = gb(torch.cuda.max_memory_allocated())
            log(f"vram step={state.global_step} alloc={alloc:.2f}GiB "
                f"reserved={reserved:.2f}GiB peak={peak:.2f}GiB")

        def on_step_end(self, args, state, control, **kwargs):  # noqa: D102
            # Fail fast on FP16 overflow instead of training a dead model.
            if state.log_history:
                loss = state.log_history[-1].get("loss")
                if isinstance(loss, float) and (math.isnan(loss) or math.isinf(loss)):
                    log(f"FATAL: non-finite loss ({loss}) at step {state.global_step}; "
                        f"stopping. Lower --lr or --max-seq-len.")
                    control.should_training_stop = True

    return [VramLogger()]


# --------------------------------------------------------------------------- #
# Model / tokenizer loading
# --------------------------------------------------------------------------- #

def load_tokenizer(model_id: str, hf_token: Optional[str]):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id, token=hf_token, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    # LFM2.5's template contains {%- generation -%} blocks -> assistant-only loss works.
    tok._hermes_generation_blocks = bool(GEN_MARKER_RE.search(tok.chat_template or ""))
    return tok


def load_quantized_model(model_id: str, hf_token: Optional[str], attn_impl: str):
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    common: Dict[str, Any] = dict(
        quantization_config=bnb,
        attn_implementation=attn_impl,
        device_map={"": 0},
        low_cpu_mem_usage=True,
        token=hf_token,
    )
    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float16, **common)
    except TypeError:
        # transformers < 5 spells it torch_dtype
        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16, **common)
    model.config.use_cache = False
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    return model


def build_model_and_tokenizer(args):
    """Load 4-bit model + tokenizer, retrying attention backends on Volta."""
    tok = load_tokenizer(args.model_id, args.hf_token)

    last_exc: Optional[Exception] = None
    for attn in ("sdpa", "eager"):
        try:
            log(f"loading {args.model_id} in 4-bit NF4 (attn_implementation={attn})")
            model = load_quantized_model(args.model_id, args.hf_token, attn)
            force_eager_experts(model)
            if getattr(args, "plateau", False):
                from plateau_rnn_lfm25 import graft_plateau
                idxs = graft_plateau(
                    model, hold_bias=args.hold_bias, reset_bias=args.reset_bias,
                    cand_std=args.cand_std, h_scale_init=args.h_scale_init,
                )
                pparams = [p for n, p in model.named_parameters()
                           if "plateau_proj" in n or "h_scale" in n]
                log(f"grafted Plateau RNN onto {len(idxs)} conv layers "
                    f"({sum(p.numel() for p in pparams) / 1e6:.2f}M fp32 params)")
                if hasattr(model, "enable_input_require_grads"):
                    model.enable_input_require_grads()
            log(f"loaded: {type(model).__name__} | "
                f"params={sum(p.numel() for p in model.parameters()) / 1e9:.2f}B | "
                f"attn={getattr(model.config, '_attn_implementation', attn)} | "
                f"VRAM={gb(torch.cuda.memory_allocated()):.2f} GiB")
            return model, tok
        except Exception as exc:  # pragma: no cover - depends on runtime
            last_exc = exc
            log(f"load with attn_implementation={attn} failed: "
                f"{type(exc).__name__}: {str(exc)[:300]}")
    raise RuntimeError(f"could not load {args.model_id}: {last_exc}")


# --------------------------------------------------------------------------- #
# Dataset loading
# --------------------------------------------------------------------------- #

def load_jsonl_split(path: str):
    from datasets import load_dataset

    if not os.path.exists(path):
        raise FileNotFoundError(path)
    ds = load_dataset("json", data_files=path, split="train")
    log(f"loaded {len(ds)} rows from {path}")
    return ds


# --------------------------------------------------------------------------- #
# Trainer construction
# --------------------------------------------------------------------------- #

def build_sft_config(args, assistant_only: bool, n_train: int = 0):
    from trl import SFTConfig

    # trl >= 1.20 removed `warmup_ratio` from SFTConfig (only `warmup_steps`
    # remains), so derive the step count here.
    if args.max_steps > 0:
        total_steps = args.max_steps
    else:
        per_epoch = max(1, math.ceil(n_train / (args.batch_size * args.grad_accum)))
        total_steps = max(1, int(per_epoch * args.epochs))
    warmup_steps = max(1, int(round(total_steps * args.warmup_ratio)))
    log(f"schedule: {total_steps} optimizer steps, warmup {warmup_steps} "
        f"(ratio {args.warmup_ratio})")

    base: Dict[str, Any] = dict(
        output_dir=args.output_dir,
        max_length=args.max_seq_len,
        packing=args.packing,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        lr_scheduler_type="cosine",
        warmup_steps=warmup_steps,
        weight_decay=args.weight_decay,
        max_grad_norm=args.max_grad_norm,
        fp16=True,                 # V100: FP16 only, never BF16
        bf16=False,
        tf32=False,                # no TF32 on Volta either
        optim="paged_adamw_8bit",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=args.logging_steps,
        logging_first_step=True,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        eval_accumulation_steps=1,
        prediction_loss_only=True,
        report_to=[],
        seed=args.seed,
        data_seed=args.seed,
        dataloader_num_workers=args.num_workers,
        dataloader_pin_memory=True,
        remove_unused_columns=True,
        assistant_only_loss=assistant_only,
    )
    try:
        return SFTConfig(**base)
    except TypeError as exc:
        # Older/newer transformers spell evaluation_strategy differently.
        if "evaluation_strategy" in str(exc) or "eval_strategy" in str(exc):
            base["evaluation_strategy"] = base.pop("eval_strategy")
            return SFTConfig(**base)
        raise


def make_plateau_state_callback(args):
    """Persist the fp32 Plateau branch next to every PEFT checkpoint."""
    from transformers import TrainerCallback

    class PlateauStateSaver(TrainerCallback):
        def _save(self, model, outdir):
            from plateau_rnn_lfm25 import plateau_state_dict
            os.makedirs(outdir, exist_ok=True)
            torch.save(plateau_state_dict(model), os.path.join(outdir, "plateau_state.pt"))
            with open(os.path.join(outdir, "plateau_config.json"), "w") as f:
                json.dump({
                    "hold_bias": args.hold_bias,
                    "reset_bias": args.reset_bias,
                    "cand_std": args.cand_std,
                    "h_scale_init": args.h_scale_init,
                    "base_model": args.model_id,
                }, f, indent=2)

        def on_save(self, args, state, control, model=None, **kwargs):
            if model is not None:
                self._save(model, os.path.join(
                    args.output_dir, f"checkpoint-{state.global_step}"))
            return control

    return PlateauStateSaver()


def build_trainer(args, model, tokenizer, train_ds, eval_ds, target_modules: List[str]):
    from peft import LoraConfig
    from trl import SFTTrainer

    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules,
    )

    assistant_only = bool(getattr(tokenizer, "_hermes_generation_blocks", False))
    if not assistant_only:
        log("WARNING: chat template has no {% generation %} markers; "
            "training on all tokens instead of assistant turns only.")
    else:
        log("chat template exposes {% generation %} -> assistant_only_loss=True")

    sft_args = build_sft_config(args, assistant_only, n_train=len(train_ds))
    callbacks = make_callbacks()

    if getattr(args, "plateau", False):
        from peft import get_peft_model
        # Build the adapter before SFTTrainer so the grafted fp32 Plateau
        # parameters survive and stay trainable (get_peft_model freezes all
        # non-LoRA params, so they are re-enabled explicitly here).
        model = get_peft_model(model, peft_config)
        for name, param in model.named_parameters():
            if "plateau_proj" in name or "h_scale" in name:
                param.requires_grad_(True)
        log("PEFT adapter attached; Plateau branch trainable")
        callbacks.append(make_plateau_state_callback(args))
        peft_config = None

    trainer = SFTTrainer(
        model=model,
        args=sft_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        processing_class=tokenizer,
        peft_config=peft_config,
        callbacks=callbacks,
    )
    return trainer


# --------------------------------------------------------------------------- #
# Merge / export
# --------------------------------------------------------------------------- #

def merge_adapter(args, tokenizer) -> None:
    """Reload the base model in FP16 on CPU and merge the LoRA adapter into it."""
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    adapter_dir = args.output_dir
    if not os.path.isdir(adapter_dir):
        raise FileNotFoundError(f"adapter dir not found: {adapter_dir}")

    log(f"merging adapter {adapter_dir} into FP16 base on CPU "
        f"(~16.9 GB RAM, 52 GB available)")
    t0 = time.time()
    base = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        dtype=torch.float16,
        device_map={"": "cpu"},
        low_cpu_mem_usage=True,
        token=args.hf_token,
    )
    merged = PeftModel.from_pretrained(base, adapter_dir, torch_dtype=torch.float16)
    merged = merged.merge_and_unload()
    merged.config.use_cache = True

    os.makedirs(args.merged_dir, exist_ok=True)
    merged.save_pretrained(args.merged_dir, safe_serialization=True, max_shard_size="4GB")
    tokenizer.save_pretrained(args.merged_dir)
    if getattr(args, "plateau", False):
        import shutil
        src_state = os.path.join(adapter_dir, "plateau_state.pt")
        if os.path.exists(src_state):
            shutil.copy2(src_state, os.path.join(args.merged_dir, "plateau_state.pt"))
        src_cfg = os.path.join(adapter_dir, "plateau_config.json")
        if os.path.exists(src_cfg):
            shutil.copy2(src_cfg, os.path.join(args.merged_dir, "plateau_config.json"))
        log("copied plateau_state.pt + plateau_config.json into the merged dir "
            "(serving still needs graft_plateau + load_plateau_state)")

    total = 0
    for name in sorted(os.listdir(args.merged_dir)):
        path = os.path.join(args.merged_dir, name)
        if os.path.isfile(path):
            total += os.path.getsize(path)
    log(f"merged model written to {args.merged_dir} "
        f"({total / 1024 ** 3:.2f} GiB, {time.time() - t0:.0f}s)")

    del merged, base
    import gc

    gc.collect()


def verify_generation(args, tokenizer) -> None:
    """Load the merged model in 4-bit and generate a short answer."""
    log("verifying merged model with a 4-bit generation test")
    patch_moe_bandwidth()
    model = load_quantized_model(args.merged_dir, args.hf_token, "sdpa")
    force_eager_experts(model)
    if getattr(args, "plateau", False):
        state_path = os.path.join(args.merged_dir, "plateau_state.pt")
        if os.path.exists(state_path):
            from plateau_rnn_lfm25 import graft_plateau, load_plateau_state
            graft_plateau(model)
            load_plateau_state(model, torch.load(state_path, weights_only=False))
            log(f"loaded Plateau state from {state_path}")
    messages = [{"role": "user", "content": "Write a Python one-liner that reverses a string."}]
    inputs = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
    ).to("cuda")
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=96, do_sample=False,
                             temperature=None, top_p=None, top_k=None)
    text = tokenizer.decode(out[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
    log("---- sample generation ----")
    log(text.strip()[:800])
    log("---------------------------")
    del model
    torch.cuda.empty_cache()


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    # LFM2.5's LIV conv layers try to pull a prebuilt `causal_conv1d` kernel from
    # kernels-community/mamba-ssm on the Hub. transformers refuses to load it
    # without trust_remote_code (untrusted publisher), and no prebuilt variant
    # targets SM 7.0 anyway. Disable hub kernels so the reference PyTorch
    # implementation is used deterministically instead of raising.
    os.environ.setdefault("USE_HUB_KERNELS", "0")

    if not torch.cuda.is_available():
        log("FATAL: CUDA is not available. Run this on the GPU box.")
        return 2

    props = torch.cuda.get_device_properties(0)
    log(f"GPU: {props.name} | {gb(props.total_memory):.1f} GiB | SM {props.major}.{props.minor} "
        f"| torch {torch.__version__} | cuda {torch.version.cuda}")
    if props.major < 8:
        log("V100-class GPU detected: FP16 + SDPA/eager only (no bf16, no FlashAttention-2)")
    arch = torch.cuda.get_arch_list()
    if f"sm_{props.major}{props.minor}" not in arch:
        log(f"FATAL: this torch build has no kernel for sm_{props.major}{props.minor} "
            f"(arch list: {arch}). Install a torch wheel that still ships sm_70.")
        return 2
    torch.backends.cudnn.benchmark = True

    # Must run before any MoE forward pass (generation, eval, training).
    patch_moe_bandwidth()

    os.makedirs(args.output_dir, exist_ok=True)

    train_ds = load_jsonl_split(os.path.join(args.data_dir, "train.jsonl"))
    valid_ds = load_jsonl_split(os.path.join(args.data_dir, "valid.jsonl"))
    if len(train_ds) == 0:
        log("FATAL: empty training set")
        return 2

    model, tokenizer = build_model_and_tokenizer(args)

    if args.target_modules:
        targets = list(args.target_modules)
        log(f"using user-supplied target modules: {targets}")
    else:
        targets, _ = discover_linear_targets(model)

    matched = count_matched_modules(model, targets)
    log(f"LoRA will wrap {matched} nn.Linear modules with r={args.lora_r}, "
        f"alpha={args.lora_alpha}")

    trainer = build_trainer(args, model, tokenizer, train_ds, valid_ds, targets)

    n_params = sum(p.numel() for p in trainer.model.parameters())
    n_trainable = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
    log(f"trainable {n_trainable / 1e6:.2f}M / {n_params / 1e9:.2f}B "
        f"({100 * n_trainable / n_params:.3f}%)")

    steps_per_epoch = math.ceil(
        len(train_ds) / (args.batch_size * args.grad_accum)
    )
    log(f"dataset: {len(train_ds)} train / {len(valid_ds)} valid | "
        f"~{steps_per_epoch} optimizer steps/epoch | max_seq_len={args.max_seq_len}")

    t0 = time.time()
    train_result = trainer.train(
        resume_from_checkpoint=args.resume or None
    )
    elapsed = time.time() - t0
    log(f"training finished in {elapsed / 3600:.2f}h | "
        f"steps={train_result.global_step} | "
        f"loss={train_result.training_loss:.4f}")
    if torch.cuda.is_available():
        log(f"peak VRAM: {gb(torch.cuda.max_memory_allocated()):.2f} GiB")

    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    if getattr(args, "plateau", False):
        from plateau_rnn_lfm25 import plateau_state_dict
        torch.save(plateau_state_dict(trainer.model),
                   os.path.join(args.output_dir, "plateau_state.pt"))
        with open(os.path.join(args.output_dir, "plateau_config.json"), "w") as fh:
            json.dump({
                "hold_bias": args.hold_bias,
                "reset_bias": args.reset_bias,
                "cand_std": args.cand_std,
                "h_scale_init": args.h_scale_init,
                "base_model": args.model_id,
            }, fh, indent=2)
        log(f"Plateau state saved ({os.path.getsize(os.path.join(args.output_dir, 'plateau_state.pt')) / 1e6:.1f} MB)")
    metrics = dict(train_result.metrics)
    metrics["peak_vram_gib"] = round(gb(torch.cuda.max_memory_allocated()), 3)
    metrics["trainable_params"] = n_trainable
    with open(os.path.join(args.output_dir, "train_metrics.json"), "w") as fh:
        json.dump(metrics, fh, indent=2)
    log(f"adapter + tokenizer saved to {args.output_dir}")

    # Free the training model before the merge pass so the FP16 copy has room.
    del trainer, model
    torch.cuda.empty_cache()
    import gc

    gc.collect()

    if args.merge_weights:
        merge_adapter(args, tokenizer)
        if args.verify_generation:
            verify_generation(args, tokenizer)
    else:
        log("skipping merge (pass --merge-weights to export a full FP16 model)")

    log("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
