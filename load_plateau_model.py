#!/usr/bin/env python3
"""Load LFM2.5-8B-A1B + a QLoRA adapter + the grafted Plateau RNN branch.

The Plateau branch is NOT part of the PEFT adapter or merged checkpoint; it is
saved separately as ``plateau_state.pt`` next to the adapter/merged directory.
Use this helper for inference/eval:

    python load_plateau_model.py --model-id LiquidAI/LFM2.5-8B-A1B \
        --adapter-dir ./out/lfm25-qlora --prompt "Write a Triton softmax kernel."

or import ``load_plateau_model`` from your own server.
"""

from __future__ import annotations

import argparse
import os

import torch

from plateau_rnn_lfm25 import graft_plateau, load_plateau_state


def _default_device():
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_plateau_model(model_id="LiquidAI/LFM2.5-8B-A1B", adapter_dir=None,
                       merged_dir=None, plateau_state=None, load_in_4bit=False,
                       device_map=None, device=None, attn_implementation="sdpa"):
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    device = device or _default_device()
    if load_in_4bit and device != "cuda":
        raise ValueError("load_in_4bit needs a CUDA GPU (bitsandbytes has no MPS build); "
                         "on a Mac use the merged FP16 folder on MPS instead")
    base = merged_dir or model_id
    tok = AutoTokenizer.from_pretrained(base)
    kwargs = dict(device_map=device_map or {"": device},
                  attn_implementation=attn_implementation)
    if load_in_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        kwargs["dtype"] = torch.float16
    else:
        kwargs["dtype"] = torch.float16 if device in ("cuda", "mps") else torch.bfloat16

    model = AutoModelForCausalLM.from_pretrained(base, **kwargs)
    if hasattr(model, "config"):
        model.config.use_cache = True

    state_path = plateau_state
    if adapter_dir:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter_dir)
        state_path = state_path or os.path.join(adapter_dir, "plateau_state.pt")
    elif state_path is None and merged_dir:
        state_path = os.path.join(merged_dir, "plateau_state.pt")

    if state_path and os.path.exists(state_path):
        graft_plateau(model)
        load_plateau_state(model, torch.load(state_path, map_location="cpu",
                                            weights_only=False))
    else:
        raise FileNotFoundError(
            "plateau_state.pt not found — pass --plateau-state or an --adapter-dir/"
            "--merged-dir that contains it")
    model.eval()
    return model, tok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", default="LiquidAI/LFM2.5-8B-A1B")
    ap.add_argument("--adapter-dir", default=None)
    ap.add_argument("--merged-dir", default=None)
    ap.add_argument("--plateau-state", default=None)
    ap.add_argument("--4bit", dest="load_in_4bit", action="store_true")
    ap.add_argument("--prompt", default="Write a Triton softmax kernel in 20 lines.")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--device", default=None, choices=["cuda", "mps", "cpu"],
                    help="default: cuda if available, else mps, else cpu")
    args = ap.parse_args()

    model, tok = load_plateau_model(
        model_id=args.model_id, adapter_dir=args.adapter_dir,
        merged_dir=args.merged_dir, plateau_state=args.plateau_state,
        load_in_4bit=args.load_in_4bit, device=args.device,
    )
    msgs = [{"role": "user", "content": args.prompt}]
    inputs = tok.apply_chat_template(msgs, add_generation_prompt=True,
                                     return_tensors="pt", return_dict=True)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=args.max_new_tokens,
                             do_sample=False, temperature=None, top_p=None, top_k=None)
    print(tok.decode(out[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True))


if __name__ == "__main__":
    main()
