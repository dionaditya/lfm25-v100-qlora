#!/usr/bin/env python3
"""Minimal interactive chat for LFM2.5-8B-A1B + QLoRA adapter + Plateau RNN branch.

Runs on CUDA, Apple MPS, or CPU via ``load_plateau_model``. The merged FP16
folder + plateau_state.pt are loaded, so no bitsandbytes is needed on a Mac.
"""

from __future__ import annotations

import argparse
import sys

import torch

from load_plateau_model import load_plateau_model


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--merged-dir", default=None)
    ap.add_argument("--adapter-dir", default=None)
    ap.add_argument("--model-id", default="LiquidAI/LFM2.5-8B-A1B")
    ap.add_argument("--plateau-state", default=None)
    ap.add_argument("--device", default=None, choices=["cuda", "mps", "cpu"])
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--prompt", default=None, help="single turn, print and exit")
    args = ap.parse_args()

    if not args.merged_dir and not args.adapter_dir:
        ap.error("pass --merged-dir (recommended on Mac) or --adapter-dir")

    model, tok = load_plateau_model(
        model_id=args.model_id,
        adapter_dir=args.adapter_dir,
        merged_dir=args.merged_dir,
        plateau_state=args.plateau_state,
        device=args.device,
    )

    def reply(messages: list[dict[str, str]]) -> str:
        inputs = tok.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
        )
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=True,
                temperature=0.2,
                top_k=80,
                top_p=0.95,
                repetition_penalty=1.05,
            )
        return tok.decode(out[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)

    if args.prompt is not None:
        print(reply([{"role": "user", "content": args.prompt}]))
        return

    messages: list[dict[str, str]] = []
    print("LFM2.5-8B-A1B Plateau chat (Ctrl-C or /exit to quit). Keep prompts short.\n")
    while True:
        try:
            text = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not text:
            continue
        if text in ("/exit", "/quit"):
            break
        messages.append({"role": "user", "content": text})
        try:
            ans = reply(messages)
        except KeyboardInterrupt:
            print("\n[interrupted]")
            continue
        print(f"\nAssistant: {ans}\n")
        messages.append({"role": "assistant", "content": ans})
        # Keep the context near the 2048-token training window.
        if len(messages) > 8:
            messages = messages[-8:]


if __name__ == "__main__":
    sys.exit(main())
