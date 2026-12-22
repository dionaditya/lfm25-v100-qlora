#!/usr/bin/env python3
"""Chat with the MLX-converted LFM2.5-8B-A1B Plateau model on Apple Silicon."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import plateau_mlx  # noqa: F401  patches mlx_lm LFM2-MoE classes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=str(Path.home() / "models/lfm25-plateau-mlx"))
    ap.add_argument("--prompt", default=None, help="single prompt, print and exit")
    ap.add_argument("--prompt-file", default=None, help="read single prompt from file")
    ap.add_argument("--max-tokens", type=int, default=-1,
                    help="max generated tokens; -1 (default) = until EOS")
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=80)
    ap.add_argument("--chat", action="store_true", help="interactive chat loop")
    ap.add_argument("--warn-context", type=int, default=8192,
                    help="warn when prompt exceeds this many tokens (trained at 2048)")
    args = ap.parse_args()
    if args.prompt_file:
        args.prompt = Path(args.prompt_file).read_text()

    from mlx_lm import load, stream_generate

    print(f"[mlx] loading {args.model_dir} ...", flush=True)
    model, tok = load(args.model_dir)
    print("[mlx] ready", flush=True)

    def run(messages):
        prompt = tok.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
        )
        n_prompt = len(tok.encode(prompt))
        if n_prompt > args.warn_context:
            print(f"[mlx] prompt is {n_prompt} tokens; model was fine-tuned at 2048 — "
                  f"quality can degrade well before 8k+", flush=True)
        text = ""
        last = None
        first = True
        for r in stream_generate(
            model, tok, prompt=prompt, max_tokens=args.max_tokens,
            sampler=_make_sampler(args.temperature, args.top_p, args.top_k),
        ):
            if first:
                print(f"[mlx] prefill {r.prompt_tokens} tok @ {r.prompt_tps:.1f} tok/s, "
                      f"peak mem {r.peak_memory:.2f} GB", flush=True)
                first = False
            print(r.text, end="", flush=True)
            text += r.text
            last = r
        if last is not None:
            print(f"\n[mlx] generated {last.generation_tokens} tok @ "
                  f"{last.generation_tps:.1f} tok/s ({last.finish_reason})", flush=True)
        else:
            print(flush=True)
        return text

    if not args.chat or args.prompt:
        prompt = args.prompt or "Write a Triton softmax kernel in 20 lines."
        run([{"role": "user", "content": prompt}])
        return

    messages = []
    print("LFM2.5-8B-A1B Plateau (MLX) chat — /exit to quit. Keep context short.\n")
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
        print("\nAssistant: ", end="", flush=True)
        ans = run(messages)
        print()
        messages.append({"role": "assistant", "content": ans})
        if len(messages) > 8:
            messages = messages[-8:]


def _make_sampler(temp: float, top_p: float, top_k: int):
    from mlx_lm.sample_utils import make_sampler

    if temp <= 0:
        return make_sampler(temp=0.0)
    return make_sampler(temp=temp, top_p=top_p, top_k=top_k)


if __name__ == "__main__":
    sys.exit(main())
