#!/usr/bin/env python3
"""Stream-convert the LFM2.5 Plateau QLoRA merged checkpoint to MLX format.

Reads the Hugging Face merged/ safetensors shards one layer at a time (low
RAM: ~1-2 GB peak instead of the full 17 GB), quantizes base weights (4-bit
group 64, router gate 8-bit) while keeping the Plateau branch in fp32, and
writes an mlx-lm-compatible directory including config + quant metadata.

Usage on Apple Silicon (after `pip install "mlx[cpu]" mlx-lm safetensors`):

    python convert_plateau_mlx.py \
        --merged-dir ~/models/lfm25-plateau/merged \
        --out ~/models/lfm25-plateau-mlx

The plateau state is read from merged/plateau_state.safetensors if present,
otherwise merged/plateau_state.pt (requires torch).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
from pathlib import Path

import mlx.core as mx

# --------------------------------------------------------------------------- #
# Plateau state loading
# --------------------------------------------------------------------------- #


def load_plateau_flat(path: Path) -> dict[str, mx.array]:
    """Return {mlx_param_name: mx.array} for the Plateau branch."""
    if path.suffix == ".safetensors":
        raw = mx.load(str(path))
        out: dict[str, mx.array] = {}
        for k, v in raw.items():
            if k.startswith("model.layers."):
                out[k] = v
            elif k.startswith("layers."):  # canonical compact form
                layer, rest = k.split(".", 1)
                out[f"model.layers.{layer}.conv.{rest}"] = v
            else:
                raise ValueError(f"unexpected plateau key: {k}")
        return out

    # torch .pt: nested {layer_idx: {plateau_proj.weight, plateau_proj.bias, h_scale}}
    import torch  # noqa: F401  (only needed for .pt)

    state = torch.load(path, map_location="cpu", weights_only=False)
    out = {}
    for idx, sd in state.items():
        base = f"model.layers.{int(idx)}.conv"
        for name, t in sd.items():
            arr = t.detach().cpu().to(torch.float32).numpy()
            out[f"{base}.{name}"] = mx.array(arr)
    return out


# --------------------------------------------------------------------------- #
# HF merged tensor access
# --------------------------------------------------------------------------- #


class HFDirReader:
    def __init__(self, merged_dir: Path):
        from safetensors import safe_open

        self.dir = merged_dir
        index_path = merged_dir / "model.safetensors.index.json"
        if index_path.exists():
            idx = json.loads(index_path.read_text())
            self.weight_map = idx["weight_map"]
        else:
            files = sorted(glob_safetensors(merged_dir))
            if not files:
                raise FileNotFoundError(f"no model*.safetensors in {merged_dir}")
            self.weight_map = {}
            for f in files:
                with safe_open(str(f), framework="numpy") as h:
                    for k in h.keys():
                        self.weight_map[k] = f.name
        self._handles = {}
        self._safe_open = safe_open

    def _handle(self, filename: str):
        if filename not in self._handles:
            self._handles[filename] = self._safe_open(
                str(self.dir / filename), framework="numpy"
            )
        return self._handles[filename]

    def get(self, name: str):
        filename = self.weight_map.get(name)
        if filename is None:
            raise KeyError(f"tensor {name} not found in merged checkpoint")
        return self._handle(filename).get_tensor(name)

    def close(self):
        for h in self._handles.values():
            try:
                h.__exit__(None, None, None)
            except Exception:
                pass
        self._handles.clear()


def glob_safetensors(d: Path):
    return [p for p in d.glob("*.safetensors") if p.name.startswith("model")]


# --------------------------------------------------------------------------- #
# Quantization helpers (produce the parameter names mlx_lm loads)
# --------------------------------------------------------------------------- #


def quant_params(w, name: str, bits: int, group_size: int):
    w = w if isinstance(w, mx.array) else mx.array(w)
    qw, scales, *biases = mx.quantize(w, group_size=group_size, bits=bits, mode="affine")
    mx.eval(qw, scales, *biases)
    out = {f"{name}.weight": qw, f"{name}.scales": scales}
    if biases:
        out[f"{name}.biases"] = biases[0]
    return out


def put_weight(t: dict, name: str, w, bits: int | None, group_size: int) -> bool:
    """Quantize into ``t`` if allowed; return True if quantized."""
    w = w if isinstance(w, mx.array) else mx.array(w)
    if bits and w.shape[-1] % group_size == 0:
        t.update(quant_params(w, name, bits, group_size))
        return True
    t[name + ".weight"] = w
    return False


# --------------------------------------------------------------------------- #
# Conversion
# --------------------------------------------------------------------------- #


def convert(merged_dir: Path, out_dir: Path, plateau_state: Path | None,
            bits: int = 4, group_size: int = 64, gate_bits: int = 8,
            quantize: bool = True):
    config = json.loads((merged_dir / "config.json").read_text())
    hidden = config["hidden_size"]
    n_layers = config["num_hidden_layers"]
    n_dense = config.get("num_dense_layers", 0)
    n_experts = config["num_experts"]
    layer_types = config.get("layer_types") or []
    if not layer_types:
        raise ValueError("config.layer_types missing")

    if plateau_state is None:
        for cand in ("plateau_state.safetensors", "plateau_state.pt"):
            if (merged_dir / cand).exists():
                plateau_state = merged_dir / cand
                break
    if plateau_state is None or not Path(plateau_state).exists():
        raise FileNotFoundError("plateau_state.safetensors / .pt not found")
    plateau_state = Path(plateau_state)
    plateau = load_plateau_flat(plateau_state)
    for i in range(n_layers):
        if layer_types[i] != "conv":
            continue
        for key in ("plateau_proj.weight", "plateau_proj.bias", "h_scale"):
            p = f"model.layers.{i}.conv.{key}"
            if p not in plateau:
                raise KeyError(f"plateau state missing {p}")
    print(f"[convert] loaded plateau state: {len(plateau)} tensors from {plateau_state.name}")

    if out_dir.exists():
        if any(out_dir.iterdir()):
            raise SystemExit(f"output dir {out_dir} exists and is not empty")
    out_dir.mkdir(parents=True, exist_ok=True)

    reader = HFDirReader(merged_dir)
    total_files = 1 + n_layers

    def write_shard(index: int, tensors: dict):
        if not tensors:
            return
        for k, v in tensors.items():
            if not isinstance(v, mx.array):
                raise TypeError(f"{k}: expected mx.array")
        fname = f"model-{index:05d}-of-{total_files:05d}.safetensors"
        mx.save_safetensors(str(out_dir / fname), tensors)
        mb = (out_dir / fname).stat().st_size / 1e6
        print(f"[convert] wrote {fname} ({mb:.1f} MB, {len(tensors)} tensors)")

    # ---- embeddings / final norm ------------------------------------------
    head = {}
    head["model.embed_tokens.weight"] = mx.array(reader.get("model.embed_tokens.weight"))
    head["model.embedding_norm.weight"] = mx.array(reader.get("model.embedding_norm.weight"))
    write_shard(1, head)
    del head

    quant_overrides: dict[str, dict] = {}

    for i in range(n_layers):
        prefix = f"model.layers.{i}"
        hf = prefix
        t: dict[str, mx.array] = {}
        t[f"{prefix}.operator_norm.weight"] = mx.array(reader.get(f"{hf}.operator_norm.weight"))
        t[f"{prefix}.ffn_norm.weight"] = mx.array(reader.get(f"{hf}.ffn_norm.weight"))

        if layer_types[i] == "full_attention":
            t[f"{prefix}.self_attn.q_layernorm.weight"] = mx.array(
                reader.get(f"{hf}.self_attn.q_layernorm.weight"))
            t[f"{prefix}.self_attn.k_layernorm.weight"] = mx.array(
                reader.get(f"{hf}.self_attn.k_layernorm.weight"))
            for proj in ("q_proj", "k_proj", "v_proj", "out_proj"):
                name = f"{prefix}.self_attn.{proj}"
                put_weight(t, name, reader.get(f"{hf}.self_attn.{proj}.weight"),
                           bits if quantize else None, group_size)
        else:
            put_weight(t, f"{prefix}.conv.in_proj", reader.get(f"{hf}.conv.in_proj.weight"),
                       bits if quantize else None, group_size)
            put_weight(t, f"{prefix}.conv.out_proj", reader.get(f"{hf}.conv.out_proj.weight"),
                       bits if quantize else None, group_size)
            # MLX Conv1d wants (out_channels, kernel, in_channels).
            cw = reader.get(f"{hf}.conv.conv.weight")
            if cw.shape[-1] > cw.shape[1]:
                cw = cw.transpose(0, 2, 1)
            t[f"{prefix}.conv.conv.weight"] = mx.array(cw)

            for key in ("plateau_proj.weight", "plateau_proj.bias", "h_scale"):
                arr = plateau[f"{prefix}.conv.{key}"]
                if key == "h_scale" and arr.size == 1:
                    arr = mx.array(float(arr.reshape(-1)[0]), dtype=mx.float32)
                t[f"{prefix}.conv.{key}"] = arr

        if i < n_dense:
            mapping = {"w1": "gate_proj", "w2": "down_proj", "w3": "up_proj"}
            for src, dst in mapping.items():
                name = f"{prefix}.feed_forward.{dst}"
                put_weight(t, name, reader.get(f"{hf}.feed_forward.{src}.weight"),
                           bits if quantize else None, group_size)
        else:
            gate_path = f"{prefix}.feed_forward.gate"
            did_q = put_weight(t, gate_path, reader.get(f"{hf}.feed_forward.gate.weight"),
                               gate_bits if quantize else None, group_size)
            if did_q:
                quant_overrides[gate_path] = {
                    "group_size": group_size, "bits": gate_bits, "mode": "affine"
                }
            t[f"{prefix}.feed_forward.expert_bias"] = mx.array(
                reader.get(f"{hf}.feed_forward.expert_bias"))

            mapping = {"w1": "gate_proj", "w2": "down_proj", "w3": "up_proj"}
            for src, dst in mapping.items():
                name = f"{prefix}.feed_forward.switch_mlp.{dst}"
                stacked = mx.stack(
                    [mx.array(reader.get(f"{hf}.feed_forward.experts.{e}.{src}.weight"))
                     for e in range(n_experts)],
                    axis=0,
                )
                put_weight(t, name, stacked, bits if quantize else None, group_size)
                del stacked

        write_shard(2 + i, t)
        del t
        gc.collect()

    reader.close()

    # ---- config + quant metadata ------------------------------------------
    if quantize:
        quant = {"group_size": group_size, "bits": bits, "mode": "affine"}
        quant.update(quant_overrides)
        config["quantization"] = quant
        config["quantization_config"] = quant
    (out_dir / "config.json").write_text(json.dumps(config, indent=2))

    # ---- tokenizer / misc files -------------------------------------------
    for name in (
        "tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
        "generation_config.json", "special_tokens_map.json", "tokenizer.model",
    ):
        src = merged_dir / name
        if src.exists():
            shutil.copy2(src, out_dir / name)

    total = sum(p.stat().st_size for p in out_dir.iterdir() if p.is_file())
    print(f"[convert] done: {out_dir} ({total / 2**30:.2f} GiB)")
    return out_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--merged-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--plateau-state", type=Path, default=None)
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--group-size", type=int, default=64)
    ap.add_argument("--gate-bits", type=int, default=8)
    ap.add_argument("--no-quantize", action="store_true")
    args = ap.parse_args()
    convert(
        args.merged_dir, args.out, args.plateau_state,
        bits=args.bits, group_size=args.group_size, gate_bits=args.gate_bits,
        quantize=not args.no_quantize,
    )


if __name__ == "__main__":
    main()
