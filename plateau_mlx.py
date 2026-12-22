"""MLX port of the LFM2.5 Plateau-gated RNN branch.

Drop-in for ``mlx_lm.models.lfm2_moe.ShortConv``: adds a per-layer fp32
"smooth plateau" recurrence

    h_t = hold_t * h_{t-1} + (1 - hold_t) * tanh(cand_t + 0.25 * reset_t * h_{t-1})
    y   = C * (conv_out + h_scale * h_t)

on top of every conv layer, matching plateau_rnn_lfm25.py (PyTorch) exactly.
Importing this module patches mlx_lm's LFM2-MoE classes so checkpoints
containing `*.conv.plateau_proj.*` and `*.conv.h_scale` load normally.
"""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn

from mlx_lm.models import lfm2_moe
from mlx_lm.models.cache import ArraysCache, KVCache
from mlx_lm.models.lfm2_moe import ShortConv

DEFAULT_HOLD_BIAS = 4.0
DEFAULT_RESET_BIAS = -2.0
DEFAULT_CAND_STD = 2e-3
DEFAULT_H_SCALE_INIT = 0.1


class PlateauShortConv(ShortConv):
    """ShortConv + fp32 Plateau-gated RNN branch (weights loaded from checkpoint)."""

    def __init__(
        self,
        args,
        layer_idx: int,
        hold_bias: float = DEFAULT_HOLD_BIAS,
        reset_bias: float = DEFAULT_RESET_BIAS,
        cand_std: float = DEFAULT_CAND_STD,
        h_scale_init: float = DEFAULT_H_SCALE_INIT,
    ):
        super().__init__(args, layer_idx)
        H = args.hidden_size
        self.plateau_proj = nn.Linear(H, 3 * H, bias=True)
        # Same init as the PyTorch branch; checkpoints overwrite these.
        self.plateau_proj.weight = (
            mx.random.normal((3 * H, H)) * cand_std
        ).astype(mx.float32)
        bias = mx.concatenate(
            [
                mx.zeros((H,), dtype=mx.float32),
                mx.full((H,), hold_bias, dtype=mx.float32),
                mx.full((H,), reset_bias, dtype=mx.float32),
            ]
        )
        self.plateau_proj.bias = bias
        self.h_scale = mx.array(h_scale_init, dtype=mx.float32)

    def _plateau_step(self, x_in: mx.array, cache, fresh: bool) -> mx.array:
        xf = x_in.astype(mx.float32)
        proj = self.plateau_proj(xf)
        cand_raw, hold_logit, reset_logit = mx.split(proj, 3, axis=-1)
        hold = mx.sigmoid(hold_logit)
        reset = mx.sigmoid(reset_logit)
        cand = mx.tanh(cand_raw)

        B, T, H = xf.shape
        if cache is not None and not fresh and cache[1] is not None:
            h = cache[1]
        else:
            h = mx.zeros((B, H), dtype=mx.float32)

        if T == 1:
            c = mx.tanh(cand[:, 0] + 0.25 * reset[:, 0] * h)
            h = hold[:, 0] * h + (1.0 - hold[:, 0]) * c
            y = h[:, None, :]
        else:
            hs = []
            for t in range(T):
                c = mx.tanh(cand[:, t] + 0.25 * reset[:, t] * h)
                h = hold[:, t] * h + (1.0 - hold[:, t]) * c
                hs.append(h)
                if T > 64 and (t & 255) == 255:
                    mx.eval(h)
            y = mx.stack(hs, axis=1)

        if cache is not None:
            cache[1] = h
        return y

    def __call__(self, x: mx.array, mask=None, cache=None):
        B, T, _ = x.shape
        x_in = x
        if mask is not None:
            x_in = mx.where(mask[..., None], x_in, 0)

        BCx = self.in_proj(x)
        b_, c_, x_ = mx.split(BCx, 3, axis=-1)
        Bx = b_ * x_
        if mask is not None:
            Bx = mx.where(mask[..., None], Bx, 0)

        fresh = True
        if cache is not None:
            if cache[0] is None:
                state = mx.zeros(
                    (B, self.L_cache - 1, self.args.hidden_size),
                    dtype=Bx.dtype,
                )
            else:
                state = cache[0]
                fresh = False
            Bx = mx.concatenate([state, Bx], axis=1)
            n_keep = self.L_cache - 1
            if cache.lengths is not None:
                ends = mx.clip(cache.lengths, 0, T)
                positions = (ends[:, None] + mx.arange(n_keep))[..., None]
                cache[0] = mx.take_along_axis(Bx, positions, axis=1)
            else:
                cache[0] = Bx[:, -n_keep:, :]
            cache.advance(T)
        else:
            Bx = mx.pad(Bx, [(0, 0), (self.L_cache - 1, 0), (0, 0)])

        conv_out = self.conv(Bx)
        h_seq = self._plateau_step(x_in, cache, fresh)
        y = c_ * (
            conv_out
            + self.h_scale.astype(conv_out.dtype)
            * h_seq.astype(conv_out.dtype)
        )
        return self.out_proj(y)


def make_plateau_cache(self):
    return [
        KVCache() if layer.is_attention_layer else ArraysCache(size=2)
        for layer in self.layers
    ]


def patch_mlx_lm() -> None:
    """Patch mlx_lm's LFM2-MoE model to use PlateauShortConv + 2-slot cache."""
    lfm2_moe.ShortConv = PlateauShortConv
    lfm2_moe.Model.make_cache = make_plateau_cache


# Import-time patch so `mlx_lm.utils.load(mlx_dir)` works after importing us.
patch_mlx_lm()


def load_plateau_mlx(model_dir: str):
    """Load a converted MLX Plateau checkpoint (directory) -> (model, tokenizer)."""
    from mlx_lm.utils import load

    return load(model_dir)
