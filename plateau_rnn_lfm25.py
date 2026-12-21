#!/usr/bin/env python3
"""Graft a Plateau-gated recurrent state (fp32) onto LFM2.5 short-conv layers.

Ported from github.com/dionaditya/lfm3-plateau (lfm3_plateau_graft.py) to
``Lfm2MoeShortConv`` (LiquidAI/LFM2.5-8B-A1B, model_type ``lfm2_moe``).
The pretrained ``in_proj`` / depthwise ``conv`` / ``out_proj`` weights are kept
untouched (including bitsandbytes 4-bit modules under QLoRA); the Plateau branch
is a separate fp32 linear projection per conv layer:

    h_t = hold_t * h_{t-1} + (1 - hold_t) * tanh(cand_t + 0.25 * reset_t * h_{t-1})
    y   = C * (conv_out + h_scale * h_seq)

With ``h_scale = 0`` the layer is numerically identical to ``Lfm2MoeShortConv``.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from transformers.models.lfm2_moe.modeling_lfm2_moe import (
    Lfm2MoeShortConv,
    apply_mask_to_padding_states,
    causal_conv1d_forward,
)

try:
    import triton
    import triton.language as tl

    HAVE_TRITON = True
except Exception:  # pragma: no cover - triton is optional
    HAVE_TRITON = False


# --------------------------------------------------------------------------- #
# Optional Triton scan (fwd/bwd) for long sequences on CUDA
# --------------------------------------------------------------------------- #

if HAVE_TRITON:

    @triton.jit
    def _tanh_clip(x):
        x = tl.minimum(tl.maximum(x, -20.0), 20.0)
        e = tl.exp(-2.0 * x)
        return (1.0 - e) / (1.0 + e)

    @triton.jit
    def _plateau_scan_fwd(hold_ptr, reset_ptr, cand_ptr, out_ptr,
                          T, H, stride_b, stride_t,
                          BLOCK: tl.constexpr):
        pid_b = tl.program_id(0)
        pid_h = tl.program_id(1)
        offs = pid_h * BLOCK + tl.arange(0, BLOCK)
        mask = offs < H
        base = pid_b * stride_b
        h = tl.zeros([BLOCK], dtype=tl.float32)
        for t in range(0, T):
            idx = base + t * stride_t + offs
            a = tl.load(hold_ptr + idx, mask=mask, other=0.0)
            r = tl.load(reset_ptr + idx, mask=mask, other=0.0)
            c = tl.load(cand_ptr + idx, mask=mask, other=0.0)
            q = _tanh_clip(c + 0.25 * r * h)
            h = a * h + (1.0 - a) * q
            tl.store(out_ptr + idx, h, mask=mask)

    @triton.jit
    def _plateau_scan_bwd(hold_ptr, reset_ptr, cand_ptr, hseq_ptr, do_ptr,
                          dhold_ptr, dreset_ptr, dcand_ptr,
                          T, H, stride_b, stride_t,
                          BLOCK: tl.constexpr):
        pid_b = tl.program_id(0)
        pid_h = tl.program_id(1)
        offs = pid_h * BLOCK + tl.arange(0, BLOCK)
        mask = offs < H
        base = pid_b * stride_b
        dh = tl.zeros([BLOCK], dtype=tl.float32)
        for tt in range(0, T):
            t = T - 1 - tt
            idx = base + t * stride_t + offs
            idx_prev = idx - stride_t
            a = tl.load(hold_ptr + idx, mask=mask, other=0.0)
            r = tl.load(reset_ptr + idx, mask=mask, other=0.0)
            c = tl.load(cand_ptr + idx, mask=mask, other=0.0)
            h_t = tl.load(hseq_ptr + idx, mask=mask, other=0.0)
            mask_prev = mask & (t > 0)
            h_prev = tl.load(hseq_ptr + idx_prev, mask=mask_prev, other=0.0)
            g = tl.load(do_ptr + idx, mask=mask, other=0.0) + dh
            u = c + 0.25 * r * h_prev
            q = _tanh_clip(u)
            da = g * (h_prev - q)
            du = g * (1.0 - a) * (1.0 - q * q)
            dc = du
            dr = du * 0.25 * h_prev
            dh = g * a + du * 0.25 * r
            tl.store(dhold_ptr + idx, da, mask=mask)
            tl.store(dreset_ptr + idx, dr, mask=mask)
            tl.store(dcand_ptr + idx, dc, mask=mask)


class _PlateauScanFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hold, reset, cand):
        hold = hold.contiguous()
        reset = reset.contiguous()
        cand = cand.contiguous()
        B, T, H = hold.shape
        out = torch.empty_like(hold)
        BLOCK = 64
        grid = (B, triton.cdiv(H, BLOCK))
        _plateau_scan_fwd[grid](
            hold, reset, cand, out, T, H,
            hold.stride(0), hold.stride(1), BLOCK=BLOCK, num_warps=2,
        )
        ctx.save_for_backward(hold, reset, cand, out)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        hold, reset, cand, hseq = ctx.saved_tensors
        grad_out = grad_out.contiguous()
        B, T, H = hold.shape
        dhold = torch.empty_like(hold)
        dreset = torch.empty_like(hold)
        dcand = torch.empty_like(hold)
        BLOCK = 64
        grid = (B, triton.cdiv(H, BLOCK))
        _plateau_scan_bwd[grid](
            hold, reset, cand, hseq, grad_out,
            dhold, dreset, dcand, T, H,
            hold.stride(0), hold.stride(1), BLOCK=BLOCK, num_warps=2,
        )
        return dhold, dreset, dcand


_TRITON_OK = None  # None = untested, True/False = result


def triton_available_on(device) -> bool:
    """Probe Triton once on this device; disable it if the kernel fails."""
    global _TRITON_OK
    if _TRITON_OK is not None:
        return _TRITON_OK
    if not HAVE_TRITON or not torch.cuda.is_available():
        _TRITON_OK = False
        return False
    try:
        hold = torch.full((1, 8, 128), 0.5, device=device, dtype=torch.float32, requires_grad=True)
        reset = torch.full_like(hold, 0.25).detach().requires_grad_(True)
        cand = torch.full_like(hold, 0.1).detach().requires_grad_(True)
        y = _PlateauScanFn.apply(hold, reset, cand)
        y.sum().backward()
        torch.cuda.synchronize()
        _TRITON_OK = True
    except Exception as exc:  # pragma: no cover - depends on GPU/Triton
        print(f"[plateau] Triton scan unavailable ({type(exc).__name__}: {str(exc)[:160]}); "
              f"using PyTorch loop", flush=True)
        _TRITON_OK = False
    return _TRITON_OK


# --------------------------------------------------------------------------- #
# Grafted conv layer
# --------------------------------------------------------------------------- #


class PlateauShortConvReal(Lfm2MoeShortConv):
    """Lfm2MoeShortConv + fp32 Plateau-gated RNN branch mixed into conv output."""

    def __init__(self, config, layer_idx, hold_bias=4.0, reset_bias=-2.0,
                 cand_std=2e-3, h_scale_init=0.1):
        super().__init__(config, layer_idx)
        H = config.hidden_size
        self.plateau_proj = nn.Linear(H, 3 * H, bias=True)  # fp32 on purpose
        with torch.no_grad():
            self.plateau_proj.weight.normal_(0.0, cand_std)
            self.plateau_proj.bias.zero_()
            self.plateau_proj.bias[H: 2 * H].fill_(hold_bias)
            self.plateau_proj.bias[2 * H: 3 * H].fill_(reset_bias)
        self.h_scale = nn.Parameter(torch.tensor(float(h_scale_init), dtype=torch.float32))
        self._h = None
        self.last_mean_hold = 0.0
        self.last_trace = None

    def _plateau_step(self, x_in, fresh):
        xf = x_in.float()
        B, T, H = xf.shape
        if fresh or self._h is None or self._h.shape[0] != B or self._h.device != xf.device:
            self._h = torch.zeros(B, H, device=xf.device, dtype=torch.float32)
        with torch.autocast(device_type=xf.device.type, enabled=False):
            cand_raw, hold_logit, reset_logit = self.plateau_proj(xf).chunk(3, dim=-1)
        hold = torch.sigmoid(hold_logit)
        reset = torch.sigmoid(reset_logit)
        cand = torch.tanh(cand_raw)
        self.last_mean_hold = float(hold.mean().detach())
        if triton_available_on(xf.device) and xf.is_cuda and T > 1 and fresh:
            y = _PlateauScanFn.apply(hold, reset, cand)
            self._h = y[:, -1].detach()
            self.last_trace = y.detach() if T > 1 else None
            return y
        h = self._h
        hs = []
        for t in range(T):
            c = torch.tanh(cand[:, t] + 0.25 * reset[:, t] * h)
            h = hold[:, t] * h + (1.0 - hold[:, t]) * c
            hs.append(h)
        self._h = h.detach()
        y = torch.stack(hs, dim=1)
        if T > 1:
            self.last_trace = y.detach()
        return y

    def forward(self, hidden_states, cache=None, attention_mask=None, **kwargs):
        hidden_states = apply_mask_to_padding_states(hidden_states, attention_mask)
        x_in = hidden_states
        BCx = self.in_proj(hidden_states).transpose(-1, -2)
        B_, C_, x_ = BCx.chunk(3, dim=-2)
        u = B_ * x_
        fresh = cache is None or cache.get_conv_state(self.layer_idx) is None
        conv_out = causal_conv1d_forward(self.conv, u, cache, self.layer_idx, **kwargs)
        h_seq = self._plateau_step(x_in, fresh=fresh)
        y = C_ * (conv_out + self.h_scale.to(conv_out.dtype) * h_seq.transpose(1, 2).to(conv_out.dtype))
        y = y.transpose(-1, -2).contiguous()
        return self.out_proj(y)


def graft_plateau(model, hold_bias=4.0, reset_bias=-2.0, cand_std=2e-3, h_scale_init=0.1):
    """Replace every conv layer of an Lfm2MoeForCausalLM with PlateauShortConvReal.

    Preserves the (possibly 4-bit quantized) in_proj / conv / out_proj objects
    in place so QLoRA's bitsandbytes weights are not rebuilt or dequantized.
    """
    idxs = []
    for idx, layer in enumerate(model.model.layers):
        if layer.is_attention_layer:
            continue
        old = layer.conv
        new = PlateauShortConvReal(
            model.config, idx, hold_bias=hold_bias, reset_bias=reset_bias,
            cand_std=cand_std, h_scale_init=h_scale_init,
        )
        # Reuse the existing (quantized) submodules untouched.
        new.conv = old.conv
        new.in_proj = old.in_proj
        new.out_proj = old.out_proj
        dev = old.in_proj.weight.device
        new.plateau_proj = new.plateau_proj.to(device=dev, dtype=torch.float32)
        new.h_scale = nn.Parameter(new.h_scale.detach().to(device=dev, dtype=torch.float32))
        layer.conv = new
        idxs.append(idx)
    # Probe Triton once here, OUTSIDE any forward/grad-checkpoint region:
    # probing lazily inside _plateau_step runs a backward pass mid-phase-1 of
    # gradient checkpointing and raises StopRecomputationError.
    if idxs:
        triton_available_on(torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    return idxs


def _layers(model):
    m = model
    inner = getattr(getattr(m, "base_model", None), "model", None)
    if inner is not None and inner is not m:
        m = inner
    for _ in range(8):
        try:
            return m.layers
        except AttributeError:
            pass
        nxt = getattr(m, "model", None)
        if nxt is None or nxt is m:
            break
        m = nxt
    raise AttributeError("cannot locate LFM2 decoder layers")


def plateau_state_dict(model):
    out = {}
    for idx, layer in enumerate(_layers(model)):
        if not layer.is_attention_layer:
            out[idx] = {
                "plateau_proj.weight": layer.conv.plateau_proj.weight.detach().cpu(),
                "plateau_proj.bias": layer.conv.plateau_proj.bias.detach().cpu(),
                "h_scale": layer.conv.h_scale.detach().cpu(),
            }
    return out


def load_plateau_state(model, state):
    layers = _layers(model)
    for idx, sd in state.items():
        conv = layers[int(idx)].conv
        if not hasattr(conv, "plateau_proj"):
            raise ValueError(f"layer {idx} has no plateau branch; call graft_plateau() first")
        conv.plateau_proj.weight.data.copy_(
            sd["plateau_proj.weight"].to(conv.plateau_proj.weight.device, dtype=torch.float32))
        conv.plateau_proj.bias.data.copy_(
            sd["plateau_proj.bias"].to(conv.plateau_proj.bias.device, dtype=torch.float32))
        conv.h_scale.data.copy_(sd["h_scale"].to(conv.h_scale.device, dtype=torch.float32))
