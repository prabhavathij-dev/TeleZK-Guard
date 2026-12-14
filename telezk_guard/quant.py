"""Symmetric per-layer INT8 post-training quantisation of client updates (Eq. 2)."""
import torch

EPS0 = 1e-8


def layer_slices(model):
    sl, o = [], 0
    for p in model.parameters():
        sl.append((o, o + p.numel())); o += p.numel()
    return sl


def quantize_int8(delta: torch.Tensor, slices):
    """Returns (q int8 tensor, scales float32 [L]).  q in [-127,127]."""
    q = torch.empty_like(delta, dtype=torch.int8)
    scales = torch.empty(len(slices), dtype=torch.float32, device=delta.device)
    for i, (a, b) in enumerate(slices):
        seg = delta[a:b]
        s = torch.clamp(seg.abs().max(), min=EPS0) / 127.0
        q[a:b] = torch.clamp(torch.round(seg / s), -127, 127).to(torch.int8)   # torch.round = half-to-even
        scales[i] = s
    return q, scales


def dequantize_int8(q, scales, slices):
    out = torch.empty(q.shape, dtype=torch.float32, device=q.device)
    for i, (a, b) in enumerate(slices):
        out[a:b] = q[a:b].float() * scales[i]
    return out


def qdq(delta, slices):
    q, s = quantize_int8(delta, slices)
    return dequantize_int8(q, s, slices)
