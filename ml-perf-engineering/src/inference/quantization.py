# weight quantization: affine, group-wise symmetric, int4 packing, QAT with STE, roofline helpers
import torch
import torch.nn as nn

def affine_params(r_min, r_max, bits, signed=True):
    q_min, q_max = (-(2 ** (bits - 1)), 2 ** (bits - 1) - 1) if signed else (0, 2**bits - 1)
    S = (r_max - r_min) / (q_max - q_min)
    Z = round(q_min - r_min / S)
    return float(S), int(Z)


def affine_quantize(x, S, Z, bits, signed=True):
    q_min, q_max = (-(2 ** (bits - 1)), 2 ** (bits - 1) - 1) if signed else (0, 2**bits - 1)
    q = torch.clamp(torch.round(x / S) + Z, q_min, q_max)
    return q.to(torch.int32)


def affine_dequantize(q, S, Z):
    return S * (q.float() - Z)


def quantize_groupwise(w, bits, group_size=None):
    out_f, in_f = w.shape
    gs = group_size or in_f
    qmax = 2 ** (bits - 1) - 1
    g = w.reshape(out_f, in_f // gs, gs)  # (rows, groups per row, group size)
    scales = g.abs().amax(dim=-1) / qmax
    scales[scales == 0] = 1.0
    q = torch.round(g / scales.unsqueeze(-1)).clamp(-qmax, qmax)
    return q.reshape(out_f, in_f).to(torch.int8), scales.float()


def dequantize_groupwise(q, scales, group_size=None):
    out_f, in_f = q.shape
    gs = group_size or in_f
    groups = q.reshape(out_f, in_f // gs, gs).float()
    return (groups * scales.unsqueeze(-1)).reshape(out_f, in_f)


def pack_int4(q):
    # two int4 codes per byte, low nibble first
    if q.shape[-1] % 2:
        raise ValueError("The last dimension must be even.")
    low = (q[..., 0::2] & 0xF).to(torch.uint8)
    high = (q[..., 1::2] & 0xF).to(torch.uint8)
    return (high << 4) | low


def unpack_int4(packed):
    low = (packed & 0xF).to(torch.int16)
    high = (packed >> 4).to(torch.int16)
    low = torch.where(low >= 8, low - 16, low)
    high = torch.where(high >= 8, high - 16, high)
    return torch.stack([low, high], dim=-1).reshape(*packed.shape[:-1], -1).to(torch.int8)


def quantize_model_(model, bits, group_size=None):
    for m in model.modules():
        if isinstance(m, nn.Linear):
            with torch.no_grad():
                q, scales = quantize_groupwise(m.weight, bits, group_size)
                m.weight.copy_(dequantize_groupwise(q, scales, group_size))
    return model


def weight_bytes(model, bits, group_size=None, scale_bytes=2):
    total, linear_ids = 0, set()
    for m in model.modules():
        if isinstance(m, nn.Linear):
            n, gs = m.weight.numel(), group_size or m.in_features
            total += (n * bits + 7) // 8 + (n // gs) * scale_bytes
            linear_ids.add(id(m.weight))
    total += sum(2 * p.numel() for p in model.parameters() if id(p) not in linear_ids)
    return int(total)


def fake_quant_ste(w, bits, group_size=None):
    q, scales = quantize_groupwise(w.detach(), bits, group_size)
    w_hat = dequantize_groupwise(q, scales, group_size)
    return w + (w_hat - w).detach()


def matmul_cost(batch, d_in, d_out, weight_bytes=4, act_bytes=4):
    flops = 2 * batch * d_in * d_out
    n_bytes = d_out * d_in * weight_bytes + batch * (d_in + d_out) * act_bytes
    return flops, n_bytes


def roofline_time(flops, n_bytes, peak_flops, bandwidth):
    return max(flops / peak_flops, n_bytes / bandwidth)
