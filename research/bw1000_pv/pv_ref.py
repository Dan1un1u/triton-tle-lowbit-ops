"""Full independent PyTorch P127 reference; no C++ packed arrays as inputs."""

import math

import torch
from fixtures import encode
from operator_base import distance
from pv_stage import edge_width, k_correction, policy
from survey import score_block


def mm_parts(codes, values, step, chunk):
    # Maximum |partial| is 128*127*127, exactly representable in FP32.
    # Do NOT split rounding across individual products in a group.
    h, r, n = codes.shape
    groups = n // chunk
    a = codes.reshape(h, r, groups, chunk).transpose(1, 2).reshape(h * groups, r, chunk)
    b = values.reshape(h * groups, chunk, 128)
    dot = torch.bmm(a, b).view(h, groups, r, 128)
    return (dot * step.transpose(1, 2)).sum(1)


def edge_sum(weights, v, chunk):
    w = weights.view(4, 1024, -1, chunk)
    peak = w.amax(-1, keepdim=True).clamp_min_(1e-28)
    narrow = (w * (1024 / peak)).half().float()
    return torch.bmm((narrow * (peak * (1.0 / 1024))).view_as(weights), v.half().float())


def reference(raw, width, tail, edge, correct_scale):
    q0, k0, v0 = raw
    q, qs = encode(q0)
    k, ks = encode(k0)
    ks_exact = ks
    if correct_scale:
        ks = ((ks.view(torch.int32) + 2) & -4).view(torch.float32)
    v, vs = encode(v0)
    vf = v.float() * vs[..., None]
    history = vf[256:8192]
    step = history.abs().amax(0).clamp_min_(1e-5) * (1.0 / 127.0)
    center = history.mean(0) / step
    offset = (vf / step - center).transpose(0, 1).contiguous()
    quant = offset.round().clamp_(-127.0, 127.0)
    truth = vf.transpose(0, 1).contiguous()
    base = torch.empty_like(q0, dtype=torch.float32)
    target = torch.empty_like(base)
    physical = torch.empty_like(base) if correct_scale else base
    n = k.size(0)
    max_log2 = torch.full((), -torch.inf, device=q.device)
    for start in range(0, 8192, 128):
        stop = n - 8192 + start + 128
        idx = torch.arange(start, start + 128, device=q.device)
        logit = score_block(q, qs, k, ks, idx)[:, :, :stop]
        weights = torch.exp2(logit - 16.0)
        mass = weights.sum(-1, keepdim=True)
        max_log2 = torch.maximum(max_log2, torch.amax(mass))
        left = 256
        right = stop - tail
        inner = weights[:, :, left:right].contiguous().view(4, 1024, -1, width)
        peak = inner.amax(-1, keepdim=True).clamp_min_(1e-28)
        codes = (inner * (127.0 / peak)).round_().view(4, 1024, -1)
        mid = mm_parts(codes, quant[:, left:right], peak * (1.0 / 127.0), width)
        mid += edge_sum(weights[:, :, :left], offset[:, :left], edge)
        mid += edge_sum(weights[:, :, right:], offset[:, right:stop], edge)
        y = (mid / mass + center[:, None, :]) * step[:, None, :]
        old = torch.bmm(weights, truth[:, :stop]) / mass
        pairs = [(base, old), (target, y)]
        if correct_scale:
            original = score_block(q, qs, k, ks_exact, idx)[:, :, :stop]
            original = torch.exp2(original - 16.0)
            pairs.append((physical, torch.bmm(original, truth[:, :stop]) / original.sum(-1, keepdim=True)))
        for out, x in pairs:
            out[start : start + 128].copy_(x.view(4, 128, 8, 128).transpose(0, 1).reshape(128, 32, 128))
    return target.to(q0.dtype), base, physical, target, math.log2(float(max_log2)) + 16.0


@torch.no_grad()
def check(f, c):
    _, x, width = policy(c.variant)
    ready = c(False).clone()
    result = c().clone()
    nflags = int(c.flags.sum())
    assert torch.equal(ready, result) and torch.isfinite(result).all()
    old = f.frozen(True).clone()
    ref, control, physical, new, peak = reference(
        f.raw, width, c.tail, edge_width(c.variant), k_correction(c.variant)
    )
    # Remove one page on the device to force the stable FP16 path. Both
    # paths consume the original dynamic cache, with the same missing page.
    saved = f.table[0, 3].clone()
    f.table[0, 3] = -1
    try:
        missing = c().clone()
        all_flags = int(c.flags.sum())
        assert all_flags == 4096 * 4 // x, all_flags
        gap = f.frozen(True).clone()
    finally:
        f.table[0, 3] = saved
    assert torch.equal(result, c()) and torch.isfinite(missing).all()
    return dict(
        elements=ref.numel(),
        same_l2=distance(result, ref),
        algorithm_l2=distance(new, physical),
        scale_l2=distance(control, physical),
        pv_only_l2=distance(new, control),
        frozen_l2=distance(result, old),
        missing_l2=distance(missing, gap),
        actual_l2=distance(result, physical),
        max_mass_log2=peak,
        missing_waves=all_flags,
        rescued_waves=nflags,
        full_matches_ready=True,
    )
