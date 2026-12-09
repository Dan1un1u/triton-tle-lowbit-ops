"""Independent PyTorch reference for the fused causal pair and online fallback."""
import math

import torch

HEADS, KV_HEADS, PAGE, QUERY = 16, 2, 128, 8192
SCALE = PAGE ** -0.5


def reference(q, k, v, table, scales, seq_len, dtype, starts, narrow):
    device = q.codes.device
    pair_size = 2 * PAGE
    assert q.codes.shape == (QUERY, HEADS, PAGE) and seq_len % pair_size == 0
    ids = table[0].long()
    present = (ids >= 0) & (ids < k.codes.shape[0])
    pages = torch.where(present, ids, 0)
    heads = torch.arange(HEADS, device=device) // (HEADS // KV_HEADS)
    keys = k.codes[pages][:, :, heads].permute(2, 0, 1, 3).float().flatten(1, 2).contiguous()
    values = v.codes[pages][:, :, heads].permute(2, 0, 1, 3).float().reshape(HEADS, -1, pair_size, PAGE)
    ks = k.scales[pages][:, :, heads].permute(2, 0, 1).flatten(1).contiguous()
    step = 1024 if narrow else 64
    truncated_scale = (ks / step).view(torch.int32).bitwise_and(-8192).view(torch.float32)
    query = q.codes.transpose(0, 1).float().contiguous()
    qs = q.scales.transpose(0, 1) * SCALE
    positions = torch.arange(keys.shape[1], device=device)
    present = present.repeat_interleave(PAGE)
    scale_per_head = scales[heads]
    scale_per_group = scale_per_head[::2]
    scale_ok = (scale_per_group > 0.0) & (scale_per_group <= 2.0 ** 64)
    base = seq_len - QUERY
    output = torch.empty_like(q.codes, dtype=dtype)
    flags_by_tile = []

    for start in starts:
        stop = start + 64
        extent = ((base + stop + pair_size - 1) // pair_size) * pair_size
        raw_scores = query[:, start:stop] @ keys[:, :extent].transpose(1, 2)
        rows = torch.arange(start, stop, device=device)
        visible = (positions[:extent] <= (base + rows[:, None])) & present[:extent]
        q_scale = qs[:, start:stop, None]
        scores = raw_scores * truncated_scale[:, None, :extent]
        if narrow:
            scores = scores.round().clamp(-128, 127)
        scores = scores.half() * (q_scale * step).half()
        weights = scores.float().masked_fill(~visible[None], -torch.inf).exp()
        weights = weights.reshape(HEADS, 64, -1, pair_size)
        left, right = weights.split(PAGE, dim=-1)
        mass = (left + right).sum(dim=-1).sum(dim=-1)
        usable_mass = ((mass >= math.exp(-40.0)) & (mass <= math.exp(52.0))) | ~visible.any(dim=-1)
        flags = usable_mass.reshape(HEADS // 2, 2, 2, 32).all(dim=-1).all(dim=1) & scale_ok[:, None]
        flags_by_tile.append(flags.to(torch.int32))
        fast = flags.all(dim=-1).repeat_interleave(2)
        tile_vs = values[:, :extent // pair_size]

        pv = weights.bfloat16().float().transpose(1, 2).contiguous() @ tile_vs
        denominator = torch.where(mass > 0, mass, 1.0)
        fast_output = pv.sum(1).bfloat16().float() * (scale_per_head[:, None] / denominator)[..., None]
        if not bool(fast.all().item()):
            logits = raw_scores * (q_scale * ks[:, None, :extent])
            logits = logits.masked_fill(~visible[None], -torch.inf).reshape(HEADS, 64, -1, pair_size)
            anchors = logits.amax(dim=-1).cummax(dim=-1).values
            safe = torch.where(anchors.isfinite(), anchors, 0.0)
            weights = (logits - safe[..., None]).exp()
            rebased = (anchors - safe[..., -1:]).exp()
            denominator = (weights.sum(dim=-1) * rebased).sum(dim=-1)
            denominator = torch.where(denominator > 0, denominator, 1.0)
            pv = weights.half().float().transpose(1, 2).contiguous() @ tile_vs
            fallback = (pv * rebased.transpose(1, 2)[..., None]).sum(1)
            fallback = fallback * (scale_per_head[:, None] / denominator)[..., None]
            fast_output = torch.where(fast[:, None, None], fast_output, fallback)
        output[start:stop] = fast_output.transpose(0, 1)
    return output, torch.stack(flags_by_tile, dim=1).reshape(-1, 2)
