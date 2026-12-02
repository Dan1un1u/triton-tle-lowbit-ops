"""Independent PyTorch reference for a half-width QK prefix handoff."""

import math
import torch

from verify_headwise import HEADS, KV_HEADS, PAGE, SCALE


def reference(q, k, v, table, scales, seq_len, dtype):
    heads = torch.arange(HEADS, device=q.codes.device) // (HEADS // KV_HEADS)
    queries = q.codes.shape[0]
    span = 2 * PAGE
    ids = table[0].long()
    if ids.numel() % 2:
        ids = torch.cat((ids, ids.new_full((1,), -1)))
    present = (ids >= 0) & (ids < k.codes.shape[0])
    pages = torch.where(present, ids, 0)
    keys = k.codes[pages][:, :, heads].permute(2, 0, 1, 3).float().flatten(1, 2).contiguous()
    values = v.codes[pages][:, :, heads].permute(2, 0, 1, 3).float().reshape(HEADS, -1, span, PAGE)
    ks = k.scales[pages][:, :, heads].permute(2, 0, 1).flatten(1).contiguous()
    query = q.codes.transpose(0, 1).float().contiguous()
    qs = q.scales.transpose(0, 1) * SCALE
    positions = torch.arange(keys.shape[1], device=keys.device)
    present = present.repeat_interleave(PAGE)
    base = seq_len - queries
    output = torch.empty_like(q.codes, dtype=dtype)
    measured = []
    for start in range(0, queries, 64):
        stop = min(start + 64, queries)
        rows = stop - start
        prefix_pairs = (base + start + 1) // span if rows == 64 else 0
        prefix_keys = prefix_pairs * span
        extent = ((base + stop + span - 1) // span) * span
        raw_scores = query[:, start:stop] @ keys[:, :extent].transpose(1, 2)
        q_scale = qs[:, start:stop, None]
        k_scale = ks[:, None, :extent]
        logits = raw_scores * (q_scale * k_scale)
        if prefix_pairs:
            narrow = (raw_scores[..., :prefix_keys] * (1 / 64)).half().float()
            scores = narrow * ((q_scale * 64) * k_scale[..., :prefix_keys])
            valid = present[:prefix_keys]
            mass = scores.exp().masked_fill(~valid[None, None], 0.0).sum(-1)
            allowed = ((mass >= math.exp(-40.0)) & (mass <= math.exp(40.0))) | ~valid.any()
            flags = allowed.reshape(HEADS // 2, 2, 2, 32).all(dim=3).all(dim=1)
        else:
            flags = torch.ones((HEADS // 2, 2), device=logits.device, dtype=torch.bool)
        v_scale = scales[heads[::2]]
        valid_scale = (v_scale > 0.0) & (v_scale <= 2.0 ** 64)
        flags &= valid_scale[:, None]
        measured.append(flags.to(torch.int32))
        fast = flags.all(dim=1).repeat_interleave(2)[:, None, None]
        if prefix_pairs:
            logits[..., :prefix_keys] = torch.where(fast, scores, logits[..., :prefix_keys])
        q_pos = torch.arange(start, stop, device=keys.device) + base
        visible = (positions[:extent] <= q_pos[:, None]) & present[:extent]
        logits = logits.masked_fill(~visible[None], -torch.inf).reshape(HEADS, rows, -1, span)
        maxima = logits.amax(dim=-1)
        anchor = maxima.cummax(dim=-1).values
        if prefix_pairs:
            prefix_anchor = torch.where(
                present[:prefix_keys].any(), logits.new_zeros(()), logits.new_full((), -torch.inf),
            )
            fixed = torch.full_like(anchor, 0.0) + prefix_anchor
            if prefix_keys < extent:
                new_anchor = maxima[..., prefix_pairs:].cummax(dim=-1).values
                fixed[..., prefix_pairs:] = torch.maximum(prefix_anchor, new_anchor)
            anchor = torch.where(fast, fixed, anchor)
        safe = torch.where(anchor.isfinite(), anchor, 0.0)
        weights = torch.exp(logits - safe[..., None])
        rebased = torch.exp(anchor - safe[..., -1:])
        denominator = (weights.sum(-1) * rebased).sum(-1)
        denominator = torch.where(denominator > 0, denominator, 1.0)
        p = weights.half().float()
        if prefix_pairs:
            left = weights[..., :prefix_pairs, :]
            p[..., :prefix_pairs, :] = torch.where(fast[..., None], left.bfloat16().float(), p[..., :prefix_pairs, :])
        pv = p.transpose(1, 2).contiguous() @ values[:, :extent // span]
        numerator = (pv * rebased.transpose(1, 2)[..., None]).sum(1)
        output[start:stop] = (numerator * (scales[heads, None] / denominator)[..., None]).transpose(0, 1)
    return output, torch.stack(measured, dim=1).reshape(-1, 2)
