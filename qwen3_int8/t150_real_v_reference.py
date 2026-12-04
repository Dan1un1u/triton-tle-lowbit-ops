"""Independently compare the two FP16 PV scale placements on sampled real rows."""

import math

import torch

from quant_attention.reference import _fp16_pv_numerator, relative_l2


def check_v_reference(query, k_cache, v_cache, table, context, candidate, previous):
    delta = (candidate.float() - previous.float()).flatten(1)
    worst = torch.linalg.vector_norm(delta, dim=1).topk(4).indices.tolist()
    positions = sorted({0, 2047, 4095, 6143, 8191, *worst})
    ids = torch.tensor(positions, dtype=torch.long, device=candidate.device)
    pages = table[0, :context // 128].long()
    if not bool(((pages >= 0) & (pages < k_cache.codes.size(0))).all()):
        raise ValueError("real sample includes an unmapped key page")

    def unpack(rows):
        codes = rows.codes.index_select(0, pages).permute(2, 0, 1, 3).reshape(2, 1, context, 128).cpu().float()
        scales = rows.scales.index_select(0, pages).permute(2, 0, 1).reshape(2, 1, context).cpu()
        return codes, scales

    q = query.codes.index_select(1, ids).permute(0, 2, 1, 3).cpu().float()
    qs = query.scales.index_select(1, ids).permute(0, 2, 1).cpu()
    k, ks = unpack(k_cache)
    v, vs = unpack(v_cache)
    scores = (q @ k.transpose(-1, -2)) * ((qs[..., None] * (128 ** -0.5 * math.log2(math.e))) * ks[:, :, None])
    limits = torch.tensor(positions) + context - 8192
    valid = torch.arange(context)[None, :] <= limits[:, None]
    scores = scores.masked_fill(~valid, -torch.inf)
    weights = torch.exp2(scores - scores.amax(dim=-1, keepdim=True))
    denominator = weights.sum(dim=-1, keepdim=True)
    weighted = weights * vs[:, :, None]
    dequantized_v = (v * vs[..., None]).half().float()
    keys_per_split = 32768 if context == 32768 else 16384
    correct_previous = _fp16_pv_numerator(scores, v, vs, 128, keys_per_split, False, False)
    correct_candidate = _fp16_pv_numerator(scores, dequantized_v, vs, 128, keys_per_split, False, True)
    ref_old = (correct_previous / denominator).to(candidate.dtype)
    ref_new = (correct_candidate / denominator).to(candidate.dtype)
    ref_fp32 = ((weighted @ v) / denominator).to(candidate.dtype)

    def sample(output):
        return output.index_select(0, ids).reshape(len(positions), 2, 8, 128).permute(1, 2, 0, 3).cpu()

    old, new = sample(previous), sample(candidate)
    return {
        "new_ref": relative_l2(new, ref_new),
        "old_ref": relative_l2(old, ref_old),
        "new_ref_vs_fp32_pv": relative_l2(ref_new, ref_fp32),
        "old_ref_vs_fp32_pv": relative_l2(ref_old, ref_fp32),
        "new_actual_vs_fp32_pv": relative_l2(new, ref_fp32),
        "old_actual_vs_fp32_pv": relative_l2(old, ref_fp32),
        "vs_previous_full": relative_l2(candidate, previous),
        "sampled_positions": positions,
        "scaled_p_became_zero_fraction": ((weights > 0) & (weighted.half() == 0)).float().mean().item(),
        "p_became_zero_fraction": ((weights > 0) & (weights.half() == 0)).float().mean().item(),
    }
