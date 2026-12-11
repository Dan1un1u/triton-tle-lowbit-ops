"""Stable split attention for a sparse set of queries rejected by the Prefill anchor."""
import torch
import triton

from .kunlun_attention import _attention_tile
from .kunlun_merge import weighted_split_sum


BLOCK_Q = 64
BLOCK_K = 512


def repair_prefill_rows(query, key, value, past_key, past_value, rejected):
    """Recompute selected rows using the existing stable Attention kernel."""
    heads, tokens, width = query.shape
    prefix = 0 if past_key is None else past_key.size(1)
    context = prefix + tokens
    device = query.device
    key_positions = torch.arange(context, device=device, dtype=torch.int32)
    q_heads, q_rows = rejected.unbind(1)
    per_kv = q_heads * key.size(0) // heads
    indices, outputs = [], []
    for kv_head in per_kv.unique().tolist():
        selected = per_kv == kv_head
        local_heads, local_rows = q_heads[selected], q_rows[selected]
        rows = local_rows.numel()
        padded = triton.cdiv(rows, BLOCK_Q) * BLOCK_Q
        pad = padded - rows
        gather = (local_heads * tokens + local_rows).to(device)
        q = query.view(-1, width).index_select(0, gather)
        k = key[kv_head].contiguous()
        v = value[kv_head].half()
        if prefix:
            k = torch.cat((past_key[kv_head], k))
            v = torch.cat((past_value[kv_head].half(), v))
        q = torch.nn.functional.pad(q, (0, 0, 0, pad))
        limit = torch.nn.functional.pad((local_rows + prefix).to(device=device, dtype=torch.int32), (0, pad), value=-1)
        visible = key_positions[None, :] <= limit[:, None]
        bias = torch.where(visible, 0.0, -1e30)
        splits = context // BLOCK_K
        part = torch.empty((padded, splits, width), device=device, dtype=torch.float32)
        peak = torch.empty((splits, padded), device=device, dtype=torch.float32)
        mass = torch.empty_like(peak)
        _attention_tile[(padded // BLOCK_Q, 1, splits)](
            q, k, v, None, None, bias, part, peak, mass, padded, context, width, 1,
            splits, BLOCK_Q, BLOCK_K, 1.0, SCALED_QK=True,
        )
        coeff = (peak - peak.amax(0, keepdim=True)).exp()
        coeff /= (coeff * mass).sum(0, keepdim=True).clamp_min(1e-20)
        output = weighted_split_sum(part, coeff.T.contiguous())[:rows]
        indices.append(local_rows * heads + local_heads)
        outputs.append(output)
    return torch.cat(indices).to(device), torch.cat(outputs)
