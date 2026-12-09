"""Independent check for an unbroken BF16 Attention call on the first 16K tokens."""
from os import environ

import torch


NATIVE_FIRST = environ.get("FLAGOS_NATIVE_FIRST_16K") == "1"
NATIVE_LAYER_CHECKS = (0, 2, 47)


def check_native_prefix(query, key, value, output, scale):
    tokens, heads, head_dim = query.shape
    assert tokens in (8192, 16384) and heads == 16 and head_dim == 128
    assert query.dtype == key.dtype == value.dtype == output.dtype == torch.bfloat16
    assert key.shape == value.shape == (tokens, 2, head_dim) and output.shape == query.shape
    rows = torch.tensor([0, 1, 4095, 8191] if tokens == 8192 else
                        [0, 1, 4095, 8191, 8192, 8193, 12287, 16383])
    indices = rows.to(query.device)
    q = query.index_select(0, indices).cpu().float()
    y = output.index_select(0, indices).cpu().float()
    k, v = key.cpu().float(), value.cpu().float()
    visible = torch.arange(tokens)[None, :] <= rows[:, None]
    groups = []
    for head in range(2):
        local = q[:, head * 8:(head + 1) * 8]
        score = (local @ k[:, head].transpose(0, 1)) * scale
        score.masked_fill_(~visible[:, None, :], float("-inf"))
        groups.append(torch.softmax(score, dim=-1) @ v[:, head])
    expected = torch.cat(groups, dim=1).bfloat16().float()
    error = ((y - expected).norm() / expected.norm().clamp_min(1e-12)).item()
    assert torch.isfinite(y).all().item() and error < 0.01, error
    return {"query_rows": rows.tolist(), "relative_l2": error}
