"""Independent PyTorch reference, separate from the Triton encoder."""

import torch


def levels(x, c, ratio):
    # Construct the 128 non-negative reconstruction values explicitly.
    a = list(range(c + 1))
    a += [c + k * ratio for k in range(1, 128 - c)]
    return torch.tensor(a, device=x.device, dtype=torch.float32)


def restore(x, group_size, c, ratio):
    assert x.dtype == torch.bfloat16 and group_size in (8, 16, 32, 64)
    u = x.float().reshape(-1, group_size)
    a = levels(x, c, ratio)
    peak = u.abs().amax(dim=1, keepdim=True)
    length = c + (127 - c) * ratio
    boundaries = a[:-1] + a[1:]
    v = u.abs() * (2 * length)
    # A nearby bucket index only narrows the search. Choose among its
    # neighbours by comparing the original value with exact midpoints.
    normalized = v / torch.where(peak > 0, peak, 1.0)
    idx = torch.searchsorted(boundaries, normalized).clamp_max(127)
    left = boundaries[(idx - 1).clamp_min(0)] * peak
    right = boundaries[idx.clamp_max(126)] * peak
    odd = idx % 2 == 1
    prev = ((v < left) | ((v == left) & odd)) & (idx > 0)
    nxt = ((v > right) | ((v == right) & odd)) & (idx < 127)
    pick = idx - prev.long() + nxt.long()
    pos = a[pick] * peak * (1.0 / length)
    return torch.where(u < 0, -pos, pos).bfloat16().reshape_as(x)


def partial(down, weights):
    rows = down.view(8192, 8, 2048)
    p = weights.float().view(8192, 8, 1)
    acc = torch.zeros((8192, 2048), device=down.device, dtype=torch.float32)
    for k in range(8):
        acc = acc + rows[:, k].float() * p[:, k]
    return acc.bfloat16()
