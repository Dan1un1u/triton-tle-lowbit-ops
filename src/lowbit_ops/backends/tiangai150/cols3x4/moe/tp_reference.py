"""PyTorch-only independent quantization of the BF16 TP partial."""

from functools import lru_cache
import torch


@lru_cache(maxsize=8)
def peak_grid(device):
    # CPU-generated binary rationals. ldexp on this device is not exact
    # even for these normal powers of two, see peak_audit.py.
    return torch.tensor(
        [(1.0 + m / 8.0) * (2.0**e) for e in range(-16, 16) for m in range(8)],
        dtype=torch.float32,
        device=device,
    )


def reference(x, n, g, s):
    u = x.float().reshape(-1, g)
    high = u.abs().amax(dim=1, keepdim=True)
    if s == 8:
        grid = peak_grid(u.device)
        peak = grid[torch.searchsorted(grid, high).clamp_max(255)]
        excess = int((high > peak).sum())
    else:
        peak = high
        excess = 0
    limit = (1 << (n - 1)) - 1
    divisor = peak * (1.0 / limit)
    code = (u / torch.where(divisor > 0, divisor, 1.0)).round().clamp(-limit, limit)
    return (code * peak).reshape_as(x), excess


def float_reference(x, e, g):
    # Match by round-to-nearest on the subnormal grid. frexp returns h+1.
    u = x.float().reshape(-1, g)
    _, expo = torch.frexp(u.abs().amax(1, True))
    smallest = (expo - 1 - ((1 << e) - 2)).clamp_min(-119)
    grid = power_grid(u.device)
    unit = grid[(smallest - 7 + 126).long()]
    normal = unit * 128.0
    return torch.where(u.abs() < normal, torch.round(u / unit) * unit, u).reshape_as(x)


@lru_cache(maxsize=8)
def power_grid(device):
    return torch.tensor(
        [2.0**i for i in range(-126, 128)], dtype=torch.float32, device=device
    )
