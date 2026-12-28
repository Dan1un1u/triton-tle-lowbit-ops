"""Independent FP32 rescaling and Down contraction for the FP16 staging experiment."""

import torch
from tp_reference import power_grid


def shifts(a, b, floor):
    largest = torch.maximum(a.flatten().float(), b.flatten().float())
    _, exp = torch.frexp(largest)
    # frexp(0) returns exponent zero, which has no physical meaning here.
    k = torch.where(largest > 0, exp.long() + 4, floor).clamp_min(floor)
    table = power_grid(a.device)
    return table[126 - k], table[k + 126]


def merge(parts, scales, weight, mode, floor=0):
    assert mode in (4, 5, 6, 7)
    inv, gain = (
        shifts(*scales, floor)
        if mode >= 6
        else (torch.ones_like(scales[0]), torch.ones_like(scales[0]))
    )
    x, y = [v.float() * inv[:, None] for v in parts]
    if mode in (5, 7):
        z = (x * weight).bfloat16().float() + (y * weight).bfloat16().float()
    else:
        z = (x + y) * weight
    return z.to(torch.float16 if mode >= 6 else torch.bfloat16), gain
