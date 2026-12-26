"""Independent PyTorch reference for the repaired physical tokens."""

import torch


def positions(flags):
    # A 32-row wave covers four tokens and eight query heads per token.
    result = []
    for h, row in flags.nonzero().tolist():
        mask = int(flags[h, row])
        assert row % 2 == 0 and 0 < mask <= 15
        for bit in range(4):
            if (mask >> bit) & 1:
                result.append((row * 2 + bit, h))
    assert len(result) == len(set(result))
    return result


def stable(logits, v):
    """Independent FP32 max and normalizer; raw FP16 operands, 64 tokens per physical page."""
    peak = torch.full((8, 1), -float("inf"), device=v.device)
    total = torch.zeros_like(peak)
    acc = torch.zeros((8, 128), dtype=torch.float32, device=v.device)
    for z, values in zip(logits.split(64, dim=1), v.split(64)):
        updated = torch.maximum(peak, z.amax(dim=1, keepdim=True))
        keep = torch.exp2(peak - updated)
        w = torch.exp2(z - updated)
        total = keep * total + w.sum(1, keepdim=True)
        acc = keep * acc + w.half().float() @ values.half().float()
        peak = updated
    assert torch.isfinite(acc).all() and (total >= 1).all()
    return acc / total
