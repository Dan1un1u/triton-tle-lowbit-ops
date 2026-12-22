"""Range proof for eight signed reductions scaled after FP16 handoff."""

from math import frexp, isfinite

# |i8 x i8| across 384 products, divided by 128 in Fixpipe. Bound is
# representable in FP16. All later factors are FP32 times BF16/FP32.
BASE_LIMIT = 49152.0
PAD = 1.0 + 1.0 / 256.0
MAX_SHIFT = 28


def base_exponent(maximum):
    assert isfinite(maximum) and maximum > 0
    # A folded coefficient in [2**e,2**(e+1)) is shifted into
    # [2**q,2**(q+1)), or less if the shift cap is reached.
    q = frexp(((1 << 27) - 32) / (BASE_LIMIT * maximum * PAD))[1] - 1
    assert 2 <= q <= 40
    assert BASE_LIMIT * maximum * PAD * 2 ** (q + 1) <= 2**28 - 64
    return q


def factors(coefficients, maximum):
    """Independent CPU arithmetic using the ordinary FP32 exponent, including zero."""
    import torch

    assert (
        coefficients.ndim == 2
        and coefficients.shape[1] == 8
        and coefficients.device.type == "cpu"
    )
    peak = coefficients.float().abs().max(dim=1).values
    assert torch.isfinite(peak).all()
    _, exp = torch.frexp(peak)
    exp = torch.where(peak == 0, -126, exp)
    k = (base_exponent(maximum) - exp + 1).clamp(max=MAX_SHIFT)
    return torch.ldexp(torch.ones_like(peak), k)


def cpu_sum(planes, folded, order, channel_scale, indices):
    """PyTorch check using FP32 contributions recorded before the epilogue."""
    import torch

    assert planes.shape[0] == 8 and planes.shape[1] == len(indices)
    order = order.cpu().long()
    grouped = torch.empty_like(order, dtype=torch.float32)
    grouped[order] = folded.cpu()
    grouped = grouped.view(-1, 8).index_select(0, indices.cpu())
    factor = factors(grouped, float(channel_scale.cpu().float().abs().max()))
    code = (planes * factor[None, :, None]).round()
    assert torch.isfinite(code).all() and code.abs().max() < 2**28
    # Int64 reference checks that the actual hardware INT32 sum is in range.
    total = code.long().sum(dim=0)
    assert total.abs().max() < 2**31
    return total.int(), factor
