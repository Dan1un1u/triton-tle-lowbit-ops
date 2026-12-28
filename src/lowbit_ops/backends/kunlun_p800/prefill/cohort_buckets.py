"""Coarse peak order with exact original per-row exponent bounds."""
from functools import cache
import torch
import triton
import triton.language as tl
from triton.experimental import tle


@cache
def _bucket_kernel():
    import cohort_bucket_payload

    @triton.jit
    def order_peaks(peaks, ordered, inverse, BINS: tl.constexpr):
        tle.raw.call(cohort_bucket_payload.bucket_order_regions,
            (peaks, ordered, inverse, tl.program_id(0), tl.full((), BINS, tl.int32)))

    return order_peaks


@cache
def _vector_kernel():
    import cohort_bucket_payload

    @triton.jit
    def order_peaks_vector(peaks, ordered, inverse, BINS: tl.constexpr):
        tle.raw.call(cohort_bucket_payload.vector_order_regions,
            (peaks, ordered, inverse, tl.program_id(0), tl.full((), BINS, tl.int32)))

    return order_peaks_vector


def bucket_rows(maxima, masses, bins=256, *, vector=False):
    assert maxima.shape == masses.shape == (512, 512)
    ordered = torch.empty(maxima.numel(), device=maxima.device, dtype=torch.int32)
    inverse = torch.empty_like(ordered)
    order = _vector_kernel() if vector else _bucket_kernel()
    order[(8 if vector else 64,)](maxima, ordered, inverse, bins, enable_fp_fusion=False)
    upper = maxima + torch.log((masses * .99).clamp_min(1.) / .055)
    return ordered, inverse, upper


def bucket_cohorts(maxima, masses, bins=256, *, vector=False):
    ordered, inverse, upper = bucket_rows(maxima, masses, bins, vector=vector)
    indices = ordered.to(torch.int64)
    centers = upper.flatten().index_select(0, indices).view_as(upper)
    return indices, inverse, centers, None
