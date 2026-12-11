"""P800 causal Prefill over disjoint visible rectangles and diagonal panels."""

import math

import torch
import triton
import triton.language as tl


@triton.jit
def _diagonal(q, k, v, mask, numerator, mass, tokens: tl.constexpr,
              block_q: tl.constexpr, block_k: tl.constexpr, half: tl.constexpr,
              shift: tl.constexpr):
    head = tl.program_id(1)
    first_key = tl.program_id(0) * block_k
    first_query = first_key + half * block_q
    width: tl.constexpr = 128
    channels = tl.arange(0, width)
    query_rows = head * tokens + first_query + tl.arange(0, block_q)
    kv_rows = (head // 8) * tokens + first_key + tl.arange(0, block_k)
    query = tl.load(q + query_rows[:, None] * width + channels[None, :])
    key = tl.load(k + kv_rows[:, None] * width + channels[None, :])
    value = tl.load(v + kv_rows[:, None] * width + channels[None, :])
    mask_tile = tl.make_block_ptr(mask, (block_k, block_k), (block_k, 1),
                                  (half * block_q, 0), (block_q, block_k), (1, 0))
    active = tl.load(mask_tile)
    logits = tl.dot(query, tl.trans(key), out_dtype=tl.float32) - shift
    probability = (tl.exp(logits) * active).to(tl.bfloat16)
    output = tl.dot(probability, value, out_dtype=tl.float32)
    denominator = tl.dot(probability, tl.full((block_k, 16), 1.0, tl.bfloat16), out_dtype=tl.float32)
    tl.store(numerator + query_rows[:, None] * width + channels[None, :], output)
    tl.store(mass + query_rows[:, None] * 16 + tl.arange(0, 16)[None, :], denominator)


@triton.jit
def _visible_band(q, k, v, numerator, mass, tokens: tl.constexpr,
                  span: tl.constexpr, block_q: tl.constexpr, block_k: tl.constexpr,
                  shift: tl.constexpr):
    head = tl.program_id(1)
    compact_start = tl.program_id(0) * block_q
    # For each pair of spans, only the second span's queries attend to the first.
    first_key = compact_start // span * (2 * span)
    first_query = first_key + span + compact_start % span
    width: tl.constexpr = 128
    lanes, channels = tl.arange(0, block_q), tl.arange(0, width)
    query_rows = head * tokens + first_query + lanes
    query = tl.load(q + query_rows[:, None] * width + channels[None, :])
    base = (head // 8) * tokens * width
    keys = tl.make_block_ptr(k + base, (tokens, width), (width, 1), (first_key, 0),
                             (block_k, width), (1, 0))
    values = tl.make_block_ptr(v + base, (tokens, width), (width, 1), (first_key, 0),
                               (block_k, width), (1, 0))
    output = tl.zeros((block_q, width), tl.float32)
    denominator = tl.zeros((block_q, 16), tl.float32)
    ones = tl.full((block_k, 16), 1.0, tl.bfloat16)
    for _ in range(span // block_k):
        key = tl.load(keys)
        value = tl.load(values)
        keys = tl.advance(keys, (block_k, 0))
        values = tl.advance(values, (block_k, 0))
        logits = tl.dot(query, tl.trans(key), out_dtype=tl.float32) - shift
        probability = tl.exp(logits).to(tl.bfloat16)
        output = tl.dot(probability, value, output, out_dtype=tl.float32)
        denominator = tl.dot(probability, ones, denominator, out_dtype=tl.float32)
    rows = head * (tokens // 2) + compact_start + lanes
    tl.store(numerator + rows[:, None] * width + channels[None, :], output)
    tl.store(mass + rows[:, None] * 16 + tl.arange(0, 16)[None, :], denominator)


@triton.jit
def _sum_bands(diagonal, bands, result, tokens: tl.constexpr, heads: tl.constexpr,
               width: tl.constexpr, levels: tl.constexpr, base_span: tl.constexpr,
               block: tl.constexpr):
    index = tl.program_id(0) * block + tl.arange(0, block)
    row, channel = index // width, index % width
    position, head = row % tokens, row // tokens
    # A program covers an aligned set of rows within the smallest span, so
    # each visible band is either needed by every row or skipped entirely.
    first_position = (tl.program_id(0) * block // width) % tokens
    total = tl.load(diagonal + index)
    for level in tl.static_range(levels):
        span = base_span << level
        if (first_position // span) % 2 != 0:
            compact = position // (2 * span) * span + position % span
            band_row = (level * heads + head) * (tokens // 2) + compact
            total += tl.load(bands + band_row * width + channel)
    tl.store(result + index, total)


def causal_tail_numerators(query, key, value, shift):
    """Return FP32 PV numerators and masses referenced to the shared shift."""
    heads, tokens, width = query.shape
    block_q, base_span = 128, 256
    levels = (tokens // base_span).bit_length() - 1
    options = dict(exp_range="-72:48", num_stages=1, isCloseMemoryAsync=True)
    device = query.device
    diagonal = torch.empty((heads, tokens, width), device=device, dtype=torch.float32)
    diagonal_mass = torch.empty((heads, tokens, 16), device=device, dtype=torch.float32)
    bands = torch.empty((levels, heads, tokens // 2, width), device=device, dtype=torch.float32)
    band_masses = torch.empty((levels, heads, tokens // 2, 16), device=device, dtype=torch.float32)
    numerator = torch.empty_like(diagonal)
    mass = torch.empty_like(diagonal_mass)
    positions = torch.arange(base_span, device=device, dtype=torch.int32)
    mask = (positions[:, None] >= positions[None, :]).to(torch.float32)

    # Static mask offsets give the compiler one contiguous DMA load per panel.
    for half in range(2):
        _diagonal[(tokens // base_span, heads)](
            query, key, value, mask, diagonal, diagonal_mass, tokens, block_q, base_span,
            half, shift, **options,
        )
    for level in range(levels):
        span = base_span << level
        _visible_band[(tokens // (2 * block_q), heads)](
            query, key, value, bands[level], band_masses[level], tokens, span, block_q,
            min(span, 512), shift, **options,
        )
    numerator_block, mass_block = 8192, base_span * 16
    _sum_bands[(numerator.numel() // numerator_block,)](
        diagonal, bands, numerator, tokens, heads, width, levels, base_span, numerator_block,
        enable_fp_fusion=False,
    )
    _sum_bands[(mass.numel() // mass_block,)](
        diagonal_mass, band_masses, mass, tokens, heads, 16, levels, base_span, mass_block,
        enable_fp_fusion=False,
    )
    return numerator, mass[..., 0]


def fixed_anchor_rows_are_safe(mass, span):
    # An upper-saturated term exceeds the bound. The lower tail contributes
    # negligibly once the row mass exceeds the floor.
    return (mass >= math.exp(-36.0)) & (mass <= math.exp(42.0) * (span / 4096))


def fixed_anchor_mass_is_safe(mass, values, span):
    return bool(fixed_anchor_rows_are_safe(mass, span).all() & (values.abs().amax() < 1e18))
