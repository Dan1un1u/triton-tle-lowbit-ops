"""Run complete historical tiles and leave the exact causal fringe to the tail kernel."""
import math

import torch

from fringe_band import _band, _cached_mask, _stacked_history
from fringe_merge import merge_mixed_partial, scan_mixed_mass


def build_fringe(q, k, v, qs, ks, panels, output, head_guard, tile_keys, fold_history, adapt_tail,
                 early_value=False):
    heads, queries, width = q.shape
    keys = k.size(1)
    assert (heads, queries, width) == (32, 8192, 128)
    rows, window, tail_rows = 64, 512, 128
    small_tail = math.gcd(128, tile_keys)
    tiles_per_split = 16384 // tile_keys
    span = tile_keys * tiles_per_split
    key_panel = panels[1]
    factors = panels[0].size(-1)
    assert factors == 16 and panels[0].shape == (heads, queries, factors)
    query_view = q.reshape(heads // 2, 2, queries // rows, rows, width).transpose(1, 2)
    query_factors = panels[0].reshape(heads // 2, 2, queries // rows, rows, factors).transpose(1, 2)
    packed_q = query_view.contiguous()
    packed_query_factors = query_factors.contiguous()
    query_step = (qs * 160000.0).contiguous()
    boundary = []
    for first in range(0, queries, window):
        visible_before = keys - queries + first
        total_tiles, fringe = divmod(visible_before, tile_keys)
        if fold_history:
            regular, residual = 0, total_tiles
        else:
            regular, residual = divmod(total_tiles, tiles_per_split)
        hist_splits = regular + int(residual > 0)
        tail_keys = 256 if adapt_tail and fringe % 256 == 0 else small_tail
        span_steps = (fringe + window) // tail_keys
        assert (fringe + window) % tail_keys == 0
        mask = _cached_mask(fringe, window, tail_rows, tail_keys, 1, span_steps, False, q.device)
        boundary.append((first, regular, residual, hist_splits, visible_before - fringe,
                         tail_keys, span_steps, mask))
    capacity = 1 + max(plan[3] for plan in boundary)
    part = torch.empty((heads, window, capacity, width), dtype=torch.float32, device=q.device)
    history_part = torch.empty_like(part)
    masses = torch.empty((heads, capacity, window), dtype=torch.float32, device=q.device)
    history_masses = torch.empty_like(masses)
    peaks = torch.empty_like(masses)
    inverse = torch.empty((heads, window), dtype=torch.float32, device=q.device)
    common = dict(exp_range="-72:48", enable_fp_fusion=False)

    def run(prepare=False):
        if prepare:
            packed_q.copy_(query_view)
            packed_query_factors.copy_(query_factors)
            torch.mul(qs, 160000.0, out=query_step)
        launches = []
        for first, regular, residual, hist_splits, history_end, tail_keys, steps, mask in boundary:
            splits = hist_splits + 1

            def history(count, group, base, key_start, use_key_start):
                launches.append(_stacked_history[(window // rows, heads // 2, count)](
                    packed_q, k, v, query_step, ks, packed_query_factors, key_panel,
                    history_part, peaks, history_masses, queries, keys, window, first,
                    splits, rows, tile_keys, group, base, key_start, use_key_start,
                    factors, False, factors, False, False, False, False, False, early_value,
                    num_stages=2, isCloseMemoryAsync=False, **common))

            if regular:
                history(regular, tiles_per_split, 0, 0, False)
            if residual:
                history(1, residual, regular, regular * span, True)
            launches.append(_band[(window // tail_rows, heads, 1)](
                q, k, v, query_step, ks, mask, part, peaks, masses,
                queries, keys, window, first, splits, hist_splits, 1,
                tail_rows, tail_keys, steps, True, False, False,
                True, span, False, 0.0, True, history_end, True,
                num_stages=1, isCloseMemoryAsync=True, **common))
            scan_mixed_mass[(heads,)](
                history_masses, masses, inverse, head_guard[first // window],
                window, rows, splits, hist_splits, 1.e-20 * math.exp(6.0),
                1.e19 * math.exp(6.0), enable_fp_fusion=False)
            merge_mixed_partial[(window * width // 4096, heads)](
                history_part, part, inverse, output, window, first, rows, splits, hist_splits,
                4096, False, enable_fp_fusion=False)
        return launches

    return run
