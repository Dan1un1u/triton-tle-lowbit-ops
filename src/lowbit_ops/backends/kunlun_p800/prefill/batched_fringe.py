"""Batch history, three static causal patterns, and normalization across Prefill windows."""
import math
import os

import torch

from fringe_band import _band, _cached_mask, _stacked_history
from fringe_merge import merge_mixed_partial, scan_mixed_mass


def build_batched_fringe(q, k, v, qs, ks, panels, output, head_guard, native_depth=None, native_rows=128, native_keys=384, online=False, sampled=False, bounded=False, split_pack=False, vector_scale=False, cohort=False, grouped_launch=False, key384=False):
    heads, queries, hidden = q.shape
    keys = k.size(1)
    window, rows, tail_rows = 512, 64, 128
    history_tile = native_keys if native_depth is not None else 384
    windows = queries // window
    factor_width = 16 if vector_scale else panels[0].size(-1)
    assert (heads, queries, hidden, factor_width) == (32, 8192, 128, 16)
    assert keys in (8192, 16384, 24576, 32768)
    q_view = q.reshape(heads // 2, 2, queries // rows, rows, hidden).transpose(1, 2)
    factor_view = None if vector_scale else panels[0].reshape(
        heads // 2, 2, queries // rows, rows, factor_width).transpose(1, 2)
    packed_q = None if cohort else q_view.contiguous()
    packed_factor = None if vector_scale else factor_view.contiguous()
    query_steps = (qs * 160000.0).contiguous()

    stable_fringe = online and not sampled
    classes = {}
    stride = history_tile // math.gcd(history_tile, window) * window
    for first in range(0, queries, window):
        visible_before = keys - queries + first
        tail_start = (visible_before // history_tile) * history_tile
        fringe = visible_before - tail_start
        tail_keys = 128 if stable_fringe or fringe % 256 != 0 else 256
        steps = (fringe + window) // tail_keys
        assert (fringe + window) % tail_keys == 0
        mask = _cached_mask(fringe, window, tail_rows, tail_keys, 1, steps, False, q.device)
        classes.setdefault((tail_keys, steps), []).append((first, tail_start, mask))
    calls = []
    for (tile, steps), group in classes.items():
        first, start, mask = group[0]
        assert all(q0 == first + idx * stride and k0 == start + idx * stride
                   for idx, (q0, k0, _) in enumerate(group))
        calls.append((tile, steps, first, start, mask, len(group)))

    qualified_contexts=os.environ.get("FLAGOS_P800_CAUSAL_CONTEXTS","32768").split(",")
    fused = str(keys) in qualified_contexts and key384 and cohort and os.environ.get("FLAGOS_P800_FUSED_CAUSAL") == "1"
    empty_windows = int(keys == queries)
    repair_tiles = fused and os.environ.get("FLAGOS_P800_DMA_GUARD") == "1"
    if fused:
        calls=[(tile,steps,first,start,mask,1) for tile,steps,first,start,mask,_ in calls
               if empty_windows and first==0]
        from causal_finalize import causal_weights, causal_values
    dtype, device = torch.float32, q.device
    history_partial = torch.empty((windows, heads, window, hidden), dtype=dtype, device=device)
    history_mass = torch.empty((windows, heads, window), dtype=dtype, device=device)
    tail_partial = torch.empty_like(history_partial[:empty_windows] if fused else history_partial)
    tail_stats = history_mass[:empty_windows] if fused else history_mass
    tail_mass = torch.empty_like(tail_stats)
    peaks = torch.empty_like(tail_stats)
    inverse = torch.empty_like(tail_stats)
    options = dict(exp_range="-72:48", enable_fp_fusion=False)
    active = windows - empty_windows
    first_query = empty_windows * window

    native_history = None
    if online:
        assert native_rows == 256 and native_keys == 384
        from online_history import build_online_history
        from online_merge import merge_weights, merge_values
        from sampled_history import build_sampled_history
        history_peak = torch.empty_like(history_mass)
        weights = torch.empty((windows,heads,window,1 if fused else 2),dtype=dtype,device=device)
        assert not bounded or sampled
        assert not split_pack or bounded
        assert not vector_scale or split_pack
        assert not grouped_launch or cohort
        assert not cohort or (vector_scale and (keys>=24576 or key384))
        history_upper = torch.empty_like(history_mass) if bounded else history_mass
        if cohort:
            from cohort_history import build_cohort_history
            native_history = build_cohort_history(q,k,v,qs,ks,history_partial,history_mass,history_upper,grouped_launch,key384,fused=fused)
        elif sampled:
            native_history = build_sampled_history(q,packed_q,k,v,qs,ks,packed_factor,
                                                   None if vector_scale else panels[1],
                                                   history_partial,history_mass,history_peak,history_upper if bounded else None,split_pack,vector_scale)
        else:
            native_history = build_online_history(packed_q,k,v,packed_factor,panels[1],
                                                   history_partial,history_mass,history_peak)
    elif native_depth is not None:
        from native_history import build_native_history
        native_history = build_native_history(packed_q, k, v, packed_factor, panels[1],
                                              history_partial, history_mass, depth=native_depth, query_rows=native_rows, tile_keys=native_keys)

    def run(prepare=False):
        if prepare:
            if not cohort:
                packed_q.copy_(q_view)
            if not vector_scale:
                packed_factor.copy_(factor_view)
            torch.mul(qs, 160000.0, out=query_steps)
        if cohort:
            active_peak,row_order = native_history(prepare=prepare)
            if fused:
                run.shift_reference=native_history.shift_reference
            if empty_windows:
                skipped = heads*window
                row_order = row_order[skipped:] - skipped
            run.fast_tasks=native_history.fast_tasks
        elif online:
            native_history(prepare=prepare)
            active_peak,row_order=history_peak,history_mass
        elif native_history is not None:
            native_history()
        else:
            _stacked_history[(window // rows, heads // 2, active)](
                packed_q, k, v, query_steps, ks, packed_factor, panels[1],
                history_partial[empty_windows:], peaks, history_mass[empty_windows:],
                queries, keys, window, first_query, 1,
                rows, history_tile, 0, 0, 0, True, factor_width, False, factor_width,
                False, False, False, False, False, True, True,
                num_stages=2, isCloseMemoryAsync=False, **options,
            )
        for bk, steps, first, start, mask, count in calls:
            _band[(window // tail_rows, heads, count)](
                q, k, v, query_steps, ks, mask, tail_partial, peaks, tail_mass,
                queries, keys, window, first, 1, 0, 1, tail_rows, bk, steps,
                True, stable_fringe, False, True, 16384, False, 0.0, True, start, True, stride,
                num_stages=1, isCloseMemoryAsync=True, **options,
            )
        if empty_windows:
            scan_mixed_mass[(heads,)](
                history_mass[0], tail_mass[0], inverse[0], head_guard[0],
                window, rows, 1, 0, 1.e-20 * math.exp(6.0), 1.e19 * math.exp(6.0),
                True, enable_fp_fusion=False,
            )
            merge_mixed_partial[(window * hidden // 4096, heads)](
                history_partial[0], tail_partial[0], inverse[0], output, window, 0,
                rows, 1, 0, 4096, False, True, enable_fp_fusion=False,
            )
        if fused:
            causal_weights[(heads,active)](history_mass[empty_windows:],history_upper[empty_windows:],
                                           weights[empty_windows:],head_guard[empty_windows:],row_order,
                                           window,rows,repair_tiles,2.0**(-native_history.p_shift),enable_fp_fusion=False)
            causal_values[(window*hidden//4096,heads,active)](history_partial[empty_windows:],
                            weights[empty_windows:],output[first_query:],row_order,
                            window,rows,4096,enable_fp_fusion=False)
            return
        if online:
            merge_weights[(heads,active)](history_mass[empty_windows:],active_peak[empty_windows:],
                                           history_upper[empty_windows:],
                                           tail_mass[empty_windows:],peaks[empty_windows:],
                                           weights[empty_windows:],head_guard[empty_windows:],row_order,
                                           window,rows,0,sampled,cohort,**options)
            merge_values[(window*hidden//4096,heads,active)](history_partial[empty_windows:],
                       tail_partial[empty_windows:],weights[empty_windows:],output[first_query:],row_order,
                       window,rows,4096,0,cohort,enable_fp_fusion=False)
            return
        scan_mixed_mass[(heads, active)](
            history_mass[empty_windows:], tail_mass[empty_windows:],
            inverse[empty_windows:], head_guard[empty_windows:],
            window, rows, 2, 1, 1.e-20 * math.exp(6.0), 1.e19 * math.exp(6.0),
            True, True, 0, enable_fp_fusion=False,
        )
        merge_mixed_partial[(window * hidden // 4096, heads, active)](
            history_partial[empty_windows:], tail_partial[empty_windows:], inverse[empty_windows:],
            output, window, first_query, rows, 2, 1, 4096, False, True, True, 0,
            enable_fp_fusion=False,
        )

    run.history_symbol=getattr(native_history,"history_symbol",None)
    run.p_shift=getattr(native_history,"p_shift",0)
    run.cost_order=getattr(native_history,"cost_order",False)
    return run

