"""Dispatch the compact tail against vLLM's active KV pages."""

import os
from pathlib import Path

import numpy as np
import torch

from compact_full import build_compact
from pv_features import GROUP_REPAIRS, MERGE, GUARD_OVERLAP
from compact_sparse_repair import build as build_repair


SYMBOL = "p800_compact_overlap_findmax"
SPLIT_SYMBOL = "p800_compact_split_mass"
USE_SPLIT_WRITEBACK = False
OVERLAP_WRITEBACK_CONTEXTS: tuple[int, ...] = ()
WINDOW = 512
REPAIR_ROWS = 128
REPAIR_KEYS = 256
REPAIR_PACK_META_CALLS = 0
REPAIR_FAST_PLAN_CALLS = 0
REPAIR_COPY_BLOCK = 4096
REPAIR_COPY_CALLS: dict[int, int] = {}
REPAIR_COPY_WINDOWS: dict[int, int] = {}


def _select_repairs(flags):
    plans = []
    for window, heads in enumerate(flags.tolist()):
        tiles = tuple(
            (head, tile)
            for head, bits in enumerate(heads)
            for tile in range(WINDOW // REPAIR_ROWS)
            if bits & (1 << (4 + tile))
        )
        if tiles:
            plans.append((window * WINDOW, tiles))
    return tuple(plans)


_REPAIR_TILE_MASKS = np.array([1 << (4 + tile) for tile in range(WINDOW // REPAIR_ROWS)], dtype=np.int32)


def _select_repairs_vectorized(flags):
    windows, _ = flags.shape
    window, head, tile = np.nonzero(flags.cpu().numpy()[..., None] & _REPAIR_TILE_MASKS)
    if window.size == 0:
        return ()
    counts = np.bincount(window, minlength=windows).tolist()
    tiles = tuple(zip(head.tolist(), tile.tolist()))
    plan = []
    offset = 0
    for index, count in enumerate(counts):
        if count:
            plan.append((index * WINDOW, tiles[offset:offset+count]))
            offset += count
    return tuple(plan)


def _capture(call, q, k, v, qs, ks, out, compute, plan):
    evidence = Path(__file__).with_name("live-tensors")
    evidence.mkdir(exist_ok=True)
    from compact_full import key_tile
    from pv_features import target_audit
    center, inverse = compute.shift_reference
    if compute.history_symbol == "p800_compact_writeback_bank_anchor":
        center = center[:,None].expand(-1,64).contiguous()
    torch.save(
        dict(q=q.cpu(), k=k.cpu(), v=v.cpu(), qs=qs.cpu(), ks=ks.cpu(),
             output=out.cpu(), center=center.cpu(), inverse=inverse.cpu(),
             factors=compute.compact_factor.cpu(), layer=call%48, key_tile=key_tile(k.size(1)), repair_plan=plan, **target_audit(compute)),
        evidence / f"tail-layer-{call}.pt",
    )


RELATIVE_MASK_CONTEXTS = ()
BANK_ANCHOR_CONTEXTS = ()
STRIDED_REPAIR_CONTEXTS = ()


def _overlap_readback(compute, guard):
    # The copy and the following normalization use the same current stream.
    # An event recorded BETWEEN those operations makes the pinned buffer
    # visible before the CPU decides which rows to recompute. Never reuse the
    # host storage across owners. No device-wide sync or auxiliary stream.
    host = torch.empty_like(guard, device="cpu", pin_memory=True)
    ready = torch.cuda.Event(enable_timing=False)

    def issue():
        host.copy_(guard, non_blocking=True)
        ready.record()

    compute(before_normalize=issue)
    ready.synchronize()
    return host


def run_tail(q, k, v, qs, ks, out, capture_index=None, certified_v_gain=False, prepared_pv=None, *, refine_peak=None, layer=None, prefix=None):
    guard = torch.empty((q.size(1) // WINDOW, q.size(0)), device=q.device, dtype=torch.int32)
    context = k.size(1)
    if USE_SPLIT_WRITEBACK and context in OVERLAP_WRITEBACK_CONTEXTS:
        if context in BANK_ANCHOR_CONTEXTS:
            symbol = "p800_compact_writeback_bank_anchor"
        elif context in RELATIVE_MASK_CONTEXTS:
            symbol = "p800_compact_writeback_relative_mask"
        else:
            symbol = "p800_compact_writeback_overlap"
    else:
        symbol = SPLIT_SYMBOL if USE_SPLIT_WRITEBACK else SYMBOL
    compute = build_compact(q, k, v, qs, ks, out, guard, symbol, certified_v_gain=certified_v_gain,
                            prepared_pv=prepared_pv, refine_peak=refine_peak, layer=layer, prefix=prefix)
    if GUARD_OVERLAP:
        flags = _overlap_readback(compute, guard)
        from backends.kunlun_p800.portable_runtime import _count
        _count(f"prefill_early_flag_copy_{context}", 8192)
    else:
        compute()
        flags = guard.cpu()
    if os.environ.get("FLAGOS_P800_PREFILL_REPAIR_FAST_PLAN") == "1":
        global REPAIR_FAST_PLAN_CALLS
        plan = _select_repairs_vectorized(flags)
        REPAIR_FAST_PLAN_CALLS += 1
    else:
        plan = _select_repairs(flags)
    if plan:
        global REPAIR_PACK_META_CALLS
        use_packed_metadata = os.environ.get("FLAGOS_P800_PREFILL_REPAIR_PACK_META") == "1"
        repair_query = q if context in STRIDED_REPAIR_CONTEXTS else q.contiguous()
        # Narrow, sparse repairs incur repeated dispatch for each affected
        # window. Dense or isolated windows keep the original small workspace.
        sparse = len(plan) >= 3 and sum(len(t) for _,t in plan) <= 2*len(plan)
        if GROUP_REPAIRS and use_packed_metadata and (GROUP_REPAIRS == 2 or sparse):
            from pv_repair import grouped
            from pv_features import TARGETED
            fix=None
            if TARGETED and context in (24576,32768):
                from pv_targeted import choose
                fix=choose(compute,repair_query,k,v,qs,ks,plan,out)
            if fix is not None:
                fix()
                from backends.kunlun_p800.portable_runtime import _count
                _count(f"prefill_pv_targeted_{context}",8192)
                if fix.bound_calls[0]:
                    assert fix.bound_calls[0]==5
                    _count(f"prefill_bound_repairs_{context}",8192)
            else:
                grouped(repair_query, k, v, qs, ks, plan, out, REPAIR_COPY_BLOCK,
                        bucketed=GROUP_REPAIRS == 2)()
            if MERGE:
                from backends.kunlun_p800.portable_runtime import _count
                _count(f"prefill_pv_merge_{context}",8192)
        else:
            build_repair(repair_query, k, v, qs, ks, REPAIR_ROWS, REPAIR_KEYS, WINDOW,
                         plan, out, selected_tiles=True, packed_metadata=use_packed_metadata,
                         copy_block=REPAIR_COPY_BLOCK)()
        REPAIR_COPY_CALLS[context] = REPAIR_COPY_CALLS.get(context, 0) + 1
        REPAIR_COPY_WINDOWS[context] = REPAIR_COPY_WINDOWS.get(context, 0) + len(plan)
        REPAIR_PACK_META_CALLS += int(use_packed_metadata)
    if capture_index is not None:
        _capture(capture_index, q, k, v, qs, ks, out, compute, plan)
    return flags, plan
