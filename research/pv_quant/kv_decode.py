"""Graph-safe diagnostic Decode using exactly the same static tables as Prefill."""

from functools import lru_cache

import torch
import triton
import triton.language as tl
from quant_attention.cache import _round_and_clamp

from kv_shadow import CANDIDATES, PAGES, pinned


@lru_cache(None)
def state():
    # All graph replays use the same addresses. Only begin() edits the controls.
    dev = torch.device("cuda")
    tables = pinned(torch.distributed.get_rank())
    return (
        tables,
        torch.ones((2, 48, 2, 128), device=dev, dtype=torch.float32),
        torch.zeros(2, device=dev, dtype=torch.int32),
        torch.zeros((48, 2), device=dev, dtype=torch.int32),
    )


@torch.inference_mode()
def begin(arm):
    tables, active, flags, hits = state()
    mode = CANDIDATES.get(arm, "")
    hits.zero_()
    for i, kind in enumerate("kv"):
        flags[i].fill_(int(kind in mode))
        if kind in mode:
            active[i].copy_(tables[i])
        else:
            active[i].fill_(1.0)


def check(arm):
    _, _active, _flags, hits = state()
    mode = CANDIDATES.get(arm, "")
    want = [127 * int(kind in mode) for kind in "kv"]
    assert hits.cpu().tolist() == [want] * 48, (
        hits.min().item(),
        hits.max().item(),
        want,
    )
    return want


def handover(layer, k, v, arm):
    # One diagnostic copy per layer after 32K. The last cache page is for Decode.
    mode = CANDIDATES[arm]
    if "k" in mode:
        k.codes.copy_(PAGES[layer, "k"])
        k.scales.fill_(1.0)
    if "v" in mode:
        v.codes.copy_(PAGES[layer, "v"].permute(0, 3, 1, 2))
        v.scales.fill_(1.0)


def ordinal(layer):
    name = layer.layer_name.split(".")
    return int(name[name.index("layers") + 1])


@triton.jit
def _rewrite(
    key,
    value,
    slots,
    kc,
    vc,
    ks,
    vs,
    sk,
    sv,
    flags,
    hits,
    KH: tl.constexpr,
    VH: tl.constexpr,
    KC: tl.constexpr,
    VC: tl.constexpr,
    KS: tl.constexpr,
    VS: tl.constexpr,
    NP: tl.constexpr,
):
    h = tl.program_id(0)
    d = tl.arange(0, 128)
    slot = tl.load(slots).to(tl.int64)
    valid = (slot >= 0) & (slot < NP * 128)
    page = slot // 128
    row = slot % 128 * 2 + h
    if tl.load(flags) != 0:
        x = tl.load(key + h * KH + d).to(tl.float32)
        code = _round_and_clamp(x, tl.load(sk + h * 128 + d), 127.0)
        tl.store(kc + page * KC + row * 128 + d, code, valid)
        tl.store(ks + page * KS + row, 1.0, valid)
        if h == 0:
            tl.store(hits, tl.load(hits) + valid.to(tl.int32))
    if tl.load(flags + 1) != 0:
        x = tl.load(value + h * VH + d).to(tl.float32)
        code = _round_and_clamp(x, tl.load(sv + h * 128 + d), 127.0)
        tl.store(vc + page * VC + h * 16384 + d * 128 + slot % 128, code, valid)
        tl.store(vs + page * VS + row, 1.0, valid)
        if h == 0:
            tl.store(hits + 1, tl.load(hits + 1) + valid.to(tl.int32))


def rewrite(layer, key, value, slots, k, v):
    i = ordinal(layer)
    _, active, flags, hits = state()
    assert v.codes.stride()[1:] == (1, 16384, 128)
    _rewrite[(2,)](
        key,
        value,
        slots,
        k.codes,
        v.codes,
        k.scales,
        v.scales,
        active[0, i],
        active[1, i],
        flags,
        hits[i],
        key.stride(1),
        value.stride(1),
        k.codes.stride(0),
        v.codes.stride(0),
        k.scales.stride(0),
        v.scales.stride(0),
        k.codes.size(0),
        num_warps=1,
    )


def fold(layer, q):
    active = state()[1]
    i = ordinal(layer)
    return (q.float().view(-1, 2, 8, 128) * active[0, i, :, None, :]).reshape_as(
        q
    ), active[1, i]
