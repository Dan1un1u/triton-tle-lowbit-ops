"""Static V cache writer and prefix centers. Only used by the diagnostic graph."""

from functools import lru_cache

import torch
import triton
import triton.language as tl
from quant_attention.cache import _round_and_clamp
from qwen3_int8.t150_prefill_attention import _quantize_grouped_rows

from kv_shadow import pinned

ARMS = ("full_direct", "full_center", "full_direct127", "full_center127")
PREFILL = {}
CURRENT = "frozen"


@lru_cache(None)
def state():
    _, sv = pinned(torch.distributed.get_rank())
    meta = torch.zeros((48, 2, 2, 128), device="cuda")
    meta[:, 0].copy_(sv)
    return (
        meta,
        torch.ones_like(sv),
        torch.zeros(1, dtype=torch.int32, device="cuda"),
        torch.zeros((48, 2), dtype=torch.int32, device="cuda"),
        torch.empty((512, 256), dtype=torch.int32, device="cuda"),
    )


@torch.inference_mode()
def begin(arm):
    global CURRENT
    CURRENT = arm
    PREFILL.clear()
    meta, active, flag, hits, _ = state()
    meta[:, 1].zero_()
    flag.fill_(int(arm in ARMS))
    if arm in ARMS:
        active.copy_(meta[:, 0])
    else:
        active.fill_(1)
    hits.zero_()


def ordinal(layer):
    parts = layer.layer_name.split(".")
    return int(parts[parts.index("layers") + 1])


def audit():
    meta, _, _, hits, _ = state()
    want = [4, 127] if CURRENT in ARMS else [0, 0]
    assert hits.cpu().tolist() == [want] * 48
    nonzero = int(torch.count_nonzero(meta[:, 1]))
    assert (nonzero > 0) == (CURRENT in ("full_center", "full_center127"))
    if CURRENT in ARMS:
        assert PREFILL == dict.fromkeys(range(48), 4)
    return {"writes_per_layer": want, "nonzero": nonzero}


@triton.jit
def _write(
    key,
    value,
    slots,
    kc,
    vc,
    ks,
    vs,
    sv,
    flag,
    hits,
    partial,
    PAGES: tl.constexpr,
    KT: tl.constexpr,
    KH: tl.constexpr,
    VT: tl.constexpr,
    VH: tl.constexpr,
    KC: tl.constexpr,
    VC: tl.constexpr,
    KS: tl.constexpr,
    VS: tl.constexpr,
    ROWS: tl.constexpr,
    FIRST: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * 32 + tl.arange(0, 32)
    tok, head = rows // 2, rows % 2
    col = tl.arange(0, 128)
    slot = tl.load(slots + tok, tok < ROWS, -1)
    valid = (slot >= 0) & (slot < PAGES * 128)
    k = tl.load(
        key + (tok * KT + head * KH)[:, None] + col[None, :], valid[:, None], 0.0
    ).to(tl.float32)
    v = tl.load(
        value + (tok * VT + head * VH)[:, None] + col[None, :], valid[:, None], 0.0
    ).to(tl.float32)
    ki, sk = _quantize_grouped_rows(k)
    if tl.load(flag) != 0:
        scale = tl.load(sv + head[:, None] * 128 + col[None, :])
        vi = _round_and_clamp(v, scale, 127.0)
        row_scale = tl.full((32,), 1.0, tl.float32)
        if pid == 0:
            tl.store(hits, tl.load(hits) + (tl.load(slots) >= 0).to(tl.int32))
    else:
        vi, row_scale = _quantize_grouped_rows(v)
    page = slot.to(tl.int64) // 128
    row = slot % 128 * 2 + head
    tl.store(kc + (page * KC + row * 128)[:, None] + col[None, :], ki, valid[:, None])
    tl.store(
        vc + (page * VC + head * 16384 + slot % 128)[:, None] + col[None, :] * 128,
        vi,
        valid[:, None],
    )
    tl.store(ks + page * KS + row, sk, valid)
    tl.store(vs + page * VS + row, row_scale, valid)
    if FIRST:
        s = tl.sum(tl.reshape(vi.to(tl.int32), (16, 256)), axis=0)
        tl.store(partial + pid * 256 + tl.arange(0, 256), s)


@triton.jit
def _reduce(partial, center):
    col = tl.program_id(0) * 16 + tl.arange(0, 16)
    idx = tl.arange(0, 512)
    s = tl.sum(tl.load(partial + idx[:, None] * 256 + col[None, :]), axis=0)
    # Exact integer tie-to-even for 15 * sum / 2**17, including negative sums.
    a = s * 15
    c = (a + 65535 + ((a >> 17) & 1)) >> 17
    tl.store(center + col, c.to(tl.float32))


def write(layer, key, value, slots, k, v):
    rows = key.size(0)
    assert key.shape == value.shape == (rows, 2, 128)
    assert slots.shape == (rows,) and slots.is_contiguous()
    assert key.stride(-1) == value.stride(-1) == 1
    assert v.codes.stride()[1:] == (1, 16384, 128) and k.codes.stride()[1:] == (
        256,
        128,
        1,
    )
    assert k.scales.stride()[1:] == v.scales.stride()[1:] == (2, 1)
    i = ordinal(layer)
    meta, active, flag, hits, partial = state()
    first = False
    if rows == 8192 and CURRENT in ARMS:
        first = CURRENT in ("full_center", "full_center127") and not PREFILL.get(i)
        PREFILL[i] = PREFILL.get(i, 0) + 1
    _write[(triton.cdiv(rows * 2, 32),)](
        key,
        value,
        slots,
        k.codes,
        v.codes,
        k.scales,
        v.scales,
        active[i],
        flag,
        hits[i, int(rows == 1)],
        partial,
        k.codes.size(0),
        *key.stride()[:2],
        *value.stride()[:2],
        k.codes.stride(0),
        v.codes.stride(0),
        k.scales.stride(0),
        v.scales.stride(0),
        rows,
        first,
        num_warps=4,
    )
    if first:
        _reduce[(16,)](partial, meta[i, 1], num_warps=4)
    return True
