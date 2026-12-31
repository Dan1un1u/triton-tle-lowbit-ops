"""Preserve the frozen decoded pages. Prepare a request-local P127 view."""

import ctypes as ct
import hashlib
import math
from pathlib import Path

import torch
import triton
import triton.language as tl
from risk import BOUNDED, CLIP_BUDGET, FRONT, LOCAL_KV, NEXT, WIDE_LOCAL, WIDE_CENTERED, RECENT_GAIN, RANGE_ALARM

from backends.hygon_bw1000.prefill_qkv import key_fragment_offset, value_fragment_offset

# 928 and 929 share identical code in pv_wave.hip. Rounding the metadata
# is the only difference. The remaining two are instruction/accuracy controls.

TRANSFER = {
    **dict.fromkeys(FRONT, "first_chunk"),
    928: "aligned",
    **dict.fromkeys(range(1018, 1044), "split_quarter"),
    **dict.fromkeys(range(1073, 1091), "reuse"),
    929: "continuous",
    930: "compiler_mma",
    931: "hardware_exp",
    **dict.fromkeys(range(950, 957), "early_publish"),
    **dict.fromkeys(range(957, 972), "pickup_v"),
    **dict.fromkeys(range(972, 996), "pressure"),
}


def policy(variant):
    # W, X, P group. The grid geometry is a contract with pv_wave.hip.
    return {
        130: (4, 2, 32),
        131: (4, 2, 64),
        132: (4, 1, 64),
        133: (8, 1, 64),
        134: (8, 1, 128),
        135: (4, 1, 128),
        **dict.fromkeys(range(136, 141), (4, 2, 64)),
        **dict.fromkeys(range(141, 144), (8, 1, 128)),
        144: (8, 1, 64),
        145: (8, 1, 64),
        146: (4, 2, 32),
        147: (4, 2, 32),
        148: (4, 2, 128),
        **dict.fromkeys(range(149, 154), (4, 2, 64)),
        **dict.fromkeys(range(154, 157), (4, 2, 32)),
        **dict.fromkeys(range(157, 160), (8, 1, 128)),
        **dict.fromkeys(range(160, 166), (4, 2, 64)),
        166: (4, 2, 32),
        167: (8, 1, 128),
        168: (4, 1, 64),
        169: (8, 1, 64),
        170: (4, 2, 64),
        171: (4, 2, 64),
        172: (4, 2, 64),
        173: (4, 2, 32),
        174: (4, 2, 32),
        **dict.fromkeys(range(175, 180), (4, 2, 64)),
        180: (4, 2, 32),
        181: (8, 1, 128),
        182: (4, 2, 64),
        183: (4, 2, 64),
        184: (4, 2, 64),
        185: (4, 2, 32),
        186: (4, 2, 32),
        187: (4, 2, 128),
        **dict.fromkeys(range(188, 193), (4, 2, 64)),
        193: (4, 2, 128),
        194: (4, 2, 128),
        195: (4, 2, 128),
        196: (8, 1, 128),
        197: (4, 2, 32),
        198: (4, 2, 64),
        199: (4, 2, 64),
        200: (4, 2, 64),
        **dict.fromkeys(range(201, 212), (4, 2, 64)),
        212: (4, 2, 32),
        213: (4, 2, 32),
        214: (4, 2, 64),
        215: (4, 2, 64),
        216: (4, 2, 64),
        **dict.fromkeys(range(217, 223), (4, 2, 128)),
        223: (4, 2, 64),
        224: (4, 2, 64),
        225: (8, 1, 128),
        226: (4, 1, 128),
        227: (4, 2, 128),
        228: (4, 2, 128),
        **dict.fromkeys(range(229, 242), (4, 2, 64)),
        **dict.fromkeys(range(242, 928), (4, 2, 128)),
        **dict.fromkeys(range(479, 494), (8, 1, 128)),
        595: (4, 2, 128),
        596: (4, 2, 64),
        597: (4, 2, 64),
        598: (4, 2, 64),
        599: (4, 2, 64),
        600: (4, 1, 64),
        601: (4, 1, 64),
        602: (4, 1, 64),
        603: (4, 1, 64),
        604: (8, 1, 64),
        605: (8, 1, 64),
        606: (8, 1, 64),
        607: (8, 1, 64),
        632: (4, 2, 128),
        633: (4, 2, 128),
        634: (4, 2, 128),
        635: (4, 2, 128),
        636: (4, 2, 128),
        637: (4, 2, 128),
        638: (4, 2, 64),
        639: (4, 2, 64),
        640: (4, 2, 64),
        641: (4, 2, 64),
        642: (4, 2, 64),
        643: (4, 2, 64),
        790: (8, 1, 128),
        791: (8, 1, 128),
        792: (4, 1, 128),
        793: (4, 1, 128),
        794: (4, 2, 64),
        795: (4, 2, 64),
        796: (8, 1, 64),
        797: (8, 1, 64),
        798: (4, 1, 64),
        799: (4, 1, 64),
        800: (8, 1, 64),
        801: (8, 1, 64),
        802: (8, 1, 64),
        803: (8, 1, 64),
        804: (8, 1, 64),
        805: (8, 1, 64),
        806: (8, 1, 128),
        807: (8, 1, 128),
        808: (8, 1, 128),
        809: (8, 1, 128),
        810: (8, 1, 128),
        811: (8, 1, 128),
        **dict.fromkeys(TRANSFER, (4, 2, 128)),
        **dict.fromkeys((*range(1074, 1082), *range(1085, 1091)), (8, 2, 128)),
        **dict.fromkeys(range(9000, 9012), (4, 2, 128)),
    }[variant]


def pair_k(variant):
    return 676 <= variant <= 683 or 662 <= variant <= 669 or 646 <= variant <= 655


def aligned_v(variant):
    return variant in (871, 873) or (variant in TRANSFER and variant != 929)


def token_rescue(variant):
    return 827 <= variant < 9000


def isolated(variant, n):
    # One bit for each 128 keys of the first chunk; the other chunks still
    # retain the existing suffix policy.  1069/1070 are suffix controls.
    return n == 8192 and (1063 <= variant <= 1068 or variant in (1071, 1072))


def range_factor(variant, n):
    if n == 8192 and 1063 <= variant <= 1072:
        return (1.25, 1.25, 1.5, 2.0, 1.5, 1.375, 1.375, 1.5, 1.375, 1.5)[variant - 1063]
    if n == 8192 and (1044 <= variant <= 1062 or 1091 <= variant <= 1125 or variant in NEXT):
        return 1.25
    # On the first chunk only, reserve headroom for previously unseen V.
    if n == 8192 and 1010 <= variant <= 1017:
        return (1.25, 1.5, 2.0, 1.25)[(variant - 1010) % 4]
    return 1.0


def shift_limits(variant, n=32768):
    if variant in CLIP_BUDGET:
        # A negative mode selects a single integer reduction in _pack_dwords.
        return -1, CLIP_BUDGET[variant][int(n > 8192)]
    if variant == 1122:
        return (4 if n == 8192 else 8), 174.625
    # One rule across all layers, domains and heads. Keep the calibrated
    # first chunk unchanged. Counts refer to one 32 x 128 check region.
    if n > 8192 and 1111 <= variant <= 1116:
        return {
            1111: (4, 190.5),  # same predicate as the short history
            1112: (16, 254.0),  # pre-existing moderate predicate
            1113: (64, 190.5),  # isolate the peak at fixed count
            1114: (4, 381.0),  # isolate the count at fixed peak
            1115: (16, 190.5),
            1116: (1, 127.5),  # expensive diagnostic upper bound on protection
        }[variant]
    if n == 8192 and 1063 <= variant <= 1072:
        return (4, 190.5) if variant in (1063, 1067, 1070) else (1, 127.5)
    if n == 8192 and 1091 <= variant <= 1125:
        return (4, 190.5)
    if n == 8192 and (1010 <= variant <= 1017 or 1044 <= variant <= 1062):
        return (4, 190.5) if variant in (1013, 1017) else (16, 254.0)
    if n == 8192 and 1002 <= variant <= 1009:
        return ((64, 381.0), (16, 254.0), (4, 190.5), (1, 127.5))[(variant - 1002) % 4]
    # Set a local FP16 boundary when 32 tokens of a single KV head
    # contain unusually many clipped elements or an extreme departure.
    if 778 <= variant < 9000:
        return 64, 381.0
    return {774: (64, 381.0), 775: (16, 254.0), 776: (4, 190.5), 777: (1, 127.5)}.get(variant, (0, 0.0))


def v_guard(variant):
    return 644 <= variant <= 927 or variant in TRANSFER or variant in {609, 610, 628, 629, 630, 631}


def centered_fit(variant):
    """0 original, 1 centered, 2 union, 3 centered plus a 12.5% margin."""
    if 644 <= variant <= 927 or variant in TRANSFER or variant in (624, 626, 628, 629, 630, 631):
        return 2
    if variant == 627:
        return 3
    return int(578 <= variant <= 581 or 582 <= variant < 9000)


def refit(variant):
    return 644 <= variant <= 927 or variant in TRANSFER or variant in (625, 626, 629, 631)


def p_levels(variant):
    return 255 if 571 <= variant <= 575 or variant in (580, 581) else 127


def fp_control(variant):
    return variant in {634, 637, 640, 643, 1126, 1128, 1135, 1136, 1137, 1139, 1140, 1175, 1178, 1230, 1232}


def exp_mode(variant):
    if variant in BOUNDED:
        return 6
    if variant in (1206,1207,1208):
        return variant-1203
    if variant in (831, 833, 835, 837, 931, 1091, 1093, 1125, 1128, 1129, 1137, 1138, 1140, 1142, 1178, 1179, 1180):
        return 0
    if 733 <= variant <= 927 or variant in TRANSFER:
        return 2
    if variant in (654, 655) or variant in (610, 630, 631, 632, 633, 634, 638, 639, 640):
        return 0
    if 582 <= variant < 9000:
        return 1
    if variant in {543, 547, 551, 555, 558, 570, 571, 572, 573, 574, 577, 578, 580}:
        return 1
    return 0


STAGED_K_BIAS = frozenset((1272, 1273))


def _bounded_shape(n, variant):
    return (4, n * (2 if variant in STAGED_K_BIAS else 1) + n//32 + 64)


def k_correction(variant):
    if 304 <= variant <= 309 or 324 <= variant <= 927 or variant in TRANSFER or 9000 <= variant < 9012:
        return 1
    return 2 if 310 <= variant <= 315 else 0


def edge_width(variant):
    if 788 <= variant <= 799:
        return 128
    if 800 <= variant <= 811:
        return 32
    if 812 <= variant <= 927 or variant in TRANSFER:
        return 128
    if variant in (231, 232, 238, 241, 780, 781):
        return 64
    if variant in (233, 234, 239, 782, 783):
        return 128
    return 32


@triton.jit
def _stats(
    V,
    VS,
    Table,
    Part,
    PAGES: tl.constexpr,
    STRIDE: tl.constexpr,
    VS_STRIDE: tl.constexpr,
    CENTER: tl.constexpr,
    S: tl.constexpr,
):
    # Logical pages after 256 and before the first query.
    tile = tl.program_id(0)
    head = tl.program_id(1)
    p = tl.load(Table + 4 + tile)
    ok = (p >= 0) & (p < PAGES)
    p = tl.where(ok, p, 0).to(tl.int64)
    d = tl.arange(0, 128)
    t = tl.arange(0, 64)
    addr = value_fragment_offset(t[:, None], head, d[None, :])
    code = tl.load(V + p * STRIDE + addr).to(tl.float32)
    scale = tl.load(VS + p * VS_STRIDE + t * 4 + head)
    z = code * tl.where(ok, scale, 0.0)[:, None]
    pos = (tile * 4 + head) * 128 + d
    if CENTER:
        tl.store(Part + pos, tl.max(z, axis=0))
        tl.store(Part + 2 * S * 512 + pos, tl.min(z, axis=0))
    else:
        tl.store(Part + pos, tl.max(tl.abs(z), axis=0))
    tl.store(Part + S * 512 + pos, tl.sum(z, axis=0))


@triton.jit
def _stats_words(
    VW,
    VS,
    Table,
    Part,
    PAGES: tl.constexpr,
    STRIDE: tl.constexpr,
    VS_STRIDE: tl.constexpr,
    S: tl.constexpr,
    C: tl.constexpr,
):
    # Four INT8 neighbours per read in exactly the frozen PV fragment order.
    # Only the reduction tree changes. The 4 entries never share a VS.
    tile = tl.program_id(0)
    head = tl.program_id(1)
    d = tl.program_id(2) * C + tl.arange(0, C)
    q = tl.arange(0, 16)
    p = tl.load(Table + 4 + tile)
    ok = (p >= 0) & (p < PAGES)
    p = tl.where(ok, p, 0).to(tl.int64)
    off = (
        head * 2048
        + (q[:, None] // 4) * 512
        + (d[None, :] // 16) * 64
        + (q[:, None] % 4) * 16
        + d[None, :] % 16
    )
    w = tl.load(VW + p * STRIDE + off)
    hi = tl.full((16, C), -float("inf"), tl.float32)
    lo = tl.full((16, C), float("inf"), tl.float32)
    acc = tl.full((16, C), 0.0, tl.float32)
    for j in tl.static_range(4):
        vs = tl.load(VS + p * VS_STRIDE + (q * 4 + j) * 4 + head)
        z = ((w >> (8 * j)) & 255).to(tl.int8).to(tl.float32) * tl.where(ok, vs, 0.0)[:, None]
        hi = tl.maximum(hi, z)
        lo = tl.minimum(lo, z)
        acc += z
    pos = (tile * 4 + head) * 128 + d
    tl.store(Part + pos, tl.max(hi, 0))
    tl.store(Part + S * 512 + pos, tl.sum(acc, 0))
    tl.store(Part + 2 * S * 512 + pos, tl.min(lo, 0))


@triton.jit
def _combine(
    Part,
    Meta,
    CENTER: tl.constexpr,
    GUARD: tl.constexpr,
    S: tl.constexpr,
    B: tl.constexpr,
    ALIGN: tl.constexpr,
    HEADROOM: tl.constexpr,
    ISOLATED: tl.constexpr,
):
    d = tl.program_id(0) * 16 + tl.arange(0, 16)
    tile = tl.arange(0, B)
    loc = tile[:, None] * 512 + d[None, :]
    peak = tl.load(Part + loc, tile[:, None] < S, 0.0)
    total = tl.load(Part + S * 512 + loc, tile[:, None] < S, 0.0)
    mean = tl.sum(total, axis=0) * (1.0 / (S * 64))
    if CENTER:
        # The reference quantity is |V - mean|. The zero offset used
        # previously can clip a populated tail even on the fitting prefix.
        upper = tl.max(tl.where(tile[:, None] < S, peak, -float("inf")), axis=0)
        low = tl.load(Part + 2 * S * 512 + loc, tile[:, None] < S, float("inf"))
        lower = tl.min(low, axis=0)
        bound = tl.maximum(upper - mean, mean - lower)
        # Limit the code-space offset even when a channel is almost constant.
        original = tl.maximum(tl.abs(upper), tl.abs(lower))
        if CENTER == 2:
            bound = tl.maximum(bound, original)
        elif CENTER == 3:
            bound = tl.maximum(bound * 1.125, original * (1.0 / 32.0))
        else:
            bound = tl.maximum(bound, original * (1.0 / 32.0))
    else:
        bound = tl.max(peak, axis=0)
    if HEADROOM != 1.0:
        bound *= HEADROOM
    step = tl.maximum(bound, 1.0e-5) * (1.0 / 127.0)
    if GUARD:
        if tl.program_id(0) == 0:
            tl.store(Meta + 1024 + tl.arange(0, 4), 65536.0)
            if GUARD == 2:
                tl.store(Meta + 1028 + tl.arange(0, 4), 65536.0)
                if ISOLATED:
                    tl.store(Meta + 1032 + tl.arange(0, 8), 0.0)
    tl.store(Meta + d, step)
    center = tl.div_rn(mean, step)
    if ALIGN:
        center = _near_even(center).to(tl.float32)
    tl.store(Meta + 512 + d, center)


def stats_spec(variant):
    if 715 <= variant <= 927 or variant in TRANSFER:
        return 3
    return variant - 702 if 702 <= variant <= 714 else 0


def fit(v, table, variant, n):
    center = centered_fit(variant)
    end = FRONT[variant] if n == 8192 else n - 8192
    s = end // 64 - 4 if refit(variant) else 124
    assert s in (4, 12, 28, 60, 124, 252, 380) and table.shape[0] == 1 and table.shape[1] >= s + 4
    tmp = torch.empty((3 if center else 2, s, 4, 128), device=table.device, dtype=torch.float32)
    meta = torch.empty(
        1040
        if isolated(variant, n) or variant in RANGE_ALARM
        else 1032
        if shift_limits(variant)[0]
        else 1028
        if v_guard(variant)
        else (2, 4, 128),
        device=table.device,
        dtype=torch.float32,
    )
    spec = stats_spec(variant)
    if spec:
        assert center == 2
        w = v.codes.view(torch.int32)
        c = 16 << ((spec - 1) % 4)
        _stats_words[(s, 4, 128 // c)](
            w,
            v.scales,
            table,
            tmp,
            v.codes.shape[0],
            w.stride(0),
            v.scales.stride(0),
            s,
            c,
            num_warps=1 << ((spec - 1) // 4),
            enable_fp_fusion=False,
        )
    else:
        _stats[(s, 4)](
            v.codes,
            v.scales,
            table,
            tmp,
            v.codes.shape[0],
            v.codes.stride(0),
            v.scales.stride(0),
            center,
            s,
            num_warps=4,
            enable_fp_fusion=False,
        )
    _combine[(32,)](
        tmp,
        meta,
        center,
        2 if shift_limits(variant)[0] else int(v_guard(variant)),
        s,
        triton.next_power_of_2(s),
        aligned_v(variant),
        range_factor(variant, n),
        isolated(variant, n) or variant in RANGE_ALARM,
        num_warps=(2 if s == 124 else 4),
        enable_fp_fusion=False,
    )
    return meta


@triton.jit
def _near_even(x):
    xi = tl.floor(x)
    d = x - xi
    a = xi.to(tl.int32)
    up = (d > 0.5) | ((d == 0.5) & ((a & 1) != 0))
    return a + up.to(tl.int32)


@triton.jit
def _pack(
    K,
    V,
    KS,
    VS,
    Table,
    Lengths,
    Meta,
    Ko,
    KSo,
    Vo,
    Edge,
    PAIR_K: tl.constexpr,
    K_FMA: tl.constexpr,
    ALTERNATE: tl.constexpr,
    N: tl.constexpr,
    TAIL: tl.constexpr,
    PAGES: tl.constexpr,
    K_STRIDE: tl.constexpr,
    V_STRIDE: tl.constexpr,
    KS_STRIDE: tl.constexpr,
    VS_STRIDE: tl.constexpr,
):
    block = tl.program_id(0)
    head = tl.program_id(1)
    start = block * 32
    p = tl.load(Table + start // 64)
    ok = (p >= 0) & (p < PAGES)
    p = tl.where(ok, p, 0).to(tl.int64)
    t = start + tl.arange(0, 32)
    d = tl.arange(0, 128)
    idx = tl.arange(0, 4096)
    # K pages already have the permuted layout. An invalid page is handled
    # by _rescue on the original physical pages. Never index an invalid slot.
    src = p * K_STRIDE + head * 8192 + (block % 2) * 4096
    kbyte = tl.load(K + src + idx)
    if PAIR_K:
        dest = idx // 1024 * 1024 + idx % 512 // 8 * 16 + idx // 512 % 2 * 8 + idx % 8
    else:
        dest = idx
    tl.store(Ko + head * N * 128 + start * 128 + dest, kbyte)
    valid = ok & (t < tl.load(Lengths))
    row = t % 64 * 4 + head
    ks = tl.load(KS + p * KS_STRIDE + row, valid, -1.0)
    # Research probe. Preserve the physical K scale. Round only the
    # request-local copy to make -1.5*2**23 times the scale exact.
    if K_FMA:
        ks = ((ks.to(tl.int32, bitcast=True) + 2) & -4).to(tl.float32, bitcast=True)
    tl.store(KSo + head * N + t, ks)
    if K_FMA == 2:
        tl.store(KSo + 4 * N + head * N + t, ks * (-12582912.0))
    addr = value_fragment_offset((t % 64)[:, None], head, d[None, :])
    value = tl.load(V + p * V_STRIDE + addr)
    vs = tl.load(VS + p * VS_STRIDE + row, valid, 0.0)
    s = tl.load(Meta + head * 128 + d)
    c = tl.load(Meta + 512 + head * 128 + d)
    y = tl.div_rn(value.to(tl.float32) * vs[:, None], s[None, :]) - c[None, :]
    code = _near_even(tl.maximum(-127.0, tl.minimum(127.0, y)))
    # 8 columns of sixteen channels, paired dwords for the MMAC B operands.
    lane = (t % 16 // 4)[:, None] * 16 + (d % 16)[None, :]
    base = ((head * (N // 32) + block) * 4 + (d // 32)[None, :]) * 64 + lane
    pos = (base * 2 + (d // 16 % 2)[None, :]) * 8 + ((t // 16 % 2) * 4 + t % 4)[:, None]
    if ALTERNATE:
        code = tl.where((start & 128) != 0, -code, code)
    tl.store(Vo + pos, code.to(tl.int8))
    # The moving suffix overlaps the INT8 region of later CTAs. Preserve its
    # FP16 view only for pages that can be read as a floating boundary.
    FIRST: tl.constexpr = N - 8192 + 128 - TAIL
    EXTENT: tl.constexpr = 256 + N - FIRST
    if (start < 256) | (start >= FIRST):
        row16 = tl.where(t < 256, t, 256 + t - FIRST) // 16
        base16 = ((head * (EXTENT // 16) + row16[:, None]) * 4 + (d // 32)[None, :]) * 64 + lane
        pos16 = (base16 * 2 + (d // 16 % 2)[None, :]) * 4 + (t % 4)[:, None]
        tl.store(Edge + pos16, y.to(tl.float16))


@triton.jit
def _pack_dwords(
    K,
    VWords,
    KS,
    VS,
    Table,
    Lengths,
    Meta,
    Ko,
    KSo,
    VoWords,
    EdgeWords,
    Bits,
    ISOLATED: tl.constexpr,
    FLIP: tl.constexpr,
    MAGIC: tl.constexpr,
    GUARD: tl.constexpr,
    FULL_FP: tl.constexpr,
    LOCAL_V: tl.constexpr,
    MIRROR: tl.constexpr,
    CLIP_N: tl.constexpr,
    CLIP_MAG: tl.constexpr,
    MASKED: tl.constexpr,
    LEAD: tl.constexpr,
    PAIR_K: tl.constexpr,
    K_GUARD: tl.constexpr,
    STORE_K_BIAS: tl.constexpr,
    RECENT: tl.constexpr,
    ALARM: tl.constexpr,
    N: tl.constexpr,
    TAIL: tl.constexpr,
    PAGES: tl.constexpr,
    K_STRIDE: tl.constexpr,
    VW_STRIDE: tl.constexpr,
    KS_STRIDE: tl.constexpr,
    VS_STRIDE: tl.constexpr,
):
    # One invocation handles four adjacent positions in the physical V page.
    block = tl.program_id(0)
    head = tl.program_id(1)
    start = block * 32
    page = tl.load(Table + block // 2)
    ok = (page >= 0) & (page < PAGES)
    page = tl.where(ok, page, 0).to(tl.int64)
    capacity = tl.load(Lengths)
    ix = tl.arange(0, 4096)
    k = tl.load(K + page * K_STRIDE + head * 8192 + block % 2 * 4096 + ix)
    # Interleave depth fragments in the transient buffer only. Two K operands
    # of the same lane now form one 16-byte read, not two separated by 512B.
    if PAIR_K:
        dst = ix // 1024 * 1024 + (ix % 512 // 8) * 16 + (ix % 1024 // 512) * 8 + ix % 8
    else:
        dst = ix
    tl.store(Ko + (head * N + start) * 128 + dst, k)
    t = start + tl.arange(0, 32)
    ks = tl.load(KS + page * KS_STRIDE + (t % 64) * 4 + head, ok & (t < capacity), -1.0)
    ks = ((ks.to(tl.int32, bitcast=True) + 2) & -4).to(tl.float32, bitcast=True)
    tl.store(KSo + head * N + t, ks)
    if STORE_K_BIAS:
        # Four scale slices, four groups of N/32 norms and 4*64 CTA bounds.
        # Nothing is written to the physical cache or reused by Decode.
        tl.store(KSo + 4*N + N//8 + 256 + head*N + t, ks * (-12582912.0))
    if K_GUARD:
        # K as [16-key group, depth/8, key%4, (key/4)%4, depth%8].
        tile = tl.permute(tl.reshape(k, (2,16,4,4,8)), (0,3,2,1,4))
        code = tl.reshape(tile, (32,128)).to(tl.int32)
        norm2 = tl.sum(code * code, 1).to(tl.float32) * ks * ks
        tl.store(KSo + 4*N + head*(N//32) + block, tl.max(norm2, 0))
    idx = tl.arange(0, 1024)
    if FLIP:
        strip = idx % 2
        lane = (idx // 4) % 64
        group = idx // 256 * 2 + idx // 2 % 2
        addr = strip * 512 + group * 64 + lane
        dest = idx
    else:
        strip = idx // 512
        lane = idx % 64
        group = idx // 64 % 8
        addr = idx
        dest = (group // 2 * 64 + lane) * 4 + (group % 2) * 2 + strip
    col = group * 16 + lane % 16
    pos = start + strip * 16 + lane // 16 * 4
    v = tl.load(VWords + page * VW_STRIDE + head * 2048 + block % 2 * 1024 + addr)
    step = tl.load(Meta + head * 128 + col)
    center = tl.load(Meta + 512 + head * 128 + col)
    FIRST: tl.constexpr = 256 if LEAD else N - 8192 + 128 - TAIL
    EXTENT: tl.constexpr = 256 + N - FIRST + LEAD
    row16 = (start if FULL_FP else tl.where(start < 256, start, 256 + start - FIRST)) // 16 + strip
    # Rows [N,N+LEAD) hold uncentered, causally safe V for the first queries.
    ELEM: tl.constexpr = N + LEAD if FULL_FP else EXTENT
    out16 = (((head * (ELEM // 16) + row16) * 4 + group // 2) * 64 + lane) * 4 + group % 2 * 2
    word = tl.full((1024,), 0, tl.int32)
    h = tl.full((1024,), 0, tl.int32)
    raw_low = tl.full((1024,), 0, tl.int32)
    risky = tl.full((1024,), 65536, tl.int32)
    count = tl.full((1024,), 0, tl.int32)
    high = tl.full((1024,), 0.0, tl.float32)
    for j in tl.static_range(4):
        vs = tl.load(VS + page * VS_STRIDE + ((pos % 64) + j) * 4 + head, ok & ((pos + j) < capacity), 0.0)
        value = ((v >> (8 * j)) & 255).to(tl.int8).to(tl.float32)
        if LEAD:
            # Early rows must never use statistics fitted on their own
            # future. Store an uncentered FP16 view beside the regular one.
            bits = (value * vs).to(tl.float16).to(tl.uint16, bitcast=True).to(tl.int32)
            if j % 2 == 0:
                raw_low = bits
            else:
                if start < LEAD:
                    tl.store(EdgeWords + out16 + N * 64 + j // 2, raw_low | (bits << 16))
        y = tl.div_rn(value * vs, step) - center
        if GUARD:
            # One bound per head, relative to the historical V scale. Avoid
            # overflowing FP16 on a low-variance prefix followed by a step.
            risky = tl.where(tl.abs(y) <= 32768.0, risky, tl.minimum(risky, pos + j))
        if RECENT != 1.0:
            # Only the INT8 transient and its clipping guard use this gain.
            # The raw FP16 edge and the emergency overflow guard keep y.
            code_y = tl.where(start >= N - 8192 + LEAD, tl.div_rn(y, RECENT), y)
        else:
            code_y = y
        if CLIP_N == -1:
            # Code steps lost to saturation. Cap each witness at 128, so
            # even a whole 4096-element region fits in a signed int32.
            # The half-up tie rule only affects the alarm, not stored V.
            lost = tl.maximum(0.0, tl.minimum(tl.abs(code_y) + 0.5, 255.0) - 127.0).to(tl.int32)
            count += lost * lost
        elif CLIP_N > 0:
            count += (tl.abs(y) > 127.5).to(tl.int32)
            high = tl.maximum(high, tl.abs(y))
        z = tl.maximum(-127.0, tl.minimum(127.0, tl.where((start & 128) != 0, -code_y, code_y)))
        if MAGIC:
            q = (z + 12582912.0).to(tl.int32, bitcast=True)
        else:
            q = _near_even(z)
        word = word | ((q & 255) << (8 * j))
        # A future V cannot be allowed to create 0 * infinity on a
        # still-valid prefix. Visible unsafe positions use _rescue.
        safe_y = tl.where(tl.abs(y) <= 32768.0, y, 0.0) if MASKED else y
        hbits = safe_y.to(tl.float16).to(tl.uint16, bitcast=True).to(tl.int32)
        if j % 2 == 0:
            h = hbits
        else:
            if FULL_FP | (start < 256) | (start >= FIRST):
                tl.store(EdgeWords + out16 + j // 2, h | (hbits << 16))
    if (not FULL_FP) and (not LOCAL_V):
        tl.store(VoWords + (head * N + start) * 32 + dest, word)
        if MIRROR:
            tl.store(VoWords + (4 * N + head * N + start) * 32 + dest, word)
    if GUARD:
        first = tl.min(risky, axis=0)
        if first < 65536:
            tl.atomic_min(Meta + 1024 + head, first.to(tl.float32), sem="relaxed")
    if CLIP_N != 0:
        if (start >= N - 8192 + LEAD) & (start < N - TAIL):
            if CLIP_N == -1:
                protect = tl.sum(count, 0) >= CLIP_MAG
            else:
                protect = (tl.sum(count, 0) >= CLIP_N) | (tl.max(high, 0) > CLIP_MAG)
            if ALARM:
                # The same 32-key producer already accumulated the tail
                # energy. The next kernel only revisits flagged groups.
                band = (start - (N-8192)) // 128
                if tl.sum(count,0) >= ALARM:
                    tl.atomic_or(Bits + 1032 + head*2 + band//32, 1 << (band%32), sem="relaxed")
            elif protect:
                tl.atomic_min(Meta + 1028 + head, start.to(tl.float32), sem="relaxed")
                if ISOLATED:
                    band = start // 128
                    tl.atomic_or(Bits + 1032 + head * 2 + band // 32, 1 << (band % 32), sem="relaxed")


@triton.jit
def _grow_groups(VWords, VS, Table, Lengths, Meta, Bits, VoWords,
                 N: tl.constexpr, LEAD: tl.constexpr, CLIP: tl.constexpr,
                 PAGES: tl.constexpr, VW_STRIDE: tl.constexpr, VS_STRIDE: tl.constexpr):
    """Re-encode only the four 32-key fragments of a flagged group."""
    head = tl.program_id(1)
    local = tl.program_id(0)*32 + LEAD
    start = N - 8192 + local
    mask = tl.load(Bits + 1032 + head*2 + local//4096).to(tl.uint32)
    if ((mask >> (local//128%32)) & 1) != 0:
        page = tl.load(Table + start//64)
        ok = (page >= 0) & (page < PAGES)
        page = tl.where(ok,page,0).to(tl.int64)
        capacity = tl.load(Lengths)
        i = tl.arange(0,1024)
        strip = i%2
        lane = i//4%64
        group = i//256*2 + i//2%2
        addr = strip*512 + group*64 + lane
        col = group*16 + lane%16
        pos = start + strip*16 + lane//16*4
        v = tl.load(VWords+page*VW_STRIDE+head*2048+start//32%2*1024+addr)
        step = tl.load(Meta+head*128+col)
        center = tl.load(Meta+512+head*128+col)
        word = tl.full((1024,),0,tl.int32)
        energy = tl.full((1024,),0,tl.int32)
        for j in tl.static_range(4):
            vs = tl.load(VS+page*VS_STRIDE+((pos%64)+j)*4+head,ok & ((pos+j)<capacity),0.)
            value = ((v>>(8*j))&255).to(tl.int8).to(tl.float32)
            y = tl.div_rn(tl.div_rn(value*vs,step)-center,1.5)
            lost = tl.maximum(0.,tl.minimum(tl.abs(y)+.5,255.)-127.).to(tl.int32)
            energy += lost*lost
            z = tl.maximum(-127.,tl.minimum(127.,tl.where((start&128)!=0,-y,y)))
            q = (z+12582912.).to(tl.int32,bitcast=True)
            word = word | ((q&255) << (8*j))
        tl.store(VoWords+(head*N+start)*32+i,word)
        if tl.sum(energy,0) >= CLIP:
            tl.atomic_min(Meta+1028+head,start.to(tl.float32),sem="relaxed")


@triton.jit
def _causal_bound(KSo, N: tl.constexpr, TAIL: tl.constexpr):
    # Only the middle path uses the short exponent. Never include future K.
    b = tl.program_id(0)
    h = tl.program_id(1)
    i = tl.arange(0,1024)
    end = N-8192+128*(b+1)-TAIL
    k2 = tl.load(KSo+4*N+h*(N//32)+i, (i>=8)&(i*32<end), 0.)
    tl.store(KSo+4*N+N//8+h*64+b, tl.max(k2,0))


@triton.jit
def _local_v(VWords, VS, Table, Lengths, Meta, Codes, Ratios,
             N: tl.constexpr, PAGES: tl.constexpr, VW_STRIDE: tl.constexpr,
             VS_STRIDE: tl.constexpr, GRID: tl.constexpr, MAP: tl.constexpr, WIDE: tl.constexpr):
    # One CTA builds one 128-key x 16-channel piece from the same two
    # physical Decode pages. Only completed groups can use a local step.
    pair, slot, slab = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    head = slot if MAP == 228 else (MAP >> (2 * slot)) & 3
    i = tl.arange(0, 32)
    j = tl.arange(0, 16)
    col = slab * 16 + j
    page = tl.load(Table + pair * 2 + i // 16)
    ok = (page >= 0) & (page < PAGES)
    page = tl.where(ok, page, 0).to(tl.int64)
    capacity = tl.load(Lengths)
    word = page * VW_STRIDE + head * 2048 + i % 16 // 4 * 512 + slab * 64 + i % 4 * 16
    packed = tl.load(VWords + word[:, None] + j[None, :])
    center = tl.load(Meta + 512 + head * 128 + col)
    step = tl.load(Meta + head * 128 + col)
    # Keep the exact historical guard policy. The first 256 keys and
    # causal edge always read the original unquantized transient V view.
    peak = tl.full((32, 16), 1.0e-5, tl.float32)
    base = page * VS_STRIDE + i % 16 * 16 + head
    values = ()
    for b in tl.static_range(4):
        valid = ok & (pair * 128 + i * 4 + b < capacity)
        scale = tl.load(VS + base + b * 4, valid, 0.0)
        v = ((packed >> (b * 8)) & 255).to(tl.int8).to(tl.float32)
        y = tl.div_rn(v * scale[:, None], step[None, :]) - center[None, :]
        # The consumer checks the exact first-unsafe position separately.
        safe = tl.where(tl.abs(y) <= 32768., y, 0.)
        peak = tl.maximum(peak, tl.abs(safe))
        values += (safe,)
    spacing = tl.max(peak, 0) * (1.0 / 127.0)
    if GRID == 1:
        bits = spacing.to(tl.int32, bitcast=True)
        spacing = ((bits + 4194303) & -4194304).to(tl.float32, bitcast=True)
    if GRID == 2:
        spacing = tl.full((16,), 1., tl.float32)
    out = tl.full((32,16), 0, tl.int32)
    total = tl.full((32,16), 0, tl.int32)
    for b in tl.static_range(4):
        vq = tl.div_rn(values[b], spacing[None, :])
        vq = tl.maximum(-127., tl.minimum(127., vq))
        iv = (vq + 12582912.).to(tl.int32, bitcast=True)
        out = out | ((iv & 255) << (8 * b))
        if WIDE:
            total += iv - 0x4B400000
    # Pairs of columns are loaded as float2 in MMAC output lane order.
    # Only selected heads own a multiplier range. Do not return padding
    # backed by uninitialized bytes from a captured allocator.
    step_index = slot * N * (2 if WIDE else 1) + pair * 128 + slab * 16 + j % 4 * 4 + j // 4
    tl.store(Ratios + step_index, spacing)
    if WIDE:
        # Seed the signed P dot so that C starts at 128 * sum(vq).
        # The 16-column order is the MMAC accumulator layout, not V memory.
        seed = 0x4B400000 + 128 * tl.sum(total, 0)
        tl.store(Ratios + step_index + N, seed.to(tl.float32, bitcast=True))
    pos = (head * N + pair * 128) * 32 + i // 8 * 1024 + slab // 2 * 256
    pos += (i % 4) * 64 + (slab % 2) * 2 + i % 8 // 4
    tl.store(Codes + pos[:,None] + j[None,:] * 4, out)


@triton.jit
def _seeds(VoWords, Seed):
    # Indexing is in the staged V layout. C fragments store cols
    # g,g+4,g+8,g+12 contiguously where g=lane//16.
    tile = tl.program_id(0)
    start = tl.program_id(1) * 32
    d = start + tl.arange(0, 32)
    x = tl.arange(0, 32)
    lane = (x % 4)[:, None] * 16 + (d % 16)[None, :]
    ptr = (
        (x // 8)[:, None] * 1024
        + ((d // 32)[None, :] * 64 + lane) * 4
        + (d // 16 % 2)[None, :] * 2
        + (x // 4 % 2)[:, None]
    )
    word = tl.load(VoWords + tile * 4096 + ptr)
    total = tl.full((32, 32), 0, tl.int32)
    for j in tl.static_range(4):
        total += ((word >> (8 * j)) & 255).to(tl.int8).to(tl.int32)
    seed = 0x4B400000 + 128 * tl.sum(total, 0)
    dst = d // 16 * 16 + d % 4 * 4 + d // 4 % 4
    tl.store(Seed + tile * 128 + dst, seed)


def pack(q, k, v, table, lengths, n, tail, meta, variant):
    assert q.codes.shape == (8192, 32, 128) and q.bits == k.bits == v.bits == 8
    assert q.codes.is_contiguous() and q.scales.is_contiguous()
    assert table.shape[0] == 1 and table.shape[1] >= n // 64 and table.stride(-1) == 1
    assert n in (8192, 16384, 24576, 32768) and 128 <= tail <= 2048 and tail % 128 == 0
    lead = FRONT[variant] if n == 8192 else 0
    assert not lead or tail == 256
    assert k.codes.shape[1:] == v.codes.shape[1:] == (64, 4, 128)
    assert k.codes.shape[0] == v.codes.shape[0] and meta.numel() == (
        1040
        if isolated(variant, n) or variant in RANGE_ALARM
        else 1032
        if shift_limits(variant)[0]
        else 1028
        if v_guard(variant)
        else 1024
    )
    device = q.codes.device
    ko = torch.empty((4, n, 128), dtype=torch.int8, device=device)
    k_fma = k_correction(variant)
    bounded = variant in BOUNDED
    assert not bounded or (k_fma == 1 and tail == 256)
    scale_shape = _bounded_shape(n, variant) if bounded else (8 if k_fma == 2 else 4, n)
    staged_bias = variant in STAGED_K_BIAS
    assert not staged_bias or bounded
    kso = torch.empty(scale_shape, dtype=torch.float32, device=device)
    seeded = variant in WIDE_CENTERED
    wide = p_levels(variant) == 255 or seeded
    local_v = variant in (1181, 1182, 1183, 1184, 1185) or variant in LOCAL_KV
    heads = LOCAL_KV.get(variant,(0,1,2,3))
    extra_slots = len(heads) * (2 if variant in WIDE_LOCAL else 1)
    vo = torch.empty((4, n, 128+extra_slots), device=device, dtype=torch.int8) if wide or local_v else torch.empty_like(ko)
    mirror = variant in (1187,1189,1191,1193,1194,1195,1196,1198,1200,1240,1241,1243,1244)
    if mirror:
        vo = torch.empty((4,n,256), device=device, dtype=torch.int8)
    full_fp = fp_control(variant)
    edge_rows = n + lead if lead else n if full_fp else 8320 + tail
    edge = torch.empty((4, edge_rows, 128), dtype=torch.float16, device=device)
    if full_fp:
        vo = edge.view(torch.int8)
    if variant >= 466:
        index = variant - 466 if variant <= 477 else 3
        vw = v.codes.view(torch.int32)
        _pack_dwords[(n // 32, 4)](
            k.codes,
            vw,
            k.scales,
            v.scales,
            table,
            lengths,
            meta,
            ko,
            kso,
            vo.view(-1).view(torch.int32),
            edge.view(torch.int32),
            meta.view(torch.int32),
            isolated(variant, n),
            bool(index & 1),
            bool(index & 2),
            v_guard(variant),
            full_fp,
            local_v and len(heads)==4,
            mirror,
            *shift_limits(variant, n),
            token_rescue(variant),
            lead,
            pair_k(variant),
            bounded,
            staged_bias,
            RECENT_GAIN.get(variant,1.0),
            RANGE_ALARM.get(variant,0),
            n,
            tail,
            k.codes.shape[0],
            k.codes.stride(0),
            vw.stride(0),
            k.scales.stride(0),
            v.scales.stride(0),
            num_warps=2 << (index // 4),
            enable_fp_fusion=False,
        )
        if variant in RANGE_ALARM:
            assert not (full_fp or local_v or (wide and not seeded) or mirror) and index==3 and tail==256
            assert shift_limits(variant,n)[1] >= RANGE_ALARM[variant]
            _grow_groups[((8192-lead-tail)//32,4)](
                vw,v.scales,table,lengths,meta,meta.view(torch.int32),vo.view(-1).view(torch.int32),
                n,lead,shift_limits(variant,n)[1],v.codes.shape[0],vw.stride(0),v.scales.stride(0),
                num_warps=2,enable_fp_fusion=False)
        if bounded:
            _causal_bound[(64,4)](kso, n, tail, num_warps=4, enable_fp_fusion=False)
        if local_v:
            words = vo.view(-1).view(torch.int32)
            # Mixed schedules leave the normal, sign-oriented V in place
            # for all unselected heads. The following producer replaces
            # only the dense slice consumed by the locally scaled GEMM.
            head_map = sum(h << (2*i) for i,h in enumerate(heads))
            _local_v[(n // 128, len(heads), 8)](
                vw, v.scales, table, lengths, meta, words, words[4 * n * 32:].view(torch.float32),
                n, k.codes.shape[0], vw.stride(0), v.scales.stride(0),
                {1182: 1, 1183: 2}.get(variant, 0), head_map, variant in WIDE_LOCAL, num_warps=4, enable_fp_fusion=False,
            )
        if wide:
            words = vo.view(-1).view(torch.int32)
            _seeds[(n // 32, 4)](words, words[4 * n * 32 :], num_warps=2)
        return q.codes, q.scales, ko, kso, vo, edge, meta
    _pack[(n // 32, 4)](
        k.codes,
        v.codes,
        k.scales,
        v.scales,
        table,
        lengths,
        meta,
        ko,
        kso,
        vo,
        edge,
        ((246 <= variant <= 258 and variant % 2 == 0) or (261 <= variant <= 271 and variant % 2 == 1)),
        k_fma,
        372 <= variant <= 379 or 396 <= variant <= 927 or variant in TRANSFER,
        n,
        tail,
        k.codes.shape[0],
        k.codes.stride(0),
        v.codes.stride(0),
        k.scales.stride(0),
        v.scales.stride(0),
        num_warps=4,
        enable_fp_fusion=False,
    )
    return q.codes, q.scales, ko, kso, vo, edge, meta


@triton.jit
def _rescue(
    Flags,
    Q,
    QS,
    K,
    KS,
    V,
    VS,
    Table,
    Lengths,
    Offsets,
    Out,
    N: tl.constexpr,
    ROWS: tl.constexpr,
    MASKED: tl.constexpr,
    PAGES: tl.constexpr,
    K_STRIDE: tl.constexpr,
    V_STRIDE: tl.constexpr,
    KS_STRIDE: tl.constexpr,
    VS_STRIDE: tl.constexpr,
):
    group = tl.program_id(0)
    h = tl.program_id(1)
    retry = tl.load(Flags + h * 4096 + group * (ROWS // 16)).to(tl.int32)
    if retry == 0:
        return
    row = group * ROWS + tl.arange(0, ROWS)
    i = row // 8 * 32 + h * 8 + row % 8
    d = tl.arange(0, 128)
    query = tl.load(Q + i[:, None] * 128 + d[None, :])
    scale = tl.load(QS + i) * 0.12751743082459868
    peak = tl.full((ROWS,), -float("inf"), tl.float32)
    total = tl.full((ROWS,), 0.0, tl.float32)
    y = tl.full((ROWS, 128), 0.0, tl.float32)
    length = tl.minimum(tl.load(Lengths), N)
    query_span = tl.load(Offsets + 1) - tl.load(Offsets)
    top = length - query_span + row // 8
    for j in range(0, N // 64):
        page = tl.load(Table + j)
        if (page >= 0) & (page < PAGES):
            p = page.to(tl.int64)
            t = tl.arange(0, 64)
            kaddr = key_fragment_offset(t[:, None], h, d[None, :])
            vaddr = value_fragment_offset(t[:, None], h, d[None, :])
            key = tl.load(K + p * K_STRIDE + kaddr)
            val = tl.load(V + p * V_STRIDE + vaddr)
            ks = tl.load(KS + p * KS_STRIDE + t * 4 + h)
            vs = tl.load(VS + p * VS_STRIDE + t * 4 + h)
            raw = tl.dot(query, tl.trans(key), out_dtype=tl.int32)
            score = raw.to(tl.float32) * ks[None, :] * scale[:, None]
            visible = (j * 64 + t[None, :] <= top[:, None]) & (j * 64 + t[None, :] < length)
            score = tl.where(visible, score, -float("inf"))
            m = tl.maximum(peak, tl.max(score, axis=1))
            shift = tl.where(m > -float("inf"), m, 0.0)
            g = tl.exp2(peak - shift)
            w = tl.exp2(score - shift[:, None])
            total = total * g + tl.sum(w, axis=1)
            y = y * g[:, None] + tl.dot(
                w.to(tl.float16), (val.to(tl.float32) * vs[:, None]).to(tl.float16), out_dtype=tl.float32
            )
            peak = m
    dst = Out + i[:, None] * 128 + d[None, :]
    result = y / tl.maximum(total[:, None], 1.0)
    if MASKED:
        selected = ((retry >> (tl.arange(0, ROWS) // 8)) & 1) != 0
        tl.store(dst, result, selected[:, None])
    else:
        tl.store(dst, result)


LOG2_SCALE = 128**-0.5 * math.log2(math.e)


class Native:
    def __init__(self, path="/work/pv_wave.so"):
        p = Path(path).resolve(strict=True)
        self.digest = hashlib.sha256(p.read_bytes()).hexdigest()
        self.source = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        self.lib = ct.CDLL(str(p))
        self.entry = self.lib.bw_pv
        self.entry.argtypes = (
            [ct.c_void_p] * 10 + [ct.c_int] * 3 + [ct.c_float, ct.c_void_p, ct.c_int, ct.c_void_p]
        )
        self.entry.restype = ct.c_int

    @staticmethod
    def flags(device):
        return torch.zeros((4, 4096), dtype=torch.uint8, device=device)

    def launch(self, geo, ops, out, flags, tail, variant, cycles=None):
        n = ops[2].shape[1]
        if variant in BOUNDED:
            assert ops[3].is_contiguous() and ops[3].shape == _bounded_shape(n, variant) and tail==256
        assert out.is_contiguous() and out.shape == (8192, 32, 128)
        assert out.dtype in (torch.bfloat16, torch.float16)
        err = self.entry(
            *(x.data_ptr() for x in (geo, *ops, out, flags)),
            n,
            tail,
            int(out.dtype == torch.bfloat16),
            LOG2_SCALE,
            torch.cuda.current_stream(out.device).cuda_stream,
            variant,
            cycles.data_ptr() if cycles is not None else None,
        )
        if err:
            raise RuntimeError(f"bw_pv HIP status {err}")
        return out

    def complete(self, geo, ops, out, flags, tail, variant, k, v, table, lengths, offsets):
        rows = policy(variant)[1] * 16
        self.launch(geo, ops, out, flags, tail, variant)
        _rescue[(65536 // rows, 4)](
            flags,
            ops[0],
            ops[1],
            k.codes,
            k.scales,
            v.codes,
            v.scales,
            table,
            lengths,
            offsets,
            out,
            ops[2].shape[1],
            rows,
            token_rescue(variant),
            k.codes.shape[0],
            k.codes.stride(0),
            v.codes.stride(0),
            k.scales.stride(0),
            v.scales.stride(0),
            num_warps=4,
            enable_fp_fusion=False,
        )
        return out
