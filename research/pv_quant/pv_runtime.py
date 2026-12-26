"""Temporary A/B harness. Decode extensions are opt-in in the disposable export."""

import hashlib
import math
import os
from collections import Counter

import torch
from qwen3_int8 import t150_prefill_attention as base

from online import FROZEN_HASH, OnlinePV
from pv_policy import PLANS, POLICY, resolve

STATIC = ("full_ak", "full_av", "full_akv")
LIVE_ARMS = ()
VISITS = Counter()
ARM = "frozen"
CALLS = Counter()
HITS = Counter()
VERIFIED = Counter()
CACHE = {}
OBJECTS = {}
BLOCK_META = {}
BLOCK_ARMS = ("full_block127", "full_block255")


def contexts(arm):
    if arm.startswith("full_"):
        return (8192, 16384, 24576, 32768)
    return (16384, 24576, 32768) if arm.startswith("from16_") else (24576, 32768)


def begin(arm):
    global ARM
    assert base.SOURCE_SHA256 == FROZEN_HASH
    arm_plan = arm.removeprefix("from16_").removeprefix("full_")
    if (
        arm not in ("frozen", "repeat")
        and arm_plan not in PLANS
        and arm_plan not in POLICY
    ):
        raise ValueError(arm)
    if arm in STATIC:
        import kv_shadow

        kv_shadow.WRITES.clear()
    ARM = arm
    VISITS[arm] += 1
    CALLS.clear()
    BLOCK_META.clear()
    HITS.clear()
    VERIFIED.clear()


def record():
    if ARM not in ("frozen", "repeat"):
        assert CALLS == dict.fromkeys(contexts(ARM), 48), dict(CALLS)
        assert VERIFIED == CALLS
        logical = ARM.removeprefix("from16_").removeprefix("full_")
        assert HITS == Counter(
            f"{resolve(logical, l, ctx)}_{ctx}"
            for ctx in contexts(ARM)
            for l in range(48)
        )
    if ARM in BLOCK_ARMS:
        expected = {layer for ctx in contexts(ARM) for layer in range(48)
                    if resolve(logical, layer, ctx) not in ("fast", "bfp")}
        assert set(BLOCK_META) == expected
    if ARM in STATIC:
        import kv_shadow

        assert kv_shadow.WRITES == dict.fromkeys(range(48), 4)
    return {
        "block_fits": len(BLOCK_META),
        "static_calls": sum(kv_shadow.WRITES.values()) if ARM in STATIC else 0,
        "arm": ARM,
        "calls": dict(CALLS),
        "physical": dict(HITS),
        "verified_layer_names": dict(VERIFIED),
        "kernels": {k: v for k, v in OBJECTS.items() if k.startswith(ARM + "_")},
    }


class Data:
    def __init__(self, q, k, v, table, context, scale):
        self.raw = (k.codes, v.codes, k.scales, v.scales)
        self.q, self.qs = q.codes, q.scales
        self.table = table
        self.d = {"scale": scale}
        self.scale = scale * math.log2(math.e)
        self.p = p = context // 128
        assert (
            q.codes.shape == (2, 8192, 8, 128)
            and q.codes.is_contiguous()
            and q.scales.is_contiguous()
        )
        assert k.codes.shape[1:] == v.codes.shape[1:] == (128, 2, 128)
        assert k.codes.stride()[1:] == (256, 128, 1)
        self.transposed = v.codes.stride()[1:] == (1, 16384, 128)
        assert self.transposed or v.codes.stride()[1:] == (256, 128, 1)
        assert k.scales.stride()[1:] == v.scales.stride()[1:] == (2, 1)
        assert q.codes.dtype == k.codes.dtype == v.codes.dtype == torch.int8
        assert q.scales.dtype == k.scales.dtype == v.scales.dtype == torch.float32
        assert table.shape[0] == 1 and table.shape[1] >= p and table.stride(-1) == 1
        self.k = q.codes.new_empty((p, 2, 128, 128))
        self.v = torch.empty_like(self.k)
        self.ks = q.scales.new_empty((p, 2, 128))
        self.vs = torch.empty_like(self.ks)
        self.vb = torch.empty_like(self.v, dtype=torch.bfloat16)
        self.gate = q.scales.new_empty((3,))


def remember(key, obj):
    if key not in OBJECTS:
        OBJECTS[key] = {
            "n_regs": obj.n_regs,
            "spills": obj.n_spills,
            "shared": obj.metadata.shared,
            "hash": hashlib.sha256(obj.asm["cubin"]).hexdigest(),
        }


def dispatch(q, k, v, table, **kw):
    ctx = kw["context"]
    source_layer = kw.pop("source_layer", None)
    projected = kw.pop("projected", None)
    if ctx not in contexts(ARM) or ARM in ("frozen", "repeat"):
        return base.prefill_attention(q, k, v, table, **kw)
    assert (
        kw.get("block_keys", 128) == 128
        and kw.get("stage_kv")
        and kw.get("dequantize_value")
    )
    assert kw.get("query_load") == "grouped"
    assert kw.get("keys_per_split") == (ctx if ctx <= 16384 else 32768)
    assert q.bits == k.bits == v.bits == 8
    assert (kw["tile_fallback"], kw["block_queries"]) == (
        ctx >= 24576,
        256 if ctx == 16384 else 512,
    )
    out = kw["out"]
    assert (
        out.is_contiguous()
        and out.shape == (8192, 16, 128)
        and out.dtype in (torch.float16, torch.bfloat16)
    )
    scale = kw["scale"]
    plan_id = ARM.removeprefix("from16_").removeprefix("full_")
    layer_index = CALLS[ctx]
    if source_layer is not None:
        # In vLLM, independently verify the ordinal before selecting a kernel.
        path = source_layer.split(".")
        layer_index = int(path[path.index("layers") + 1])
        if layer_index != CALLS[ctx]:
            raise RuntimeError(
                f"Layer order mismatch at {ctx}: {source_layer} vs {CALLS[ctx]}"
            )
        VERIFIED[ctx] += 1
    tier = resolve(plan_id, layer_index, ctx)
    CALLS[ctx] += 1
    HITS[f"{tier}_{ctx}"] += 1
    o = Data(q, k, v, table, ctx, scale)
    static_v = None
    if ARM in BLOCK_ARMS and tier not in ("fast", "bfp"):
        import block_v

        assert ctx >= 16384 and o.transposed
        if layer_index not in BLOCK_META:
            BLOCK_META[layer_index] = block_v.fit(v, table)
        o.direct_meta = BLOCK_META[layer_index]
        o.block_v = True
        static_v = o.direct_meta[0]
    if ARM in ("full_direct", "full_center", "full_direct127", "full_center127"):
        import direct_v

        assert direct_v.PREFILL[layer_index] == ctx // 8192 and o.transposed
        o.direct_meta = direct_v.state()[0][layer_index]
        static_v = o.direct_meta[0]
    if ARM in STATIC:
        import kv_shadow

        static_v = kv_shadow.apply(o, projected, ARM, layer_index, ctx, base)
    key = f"{ARM}_{ctx}_{out.dtype}"
    if plan_id in POLICY:
        key += "_" + tier
    flags = o.q.new_empty((256,))
    if tier in ("bfp", "fast"):
        from schedule import BfPipeline

        key_codes, value_codes, ks, vs = o.raw
        if tier == "fast":
            import short

            o.vb = torch.empty_like(o.v, dtype=torch.float16)
        base._stage_kv_tiles[(16, 2, o.p)](
            key_codes,
            value_codes,
            ks,
            vs,
            o.table,
            o.k,
            o.vb,
            o.ks,
            o.vs,
            key_codes.shape[0],
            *[x.stride(0) for x in o.raw],
            128,
            True,
            o.transposed,
            num_warps=4,
        )
        if tier == "fast":
            o.gate[:1].copy_(o.ks.amin().view(1))
        else:
            bound = (
                base._norm_bound(o.q, o.qs, False) * base._norm_bound(o.k, o.ks, True)
            ).sqrt() * scale
            o.gate.copy_(torch.stack((o.vs.amax(), o.ks.amin(), bound)))
    else:
        candidate = OnlinePV(o, PLANS[tier])
        candidate.stage()
    if static_v is not None and (
        tier in ("fast", "bfp") or not hasattr(o, "direct_meta")
    ):
        # Fallback and all-floating tiers require values in real units.
        o.vb.mul_(static_v[None, :, :, None])
    operands = (
        o.q,
        o.k,
        o.vb,
        o.qs,
        o.ks,
        o.vs,
        o.vb,
        table,
        out,
        out,
        out,
        o.gate,
        flags,
        o.p,
        32768,
        32768,
        256,
        256,
        1,
        o.p - 64,
        256,
        scale * math.log2(math.e),
        512,
        True,
        False,
        3,
        True,
        True,
        128,
    )
    if tier in ("bfp", "fast"):
        if key not in CACHE:
            CACHE[key] = BfPipeline(base if tier == "bfp" else short)
        obj = CACHE[key]._prefill[(128, 2, 1)](*operands, 1, num_warps=16, num_stages=1)
    else:
        args = candidate.args(flags, out)
        if static_v is not None:
            meta = (
                o.direct_meta
                if hasattr(o, "direct_meta")
                else torch.stack((static_v, torch.zeros_like(static_v)))
            )
            args = (*args[:5], meta, *args[6:], True)
        if key not in CACHE:
            CACHE[key] = candidate.config(args)
        obj = candidate.launch(args, CACHE[key])
    base._prefill[(128, 2, 1)](*operands, 2, num_warps=16, num_stages=1)
    if os.environ.get("FLAGOS_PREFILL_RECORD_GUARD") == "1":
        base._tile_observations.append((ctx, flags))
    resources = kw.get("resources")
    if resources is not None and "tile_domain_check" not in resources:
        resources["tile_domain_check"] = {
            "tiles": flags.numel(),
            "rerun_tiles": int(flags.sum().item()),
        }
    if ARM in LIVE_ARMS and VISITS[ARM] == 1:
        from capture_pv import capture

        capture(q, k, v, table, ctx, layer_index, scale, out, live_arm=plan_id)
    remember(key, obj)
    return out
