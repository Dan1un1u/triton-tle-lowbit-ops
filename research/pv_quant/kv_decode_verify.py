"""Verify one-token static decode on the captured last position, split size 2 pages."""

import json
import math
import sys
from types import SimpleNamespace
from unittest.mock import patch

import torch
from quant_attention.cache import quantize_token_heads
from qwen3_int8.t150_decode_attention import decode_attention
from qwen3_int8.t150_prefill_attention import TransposedValuePages, write_prefill_kv

import kv_decode as dec
from kv_910 import tables
from kv_screen import raw
from transfer import load


def simulate(q, k, v, qs, ks, vs, sv):
    # [2 heads, 128 splits, 8 queries, 2 pages, 128 keys]
    q = q.reshape(2, 8, 128).float()
    scale = qs.reshape(2, 8, 1) * (math.log2(math.e) / math.sqrt(128))
    keys = k.permute(2, 0, 1, 3).contiguous()
    logits = (q @ keys.reshape(2, 32768, 128).float().transpose(1, 2)) * (
        scale * ks.permute(2, 0, 1).reshape(2, 1, 32768)
    )
    logits = logits.reshape(2, 8, 128, 2, 128).transpose(1, 2)
    mx = logits.amax(-1).cummax(-1).values
    w = (logits - mx[..., None]).exp2()
    scalars = vs.permute(2, 0, 1).reshape(2, 128, 1, 2, 128)
    weighted = (w * scalars).half().float()
    values = v.permute(2, 0, 1, 3).reshape(2, 128, 2, 128, 128).float()
    partial = weighted.transpose(2, 3) @ values
    factor = (mx - mx[..., 1:]).exp2()
    num = (partial.transpose(2, 3) * factor[..., None]).sum(3)
    mass = (w.sum(-1) * factor).sum(-1)
    merge = (mx[..., 1] - mx[..., 1].amax(1, keepdim=True)).exp2()
    out = (num * merge[..., None]).sum(1) / (mass * merge).sum(1)[..., None]
    return (out * sv[:, None, :]).bfloat16().float()


@torch.inference_mode()
def check(rank, lid):
    n = 32768
    d = load("fixtures", n, rank, lid)
    kt = raw("fixtures", n, rank, lid, "raw_k")
    vt = raw("fixtures", n, rank, lid, "projected")
    qt = d["raw_q"][-1:].cuda()
    layer = SimpleNamespace(layer_name=f"model.layers.{lid}.self_attn")
    sk, sv = (s[lid] for s in tables("/kv", rank))
    page = torch.arange(256, dtype=torch.int32, device="cuda").view(1, -1)
    slot = torch.tensor([32767], device="cuda")
    lengths = torch.tensor([32768], device="cuda", dtype=torch.int32)
    offsets = torch.tensor([0, 1], device="cuda", dtype=torch.int32)
    for arm in ("full_select", "full_ak", "full_akv", "full_av"):
        dec.begin(arm)
        mode = dec.CANDIDATES.get(arm, "")
        k = SimpleNamespace(
            codes=d["k"].transpose(1, 2).contiguous().cuda(),
            scales=d["ks"].transpose(1, 2).contiguous().cuda(),
            bits=8,
        )
        v = TransposedValuePages(
            d["v"].cuda().permute(0, 3, 1, 2),
            d["vs"].transpose(1, 2).contiguous().cuda(),
        )
        if "k" in mode:
            k.codes.copy_((kt / sk).round().clamp(-127, 127).view_as(k.codes))
            k.scales.fill_(1)
        if "v" in mode:
            v.codes.copy_((vt / sv).round().clamp(-127, 127).view_as(v.codes))
            v.scales.fill_(1)
        before = [b[-1, -1].clone() for b in (k.codes, k.scales, v.codes, v.scales)]
        assert write_prefill_kv(kt[-1:], vt[-1:], slot, k, v)
        dec.rewrite(layer, kt[-1:], vt[-1:], slot, k, v)
        for a, b in zip(before, (k.codes, k.scales, v.codes, v.scales)):
            assert torch.equal(a, b[-1, -1]), (arm, (a != b[-1, -1]).sum())
        folded, factor = dec.fold(layer, qt)
        input_q = quantize_token_heads(folded, bits=8)
        out = torch.empty_like(qt)
        assert (
            decode_attention(
                input_q,
                k,
                v,
                page,
                lengths,
                offsets,
                scale=d["scale"],
                out=out,
                pages_per_split=2,
                query_load="packed",
                static_sv=factor,
            )
            is not None
        )
        ref = simulate(
            input_q.codes,
            k.codes,
            v.codes,
            input_q.scales,
            k.scales,
            v.scales,
            sv if "v" in mode else torch.ones_like(sv),
        )
        err = float((out.float().view_as(ref) - ref).norm() / ref.norm())
        print(json.dumps({"arm": arm, "rank": rank, "layer": lid, "decode_l2": err}))
        assert err < 0.01


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    for spec in sys.argv[1:]:
        rank, lid = map(int, spec.split(","))
        dec.state.cache_clear()
        with (
            patch.object(dec, "pinned", return_value=tables("/kv", rank)),
            patch.object(torch.distributed, "get_rank", return_value=rank),
        ):
            check(rank, lid)
