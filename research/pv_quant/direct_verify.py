"""Raw 32K replay. Check first write, original codes, centers, PV and last-slot Decode."""

import json
import sys
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
from quant_attention.cache import quantize_token_heads
from qwen3_int8.t150_decode_attention import decode_attention
from qwen3_int8.t150_prefill_attention import TransposedValuePages

import direct_v
import pv_runtime as rt
from head import Replay
from kv_910 import tables
from kv_decode_verify import simulate
from kv_screen import raw
from pv_policy import PLANS, resolve
from verify_online import reference


@torch.inference_mode()
def check(rank, lid, signed=False, block=False):
    n = 32768
    o = Replay(n, rank, lid)
    d = o.d
    kt = raw("fixtures", n, rank, lid, "raw_k").bfloat16()
    vt = raw("fixtures", n, rank, lid, "projected").bfloat16()
    qt = d["raw_q"][-1:].cuda()
    layer = NS(layer_name=f"model.layers.{lid}.self_attn")
    sv = tables("/kv", rank)[1][lid]
    orig = (vt.cpu().float() / sv.cpu()).round().clamp(-127, 127).to(torch.int8)
    c = (orig[:8192].float().mean(0) * (15 / 16)).round().cuda()
    phys = torch.arange(255, -1, -1, device="cuda")
    table = phys.int()[None, :]
    slots = (phys[:, None] * 128 + torch.arange(128, device="cuda")).flatten()
    q = NS(codes=o.q, scales=o.qs, bits=8)
    trials = direct_v.ARMS if signed else ("full_direct", "full_center")
    if block:
        trials = ("full_dyn127", "full_center127", "full_block127", "full_block255")
    for arm in ("full_select", *trials):
        rt.begin(arm)
        direct_v.begin(arm)
        static = arm in direct_v.ARMS
        center = c if arm in ("full_center", "full_center127") else torch.zeros_like(c)
        kc, vc, ks, vs = [torch.empty_like(t) for t in o.raw]
        k = NS(codes=kc, scales=ks, bits=8)
        v = TransposedValuePages(vc.permute(0, 3, 1, 2), vs)
        for j in range(0, n, 8192):
            s = slice(j, j + 8192)
            direct_v.write(layer, kt[s], vt[s], slots[s], k, v)
        assert torch.equal(kc[phys], o.raw[0]) and torch.equal(ks[phys], o.raw[2])
        if static:
            assert torch.equal(orig, v.codes[phys].reshape_as(orig).cpu())
            assert (vs == 1).all()
        else:
            assert torch.equal(vc[phys], o.raw[1]) and torch.equal(vs[phys], o.raw[3])
        assert torch.equal(direct_v.state()[0][lid, 1], center)
        y = torch.empty((8192, 16, 128), dtype=torch.bfloat16, device="cuda")
        rt.CALLS[n] = lid
        res = {}
        rt.dispatch(
            q,
            k,
            v,
            table,
            context=n,
            scale=d["scale"],
            out=y,
            source_layer=layer.layer_name,
            query_load="grouped",
            block_queries=512,
            keys_per_split=32768,
            dequantize_value=True,
            stage_kv=True,
            tile_fallback=True,
            resources=res,
        )
        assert not res["tile_domain_check"]["rerun_tiles"]
        plan = PLANS[resolve(arm.removeprefix("full_"), lid, n)]
        args = (orig.cuda().float(), sv, center) if static else None
        recode = arm.startswith("full_block")
        clip = None
        if recode:
            dynamic = (
                (o.raw[1].float() * o.raw[3].transpose(1, 2)[:, :, None, :])
                .permute(0, 3, 1, 2)
                .reshape(-1, 2, 128)
            )
            prefix = dynamic[256:8192]
            step = prefix.abs().amax(0).clamp_min(1e-5) * (1.0 / 127.0)
            center = prefix.mean(0) / step
            meta = rt.BLOCK_META[lid]
            torch.testing.assert_close(meta[0], step)
            torch.testing.assert_close(meta[1], center, rtol=1e-5, atol=1e-4)
            norm = dynamic / step
            args = (norm, step, center)
            clip = int(((norm - center).round().abs() > 127).sum())
        ref, ideal = reference(o, plan, static_v=args, recode=recode)
        err = float((y.float() - ref).norm() / ref.norm())
        pv = float((y.float() - ideal).norm() / ideal.norm())
        before = [t.clone() for t in (kc, vc, ks, vs)]
        direct_v.write(layer, kt[-1:], vt[-1:], slots[-1:], k, v)
        for a, b in zip(before, (kc, vc, ks, vs)):
            assert torch.equal(a, b)
        dq = quantize_token_heads(qt, bits=8)
        out = torch.empty_like(qt)
        assert (
            decode_attention(
                dq,
                k,
                v,
                table,
                torch.tensor([n], device="cuda", dtype=torch.int32),
                torch.tensor([0, 1], device="cuda", dtype=torch.int32),
                scale=d["scale"],
                out=out,
                pages_per_split=2,
                query_load="packed",
                static_sv=direct_v.state()[1][lid],
            )
            is not None
        )
        target = simulate(
            dq.codes,
            kc[phys],
            v.codes[phys],
            dq.scales,
            ks[phys],
            vs[phys],
            sv if static else torch.ones_like(sv),
        )
        dl = float((out.float().view_as(target) - target).norm() / target.norm())
        print(
            json.dumps(
                {
                    "arm": arm,
                    "rank": rank,
                    "layer": lid,
                    "contract": err,
                    "pv": pv,
                    "decode_l2": dl,
                    "center_nonzero": int(center.count_nonzero()),
                    "clip": clip
                    if recode
                    else int(
                        ((orig.int() - center.cpu()) < -128).sum()
                        + ((orig.int() - center.cpu()) > 127).sum()
                    ),
                }
            ),
            flush=True,
        )
        assert err < 0.01 and dl < 0.01


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.cuda.stream(torch.cuda.Stream()):
        signed = sys.argv[1] == "--signed"
        block = sys.argv[1] == "--block"
        for spec in sys.argv[2 if signed or block else 1 :]:
            rank, lid = map(int, spec.split(","))
            direct_v.state.cache_clear()
            with (
                patch.object(direct_v, "pinned", return_value=tables("/kv", rank)),
                patch.object(torch.distributed, "get_rank", return_value=rank),
            ):
                check(rank, lid, signed, block)
