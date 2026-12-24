"""Exercise the same prefill dispatch used in vLLM on permuted pages, both ranks."""

import json
import sys
from types import SimpleNamespace
from unittest.mock import patch

import torch

import kv_shadow
import pv_runtime as rt
from head import Replay
from kv_910 import tables
from kv_screen import raw
from pv_policy import PLANS, resolve
from transfer import load
from verify_online import reference


@torch.inference_mode()
def check(rank, layer):
    n = 32768
    o = Replay(n, rank, layer)
    d = o.d
    sk, sv = (t[layer] for t in tables("/kv", rank))
    phys = torch.arange(255, -1, -1, device="cuda")
    table = phys.int().view(1, -1)
    kc, vc, ks, vs = [z.index_select(0, phys) for z in o.raw]
    k = SimpleNamespace(codes=kc, scales=ks, bits=8)
    v = SimpleNamespace(codes=vc.permute(0, 3, 1, 2), scales=vs, bits=8)
    q = SimpleNamespace(codes=o.q, scales=o.qs, bits=8)
    kraw = raw("fixtures", n, rank, layer, "raw_k")
    vraw = raw("fixtures", n, rank, layer, "projected")
    qr = d["raw_q"].cuda().float()
    assert qr.shape == (8192, 16, 128)
    expected_k = (
        (kraw.cpu() / sk.cpu())
        .round()
        .clamp(-127, 127)
        .to(torch.int8)
        .view(256, 128, 2, 128)
    )
    expected_v = (
        (vraw.cpu() / sv.cpu())
        .round()
        .clamp(-127, 127)
        .to(torch.int8)
        .view(256, 128, 2, 128)
    )
    for arm, mode in kv_shadow.CANDIDATES.items():
        rt.begin(arm)
        kv_shadow.PAGES.clear()
        # Fill each preceding chunk at its actual page indices, then dispatch the tail.
        for ctx in (8192, 16384, 24576):
            cache = rt.Data(q, k, v, table, ctx, d["scale"])
            t = slice(ctx - 8192, ctx)
            ki = load("fixtures", ctx, rank, layer)["raw_q"].cuda()
            kv_shadow.apply(cache, (ki, kraw[t], vraw[t]), arm, layer, ctx, rt.base)
        rt.CALLS[n] = layer
        y = torch.empty((8192, 16, 128), device="cuda", dtype=torch.bfloat16)
        resources = {}
        kwargs = {
            "source_layer": f"model.layers.{layer}.self_attn",
            "projected": (qr, kraw[-8192:], vraw[-8192:]),
            "context": n,
            "scale": d["scale"],
            "out": y,
            "query_load": "grouped",
            "block_queries": 512,
            "keys_per_split": 32768,
            "dequantize_value": True,
            "stage_kv": True,
            "tile_fallback": True,
            "resources": resources,
        }
        rt.dispatch(q, k, v, table, **kwargs)
        assert resources["tile_domain_check"]["rerun_tiles"] == 0
        fresh = dict(d)
        if "k" in mode:
            check_k = kv_shadow.PAGES[layer, "k"][phys].cpu()
            assert torch.equal(check_k, expected_k)
            fq = qr.cpu().reshape(8192, 2, 8, 128) * sk.cpu()[:, None, :]
            scale = fq.abs().amax(-1) * (1.0 / 127)
            scale = torch.where(scale > 0, scale, 1.0)
            fresh.update(
                k=expected_k.transpose(1, 2),
                ks=torch.ones_like(d["ks"]),
                full_q=(fq / scale[..., None])
                .round()
                .clamp(-127, 127)
                .transpose(0, 1)
                .to(torch.int8),
                full_qs=scale.transpose(0, 1),
            )
        static = None
        if "v" in mode:
            check_v = kv_shadow.PAGES[layer, "v"][phys].permute(0, 3, 1, 2).cpu()
            assert torch.equal(check_v, expected_v)
            static = (
                expected_v.reshape(n, 2, 128).float().cuda(),
                sv,
                torch.zeros_like(sv),
            )
        plan = PLANS[resolve("select", layer, n)]
        ref, _ = reference(
            SimpleNamespace(d=fresh, n=n, scale=o.scale), plan, static_v=static
        )
        err = float((y.float() - ref).norm() / ref.norm())
        print(
            json.dumps(
                {
                    "arm": arm,
                    "rank": rank,
                    "layer": layer,
                    "contract": err,
                    "guard": resources["tile_domain_check"],
                }
            ),
            flush=True,
        )
        assert err < 0.01


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.cuda.stream(torch.cuda.Stream()):
        for spec in sys.argv[1:]:
            rank, layer = map(int, spec.split(","))
            with (
                patch.object(kv_shadow, "pinned", return_value=tables("/kv", rank)),
                patch.object(torch.distributed, "get_rank", return_value=rank),
            ):
                check(rank, layer)
