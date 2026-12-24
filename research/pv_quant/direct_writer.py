"""Graph microbenchmark of four writes plus the prior static-cache handover."""

import json
import sys
from statistics import median
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
from qwen3_int8.t150_prefill_attention import TransposedValuePages, write_prefill_kv

import direct_v
import kv_shadow
from head import once
from kv_910 import tables
from kv_decode import handover
from kv_screen import raw
from transfer import load


@torch.inference_mode()
def run(rank, lid):
    data = load("fixtures", 32768, rank, lid)
    kt = raw("fixtures", 32768, rank, lid, "raw_k").bfloat16()
    vt = raw("fixtures", 32768, rank, lid, "projected").bfloat16()
    q = data["raw_q"].cuda()
    layer = NS(layer_name=f"model.layers.{lid}.self_attn")
    order = torch.arange(255, -1, -1, device="cuda")
    table = order.int().view(1, -1)
    slots = (order[:, None] * 128 + torch.arange(128, device="cuda")).flatten()
    sv = tables("/kv", rank)[1][lid]
    expected = (vt.cpu().float() / sv.cpu()).round().clamp(-127, 127).to(torch.int8)
    expected_center = (expected[:8192].float().mean(0) * 15 / 16).round()
    graphs = {}
    keep = []
    results = {}
    for arm in ("original", "shadow", "full_select", "full_direct", "full_center"):
        kc = torch.empty((256, 128, 2, 128), dtype=torch.int8, device="cuda")
        vc = torch.empty((256, 2, 128, 128), dtype=torch.int8, device="cuda")
        ks = torch.empty((256, 128, 2), device="cuda")
        vs = torch.empty_like(ks)
        k = NS(codes=kc, scales=ks, bits=8)
        v = TransposedValuePages(vc.permute(0, 3, 1, 2), vs)

        def writes(arm=arm, k=k, v=v, kc=kc, ks=ks, vs=vs):
            direct_v.PREFILL.clear()
            kv_shadow.WRITES.clear()
            for i in range(4):
                s = slice(i * 8192, (i + 1) * 8192)
                if arm in ("original", "shadow"):
                    assert write_prefill_kv(kt[s], vt[s], slots[s], k, v)
                    if arm == "shadow":
                        tmp = NS(
                            transposed=True,
                            table=table,
                            p=(i + 1) * 64,
                            raw=(kc, v.codes, ks, vs),
                        )
                        kv_shadow.apply(
                            tmp, (q, kt[s], vt[s]), "full_av", lid, (i + 1) * 8192, None
                        )
                else:
                    direct_v.write(layer, kt[s], vt[s], slots[s], k, v)
            if arm == "shadow":
                handover(lid, k, v, "full_av")

        direct_v.begin(arm)
        writes()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
            writes()
        g.replay()
        keep.append((k, v))
        graphs[arm] = g
        results[arm] = []
    for i in range(40):
        for arm in list(graphs) if i % 2 == 0 else list(graphs)[::-1]:
            direct_v.begin(arm)
            t = once(graphs[arm])
            if i >= 8:
                results[arm].append(t)
    for arm, (k, v) in zip(graphs, keep):
        direct_v.begin(arm)
        graphs[arm].replay()
        assert torch.equal(k.codes[order].transpose(1, 2).cpu(), data["k"])
        assert torch.equal(k.scales[order].transpose(1, 2).cpu(), data["ks"])
        if arm in ("original", "full_select"):
            assert torch.equal(v.codes[order].permute(0, 2, 3, 1).cpu(), data["v"])
            assert torch.equal(v.scales[order].transpose(1, 2).cpu(), data["vs"])
        else:
            assert torch.equal(v.codes[order].reshape_as(expected).cpu(), expected)
            assert bool((v.scales == 1).all())
        if arm == "full_center":
            assert torch.equal(direct_v.state()[0][lid, 1].cpu(), expected_center)
    print(
        json.dumps(
            {
                "rank": rank,
                "layer": lid,
                "ms": {a: median(x) for a, x in results.items()},
                "samples": results,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        for spec in sys.argv[1:]:
            rank, lid = map(int, spec.split(","))
            direct_v.state.cache_clear()
            with (
                patch.object(direct_v, "pinned", return_value=tables("/kv", rank)),
                patch.object(kv_shadow, "pinned", return_value=tables("/kv", rank)),
                patch.object(torch.distributed, "get_rank", return_value=rank),
            ):
                run(rank, lid)
