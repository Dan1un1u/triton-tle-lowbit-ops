"""32K tail graph replay. Time the dispatched kernel and complete last chunk separately."""

import json
import sys
from statistics import median
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
from qwen3_int8.t150_prefill_attention import TransposedValuePages

import direct_v
import pv_runtime as rt
from head import Replay, once
from kv_910 import tables
from kv_screen import raw
from signed_elf import sections

ARMS = ("full_select", "full_direct", "full_center", "full_direct127", "full_center127")


def capture(fn):
    fn()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
        fn()
    g.replay()
    return g


@torch.inference_mode()
def measure(rank, lid):
    n = 32768
    o = Replay(n, rank, lid)
    qt = o.d["raw_q"].reshape(8192, 16, 128).cuda()
    kt = raw("fixtures", n, rank, lid, "raw_k").bfloat16()
    vt = raw("fixtures", n, rank, lid, "projected").bfloat16()
    phys = torch.arange(255, -1, -1, device="cuda")
    table = phys.int()[None, :]
    slots = (phys[:, None] * 128 + torch.arange(128, device="cuda")).flatten()
    layer = NS(layer_name=f"model.layers.{lid}.self_attn")
    q = rt.base.quantize_prefill_query(qt)
    assert torch.equal(q.codes, o.q) and torch.equal(q.scales, o.qs)
    graphs = {}
    retained = []
    binaries = {}

    def prepare(arm):
        direct_v.state.cache_clear()
        rt.begin(arm)
        direct_v.begin(arm)
        kc, vc, ks, vs = [torch.empty_like(t) for t in o.raw]
        k = NS(codes=kc, scales=ks, bits=8)
        v = TransposedValuePages(vc.permute(0, 3, 1, 2), vs)
        for j in range(0, n, 8192):
            s = slice(j, j + 8192)
            direct_v.write(layer, kt[s], vt[s], slots[s], k, v)
        y = torch.empty_like(qt, dtype=torch.bfloat16)

        def run(query, resources=None):
            rt.CALLS[n] = lid
            rt.dispatch(
                query,
                k,
                v,
                table,
                context=n,
                scale=o.d["scale"],
                out=y,
                source_layer=layer.layer_name,
                query_load="grouped",
                block_queries=512,
                keys_per_split=32768,
                dequantize_value=True,
                stage_kv=True,
                tile_fallback=True,
                resources=resources,
            )

        res = {}
        launch = rt.OnlinePV.launch
        seen = []

        def observe(self, args, cfg):
            seen.append((self, args, cfg))
            return launch(self, args, cfg)

        with patch.object(rt.OnlinePV, "launch", observe):
            run(q, res)
        assert not res["tile_domain_check"]["rerun_tiles"]
        ((op, args, cfg),) = seen
        ref = y.clone()

        def whole():
            direct_v.PREFILL[lid] = 3
            direct_v.write(layer, kt[-8192:], vt[-8192:], slots[-8192:], k, v)
            run(rt.base.quantize_prefill_query(qt))

        graphs[arm] = {}
        for name, fn in [
            ("main", lambda: op.launch(args, cfg)),
            ("staged", lambda: (op.stage(), op.launch(args, cfg))),
            ("whole", whole),
        ]:
            y.zero_()
            graphs[arm][name] = capture(fn)
            assert torch.equal(ref, y), name
        retained.append((direct_v.state(), k, v, y, op, args))
        binaries[arm] = next(
            vv
            for kk, vv in rt.OBJECTS.items()
            if kk.startswith(arm + "_32768_")
            and kk.endswith("_" + rt.resolve(arm[5:], lid, n))
        )
        binaries[arm] = dict(
            binaries[arm], sections=sections(op.launch(args, cfg).asm["cubin"])
        )

    for arm in ARMS:
        prepare(arm)
    samples = {a: {key: [] for key in graphs[a]} for a in ARMS}
    for key in graphs[ARMS[0]]:
        for i in range(20):
            order = [ARMS[(k + i) % 5] for k in (0, 1, 4, 2, 3)]
            if i % 10 >= 5:
                order.reverse()
            for arm in order:
                samples[arm][key].append(once(graphs[arm][key]))
    print(
        json.dumps(
            {
                "rank": rank,
                "layer": lid,
                "kernels": binaries,
                "ms": {
                    a: {k: median(v) for k, v in row.items()}
                    for a, row in samples.items()
                },
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        block = sys.argv[1] == "--block"
        if block:
            ARMS = [
                "full_select",
                "full_dyn127",
                "full_center127",
                "full_block127",
                "full_block255",
            ]
        for spec in sys.argv[2 if block else 1 :]:
            rank, lid = map(int, spec.split(","))
            with (
                patch.object(direct_v, "pinned", return_value=tables("/kv", rank)),
                patch.object(torch.distributed, "get_rank", return_value=rank),
            ):
                measure(rank, lid)
