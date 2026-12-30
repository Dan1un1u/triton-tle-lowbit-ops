"""Use the model's actual dynamic KV writer and full_block127 dispatch on captured data."""

import json
import sys
from statistics import median
from types import SimpleNamespace

import torch
from qwen3_int8.t150_prefill_attention import TransposedValuePages, write_prefill_kv

import pv_runtime as rt
from head import Replay, once
from pv_policy import CONTEXTS, PLANS, resolve
from verify_online import reference


@torch.inference_mode()
def replay(rank, layer, repeats):
    n = CONTEXTS[-1]
    o = Replay(n, rank, layer)
    tier = resolve("block127", layer, n)
    if tier not in PLANS:
        raise ValueError("Select a layer using mixed PV for the 32K tail")
    rt.begin("full_block127")
    # Reverse physical pages so incorrect logical addressing cannot pass.
    phys = torch.arange(n // 128 - 1, -1, -1, device="cuda")
    table = phys.int()[None, :]
    slots = (phys[:, None] * 128 + torch.arange(128, device="cuda")).flatten()
    kc, vc, ks, vs = [torch.empty_like(t) for t in o.raw]
    k = SimpleNamespace(codes=kc, scales=ks, bits=8)
    v = TransposedValuePages(vc.permute(0, 3, 1, 2), vs)
    q0 = o.d["raw_q"].reshape(8192, 16, 128).cuda()
    q = rt.base.quantize_prefill_query(q0)
    assert torch.equal(q.codes, o.q) and torch.equal(q.scales, o.qs)
    for j, ctx in enumerate(CONTEXTS):
        d = Replay(ctx, rank, layer).d if ctx != n else o.d
        key, val = [d[x].cuda().bfloat16() for x in ("raw_k", "projected")]
        chunk = slots[j * 8192 : (j + 1) * 8192]
        assert write_prefill_kv(key, val, chunk, k, v)
    for src, cap in zip((kc, vc, ks, vs), o.raw):
        assert torch.equal(src[phys], cap)
    y = torch.empty_like(q0, dtype=torch.bfloat16)

    def run(query, resources=None):
        rt.CALLS[n] = layer
        result = rt.dispatch(
            query,
            k,
            v,
            table,
            context=n,
            scale=o.d["scale"],
            out=y,
            source_layer=f"model.layers.{layer}.self_attn",
            query_load="grouped",
            block_queries=512,
            keys_per_split=n,
            dequantize_value=True,
            stage_kv=True,
            tile_fallback=True,
            resources=resources,
        )
        assert result is y

    res = {}
    run(q, res)
    assert res["tile_domain_check"]["rerun_tiles"] == 0
    dynamic = o.raw[1].float() * o.raw[3].transpose(1, 2)[:, :, None, :]
    dynamic = dynamic.permute(0, 3, 1, 2).reshape(n, 2, 128)
    prefix = dynamic[256:8192]
    step = prefix.abs().amax(0).clamp_min(1e-5) * (1.0 / 127.0)
    center = prefix.mean(0) / step
    meta = rt.BLOCK_META[layer]
    torch.testing.assert_close(meta[0], step)
    torch.testing.assert_close(meta[1], center, rtol=1e-5, atol=1e-4)
    ref, _ = reference(
        o, PLANS[tier], static_v=(dynamic / step, step, center), recode=True
    )
    expected = y.clone()
    l2 = float((y.float() - ref).norm() / ref.norm())
    assert l2 < 0.01, l2

    def whole():
        assert write_prefill_kv(key, val, chunk, k, v)
        run(rt.base.quantize_prefill_query(q0))

    whole()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        whole()
    y.zero_()
    graph.replay()
    assert torch.equal(y, expected)
    ms = [once(graph) for _ in range(repeats)]
    key_name = f"full_block127_{n}_{y.dtype}_{tier}"
    return {
        "rank": rank,
        "layer": layer,
        "l2": l2,
        "kernel": key_name,
        "compiled": rt.OBJECTS[key_name],
        "median_ms": median(ms),
        "samples_ms": ms,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.cuda.stream(torch.cuda.Stream()):
        for pair in sys.argv[2:]:
            print(
                "TAIL",
                json.dumps(replay(*map(int, pair.split(",")), int(sys.argv[1]))),
                flush=True,
            )
