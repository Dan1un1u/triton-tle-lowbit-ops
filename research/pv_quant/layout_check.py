"""Assert runtime vs. compact replay on a non-compact 258-page vLLM pool."""

import json
import sys
from types import SimpleNamespace

import pv_runtime as runtime
import torch
from head import Replay
from online import make, resolve


@torch.inference_mode()
def check(arm, context, rank, layer):
    o = Replay(context, rank, layer)
    tier = resolve(arm, layer, context)
    expected_case = make(o, arm)
    expected_case[0]["total"].replay()
    expected = expected_case[2].clone()
    assert not expected_case[3].any()
    table = torch.full((1, 258), -1, device="cuda", dtype=torch.int32)
    pools = [x.new_zeros((258, *x.shape[1:])) for x in o.raw]

    def scatter(ids):
        assert len(ids.unique()) == o.p and len(ids) == o.p
        for pool, t in zip(pools, o.raw):
            pool.zero_()
            pool.index_copy_(0, ids, t)
        table[0, : o.p].copy_(ids)

    def data(c, s):
        return SimpleNamespace(codes=c, scales=s, bits=8)

    q = data(o.q, o.qs)
    k = data(pools[0], pools[2])
    v = data(pools[1].permute(0, 3, 1, 2), pools[3])
    y = torch.empty_like(expected)

    def run():
        runtime.begin("full_" + arm)
        runtime.CALLS[context] = layer
        runtime.base._tile_observations.clear()
        runtime.dispatch(
            q,
            k,
            v,
            table,
            context=context,
            stage_kv=True,
            dequantize_value=True,
            query_load="grouped",
            keys_per_split=context if context <= 16384 else 32768,
            tile_fallback=context >= 24576,
            block_queries=256 if context == 16384 else 512,
            scale=o.d["scale"],
            out=y,
        )
        assert runtime.HITS == {f"{tier}_{context}": 1}

    scatter(torch.arange(o.p, device="cuda"))
    run()
    run()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
        run()
    gen = torch.Generator().manual_seed(82716 + rank + layer)
    tests = []
    for name in ("compact", "first_high", "last_high"):
        ids = torch.arange(o.p, device="cuda")
        if name != "compact":
            ids = torch.randperm(257, generator=gen)[: o.p].cuda()
            ids[0 if name == "first_high" else -1] = 257
        scatter(ids)
        y.fill_(float("nan"))
        g.replay()
        err = int((expected != y).sum())
        assert err == 0, (arm, tier, context, name, err)
        assert len(runtime.base._tile_observations) == 1
        assert not runtime.base._tile_observations[0][1].any()
        tests.append({"layout": name, "max_id": int(ids.max()), "mismatches": err})
    print(
        json.dumps(
            {
                "arm": arm,
                "context": context,
                "rank": rank,
                "layer": layer,
                "tier": tier,
                "layouts": tests,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    import os

    os.environ["FLAGOS_PREFILL_RECORD_GUARD"] = "1"
    torch.set_num_threads(4)
    with torch.cuda.stream(torch.cuda.Stream()):
        for spec in sys.argv[2:]:
            for arm in sys.argv[1].split(","):
                check(arm, *map(int, spec.split(",")))
