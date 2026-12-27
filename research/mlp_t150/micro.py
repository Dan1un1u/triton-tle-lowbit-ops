"""Replay real routed inputs on a single die. Measure all intervals on device graphs."""

import argparse
import json
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import torch
from ixformer.inference import functions as ixf
import qwen3_int8.t150_moe as tm
from portable.swiglu import swiglu_int8
from qwen3_int8.int8_gemm import expert_row_tiles


def load(rank, chunk, scenario="real"):
    (file,) = Path("/fixtures").glob(f"input-r{rank}-c{chunk}-l*.pt")
    data = torch.load(file, map_location="cpu", weights_only=True)
    case = SimpleNamespace(
        **{k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in data.items()}
    )
    assert case.chunk == chunk and case.rank == rank and case.ids.shape == (8192, 8)
    if scenario != "real":
        x = torch.arange(8192, dtype=torch.int32)[:, None]
        t = torch.arange(8, dtype=torch.int32)[None, :]
        if scenario == "uniform":
            case.ids = ((x * 8 + t) % 128).cuda()
        elif scenario == "skew":
            case.ids = torch.where(x < 8113, t, ((x - 8113) * 8 + t) % 80 + 8).cuda()
        elif scenario == "tail":
            case.ids = torch.where(
                x < 8189,
                t,
                torch.tensor([[125, 126, 127, 8, 9, 10, 11, 12]], dtype=torch.int32),
            ).cuda()
        elif scenario == "zero":
            case.codes.zero_()
            case.scales.zero_()
        elif scenario == "extreme":
            case.codes[::3, ::2] = 127
            case.codes[::3, 1::2] = -127
            case.scales[::3] *= 32
        else:
            raise ValueError(scenario)
    case.global_num_experts = 128
    case.scenario = scenario
    return case


def route(c):
    inv, ix, counts, _ = ixf.moe_compute_token_index(c.ids, 128)
    return inv, ix, counts


def prepare(c):
    c.inv, c.ix, c.counts = route(c)
    c.routes = c.ix.reshape(-1).contiguous()
    idx = c.routes.long()
    c.sizes = c.counts.cpu()
    expected = c.ids.view(-1).index_select(0, idx)
    assert torch.equal(
        c.inv.view(-1).long()[idx], torch.arange(len(idx), device=idx.device)
    )
    assert torch.equal(
        expected,
        torch.arange(128).repeat_interleave(c.sizes.flatten().long()).cuda().int(),
    )
    c.ec, c.es = expand(c)
    assert torch.equal(c.ec, c.codes[idx // 8]) and torch.equal(
        c.es, c.scales[idx // 8]
    )
    c.gb = expert_row_tiles(c.counts, block_m=256)
    c.db = expert_row_tiles(c.counts, block_m=128)
    return c


def expand(c, block_rows=16):
    return tm.expand_expert_input(c.codes, c.scales, c.routes, 8, block_rows=block_rows)


def gate(c, resources=None):
    return tm.blocked_expert_gemm(
        c.ec,
        c.w13_weight,
        c.es,
        c.w13_weight_scale,
        c.gb,
        output_dtype=torch.bfloat16,
        block_shape=tm.PREFILL_GATE_BLOCK_SHAPE,
        num_stages=tm.PREFILL_GATE_STAGES,
        num_warps=tm.PREFILL_GATE_WARPS,
        read_full_tiles=True,
        direct_tile_lookup=True,
        short_m=128,
        resources=resources,
    )


def down(c, q, s, resources=None):
    return tm.blocked_expert_gemm(
        q,
        c.w2_weight,
        s,
        c.w2_weight_scale,
        c.db,
        output_dtype=torch.bfloat16,
        block_shape=tm.PREFILL_DOWN_BLOCK_SHAPE,
        num_stages=1,
        output_routes=c.routes,
        read_full_tiles=True,
        resources=resources,
    )


def reduce(c, y):
    return ixf.moe_output_reduce_sum(
        input=y.view(8192, 8, -1), topk_weight=c.weights, scaling_factor=1.0
    )


def chain(c):
    z = tm.expert_products(
        c,
        c.codes,
        c.scales,
        c.ids,
        ixf.moe_compute_token_index,
        output_dtype=torch.bfloat16,
    )
    if z is None:
        raise RuntimeError("unexpected dispatch")
    return reduce(c, z)


def graph(fn):
    fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = fn()
    g.replay()
    torch.cuda.synchronize()
    return g, out


def paired(fns, repeats=21, inner=1, warmup=4):
    """Rotate order and retain paired times. No host synchronization between device events."""
    graphs = {name: graph(fn) for name, fn in fns.items()}
    keys = list(graphs)
    for _ in range(warmup):
        for g, y in graphs.values():
            g.replay()
    events = []
    elapsed = {name: [] for name in keys}
    for i in range(repeats):
        shift = i % len(keys)
        order = keys[shift:] + keys[:shift]
        for k in order:
            a = torch.cuda.Event(enable_timing=True)
            b = torch.cuda.Event(enable_timing=True)
            g = graphs[k][0]
            a.record()
            for _ in range(inner):
                g.replay()
            b.record()
            events.append((k, a, b))
    torch.cuda.synchronize()
    for name, a, b in events:
        elapsed[name].append(a.elapsed_time(b) / inner)
    return {name: dict(ms=median(seq), times=seq) for name, seq in elapsed.items()}


def setup(c):
    c.res = dict(gate={}, down={})
    c.g = gate(c, c.res["gate"])
    c.q, c.s = swiglu_int8(c.g)
    c.y = down(c, c.q, c.s, c.res["down"])
    c.out = reduce(c, c.y)
    return c


def vendor(c):
    # FP16 baseline with identical expert ordering, scatter and projected shapes.
    ag = (c.ec.float() * c.es.float().view(-1, 1)).half()
    w13 = (c.w13_weight.float() * c.w13_weight_scale.float().view(128, 768, 1)).half()
    w2 = (c.w2_weight.float() * c.w2_weight_scale.float().view(128, 2048, 1)).half()
    gemm = ixf.moe_w16a16_group_gemm

    def gu():
        return gemm(ag, w13, torch.float16, c.sizes, format="TN")

    act = ixf.silu_and_mul

    def dn(x):
        return gemm(x, w2, torch.float16, c.sizes, dst_to_src=c.ix, format="TN")

    gates = gu()
    h = act(gates)
    y = dn(h)
    assert gates.shape == c.g.shape and h.shape == c.q.shape and y.shape == c.y.shape
    assert torch.isfinite(reduce(c, y)).all()
    return dict(
        fp_gate=gu,
        fp_swiglu=lambda: act(gates),
        fp_down=lambda: dn(h),
        fp_gate_act=lambda: act(gu()),
        fp_act_down=lambda: dn(act(gates)),
        fp_sorted=lambda: reduce(c, dn(act(gu()))),
        fp_reduce=lambda: reduce(c, y),
    )


def frozen(c):
    return dict(
        gate=lambda: gate(c),
        swiglu=lambda: swiglu_int8(c.g),
        down=lambda: down(c, c.q, c.s),
        gate_act=lambda: swiglu_int8(gate(c)),
        act_down=lambda: down(c, *swiglu_int8(c.g)),
        sorted=lambda: reduce(c, down(c, *swiglu_int8(gate(c)))),
        reduce=lambda: reduce(c, c.y),
        route=lambda: route(c),
        expand=lambda: expand(c),
        post_topk=lambda: chain(c),
        metadata=lambda: (
            expert_row_tiles(c.counts, block_m=256),
            expert_row_tiles(c.counts, block_m=128),
        ),
    )


def counters(c):
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    ref = chain(c)
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()
    assert torch.equal(ref, c.out)
    print("IXKN full expert pipeline complete", flush=True)


def describe(c):
    sizes = c.sizes.flatten().tolist()
    return dict(
        rank=c.rank,
        layer=c.layer,
        chunk=c.chunk,
        scenario=c.scenario,
        min_rows=min(sizes),
        max_rows=max(sizes),
        zeros=sizes.count(0),
        counts=sizes,
        resource=c.res,
        dtypes={key: str(v.dtype) for key, v in vars(c).items() if torch.is_tensor(v)},
    )


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rank", type=int, required=True)
    p.add_argument("--chunks", default="3")
    p.add_argument("--scenarios", default="real")
    p.add_argument("--repeats", type=int, default=21)
    p.add_argument("--inner", type=int, default=1)
    return p


def dump(rows):
    out = Path("/reports/rows.json")
    out.with_suffix(".tmp").write_text(json.dumps(rows, allow_nan=False, indent=1))
    out.with_suffix(".tmp").replace(out)


def main():
    p = arguments()
    p.add_argument("--counters", action="store_true")
    p.add_argument("--vendor", action="store_true")
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    rows = []
    device = torch.cuda.get_device_properties(0)
    print("MLP device", device)
    for scenario in args.scenarios.split(","):
        for ci in args.chunks.split(","):
            c = setup(prepare(load(args.rank, int(ci), scenario)))
            row = describe(c)
            print(
                "MLP input",
                c.rank,
                c.layer,
                scenario,
                row["max_rows"],
                c.g.dtype,
                c.es.dtype,
                c.w2_weight_scale.dtype,
                c.weights.dtype,
                c.res,
            )
            if args.counters:
                counters(c)
                continue
            if args.verify:
                from reference import verify

                row["correctness"] = verify(c)
                print("CHECK", c.layer, scenario, row["correctness"]["relative_l2"])
            else:
                ops = frozen(c)
                if args.vendor:
                    ops.update(vendor(c))
                row["bench"] = paired(ops, args.repeats, args.inner)
                print(
                    "RESULT",
                    c.rank,
                    c.layer,
                    {k: round(v["ms"], 4) for k, v in row["bench"].items()},
                )
                del ops
            rows.append(row)
            dump(rows)
            del c


if __name__ == "__main__":
    with torch.inference_mode():
        main()
