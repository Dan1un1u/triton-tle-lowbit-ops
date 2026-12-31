"""Two-rank MoE replay on captured tensors. Timing never includes the checks."""
import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
import torch_npu
import torch.distributed as dist

import ordered_down as od
from moe_columns import Stripe, prepare, D, N

ROOT = Path("/result")
RANK = int(os.environ["LOCAL_RANK"])
DEVC = f"npu:{RANK}"


def captured(layer):
    return torch.load(Path("/routes") / f"rank{RANK}/layer{layer}.pt", map_location="cpu",
                      weights_only=True, mmap=True)


def down_args(data):
    def tensor(key):
        return data[key].to(DEVC)
    return (tensor("q"), tensor("down_packed"), tensor("s").view(-1), tensor("down_ws"),
            tensor("counts"), tensor("probs"), tensor("sorted").view(-1), data["bm"], data["clear"])


def bind(xs):
    if "scaled" not in od.BINDINGS:
        raw, _ = prepare(xs)
        for kind in ("scaled", "tree"):
            od.link(ROOT / f"local{RANK}", kind, *raw)


def same(a, b, label):
    assert a.shape == b.shape and a.dtype == b.dtype
    # Compare floating storage including the sign bit of zero.
    if not torch.equal(a.view(torch.int16), b.view(torch.int16)):
        count = (a.view(torch.int16) != b.view(torch.int16)).sum().item()
        l2 = (a.float() - b.float()).norm() / b.float().norm()
        raise ValueError(f"rank {RANK} {label}: {count} changed, L2 {l2.item()}")


def record_routes(data, xs, layer):
    x, packed, scales, ws, counts, prob, order, bm, clear = xs
    buf = torch.empty((32,), device=DEVC, dtype=torch.float32)
    rows, ids, plan = od.initialize(counts, prob, order, scales, bm, buf, clear, scale_rebase=128.)
    grid = torch.empty((N * 8, D), dtype=torch.float32, device=DEVC)
    od.project("tree", x, packed, rows, ws, plan, ids, order, grid)
    indices = torch.unique(torch.cat([torch.arange(53 * layer % 127, N, 127), torch.tensor([0, N-1])]))
    vals = grid.view(8, N, D).index_select(1, indices.to(DEVC)).cpu()
    assert torch.isfinite(vals).all()
    torch.save(dict(indices=indices, route_output=vals, folded=rows.cpu(), ids=ids.cpu()),
               ROOT / f"down-rank{RANK}-layer{layer}.pt")


class Timer:
    def __init__(self):
        self.events = {}
        self.current = []

    def __call__(self, name):
        if name not in self.events:
            self.events[name] = torch.npu.Event(enable_timing=True)
        self.events[name].record()
        self.current.append(name)

    def row(self):
        start, *rest = self.current
        self.current.clear()
        first = prev = self.events[start]
        fields = {}
        for name in rest:
            next_ev = self.events[name]
            fields[name] = prev.elapsed_time(next_ev)
            prev = next_ev
        return dict(ms=first.elapsed_time(prev), timeline_ms=fields)


def synchronize():
    torch.npu.synchronize()
    dist.barrier()
    torch.npu.synchronize()


def measure(functions, reps, inner=1):
    # Rotating crossover. Each step times one complete rank-local path,
    # including a wait for any cross-stream work. No sums across devices.
    results = []
    timer = Timer()
    order = list(functions)
    for step in range(-2, reps):
        names = order[step % len(order):] + order[:step % len(order)]
        for key in names if step % 2 == 0 else names[::-1]:
            fn = functions[key]
            synchronize()
            start = perf_counter()
            timer("start")
            for i in range(inner):
                y = fn(timer if inner == 1 else None)
                del y
            timer("end")
            torch.npu.synchronize()
            host = (perf_counter() - start) * 1.e3
            row = timer.row()
            if step >= 0:
                results.append(dict(step=step, name=key, inner=inner, host_ms=host, **row))
    return results


def collect(functions, layer, *, metric="PipeUtilization"):
    trace = ROOT / f"trace{RANK}-layer{layer}"
    api = torch_npu.profiler
    synchronize()
    with api.profile(
        activities=[api.ProfilerActivity.NPU],
        schedule=api.schedule(wait=0, warmup=0, active=1, repeat=1),
        on_trace_ready=api.tensorboard_trace_handler(str(trace), analyse_flag=False),
        experimental_config=api._ExperimentalConfig(
            profiler_level=api.ProfilerLevel.Level1, aic_metrics=getattr(api.AiCMetrics,metric),
            data_simplification=False),
    ) as prof:
        for name, fn in functions.items():
            for step in range(4):
                x = fn(None)
                del x
            torch.npu.synchronize()
        prof.step()
    synchronize()


def base(xs, marker=None, local=False):
    result = od.run("scaled", *xs)
    if marker:
        marker("block")
    if not local:
        dist.all_reduce(result)
    if marker:
        marker("reduced")
    return result


def candidates(names, peer):
    variants = {}
    sizes = {"1": [2048], "2": [1024]*2, "3": [768, 768, 512], "4": [512]*4}
    sizes["8"] = [256]*8
    for name in names:
        pieces, mode = name.split("-")
        if mode=="send":
            from moe_columns import Sender
            variants[name]=Sender("/columns",sizes[pieces],peer)
        else:
            variants[name] = Stripe("/columns", sizes[pieces], dist.group.WORLD, mode)
    return variants


def study(layer, args):
    if args.norm:
        import norm_bench
        return norm_bench.run(RANK,layer,args,measure,collect)
    data = captured(layer)
    if args.decode_vendor:
        import decode_vendor
        return decode_vendor.replay(data,layer,args,RANK,measure,collect)
    if args.decode_mlp or args.router_dot:
        import decode_bench
        f = decode_bench.replay if args.decode_mlp else decode_bench.dot_bench
        return f(data,layer,args,RANK,measure,collect)
    if args.bands:
        import band_bench
        return band_bench.run(data,layer,args,RANK,measure,collect)
    if args.gate_band:
        import gate_replay
        return gate_replay.run(data,layer,args,RANK,measure,collect)
    if args.activation:
        import activation_bench
        return activation_bench.run(data,layer,args,RANK,measure,collect)
    if args.vendor:
        import vendor
        return vendor.run(data,layer,args,RANK,measure,collect,bind)
    if args.router:
        import router_bench
        return router_bench.run(data,layer,args,RANK,measure,collect)
    if args.subgraph:
        import subgraph
        return dict(layer=layer, **subgraph.run(data,layer,args,RANK,measure,collect,bind))
    if args.cost:
        import route_cost
        return dict(layer=layer, **route_cost.run(data, args, RANK, measure))
    if args.route_methods:
        import dispatch_bench
        return dict(layer=layer, **dispatch_bench.run(data, args, RANK, measure))
    xs = down_args(data)
    bind(xs)
    if args.split_tail:
        import narrow_bench
        return narrow_bench.run(data,xs,layer,args,RANK,measure,collect,same)
    if args.bank_study:
        import bank_bench
        return bank_bench.run(data,xs,layer,args,RANK,measure,collect,same)
    if args.reclaim:
        import scratch_bench
        return scratch_bench.run(data,xs,layer,args,RANK,measure,collect,same)
    if args.restore_review:
        import restore_review
        return restore_review.run(data,xs,layer,args,RANK,measure,collect,same)
    if args.fold_review:
        import fold_review
        return fold_review.run(data,xs,layer,args,RANK,measure,collect)
    if args.nz_diagnostic:
        import nz_diagnostic
        return nz_diagnostic.run(data,xs,layer,args,RANK)
    if args.wide_panel:
        import panel_wide
        return panel_wide.run(data,xs,layer,args,RANK,measure,collect,same)
    if args.layout_up or args.layout_down:
        import layout_bench
        return layout_bench.run(data,xs,layer,args,RANK,measure,collect,same)
    if args.down_panel:
        import panel_down
        return panel_down.run(data,xs,layer,args,RANK,measure,collect,same)
    if args.down_matrix:
        import down_study
        return down_study.run(data,xs,layer,args,RANK,measure,collect,same)
    if args.exchange:
        import exchange_bench
        return exchange_bench.run(data,xs,layer,args,RANK,measure,collect,same)
    original = data["partial"].to(DEVC)
    merged = data["output"].to(DEVC)
    baseline = base(xs, local=True)
    same(baseline, original, "baseline, pre-TP")
    dist.all_reduce(baseline)
    same(baseline, merged, "baseline, post-TP")
    if args.capture:
        record_routes(data, xs, layer)
    peer = None
    if any(k.endswith("-send") for k in args.candidates):
        from moe_peer import Peer
        peer = Peer(N*D*2,dist.group.WORLD)
    variants = candidates(args.candidates, peer)
    functions = {"base": lambda marker: base(xs, marker)}
    if args.local:
        functions["local"] = lambda marker: base(xs, marker, local=True)
    for key, var in variants.items():
        local, output = var.run(xs, keep=True)
        same(local, original, f"{key} local")
        same(output, original if var.mode == "local" else merged, f"{key} reduced")
        print("MOE_MATCH", RANK, layer, key, flush=True)
        functions[key] = lambda marker, v=var: v.run(xs, marker)
        del local, output
    rows = measure(functions, args.reps, args.inner)
    if args.trace:
        collect(functions, layer)
    for key, fn in functions.items():
        ref = original if key.endswith("local") else merged
        same(fn(None), ref, f"{key} after measurement")
    summary = {key: round(median(r["ms"]/r["inner"] for r in rows if r["name"] == key), 5)
               for key in functions}
    if peer is not None:
        peer.close()
    print("MOE_COLUMNS_MS", RANK, layer, summary, flush=True)
    return dict(layer=layer, samples=rows, variants={k: v.summary() for k, v in variants.items()},
                baseline=hashlib.sha256(od.BINDINGS["scaled"].asm["npubin"]).hexdigest(),
                exact_local=True, exact_tp=True, summarized=summary)


def parse():
    parser = argparse.ArgumentParser()
    parser.add_argument("--layers", nargs="+", type=int, default=[0, 2, 20, 47])
    parser.add_argument("--reps", type=int, default=12)
    parser.add_argument("--inner", type=int, default=1)
    parser.add_argument("--with-local", action="store_true", dest="local")
    parser.add_argument("--capture", action="store_true")
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--cost", action="store_true")
    parser.add_argument("--norm",nargs="+",choices=("direct","rounded","single","packed"))
    parser.add_argument("--decode-mlp",nargs="+")
    parser.add_argument("--decode-gate",default="stream",choices=("stream","gate2","gate3","gate4","gate6"),
                        help="Gate kernel used both by the independent and the chained FP16 comparison")
    parser.add_argument("--read-depth",nargs="+",
                        help="with --decode-stack, isolate MTE2 queue depths on 48 real layers")
    parser.add_argument("--decode-stack",action="store_true",
                        help="one graph per boundary walks 48 distinct layers in order, NZ weights")
    parser.add_argument("--decode-vendor",choices=("nd","nz","transposed"),
                        help="same-layer FP16 and candidate on real last-token routes, no TP")
    parser.add_argument("--graph-steps",type=int,default=40)
    parser.add_argument("--router-dot",nargs="+")
    parser.add_argument("--probe-order",action="store_true")
    parser.add_argument("--dot-samples",type=int)
    parser.add_argument("--dot-orders",action="store_true")
    parser.add_argument("--router", nargs="+")
    parser.add_argument("--down-matrix",nargs="+")
    parser.add_argument("--bands",nargs="+",help="experimental Gate/Up-SwiGLU schedules, e.g. 72+32+16+8")
    parser.add_argument("--gate-band",nargs="+",help="compare verified Gate/Up band objects with C8")
    parser.add_argument("--activation",nargs="+",help="screen a list of moe_swiglu_* suffixes")
    parser.add_argument("--vector",help="select the same activation as --mode pair for --vendor and --subgraph")
    parser.add_argument("--with-chain",action="store_true")
    parser.add_argument("--operator-graph",action="store_true")
    from moe_policy import PLANES
    parser.add_argument("--plane-reuse",choices=PLANES,help="live one-plane workspace in operator replay")
    parser.add_argument("--blocked-vector",choices=("pairs","shuffle","step"),help="paired layout under /stripes")
    parser.add_argument("--split-tail",action="store_true",help="W256 and W512 Down transfer boundaries")
    parser.add_argument("--bank-study",action="store_true",help="fixed-address Down workspace controls")
    parser.add_argument("--bank-metrics",nargs="+",default=[],choices=[
        "L2Cache","Memory","MemoryAccess","PipeUtilization"])
    parser.add_argument("--reclaim",nargs="+",help="reuse one Down accumulator, include base first")
    parser.add_argument("--restore-review",action="store_true",help="compare local and packed Down restoration")
    parser.add_argument("--plan-review",action="store_true",help="isolate Down plan/zero moves in --subgraph route16")
    parser.add_argument("--fold-review",action="store_true",help="compare exact per-token Down metadata")
    parser.add_argument("--nz-diagnostic",action="store_true",help="one-layer physical and one-hot NZ checks, untimed")
    parser.add_argument("--wide-panel",nargs="+",help="compare output launch groups for the 512-plane Down")
    parser.add_argument("--layout-up",nargs="+",help="SwiGLU producers, include skew256 first")
    parser.add_argument("--layout-down",nargs="+",help="Down consumers, include base first")
    parser.add_argument("--down-panel",nargs="+",help="compare sibling 512-column builds, include base")
    parser.add_argument("--panel-boundary",choices=("local","packed","both"),default="both")
    parser.add_argument("--down-stripes",type=int,choices=(1,2,4,8),
                        help="use MOE_MIXED_DOWN in --subgraph route16 or --vendor, dense TP result")
    parser.add_argument("--local-restore",choices=("row16","row8"),help="write four stripes directly into local dense BF16")
    parser.add_argument("--fold-tp",action="store_true",help="use the actual dispatch bins in the complete routed TP benchmark")
    parser.add_argument("--standalone-swiglu",action="store_true",help="also time the whole activation matrix in one launch")
    parser.add_argument("--vendor",choices=("nd","nz","transposed"))
    parser.add_argument("--exchange",nargs="+",choices=["local-hccl","sdma","send"]+
                        [f"{k}{s}" for k in ("pipe","sync","dist") for s in (2,4,8,16)])
    parser.add_argument("--whole",action="store_true")
    parser.add_argument("--peer", type=int, nargs="+")
    parser.add_argument("--subgraph", nargs="+")
    parser.add_argument("--route-methods", nargs="+")
    parser.add_argument("--candidates", nargs="*", default=["1-overlap", "2-late", "2-serial",
                        "2-overlap", "3-overlap", "4-overlap"])
    args=parser.parse_args()
    import replay_options
    replay_options.validate(args)
    if args.decode_gate!="stream" and (args.read_depth or not (args.decode_stack or args.decode_vendor)):
        parser.error("use --decode-gate with a Decode stack or vendor run, outside the read-depth sweep")
    if args.split_tail and (args.reclaim or args.bank_study or args.trace or args.subgraph or args.vendor or
                            len(set(args.bank_metrics))!=len(args.bank_metrics)):
        parser.error("split-tail must use its own replay")
    if args.bank_metrics and not (args.bank_study or args.split_tail):
        parser.error("bank metrics require --bank-study")
    if args.bank_study and (args.reclaim or args.trace or len(set(args.bank_metrics))!=len(args.bank_metrics)):
        parser.error("use --bank-study on its own, with at most one capture per metric")
    return args


@torch.inference_mode()
def run():
    args = parse()
    if args.read_depth and not args.decode_stack:
        raise ValueError("--read-depth requires --decode-stack")
    if args.bands and any((args.activation,args.subgraph,args.gate_band,args.vendor)):
        raise ValueError("use --bands separately")
    if args.vector and not (args.vendor or args.subgraph == ["route16"] or args.gate_band or args.bands):
        raise ValueError("--vector requires --vendor, --subgraph route16 or --gate-band")
    if args.plan_review and (args.subgraph!=["route16"] or args.down_stripes!=4 or not args.operator_graph):
        raise ValueError("--plan-review needs --subgraph route16 --down-stripes 4 --operator-graph")
    if args.local_restore or args.fold_tp or args.standalone_swiglu:
        if not args.vendor or args.down_stripes!=4:
            raise ValueError("isolated restore, fold-tp and standalone activation require --vendor and --down-stripes 4")
    if args.down_stripes is not None:
        if not (args.vendor or args.subgraph == ["route16"]):
            raise ValueError("use --down-stripes with --vendor or --subgraph route16")
        if not Path("/stripes/index.json").is_file():
            raise FileNotFoundError("set MOE_MIXED_DOWN")
    torch.npu.set_device(RANK)
    dist.init_process_group("hccl")
    assert dist.get_world_size() == 2 and dist.get_rank() == RANK
    report = dict(board=int(os.environ["FLAGOS_PHYSICAL_BOARD"]), rank=RANK, records=[])
    try:
        if args.decode_stack and (args.peer or args.decode_vendor or args.decode_mlp):
            raise ValueError("--decode-stack selects both vendor and candidate")
        for layer in (["stack48"] if args.decode_stack else args.peer or args.layers):
            if args.decode_stack:
                if args.read_depth:
                    import read_replay
                    record=read_replay.run(args,RANK,measure,collect)
                else:
                    import decode_stack
                    record=decode_stack.run(args,RANK,measure,collect)
            elif args.peer:
                import peer_bench
                record = peer_bench.probe(RANK,layer,args.reps,args.inner,measure)
            else:
                record = study(layer,args)
            report["records"].append(record)
            (ROOT / f"micro{RANK}.json").write_text(json.dumps(report))
        synchronize()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    run()
