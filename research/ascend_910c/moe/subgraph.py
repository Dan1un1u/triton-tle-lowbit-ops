"""Prefill replay, from fixed top-8 routes and BF16 activations to TP output."""
from pathlib import Path
from statistics import median

import torch
import torch_npu
import torch.distributed as dist

import moe_dispatch
import ordered_down
from c8_fixpipe_runtime import C8Fixpipe, NativeKernel
from c8_pipeline_runtime import C8Pipeline


def run(data, layer, args, rank, measure, collect, bind):
    import vllm_ascend.utils as u
    u.bootstrap_custom_op_env(include_vendor_lib=True)
    assert u.enable_custom_op()
    kernel = torch.ops._C_ascend.npu_moe_init_routing_custom
    dev = f"npu:{rank}"
    torch.npu.config.allow_internal_format = True

    def get(key):
        return data[key].to(dev)

    x, ids = get("raw"), get("topk_ids")
    w = torch_npu.npu_format_cast(get("gate_w"),29)
    assert torch_npu.get_npu_format(w) == 29
    channel = get("gate_ws")
    down_w, down_s, prob = get("down_packed"), get("down_ws"), get("probs")
    assert not data["tensor_keys"]
    kw = data["dispatch_kw"]
    pipe = C8Pipeline(C8Fixpipe(), 8)
    pipe.vector = NativeKernel("flagos_swiglu_band_div", Path("/mid-ab/div.o"), "aiv", 48)
    from vector_option import for_replay
    from hashlib import sha256
    original_vec=pipe.vector
    import replay_options as opt
    strict=opt.validate(args)
    plain=for_replay(args.vector,original_vec)
    alternative_vec=opt.vector(args,plain)
    outputs = {"end": data["output"], "local": data["partial"]}

    preplanned={"hoist","serial-plan"}
    folding=("tokens","ahead") if args.plan_review else ()
    # The 211 arm shares weights and routes with the release, not the candidate layout.
    use_hist=("control211","route16") if strict else folding
    routed="route16" in args.subgraph
    stripes=None
    if args.down_stripes:
        from moe_columns import Stripe
        from moe_nz import replay_input
        active_w=replay_input("/stripes",down_w)
        stripes=Stripe("/stripes",[2048//args.down_stripes]*args.down_stripes,
                       dist.group.WORLD,"overlap",blocked=bool(args.blocked_vector),reuse=args.plane_reuse)
        if strict:
            import json
            for root in ("/stripes","/ref211"):
                spec=json.loads((Path(root)/"index.json").read_bytes())["settings"]
                assert spec["weight_layout"]=="nz-bulk" and spec["widths"]==[512]
            control=Stripe("/ref211",[512]*4,dist.group.WORLD,"overlap")
    if routed:
        from router_bench import weight, original
        from moe_router import select
        router=weight(layer,dev)

    def dispatch(name, ids, mark=None):
        if name in preplanned:
            name="route16"
        if name in ("direct","route16") or name in use_hist:
            from moe_bins import direct
            return direct(x, ids, mark, prefix="match" if stripes else "counts",with_hist=name in use_hist)
        q, index, counts, xs = moe_dispatch.dispatch(name, kernel, x, ids, kw)
        return q, index, counts, xs, counts.cumsum(0)

    def block(name, marker, audit=False):
        p,i=prob,ids
        if routed:
            logits=torch.nn.functional.linear(x,router)
            p,i=select("fast",logits) if name=="route16" or name in preplanned or name in use_hist else original(logits)
            if marker:
                marker("router")
            if audit:
                assert torch.equal(p.view(torch.int16),prob.view(torch.int16))
                assert torch.equal(i,ids)
        parts=dispatch(name,i)
        expanded,order,counts,xs,ends=parts[:5]
        hist=parts[5] if name in use_hist else None
        if marker:
            marker("dispatch")
        if audit:
            for key, val in zip(("x","sorted","counts","xs","ends"), (expanded,order,counts,xs,ends)):
                assert torch.equal(val.cpu().view(torch.uint8), data[key].view(torch.uint8)), (key,name)
        ticket=None
        if name in preplanned:
            import moe_preplan
            ticket=moe_preplan.launch(counts,p,order,data["bm"],data["clear"],
                                      pipe.side if name=="hoist" else None)
        if name=="ahead":
            import moe_fold
            ticket=moe_fold.early(counts,data["bm"],data["clear"],pipe.side)
        pipe.vector=alternative_vec if name=="route16" or name in folding else original_vec
        if name=="control211":
            pipe.vector=plain
        hidden, gain, codes, scales = pipe.run(expanded, w, channel, ends, xs)
        if marker:
            marker("gate_swiglu")
        xs_down = (codes, down_w, scales, down_s, counts, p, order, data["bm"], data["clear"])
        if audit:
            assert gain == data["gain"]
            logical=opt.logical(args,codes) if name=="route16" else codes
            for key, val in zip(("hidden", "q","s"), (hidden,logical,scales)):
                assert torch.equal(val.cpu().view(torch.uint8), data[key].view(torch.uint8)), (key,name)
            bind(xs_down)
        if stripes is not None and (name=="route16" or name in use_hist):
            driver=control if name=="control211" else stripes
            # Keep original weights for the full Orbit control and its verifier.
            xs_down=(codes,active_w,*xs_down[2:])
            # Contiguous BF16 result for both arms. Include the join when
            # the next layer does not consume a striped representation.
            if audit:
                local,out=driver.run(xs_down,marker,keep=True,hist=hist,ticket=ticket)
                assert torch.equal(local.cpu().view(torch.int16), outputs["local"].view(torch.int16))
                assert torch.equal(out.cpu().view(torch.int16), outputs["end"].view(torch.int16))
            else:
                out=driver.run(xs_down,marker,hist=hist,ticket=ticket)
            return out
        if ticket is None:
            out = ordered_down.run("scaled", *xs_down)
        else:
            out = moe_preplan.project(ticket,xs_down,audit)
        if marker:
            marker("down")
        if audit:
            assert torch.equal(out.cpu().view(torch.int16), outputs["local"].view(torch.int16))
        dist.all_reduce(out)
        if marker:
            marker("reduce")
        if audit:
            assert torch.equal(out.cpu().view(torch.int16), outputs["end"].view(torch.int16))
        return out

    functions = {}
    for method in (["base","control211","route16"] if strict else ["base", *args.subgraph,*folding]):
        block(method, None, audit=True)
        print("EXACT_BLOCK", rank, method, flush=True)
        functions[method] = lambda marker, key=method: block(key, marker)
    if args.operator_graph:
        from decode_bench import graphify
        functions={k:graphify(lambda op=fn:op(None),1) for k,fn in functions.items()}
    rows = measure(functions, args.reps, args.inner)
    if args.trace:
        collect(functions, layer)
    for name, fn in functions.items():
        assert torch.equal(fn(None).cpu().view(torch.int16), outputs["end"].view(torch.int16))
    summary = {key: round(median(r["ms"]/r["inner"] for r in rows if r["name"] == key), 5)
               for key in functions}
    print("MOE_BLOCK_MS", rank, summary, flush=True)
    return dict(samples=rows, bitwise=True, summarized=summary, router_included=routed,
                vector=args.vector,vector_digest=sha256(alternative_vec.binary).hexdigest(),
                reference_vector=sha256(original_vec.binary).hexdigest(),
                graph=args.operator_graph, stripes=stripes.summary() if stripes else None,**opt.report(args),
                **(dict(control211=control.summary(),vector211=sha256(plain.binary).hexdigest()) if strict else {}))
