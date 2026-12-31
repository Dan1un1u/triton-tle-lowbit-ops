"""Full-tensor comparison before accepting a routing variant."""
from collections import Counter
from statistics import median
import torch
import torch_npu
import moe_dispatch


def run(data, args, rank, measure):
    import vllm_ascend.utils as u
    u.bootstrap_custom_op_env(include_vendor_lib=True)
    assert u.enable_custom_op()
    kernel = torch.ops._C_ascend.npu_moe_init_routing_custom
    device = f"npu:{rank}"
    x, ids = (data[key].to(device) for key in ("raw", "topk_ids"))
    assert not data["tensor_keys"]
    kw = data["dispatch_kw"]
    baseline = [data[key].to(device) for key in ("x", "sorted", "counts", "xs")]
    fns = {}
    diffs = {}
    for name in ("base", *args.route_methods):
        fns[name] = lambda marker, k=name: moe_dispatch.dispatch(k, kernel, x, ids, kw, marker)
        if name in ("slots","match"):
            from moe_bins import direct
            direct(x,ids,prefix=name,verify=True)
        y = fns[name](None)
        stats = []
        for actual, ref in zip(y, baseline):
            assert ref.shape == actual.shape, (ref.shape, actual.shape)
            assert ref.dtype == actual.dtype
            n = sum(int((ab != ba).sum().item()) for ab, ba in zip(actual.chunk(8), ref.chunk(8)))
            stats.append(n)
        if name == "base":
            assert not any(stats), stats
        diffs[name] = stats
        print("DISPATCH_CHANGED", rank, name, stats, flush=True)
        del y
    rows = measure(fns, args.reps, args.inner)
    summary = {key: round(median(r["ms"]/r["inner"] for r in rows if r["name"] == key), 5)
               for key in fns}
    print("DISPATCH_MS", rank, summary, flush=True)
    return dict(samples=rows, changes=diffs, summarized=summary)
