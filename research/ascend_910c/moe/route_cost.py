"""Time just the dependency chain needed to expand in token order."""
import torch
import torch_npu
from statistics import median


def run(data, args, rank, measure):
    import vllm_ascend.utils as u
    u.bootstrap_custom_op_env(include_vendor_lib=True)
    assert u.enable_custom_op()
    kernel = torch.ops._C_ascend.npu_moe_init_routing_custom
    dev = f"npu:{rank}"
    x, ids = (data[key].to(dev) for key in ("raw", "topk_ids"))
    forward = data["sorted"].long()
    ordered = data["sorted"].to(dev)
    inverse = forward.argsort().int().to(dev)
    input_row = torch.arange(len(forward), dtype=torch.int32, device=dev)
    dummy = torch.zeros((32768, 32), dtype=torch.int8, device=dev)
    plain = dict(data["dispatch_kw"], quant_mode=-1)
    direct = dict(data["dispatch_kw"], active_num=32768)
    uniform = torch.zeros((32768, 1), dtype=torch.int32, device=dev)
    q, _, _, sc = kernel(x, uniform, row_idx_type=1, **direct)
    selection = forward.argsort()[::8]
    eq = [torch.equal(q, data["x"][selection].to(dev)), torch.equal(sc,data["xs"][selection].to(dev))]
    print("ONE_COPY", rank, eq, flush=True)
    assert torch.equal(kernel(dummy, ids, row_idx_type=1, **plain)[1], ordered)
    rev = kernel(dummy, ids, row_idx_type=0, **plain)[1]
    print("INVERSE", rank, torch.equal(rev, inverse), torch.equal(rev.abs(), inverse), flush=True)
    def scatter(values):
        d = torch.empty_like(ordered)
        return d.scatter_(0, values, input_row)

    quant, scales = torch_npu.npu_dynamic_quant(x)
    fns = {
        "base": lambda _: kernel(x, ids, row_idx_type=1, **data["dispatch_kw"]),
        "prequant_only": lambda _: torch_npu.npu_dynamic_quant(x),
        "quant_single_route": lambda _: kernel(x, uniform, row_idx_type=1, **direct),
        "sort_forward": lambda _: kernel(dummy, ids, row_idx_type=1, **plain),
        "sort_reverse": lambda _: kernel(dummy, ids, row_idx_type=0, **plain),
        "scatter": lambda _: scatter(ordered),
        "scatter_reverse": lambda _: scatter(inverse),
        "expand": lambda _: kernel(quant, ids, row_idx_type=1, **dict(plain,scale=scales)),
        "index_select": lambda _: quant.index_select(0, ordered//8),
    }
    import moe_bins
    for back in (False, True):
        order, counts, ends, indices = moe_bins.bins(ids, inverse=back)
        check = [torch.equal(order, ordered),torch.equal(counts, data["counts"].to(dev)),
                 torch.equal(ends, data["ends"].to(dev)),not back or torch.equal(indices,inverse)]
        print("STABLE_SORT", rank, back, check, flush=True)
        assert all(check), check
    fns = {k:v for k,v in fns.items() if k in ("base", "sort_forward", "prequant_only", "index_select")}
    fns["bins"] = lambda _: moe_bins.bins(ids)
    fns["bins_inverse"] = lambda _: moe_bins.bins(ids, inverse=True)
    rows = measure(fns, args.reps, args.inner)
    summary = {key: round(median(r["ms"]/r["inner"] for r in rows if r["name"] == key), 5)
               for key in fns}
    print("ROUTE_COST_MS", rank, summary, flush=True)
    return dict(samples=rows, summarized=summary, single_route_exact=eq)
