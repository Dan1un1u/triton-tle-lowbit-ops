"""W8A8 dispatch experiments. Do not change the router or its probabilities."""
import torch
import torch_npu


def dispatch(method, kernel, x, ids, kwargs, mark=None):
    assert kwargs["quant_mode"] == 1 and kwargs["scale"] is None and kwargs["expert_num"] == 128
    assert x.shape == (32768, 2048) and ids.shape == (32768, 8)
    if method == "base":
        return kernel(x, ids, row_idx_type=1, **kwargs)
    if method == "once":
        codes, scales = torch_npu.npu_dynamic_quant(x)
        if mark:
            mark("quant")
        return kernel(codes, ids, row_idx_type=1, **dict(kwargs, quant_mode=-1, scale=scales))
    if method in ("direct","slots","match"):
        from moe_bins import direct
        return direct(x, ids, mark, "counts" if method=="direct" else method)[:4]
    if method == "bins-tle":
        from moe_bins import bins, expand, route_scale
        order, counts, ends, inverse = bins(ids, inverse=True)
        if mark:
            mark("bins")
        q, sc = expand(x, inverse)
        if mark:
            mark("quant")
        result = route_scale(sc, order)
        return q, order, counts, result
    if method in ("bins", "bins-index", "bins-dynamic"):
        from moe_bins import bins, expand
        scatter = method == "bins"
        order, counts, ends, inverse = bins(ids, inverse=scatter)
        if mark:
            mark("bins")
        if method == "bins-dynamic":
            codes, scales = torch_npu.npu_dynamic_quant(x)
        else:
            codes, scales = expand(x, inverse, scatter)
        if mark:
            mark("quant")
        selected = torch.div(order, 8, rounding_mode="floor")
        if not scatter:
            codes = codes.index_select(0, selected)
        return codes, order, counts, scales.index_select(0, selected)
    raise ValueError(method)
