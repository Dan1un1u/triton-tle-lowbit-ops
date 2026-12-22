"""Untimed shadow trials on identical, real prefill activations. Return no tensors."""

from bisect import bisect_right
from hashlib import sha256
from pathlib import Path
from statistics import median

import torch
from c8_fixpipe_runtime import NativeKernel
from c8_pipeline_runtime import VectorBandArguments, enqueue

ENABLED = False
REPORT = []
KERNELS = {}
WEIGHTS = {}


def toggle(on):
    global ENABLED
    if on:
        REPORT.clear()
    ENABLED = on
    return list(REPORT)


def reference(x):
    g, u = x.chunk(2, dim=-1)
    av = ((g * u) * torch.reciprocal(torch.exp(-g) + 1.0)).half().float()
    peak = av.abs().amax(1)
    c = (av * (127.0 / peak.clamp_min(2.0 ** (-24)))[:, None]).round().clamp(-127, 127)
    return c, peak * (1.0 / 127.0)


def legacy(x, weights_scale, token, sample, bounds, rank, layer):
    from gate_half_vllm_overlay import CHECKPOINT, read_gate_up

    key = rank, layer
    if key not in WEIGHTS:
        WEIGHTS[key] = read_gate_up(CHECKPOINT, rank, layer)[0]
    weights = WEIGHTS[key]
    experts = [bisect_right(bounds, r) for r in sample]
    indices = torch.tensor(sample, dtype=torch.int64, device=x.device)
    a = x.index_select(0, indices).cpu()
    raw = torch.cat(
        [
            v.reshape(1, -1).int() @ weights[e].int()
            for v, e in zip(a, experts, strict=True)
        ]
    )
    h = (
        raw.float()
        * weights_scale.cpu()[experts]
        * token.index_select(0, indices).cpu()[:, None]
    ).half()
    ga, up = h.float().chunk(2, dim=-1)
    av = (torch.nn.functional.silu(ga) * up).half().float()
    scale = av.abs().amax(1) / 127.0
    return (av / torch.where(scale > 0, scale, 1.0)[:, None]).round().clamp(
        -127, 127
    ) * scale[:, None]


def relative(x, ref):
    return float((x - ref).norm() / ref.norm().clamp_min(1.0e-12))


def run_all(pipeline, hidden, gain, token, groups, actual, scale):
    stream = torch.npu.current_stream()
    if not KERNELS:
        KERNELS["stock"] = pipeline.vector
        for name in ("div", "newton", "peak"):
            KERNELS[name] = NativeKernel(
                "flagos_swiglu_band_" + name,
                Path(__file__).with_name(name + ".o"),
                "aiv",
                48,
            )
    assert KERNELS["stock"] is pipeline.vector
    out = {k: (torch.empty_like(actual), torch.empty_like(scale)) for k in KERNELS}
    calls = {}
    for name, (codes, scales) in out.items():
        calls[name] = [
            VectorBandArguments(
                hidden.data_ptr(),
                token.data_ptr(),
                codes.data_ptr(),
                scales.data_ptr(),
                hidden.size(0),
                gain,
                groups.data_ptr(),
                i * 16,
                (i + 1) * 16,
            )
            for i in range(8)
        ]
    events = {k: [] for k in KERNELS}
    keys = list(KERNELS)
    for rep in range(20):
        start = rep % 4
        order = keys[start:] + keys[:start]
        if (rep // 4) % 2:
            order.reverse()
        for key in order:
            first = torch.npu.Event(enable_timing=True)
            last = torch.npu.Event(enable_timing=True)
            first.record(stream)
            for args in calls[key]:
                enqueue(KERNELS[key], args, stream)
            last.record(stream)
            if rep >= 4:
                events[key].append((first, last))
    torch.npu.synchronize()
    assert torch.equal(out["stock"][0], actual) and torch.equal(out["stock"][1], scale)
    return {
        k: (c, s, 1000 * median(a.elapsed_time(b) for a, b in events[k]))
        for k, (c, s) in out.items()
    }


def inspect(rank, layer, pipeline, x, ws, hidden, gain, token, groups, quant, scale):
    if not ENABLED or layer != 47:
        return
    import live_probe

    mode = live_probe.MODE
    assert mode in ("guard", "orbit8")
    n = hidden.size(0)
    assert (
        hidden.shape == (262144, 768) and pipeline.bands == 8 and groups.numel() == 128
    )
    bounds = groups.cpu().tolist()
    assert bounds[-1] == n
    rows = sorted(
        {
            0,
            n - 1,
            *(
                row
                for i in (0, 12, 32, 64, 96)
                if bounds[i] < n
                for row in (bounds[i], max(0, bounds[i] - 1))
            ),
        }
    )
    out = run_all(pipeline, hidden, gain, token, groups, quant, scale)
    old = legacy(x, ws, token, rows, bounds, rank, layer)
    sample = torch.tensor(rows, dtype=torch.int64, device=hidden.device)
    y = (
        hidden.index_select(0, sample).cpu().float()
        * (token.index_select(0, sample).cpu() * gain)[:, None]
    )
    c, s = reference(y)
    ref = c * s[:, None]
    sums = {key: [0.0, 0, 0, 0, 0.0, 0] for key in out}
    base = 0.0
    for i in range(0, n, 8192):
        sl = slice(i, i + 8192)
        a = hidden[sl].cpu().float() * (token[sl].cpu() * gain)[:, None]
        codes, sc = reference(a)
        ref_all = codes * sc[:, None]
        norms = ref_all.square().sum(1)
        base += norms.double().sum().item()
        for key, (q, t, _) in out.items():
            buf = sums[key]
            b = q[sl].cpu().float()
            e = t[sl].cpu()
            diff = (b * e[:, None] - ref_all).square().sum(1)
            error = torch.sqrt(diff / norms.clamp_min(1.0e-24))
            assert torch.isfinite(error).all()
            buf[0] += diff.double().sum().item()
            buf[1] += int((b != codes).sum())
            buf[2] += int((e != sc).sum())
            buf[3] += int((error >= 0.01).sum())
            buf[4] = max(buf[4], float(error.max()))
            buf[5] += int(((b - codes).abs() > 1).sum())
    item = dict(
        mode=mode,
        rank=rank,
        layer=layer,
        n=n,
        selected=len(rows),
        legacy_displacement=relative(old, ref),
        arms={},
    )
    for key, (q, t, us) in out.items():
        recovered = (
            q.index_select(0, sample).cpu().float()
            * t.index_select(0, sample).cpu()[:, None]
        )
        diff, cd, sd, rows_hi, worst, larger = sums[key]
        item["arms"][key] = dict(
            us=us,
            full=(diff / base) ** 0.5,
            exact=relative(recovered, ref),
            legacy=relative(recovered, old),
            codes=cd,
            scale=sd,
            row_ge_1pct=rows_hi,
            max_row=worst,
            code_gap_gt_one=larger,
            object=sha256(KERNELS[key].binary).hexdigest(),
        )
    REPORT.append(item)
    print(
        "GATE_MEASURE",
        rank,
        mode,
        len(REPORT),
        {k: (v["full"], v["exact"]) for k, v in item["arms"].items()},
        flush=True,
    )
