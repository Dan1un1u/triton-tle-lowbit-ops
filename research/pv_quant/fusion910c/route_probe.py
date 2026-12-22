"""Diagnostic timed replays on the exact live Down operands. Never feed an alternative back."""

import itertools
from pathlib import Path
from statistics import median

import torch
from ordered_down import BINDINGS, PLANES, N, D, link, project, run

RECORDS = None


def start(on):
    global RECORDS
    if on:
        assert RECORDS is None
        RECORDS = []
        return []
    assert RECORDS and len(RECORDS) == 4
    r = RECORDS
    RECORDS = None
    return r


def relative(a, b):
    a = a.float()
    b = b.float()
    return float((a - b).norm() / b.norm().clamp_min(1.0e-20))


def timed(hot, row):
    left, center, right = [torch.npu.Event(enable_timing=True) for _ in range(3)]
    left.record()
    out = hot()
    center.record()
    assert out.dtype == torch.bfloat16
    right.record()
    row.append((left, center, right))


def test(
    runtime,
    ordinal,
    x,
    packed,
    rows,
    channels,
    plan,
    ids,
    assign,
    acc,
    actual,
    counts,
    prob,
    scales,
    bm,
    clear,
):
    if RECORDS is None or ordinal not in (0, 2, 20, 47):
        return
    assert runtime.tle_arm == "half" and len(RECORDS) < 4
    assert torch.equal(
        torch.sort(assign.cpu()).values, torch.arange(N * 8, dtype=torch.int32)
    )
    assert torch.equal(assign.cpu() // 8, ids.cpu())
    assert [tuple(a.shape) for a in (acc, actual)] == [(N, D)] * 2
    BINDINGS["stock"] = runtime.tle_kernels["half"]
    arms = tuple(PLANES)
    for k in arms:
        if k not in BINDINGS:
            link(
                Path("/result") / f"route-check-{runtime.rank}",
                k,
                x,
                packed,
                rows,
                channels,
                plan,
                ids,
                acc,
            )

    def once(name):
        return run(name, x, packed, scales, channels, counts, prob, assign, bm, clear)

    # Inspect individual contributions before comparing sums. These ARM-private
    # tensors stay on the original worker. The raw model inputs never leave it.
    sample = torch.arange(0, N, 127, dtype=torch.long)
    sample_npu = sample.to(x.device)
    cpu_current = actual.index_select(0, sample_npu).cpu()
    report = dict(layer=ordinal, n=sample.numel(), arms={})
    cpu = None
    for k in arms:
        tmp = torch.empty((PLANES[k] * N, D), device=x.device, dtype=torch.float32)
        if k != "tree":
            tmp.zero_()
        probe = project(k, x, packed, rows, channels, plan, ids, assign, tmp)
        if k == "tree":
            planes = tmp.view(8, N, D)
            report["peak_contribution"] = max(
                max(abs(float(a.min())), abs(float(a.max()))) for a in planes
            )
            cpu = planes.index_select(1, sample_npu).cpu()
            assert torch.isfinite(cpu).all()
            del planes
        if k == "scaled":
            from route_math import cpu_sum

            total, factor = cpu_sum(cpu, rows, assign, channels, sample)
            raw = tmp.view(torch.int32).index_select(0, sample_npu).cpu()
            report["scaled_code_mismatch"] = int((raw != total).sum())
            report["scale_interval"] = [float(factor.min()), float(factor.max())]
            ref = (total.float() / factor[:, None]).bfloat16()
        else:
            a, b, c, d, e, f, g, h = cpu.unbind()
            ref = (((a + b) + (c + d)) + ((e + f) + (g + h))).bfloat16()
        del tmp
        sub = probe.index_select(0, sample_npu).cpu()
        e = report["arms"][k] = dict(
            torch_l2=relative(sub, ref),
            vs_stock=relative(sub, cpu_current),
            mismatches=int((sub != ref).sum()),
        )
        assert max(e["torch_l2"], e["vs_stock"]) < 0.01, (ordinal, k, e)
        repeats = []
        for _ in range(2):
            other = once(k)
            repeats.append(int(torch.count_nonzero(other != probe)))
            del other
        e["different_full_outputs"] = repeats
        if k != "stock":
            assert max(repeats) == 0, (k, ordinal, repeats)
        del probe
    assert report["scaled_code_mismatch"] == 0, report
    for _ in range(2):
        for k in arms:
            once(k)
    torch.npu.synchronize()
    seen = {k: [] for k in arms}
    for perm in itertools.permutations(arms):
        for k in perm:
            timed(lambda: once(k), seen[k])
    torch.npu.synchronize()
    for k in arms:
        vals = [a.elapsed_time(b) for a, b, _ in seen[k]]
        report["arms"][k].update(times_ms=vals, median_ms=median(vals))
    # This second pass is not used for wall comparisons. Event pairs bracket
    # metadata/zero, binary shifts, matrix & routing store, and restoration.
    groups = {k: [] for k in ("stock", "scaled")}
    for rep in range(12):
        for k in list(groups) if rep % 2 else list(reversed(groups)):
            events = [torch.npu.Event(enable_timing=True) for _ in range(5)]
            events[0].record()
            run(
                k,
                x,
                packed,
                scales,
                channels,
                counts,
                prob,
                assign,
                bm,
                clear,
                profile=events,
            )
            events[4].record()
            groups[k].append(events)
    torch.npu.synchronize()
    for k, group in groups.items():
        report["arms"][k]["profile_ms"] = [
            median(v[i].elapsed_time(v[i + 1]) for v in group) for i in range(4)
        ]
    print(
        "FINALIZE",
        runtime.rank,
        ordinal,
        {k: round(r["median_ms"], 4) for k, r in report["arms"].items()},
        flush=True,
    )
    RECORDS.append(report)
