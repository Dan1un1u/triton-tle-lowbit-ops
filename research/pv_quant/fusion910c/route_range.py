"""Per-layer range of individual route values. Read-only worker probes."""

from pathlib import Path

from ordered_down import BINDINGS, N, D, link, project
import torch

RECORDS = None


def start(on):
    global RECORDS
    if on:
        assert RECORDS is None
        RECORDS = []
        return []
    assert len(RECORDS) == 48
    data = RECORDS
    RECORDS = None
    return data


def describe(t):
    assert t.ndim == 1 and torch.isfinite(t).all()
    sorted_values = torch.sort(t.flatten()).values
    return [
        float(sorted_values[int((len(t) - 1) * q)]) for q in (0.50, 0.99, 0.999, 1.0)
    ]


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
    *rest,
):
    if RECORDS is None:
        return
    assert ordinal == len(RECORDS) and runtime.tle_arm == "half"
    if "tree" not in BINDINGS:
        link(
            Path("/result") / f"check-tree-{runtime.rank}",
            "tree",
            x,
            packed,
            rows,
            channels,
            plan,
            ids,
            acc,
        )
    raw = torch.empty((N * 8, D), device=x.device, dtype=torch.float32)
    reference = project("tree", x, packed, rows, channels, plan, ids, assign, raw)
    # Do not rely on sparse CPU sampling for outliers.
    lo = raw.min(dim=1).values.cpu()
    hi = raw.max(dim=1).values.cpu()
    peak = torch.maximum(lo.abs(), hi.abs()).view(8, N)
    assert torch.isfinite(peak).all()
    max_per_token = peak.max(dim=0).values
    inverse = assign.cpu().long().argsort()
    assert torch.equal(assign.cpu()[inverse], torch.arange(N * 8, dtype=torch.int32))
    folded = rows.cpu().abs()[inverse].view(N, 8)
    scales = channels.float().cpu().abs().amax(dim=1)
    # All 384 source values are signed bytes, Fixpipe divides by 128.
    # 49152 is representable in FP16, hence also bounds the rounded value.
    # The 1/256 padding covers both FP32 multiplications.
    factor = 49152.0 * (1.0 + 1 / 256.0)
    bound = folded.double() * factor
    grouped = bound * torch.repeat_interleave(scales, counts.cpu().long())[
        inverse
    ].view(N, 8)
    assert torch.all(peak.T <= grouped), (ordinal, int((peak.T > grouped).sum()))
    coarse = bound * float(scales.max())
    tree_diff = float(
        (reference.float() - actual.float()).norm()
        / reference.float().norm().clamp_min(1.0e-20)
    )
    assert tree_diff < 0.01
    record = dict(
        layer=ordinal,
        ws=float(scales.max()),
        peak=describe(max_per_token),
        l2=tree_diff,
        sum_of_peak=describe(peak.sum(dim=0)),
        conservative_sum=describe(coarse.sum(1)),
        per_expert_sum=describe(grouped.sum(1)),
        coarse_max=describe(coarse.max(1).values),
        route_abs=describe(folded.max(1).values),
        above={
            str(limit): int((max_per_token >= limit).sum())
            for limit in (16, 64, 128, 256, 512, 1024, 2048, 4096, 8192)
        },
    )
    print(
        "ROUTE_EXTENT",
        runtime.rank,
        ordinal,
        round(record["peak"][-1], 5),
        record["above"]["256"],
        flush=True,
    )
    RECORDS.append(record)
