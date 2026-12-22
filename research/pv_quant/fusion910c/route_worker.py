"""Private guard-only worker adapter. Frozen, shadow and Decode keep the original reduction."""

from pathlib import Path

import torch

from live_probe import CFG
from ordered_down import BINDINGS, N, D, link, project, run, initialize

SPEC = CFG["reduction"]
KIND = SPEC["kind"]
DIGEST = SPEC["binaries"][KIND]
LAYERS = []
CHECKS = []


def reset():
    LAYERS.clear()
    CHECKS.clear()


def status(mode):
    active = mode == "guard"
    assert LAYERS == (list(range(48)) if active else [])
    return dict(
        kind=KIND if active else None,
        binary=DIGEST if active else None,
        layers=list(LAYERS),
        checks=list(CHECKS),
    )


def bind(runtime, x, packed, rows, ws, plan, ids, acc):
    for k in (KIND, "tree") if SPEC["audit"] else (KIND,):
        if k not in BINDINGS:
            link(
                Path("/result") / f"ordered-rank{runtime.rank}",
                k,
                x,
                packed,
                rows,
                ws,
                plan,
                ids,
                acc,
            )


def inspect(layer, values, answer):
    """In diagnostic mode, replay individual unrounded FP32 route contributions."""
    x, packed, scales, ws, counts, prob, order, bm, clear = values
    assert torch.equal(
        torch.sort(order.cpu()).values, torch.arange(N * 8, dtype=torch.int32)
    )
    if len(LAYERS) == 0:
        assert answer.dtype == torch.bfloat16 and answer.shape == (N, D)
    again = run(KIND, *values)
    assert torch.equal(answer, again)
    del again
    scratch = torch.empty((32,), device=x.device, dtype=torch.float32)
    rows, ids, plan = initialize(
        counts, prob, order, scales, bm, scratch, clear, scale_rebase=128.0
    )
    scatter = torch.empty((N * 8, D), device=x.device, dtype=torch.float32)
    tree = project("tree", x, packed, rows, ws, plan, ids, order, scatter)
    grid = scatter.view(8, N, D)
    low, high = float(scatter.min()), float(scatter.max())
    peak = max(abs(low), abs(high))
    assert -3.4e38 < low <= high < 3.4e38
    # Spread the reference rows across all 32K positions, varying the phase with the layer.
    indices = torch.arange(53 * layer % 127, N, 127, dtype=torch.long, device="cpu").to(
        x.device
    )
    sub = answer.index_select(0, indices).cpu()
    refs = grid.index_select(1, indices).cpu()
    ref_tree = tree.index_select(0, indices).cpu()
    if KIND == "scaled":
        from route_math import cpu_sum

        codes, factor = cpu_sum(refs, rows, order, ws, indices)
        total = codes.float() / factor[:, None]
    else:
        a, b, c, d, e, f, g, h = refs.unbind()
        total = ((a + b) + (c + d)) + ((e + f) + (g + h))
    ref = total.bfloat16()
    deviations = [
        float((sub.float() - r.float()).norm() / r.float().norm().clamp_min(1.0e-20))
        for r in (ref, ref_tree)
    ]
    assert max(deviations) < 0.01
    CHECKS.append(
        dict(
            layer=layer,
            highest=peak,
            torch_l2=deviations[0],
            vs_fp32_tree=deviations[1],
            rows=int(ref.shape[0]),
            changed_vs_reference=int((sub != ref).sum()),
            second_run_equal=True,
        )
    )


def active(runtime, ordinal, x, packed, scales, ws, counts, prob, order, bm, clear):
    assert ordinal == len(LAYERS)
    assert "half" in runtime.tle_kernels
    if KIND not in BINDINGS:
        # First invocation before timing only, build the equivalent typed interface.
        acc = torch.empty((N, D), device=x.device, dtype=torch.float32)
        rows, ids, plan = initialize(
            counts, prob, order, scales, bm, acc, clear, scale_rebase=128.0
        )
        bind(runtime, x, packed, rows, ws, plan, ids, acc)
        del rows, ids, plan, acc
    inputs = (x, packed, scales, ws, counts, prob, order, bm, clear)
    answer = run(KIND, *inputs)
    if SPEC["audit"]:
        inspect(ordinal, inputs, answer)
    runtime.tle_binary_sha256 = DIGEST
    LAYERS.append(ordinal)
    return answer
