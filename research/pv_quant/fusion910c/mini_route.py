"""Isolate metadata conversion and output restoration. No model or prompts."""

from pathlib import Path
import json
from hashlib import sha256
import sys
from statistics import median
import torch
import torch_npu  # noqa: F401
import route_fast as fast
from route_tiles import reduce_routes
from route_math import factors, base_exponent

N = 32768
D = 2048


@torch.inference_mode()
def run(dst):
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format = False
    assert torch.npu.device_count() == 1
    torch.set_num_threads(2)
    g = torch.Generator().manual_seed(9571)
    # Real id layout: grouped by expert, each of 8 slots has one destination.
    order = torch.argsort(
        torch.randint(0, 128, (8 * N,), generator=g), stable=True
    ).int()
    unsorted = torch.pow(2.0, torch.randint(-17, 10, (N, 8), generator=g)) * torch.rand(
        (N, 8), generator=g
    )
    unsorted[0] = 0
    sorted_vals = unsorted.flatten()[order.long()]
    peak = unsorted.max(dim=1).values
    ws = 0.003
    q = base_exponent(ws)
    gain = factors(unsorted, ws)
    rev = gain.reciprocal()
    assert torch.isfinite(gain).all()
    x, keys, ids, a, b = [
        z.to("npu") for z in (sorted_vals, order, order // 8, unsorted.flatten(), gain)
    ]
    folded = sorted_vals * gain[(order // 8).long()]
    powers = rev.to("npu")
    # Full-size output. Cover negative values, BF16 ties and INT32 limits.
    acc = torch.randint(-2147483647, 2147483647, (N, D), generator=g, dtype=torch.int32)
    acc[:3] = torch.arange(-1024, 1024, dtype=torch.int32)
    raw = acc.to("npu")
    expected = (acc.float() * rev[:, None]).bfloat16()
    doc = dict(
        board=json.loads(Path(__file__).with_name("sweep.json").read_bytes())["board"],
        binary=fast.BIN,
        times={},
        checks={},
        failures={},
    )
    doc["source"] = {
        n: sha256(Path(__file__).with_name(n).read_bytes()).hexdigest()
        for n in (
            "route_tiles.py",
            "route_fast.py",
            "route_fast.cce",
            "route_math.py",
            "mini_route.py",
        )
    }

    def perform(name):
        if name.startswith("arrange-"):
            return fast.align(name[8:], x, keys, ids)
        if name == "powers":
            return fast.bounds(a, q)
        if name.startswith("apply-"):
            return fast.adjust(name[6:], x, ids, b)
        if name == "restore-tle":
            out = torch.empty_like(raw, dtype=torch.bfloat16)
            reduce_routes[(N,)](
                raw, out, powers, 1, N * D, D, num_warps=4, multibuffer=False
            )
            return out
        if name.startswith("restore-"):
            return fast.restore(int(name[-1]), raw, powers)
        raise ValueError(name)

    def check(name, output):
        if name == "powers":
            return int((output[0].cpu() != gain).sum() + (output[1].cpu() != rev).sum())
        if name.startswith("arrange-"):
            ref = (
                peak[:, None].expand(N, 8) if name == "arrange-max" else unsorted
            ).flatten()
        elif name.startswith("apply-"):
            ref = folded
        else:
            ref = expected
        return int((output.cpu() != ref).sum())

    cases = [
        "arrange-scatter",
        "powers",
        "apply-index",
        "restore-tle",
        "restore-4",
        "restore-2",
        "arrange-max",
        "arrange-nd32",
        "arrange-index",
        "apply-torch",
        "apply-bank8",
        "apply-bank16",
    ]
    good = []
    for k in cases:
        try:
            out = perform(k)
            diff = check(k, out)
            doc["checks"][k] = diff
            print("PRECHECK", k, diff, flush=True)
            if diff == 0:
                good.append(k)
        except (RuntimeError, ValueError, TypeError, AttributeError) as e:
            print("UNAVAILABLE", k, str(e)[:180], flush=True)
            doc["failures"][k] = type(e).__name__
        dst.write_text(json.dumps(doc, allow_nan=False))
    assert all(k in good for k in cases[:4])
    for key in good:
        for _ in range(3):
            perform(key)
    torch.npu.synchronize()
    timings = {k: [] for k in good}
    for rep in range(32):
        order = good[rep % len(good) :] + good[: rep % len(good)]
        for k in order if rep % 2 == 0 else reversed(order):
            p, q1 = [torch.npu.Event(enable_timing=True) for _ in range(2)]
            p.record()
            _ = perform(k)
            q1.record()
            timings[k].append((p, q1))
    torch.npu.synchronize()
    for k in good:
        us = [1000 * p.elapsed_time(q1) for p, q1 in timings[k]]
        doc["times"][k] = dict(median_us=median(us), min_us=min(us), max_us=max(us))
        assert check(k, perform(k)) == 0
        print("TIME", k, round(median(us), 3), flush=True)
    doc["completed"] = True
    dst.write_text(json.dumps(doc, allow_nan=False))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
