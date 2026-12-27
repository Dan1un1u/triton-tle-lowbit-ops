"""Screen one-wave router using 48 graph invocations and an independent stable sort oracle."""
from pathlib import Path
import json

import torch
from bench_five import paired
from moe_next import binary_id
from route_device import MODES, route
from vllm.model_executor.layers.fused_moe.router.fused_topk_router import vllm_topk_softmax


def alloc(rows):
    shape = (rows, 8)
    return tuple(torch.empty(shape, device="cuda", dtype=t) for t in
                 (torch.float32, torch.int32, torch.int32))


def dispatch(out, x, name):
    if name == "control":
        vllm_topk_softmax(*out, x, True)
        return None
    return route(*out, x, True, name)


def run(x, n=48):
    values = x.split(1)
    arms = ["control", *MODES]
    outs = {a: alloc(len(x)) for a in arms}
    def replay(a, count):
        w, ids, src = outs[a]
        last = None
        for i in range(count):
            last = dispatch((w[i:i+1], ids[i:i+1], src[i:i+1]), values[i], a)
        return last
    codes = {}
    for a in arms:
        code = replay(a, len(x))
        codes[a] = binary_id(code) if code is not None else None
    def bench(a):
        replay(a, n)
        return tuple(y[:n] for y in outs[a])
    t, _ = paired({a: (lambda a=a: bench(a)) for a in arms}, rounds=22, burst=10)
    ids = torch.argsort(x.float(), descending=True, stable=True, dim=-1)[:, :8]
    w = x.float().gather(1, ids).softmax(dim=1)
    a0, b0, c0 = outs["control"]
    checks = {}
    for a, (v, i, z) in outs.items():
        bad = (i != b0).any(1)
        checks[a] = dict(
            native_id_rows=int(bad.sum()), native_weight_l2=float((v-a0).norm()/a0.norm()),
            native_source_rows=int((z != c0).any(1).sum()), worst=float(((w-v).norm(dim=1)/w.norm(dim=1)).max()),
            stable_id_rows=int((ids != i).any(1).sum()), implementation_l2=float((w-v).norm()/w.norm()),
            exact_masses=int((v == a0).all(1).sum()), binary=codes[a],
            sums=float((v.sum(dim=-1)-1).abs().max()))
    print("native tied", b0[-1].tolist(), c0[-1].tolist(), flush=True)
    print("checks", {a: (c["native_id_rows"], c["stable_id_rows"], c["worst"]) for a,c in checks.items()}, flush=True)
    print("per layer", {a: round(us/n, 4) for a,us in t["median_us"].items()}, flush=True)
    return dict(checks=checks, timing=t, launches=n, rows=len(x))


if __name__ == "__main__":
    torch.set_num_threads(4)
    torch.cuda.manual_seed(8037)
    x = torch.randn((768, 128), device="cuda", dtype=torch.bfloat16)
    x[512:640] *= 16
    x[640:] = torch.floor(x[640:])
    x[-3, ::2] = 1
    x[-2, :] = -3.5
    x[-1, :] = 0.
    result = run(x)
    Path("route.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
