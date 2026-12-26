"""Vary stripe composition and guard processing. Timing handles only one change."""
import json
import torch
import os
import hashlib
from pathlib import Path
from probe_history import setup, SYMBOL, NATIVE, STEM, full, SdnnKernel, measure, _mixed_launch
from vector_guard_raw import run_vector_guard
from compact_live import _select_repairs_vectorized


def evaluate(layer):
    setup()
    frame = torch.load(f"/input/tail-layer-{layer}.pt", map_location="cpu", weights_only=True)
    q, k, v, qs, ks = (frame[key].cuda() for key in ("q", "k", "v", "qs", "ks"))
    ctx = k.shape[1]
    output = torch.empty((8192, 32, 128), dtype=torch.bfloat16, device=q.device)
    guard = torch.empty((16,32), dtype=torch.int32, device=q.device)
    old = full._native_kernel
    keep = {}
    def loader(symbol, device):
        if symbol != NATIVE:
            return old(symbol, device)
        def capture(*args, clusters, cores):
            if args[14] == 0:
                keep["args"] = args
        return capture
    full._native_kernel = loader
    try:
        execute = full.build_compact(q,k,v,qs,ks,output,guard,SYMBOL)
    finally:
        full._native_kernel = old
    ready, matrix, check, _, normalize = execute.stages
    operands = ready(prepare=True)
    matrix(operands)
    args = keep["args"]
    op = SdnnKernel(STEM, Path("long_variant") / (STEM + ".xpubin"))
    def configure(n):
        launch = _mixed_launch(op, q.device, ctx, n)
        def one():
            for first in range(0,512-n,192):
                launch(*args[:14],first,*args[15:], clusters=192, cores=8)
        return one
    plans = {n:configure(n) for n in [224,256,248,236,212,200,176,128,32,0]}
    plans[224]()
    check(operands)
    normalize(operands)
    base = output.cpu()
    flags = guard.cpu()
    mask = {}
    for n, plan in plans.items():
        args[6].fill_(float("nan"))
        plan()
        check(operands)
        normalize(operands)
        assert torch.equal(output.cpu(),base),n
        assert torch.equal(guard.cpu(),flags),n
    mask["schedules"] = measure(plans)
    forward = operands[3].argsort().int().contiguous()
    part = torch.empty((512,8),device=q.device,dtype=torch.int32)
    using_vector = lambda:run_vector_guard(args[7],forward,args[9],part,guard,.05*2.**-4)
    ctrls = {"vector":using_vector, "triton":lambda:check(operands)}
    mask["guard"] = measure(ctrls)
    trials = {}
    for z in ("clean","special","limits"):
        if z!="clean":
            args[7].flatten()[::6201] = (float("nan") if z=="special" else .05/16)
            args[9][::5] = 64001.
            args[7].flatten()[::292] = 64000.
            args[7].flatten()[::387] = 0.
            args[7].flatten()[::169] = 1.e21
        check(operands)
        baseline = guard.cpu()
        guard.fill_(255)
        using_vector()
        got = guard.cpu()
        trials[z] = dict(different=int(torch.count_nonzero(baseline!=got)),
                         tiles=sum(len(t) for _,t in _select_repairs_vectorized(baseline)))
    mask.update(flags=trials, sha256=hashlib.sha256(op.blob).hexdigest(), uuid=os.environ["P800_EXPECTED_UUID"])
    Path(f"plans-{layer}.json").write_text(json.dumps(mask))
    print("SCHEDULE_MS", layer, {n: round(v["ms"],4) for n,v in mask["schedules"].items()})
    print("GUARD_MS", layer, {n: round(v["ms"],4) for n,v in mask["guard"].items()}, trials)


if __name__ == "__main__":
    for idx in (144,191):
        evaluate(idx)
