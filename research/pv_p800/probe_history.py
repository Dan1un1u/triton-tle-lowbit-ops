"""Diagnostic only. Time prepared real K640 operands and isolate changes by binary.

Never accept output from this fast screen as formal evidence. The authoritative
contract check uses tail.sh timing with the production binary in long_variant.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import torch
import vllm_xpu._C  # noqa
import cohort_plan_position64 as cal
import compact_full as full
from check_mixed_stripes_k512 import _mixed_launch, measure, SYMBOL, NATIVE
from compact_live import _select_repairs_vectorized
from launch_sdnn import SdnnKernel

STEM = "p800_history_640_depth3"


def setup():
    torch.set_num_threads(6)
    cal.USE_VISIBLE_PREFIX = True
    cal.USE_VECTOR_BUCKETS = True
    cal.PREFIX_SAMPLE_KEYS = 64
    cal.HISTORY_SAMPLE_KEYS = 192
    cal.PEAK_ONLY_SAMPLE_BY_CONTEXT = {16384: 64}
    from pv_features import PEAK_MASS
    cal.PEAK_MASS_MULTIPLIER = PEAK_MASS
    full.USE_DENSE_DENOMINATOR = True
    full.USE_CONTIGUOUS_GUARD = True
    full.LONG_EXP_PRESET = True
    full.LONG_TAIL_COST_ORDER = True
    full.SHORT_LONG_FIRST = True
    full.PV_NORMALIZE_CONTEXTS = (24576, 32768)
    full.LONG_KEY_TILE_CONTEXTS = frozenset((24576, 32768))
    full.COMPACT_PREFILL_K_SCALE = True


def ratio(x, y):
    v = float((x.float()-y.float()).norm()/y.float().norm())
    return v if math.isfinite(v) else None


def stats(x):
    x = x.float()
    mask = torch.isfinite(x)
    if not mask.any():
        return {"bad": x.numel()}
    clean = x[mask]
    return {"bad": int((~mask).sum()), "min": float(clean.min()), "max": float(clean.max()),
            "mean": float(clean.double().mean())}


def probe(layer, kernels):
    frame = torch.load(f"/input/tail-layer-{layer}.pt", map_location="cpu", weights_only=True)
    q, k, v, qs, ks = (frame[key].cuda() for key in ("q", "k", "v", "qs", "ks"))
    ctx = k.shape[1]
    assert ctx == 32768
    output = torch.empty((8192, 32, 128), dtype=torch.bfloat16, device=q.device)
    guard = torch.empty((16, 32), dtype=torch.int32, device=q.device)
    old = full._native_kernel
    selected = "frozen"
    keep = {}
    def loader(symbol, device):
        if symbol != NATIVE:
            return old(symbol, device)
        def invoke(*args, clusters, cores):
            keep.update(num=args[6], mass=args[7], peak=args[9], factors=args[-1])
            kernels[selected](*args, clusters=clusters, cores=cores)
        return _mixed_launch(invoke, device, ctx, 224)
    full._native_kernel = loader
    try:
        execute = full.build_compact(q, k, v, qs, ks, output, guard, SYMBOL, layer=layer%48)
    finally:
        full._native_kernel = old
    ready, matrix, ranges, _, normalize = execute.stages
    operands = ready(prepare=True)
    def call(name):
        nonlocal selected
        selected = name
        matrix(operands)
    call("frozen")
    stock = {}
    control = None
    report = {}
    for name in kernels:
        print("DIAGNOSTIC_LAUNCH", layer, name)
        sentinel = 0x7fc13579
        for key in ("num", "mass", "peak"):
            keep[key].view(torch.int32).fill_(sentinel)
        call(name)
        ranges(operands)
        normalize(operands)
        bits, data = guard.cpu(), output.cpu()
        records = {"num": keep["num"].cpu(), "out": data, "mass": keep["mass"].cpu(), "peak": keep["peak"].cpu()}
        if name == "frozen":
            stock = records
            torch.save(dict(center=operands[2].cpu(), inverse=operands[3].cpu(),
                            factors=keep["factors"].cpu(), out=data), f"state-{layer}.pt")
        checked=None
        if os.environ.get("VERIFY_ALL_AGAINST_FIRST") and name!="frozen":
            if control is None:
                control={**records,"flags":bits}
            checked={k:bool(torch.equal(v,control[k])) for k,v in {**records,"flags":bits}.items()}
            assert all(checked.values()),(name,checked)
        checks = {key: ratio(value, stock[key]) for key, value in records.items()}
        unwritten = {key: int((keep[key].view(torch.int32).cpu()==sentinel).sum())
                     for key in ("num", "mass", "peak")}
        report[name] = dict(against_first=checked,before_fallback_l2=checks, unwritten=unwritten,
                            mass=stats(records["mass"]), peak=stats(records["peak"]),
                            fallback_tiles=sum(len(tiles) for _, tiles in _select_repairs_vectorized(bits)))
        print("DIAGNOSTIC_RESULT", name, checks, report[name]["fallback_tiles"], unwritten)
    clocks = measure({name: lambda name=name:call(name) for name in kernels})
    for name, value in clocks.items():
        report[name].update(value)
    print("MILLISECONDS", layer, {n: round(v["ms"],4) for n,v in clocks.items()})
    return report


def main():
    setup()
    p = argparse.ArgumentParser()
    p.add_argument("--layers", type=int, nargs="+", default=[144, 191])
    args = p.parse_args()
    paths = {"frozen": Path("long_variant") / (STEM+".xpubin")}
    paths.update({p.stem: p for p in sorted(Path("arms").glob("*.xpubin"))})
    kernels = {name:SdnnKernel(STEM, path) for name,path in paths.items()}
    identities = {name:hashlib.sha256(op.blob).hexdigest() for name,op in kernels.items()}
    assert len(set(identities.values())) == len({op.function.value for op in kernels.values()}) or (
        len(kernels) == len({op.function.value for op in kernels.values()}))
    for a in kernels:
        for b in kernels:
            if identities[a] != identities[b]:
                assert kernels[a].function.value != kernels[b].function.value
    report = dict(diagnostic=True, uuid=os.environ["P800_EXPECTED_UUID"], binary_sha256=identities,
                  plans={name:Path("arms",name+".hpp").read_text() for name in paths if name!="frozen"})
    if any("#define PV_HEAD 1" in z for z in report["plans"].values()):
        full.ADAPT_V=True
    for layer in args.layers:
        report[layer] = probe(layer, kernels)
        Path("history.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
