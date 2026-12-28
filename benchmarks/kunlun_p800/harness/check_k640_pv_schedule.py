"""Measure the P800 tail from prepared operands through BF16 writeback."""
import argparse
import os
import hashlib
from launch_sdnn import SdnnKernel
import json
import math
from pathlib import Path

import torch
import vllm_xpu._C

import cohort_plan_position64 as calibration
import compact_full as full
from check_mixed_stripes_k512 import _mixed_launch, measure, SYMBOL, NATIVE
from compact_live import REPAIR_KEYS, REPAIR_ROWS, WINDOW, _select_repairs_vectorized
from compact_sparse_repair import build as build_repair
from validate_live import compare_compact

STOCK = "p800_history_640_depth3"
KEY_TILE = 512
L2_LIMIT = 0.01
OPERANDS = ("q", "k", "v", "qs", "ks")


def replay(ident, candidate, exact):
    fixture = Path("/input") / f"tail-layer-{ident}.pt"
    frame = torch.load(fixture, map_location="cpu", weights_only=True)
    q, k, v, qs, ks = (frame[key].cuda() for key in OPERANDS)
    context = k.shape[1]
    assert full.key_tile(context) == KEY_TILE
    output = torch.empty((8192, 32, 128), dtype=torch.bfloat16, device=q.device)
    guard = torch.empty((16, 32), dtype=torch.int32, device=q.device)
    selected = "control"
    if candidate == "control":
        raise ValueError("reserved candidate name")
    evidence = {}
    retained = {}
    # Quiet NaN payload, checked before any fallback can mask missing stores.
    sentinel = 0x7FC13579
    checking = False
    raw_load = full._native_kernel

    def loader(symbol, device):
        if symbol != NATIVE:
            return raw_load(symbol, device)
        kernels = {"control": SdnnKernel(STOCK, Path("/control.xpubin"))}
        kernels[candidate] = (SdnnKernel(STOCK, Path("long_variant") / f"{STOCK}.xpubin")
                              if candidate == STOCK else raw_load(candidate, device))
        evidence.update({name: hashlib.sha256(kernel.blob).hexdigest() for name, kernel in kernels.items()})
        if evidence["control"] != evidence[candidate] and kernels["control"].function.value == kernels[candidate].function.value:
            raise RuntimeError("different XPU binaries resolved to one launch handle")

        def invoke(*args, clusters, cores):
            nonlocal checking
            if checking:
                for buf in (args[6], args[7], args[9]):
                    buf.view(torch.int32).fill_(sentinel)
                checking = False
            retained.update(numerator=args[6], mass=args[7], upper=args[9], factors=args[-1])
            kernels[selected](*args, clusters=clusters, cores=cores)

        return _mixed_launch(invoke, device, context, 224)

    full._native_kernel = loader
    try:
        from pv_features import pairing
        run = full.build_compact(q, k, v, qs, ks, output, guard, SYMBOL, layer=int(ident)%48)
        # The unmodified K640 control accepts only 64-token stripes. Do
        # not give it a candidate's head-major Q positions or output map.
        control = (full.build_compact(q,k,v,qs,ks,output,guard,SYMBOL,layer=int(ident)%48,
                                      allow_pairing=False)
                   if pairing(int(ident)%48,context) else run)
    finally:
        full._native_kernel = raw_load

    prepare, matrices, ranges, _, normalize = run.stages
    arguments = prepare(prepare=True)
    ordinary=control.stages[0](prepare=True) if control is not run else arguments
    center, inverse = (tensor.cpu() for tensor in arguments[2:4])

    def route(name):
        return (control.stages,ordinary) if name=="control" else (run.stages,arguments)

    def launch(name, finish, repair=None):
        nonlocal selected
        selected = name
        (_,matrices,ranges,_,normalize),arguments=route(name)
        matrices(arguments)
        if finish:
            ranges(arguments, frozen=(name=="control"))
            normalize(arguments)
            if repair is not None:
                repair()

    def audit(name):
        nonlocal checking
        (_,_,ranges,_,normalize),arguments=route(name)
        checking = True
        output.fill_(float("nan"))
        guard.fill_(-1)
        print("P800_OPERAND_SLOTS_DISPATCH", ident, name, flush=True)
        launch(name, False)
        if checking:
            raise RuntimeError(f"{name}: K640 not dispatched")
        for key in ("mass", "upper", "numerator"):
            values = retained[key].cpu().view(torch.int32)
            missing = int((values == sentinel).sum())
            if missing:
                raise RuntimeError(f"{name}: {missing}/{values.numel()} unwritten {key} values")
        ranges(arguments, frozen=(name=="control"))
        normalize(arguments)
        flags = guard.cpu()
        if bool((flags < 0).any()):
            raise RuntimeError(f"{name} did not write the full tail guard")
        if name != "control":
            ranges(arguments, frozen=True)
            if not torch.equal(flags, guard.cpu()):
                raise RuntimeError("guard flags differ from frozen rules on candidate data")
        plan = _select_repairs_vectorized(flags)
        repair = None
        if plan:
            from pv_features import GROUP_REPAIRS
            sparse=len(plan)>=3 and sum(len(t) for _,t in plan)<=2*len(plan)
            if name!="control" and (GROUP_REPAIRS==2 or (GROUP_REPAIRS and sparse)):
                from pv_repair import grouped
                from pv_features import TARGETED
                if TARGETED:
                    from pv_targeted import choose
                    repair=choose(run,q,k,v,qs,ks,plan,output,inverse=arguments[3])
                if repair is None:
                    repair=grouped(q,k,v,qs,ks,plan,output,bucketed=GROUP_REPAIRS==2)
            else:
                repair=build_repair(
                    q.contiguous(),k,v,qs,ks,REPAIR_ROWS,REPAIR_KEYS,WINDOW,
                    plan,output,selected_tiles=True,packed_metadata=True,copy_block=8192,
                )
            repair()
        return {
            "output": output.cpu(),
            "guard": flags,
            "mass": retained["mass"].cpu().view(torch.int32),
            "peak": retained["upper"].cpu().view(torch.int32),
        }, plan, repair

    stock, stock_plan, stock_repair = audit("control")
    outcome, candidate_plan, candidate_repair = audit(candidate)
    factors = retained["factors"].cpu()
    checks = {name: bool(torch.equal(a, outcome[name])) for name, a in stock.items()}
    baseline, candidate_output = stock["output"].float(), outcome["output"].float()
    finite = bool(torch.isfinite(baseline).all() and torch.isfinite(candidate_output).all())
    norm = float(baseline.norm())
    result = dict(
        context=context, output_elements=output.numel(), comparison="exact" if exact else "contract",
        bitwise=checks, independently_checked_guard=True,
        fallback_tiles=sum(len(tiles) for _, tiles in stock_plan),
        candidate_fallback_tiles=sum(len(tiles) for _, tiles in candidate_plan),
        l2_vs_stock=float((baseline - candidate_output).norm()) / norm if finite and norm else None,
        finite=finite, passed=False, verified_full_writes=True, binary_sha256=evidence, device_uuid=os.environ["P800_EXPECTED_UUID"],
    )
    print("P800_OPERAND_SLOTS_CHECK", ident, result, flush=True)
    if not finite:
        return result
    if exact:
        result["passed"] = all(checks.values())
    else:
        from pv_features import target_audit
        reference = compare_compact(
            dict(
                **{key: frame[key] for key in OPERANDS}, output=outcome["output"],
                center=center, inverse=inverse, factors=factors, layer=int(ident)%48, repair_plan=candidate_plan,
                key_tile=KEY_TILE, **target_audit(run),
            )
        )
        result["pytorch"] = reference
        result["passed"] = (
            reference["checked_values"] == output.numel() and math.isfinite(reference["l2"])
            and reference["l2"] < L2_LIMIT
        )
        print("P800_TAIL_PYTORCH", ident, reference, flush=True)
    if not result["passed"]:
        return result

    result["timing"] = measure({
        "stock_main": lambda: launch("control", False),
        "candidate_main": lambda: launch(candidate, False),
        "stock_finish": lambda: launch("control", True, stock_repair),
        "candidate_finish": lambda: launch(candidate, True, candidate_repair),
    })
    print("P800_OPERAND_SLOTS_TIMES", ident, {key: v["ms"] for key, v in result["timing"].items()}, flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", help="native candidate binary stem")
    parser.add_argument("layers", nargs="+", type=int)
    parser.add_argument("--exact", action="store_true", help="require bitwise matches for diagnostic replays")
    args = parser.parse_args()
    torch.set_num_threads(6)
    calibration.USE_VISIBLE_PREFIX = True
    calibration.USE_VECTOR_BUCKETS = True
    calibration.PREFIX_SAMPLE_KEYS = 64
    calibration.HISTORY_SAMPLE_KEYS = 192
    calibration.PEAK_ONLY_SAMPLE_BY_CONTEXT = {16384: 64}
    from pv_features import PEAK_MASS
    calibration.PEAK_MASS_MULTIPLIER = PEAK_MASS
    full.USE_DENSE_DENOMINATOR = True
    full.USE_CONTIGUOUS_GUARD = True
    full.LONG_EXP_PRESET = True
    full.LONG_TAIL_COST_ORDER = True
    full.SHORT_LONG_FIRST = True
    full.PV_NORMALIZE_CONTEXTS = (24576, 32768)
    full.LONG_KEY_TILE_CONTEXTS = frozenset((24576, 32768))
    full.COMPACT_PREFILL_K_SCALE = True
    results = {}
    report = Path(f"{args.candidate}.json")
    for ident in args.layers:
        result = replay(ident, args.candidate, args.exact)
        results[ident] = result
        report.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        if not result["passed"]:
            raise SystemExit(f"Tail {ident} failed {result['comparison']} validation before timing")


if __name__ == "__main__":
    main()
