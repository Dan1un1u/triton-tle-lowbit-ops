"""Measure K512 operand slots using the same prepared data and full BF16 output."""

import json
from pathlib import Path
import sys

import torch
import vllm_xpu._C

import cohort_plan_position64 as calibration
import compact_full as full
from check_mixed_stripes_k512 import _mixed_launch, measure, SYMBOL, NATIVE

STOCK = "p800_history_640_depth3"


def replay(ident, candidate):
    fixture = Path("/input") / f"tail-layer-{ident}.pt"
    frame = torch.load(fixture, map_location="cpu", weights_only=True)
    q, k, v, qs, ks = (frame[name].cuda() for name in ("q", "k", "v", "qs", "ks"))
    context = k.shape[1]
    assert full.key_tile(context) == 512
    output = torch.empty((8192, 32, 128), dtype=torch.bfloat16, device=q.device)
    guard = torch.empty((16, 32), dtype=torch.int32, device=q.device)
    selected = STOCK
    retained = {}
    raw_load = full._native_kernel

    def loader(symbol, device):
        if symbol != NATIVE:
            return raw_load(symbol, device)
        kernels = {name: raw_load(name, device) for name in (STOCK, candidate)}

        def invoke(*args, clusters, cores):
            retained.clear()
            retained.update(mass=args[7], upper=args[9])
            kernels[selected](*args, clusters=clusters, cores=cores)

        return _mixed_launch(invoke, device, context, 224)

    full._native_kernel = loader
    try:
        run = full.build_compact(q, k, v, qs, ks, output, guard, SYMBOL)
    finally:
        full._native_kernel = raw_load

    prepare, matrices, ranges, _, normalize = run.stages
    arguments = prepare(prepare=True)

    def launch(name, finish):
        nonlocal selected
        selected = name
        matrices(arguments)
        if finish:
            ranges(arguments)
            normalize(arguments)

    def audit(name):
        output.fill_(float("nan"))
        guard.fill_(-1)
        print("P800_OPERAND_SLOTS_DISPATCH", ident, name, flush=True)
        launch(name, True)
        torch.cuda.synchronize()
        return {
            "output": output.cpu(),
            "guard": guard.cpu(),
            "mass": retained["mass"].cpu().view(torch.int32),
            "peak": retained["upper"].cpu().view(torch.int32),
        }

    stock = audit(STOCK)
    outcome = audit(candidate)
    checks = {name: bool(torch.equal(a, outcome[name])) for name, a in stock.items()}
    result = dict(context=context, output_elements=output.numel(), bitwise=checks,
                  fallback_tiles=int((stock["guard"]!=0).sum()))
    print("P800_OPERAND_SLOTS_CHECK", ident, result, flush=True)
    baseline, candidate_output = stock["output"].float(), outcome["output"].float()
    result["l2_vs_stock"] = float((baseline-candidate_output).norm()/baseline.norm())
    result["finite"] = bool(torch.isfinite(candidate_output).all())
    print("P800_WIDE_HISTORY_COMPARE", ident, result, flush=True)
    assert all(checks.values()) and result["finite"], result

    result["timing"] = measure({
        "stock_main": lambda: launch(STOCK, False),
        "candidate_main": lambda: launch(candidate, False),
        "stock_finish": lambda: launch(STOCK, True),
        "candidate_finish": lambda: launch(candidate, True),
    })
    print("P800_OPERAND_SLOTS_TIMES", ident, {k: v["ms"] for k, v in result["timing"].items()}, flush=True)
    return result


def main():
    torch.set_num_threads(6)
    candidate = sys.argv[1]
    calibration.USE_VISIBLE_PREFIX = True
    calibration.USE_VECTOR_BUCKETS = True
    calibration.PREFIX_SAMPLE_KEYS = 64
    calibration.HISTORY_SAMPLE_KEYS = 192
    calibration.PEAK_ONLY_SAMPLE_BY_CONTEXT = {16384: 64}
    calibration.PEAK_MASS_MULTIPLIER = 4.0
    full.USE_DENSE_DENOMINATOR = True
    full.USE_CONTIGUOUS_GUARD = True
    full.LONG_EXP_PRESET = True
    full.LONG_TAIL_COST_ORDER = True
    full.SHORT_LONG_FIRST = True
    full.PV_NORMALIZE_CONTEXTS = (24576, 32768)
    full.LONG_KEY_TILE_CONTEXTS = frozenset((24576, 32768))
    full.COMPACT_PREFILL_K_SCALE = True
    results = {}
    report = Path(f"{candidate}.json")
    for ident in (int(x) for x in sys.argv[2:]):
        results[ident] = replay(ident, candidate)
        report.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
