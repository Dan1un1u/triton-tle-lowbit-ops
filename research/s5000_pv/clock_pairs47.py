"""Diagnose FP8 and FP16 history on one saved query. Never for formal timing.

Both probes count the interval between successive clock reads on a single
warp leader. JOINT leaves the two groups in flight. DRAIN waits after each
matrix group. Resource use, absolute graph times and reference digests are
reported separately because these probes are not performance replicas.
"""
import ctypes
import hashlib
import json
import os
import sys
from pathlib import Path

import torch
from graph import read, time_graphs
from float_path import FloatWorkspace
from trial import check_build, diff
from clock47 import JOINT, DRAIN
from probe31 import describe, verified


def sample(directory, data, ops, keep, probes):
    base = verified(data, directory)
    fp = isinstance(base, FloatWorkspace)
    label = "fp16" if fp else "fp8"
    out = torch.empty_like(data[0].codes, dtype=torch.bfloat16)
    ref = base.run(out).clone()
    assert torch.isfinite(ref).all()
    keep.extend((ref, base, out))
    result = {"plain": describe(base)}
    result["plain"]["output"] = hashlib.sha256(ref.cpu().view(torch.uint8).numpy()).hexdigest()
    ops[label+".plain"] = lambda: base.launch(0, out)
    ops[label+".stage"] = base.stage
    ops[label+".tail"] = lambda: base.launch(1, out)
    ops[label+".complete"] = lambda: base.run(out)
    if not fp:
        ops[label+".calibrate"] = base.calibrate
    for suffix, names in (("diagwatch", JOINT), ("diagdrain", DRAIN)):
        folder = probes/(directory.name+"-"+suffix)
        check_build(folder)
        ws = verified(data, directory)
        lib = ctypes.CDLL(str(folder/"candidate.so"))
        assert not hasattr(lib, "flagos_paged_w8a8_part")
        func = lib.flagos_clock_history_extended
        func.argtypes = ws.parts[0][1].argtypes
        func.restype = ctypes.c_int
        assert lib.flagos_prefill_state_group_elements() * 32 * 256 == ws.state.numel()
        ws.parts = ((lib, func), ws.parts[1])
        # Diagnostic code writes strictly after the production state, never into
        # the output. Allocate the whole area before *any* launch of a probe.
        count = ws.state.numel()
        ws.state = torch.zeros(count+32*256*4*8, dtype=torch.float32, device=out.device)
        rec = ws.state[count:].view(-1, 8)
        y = torch.empty_like(out)
        keep.extend((ws, y))
        row = result[suffix] = describe(ws)
        row.update(labels=names, trials=[])
        for i in range(6):
            rec.zero_()
            ws.run(y)
            ticks = rec.cpu().double()
            total = ticks.sum(0)
            active = int((ticks[:,7] > 0).sum())
            assert active and torch.isfinite(ticks).all() and (ticks>=0).all()
            assert torch.isfinite(y).all(), (label, suffix, i)
            relative = diff(y, ref)
            assert relative < 1.e-4, (label, suffix, relative)
            assert int(total[7]) > 0
            if i:
                row["trials"].append(dict(
                    leaders=active, iterations=int(total[7]), relative_l2=relative,
                    cycles_per_iteration=(total[:len(names)]/total[7]).tolist()))
        print(label,suffix,row["resources"],row["trials"][-1],flush=True)
        ops[label+"."+suffix] = lambda w=ws,z=y:w.launch(0, z)
    return label, result


def main(e4, fp, path, probes):
    data = read(32768, 47)
    keep, ops = [], {}
    by_path = dict(sample(folder, data, ops, keep, probes) for folder in (fp, e4))
    times = time_graphs(ops, 31, 5)
    print(times["median_ms"])
    with path.open("x") as handle:
        json.dump(dict(gpu=os.environ["PV_GPU"], context=32768, layer=47,
                       details=by_path, **times),handle,allow_nan=False)


if __name__=="__main__":
    main(*map(Path, sys.argv[1:]))
