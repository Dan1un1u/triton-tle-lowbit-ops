"""Bound CTA occupancy at different dynamic allocations and live VGPR counts."""

import ctypes as ct
import json
import re
from pathlib import Path

import torch
from isa import details


def measure():
    d = details("resident.s")
    dev = torch.cuda.get_device_properties(0)
    p = ct.c_void_p
    f = ct.CDLL("/work/resident.so").bw_probe
    f.argtypes = [ct.c_int, p, ct.c_int, p, p]
    f.restype = ct.c_int
    counts = torch.empty(3, dtype=torch.int32, device="cuda")
    stream = torch.cuda.current_stream().cuda_stream
    runs = []
    for kernel in d["kernels"]:
        match = re.search(r"residencyILi(\d+)E", kernel["label"])
        if not match:
            continue
        slots = int(match[1])
        results = []
        for size in (0, 16384, 21504, 21760, 32768):
            attrs = (ct.c_int * 3)()
            rc = f(slots, None, size, attrs, stream)
            assert not rc, rc
            peaks = []
            for _ in range(4):
                counts.zero_()
                rc = f(slots, counts.data_ptr(), size, None, stream)
                assert not rc, rc
                active, peak, total = counts.tolist()
                assert not active and total == 2048
                peaks.append(peak)
            results.append(
                dict(bytes=size, registers=attrs[0], local=attrs[1], api_cta=attrs[2], peaks=peaks)
            )
        runs.append(dict(slots=slots, kernel=kernel, sweep=results))
        print(
            slots, kernel["NumVgprs"], kernel["ScratchSize"], [max(x["peaks"]) for x in results], flush=True
        )
    assert len(runs) == 29
    with Path("residency.json").open("x") as output:
        json.dump(
            dict(cu=dev.multi_processor_count, assembly=d["assembly_sha256"], measurements=runs),
            output,
            indent=2,
        )
        output.write("\n")


if __name__ == "__main__":
    measure()
