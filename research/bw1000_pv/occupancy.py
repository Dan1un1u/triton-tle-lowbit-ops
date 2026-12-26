"""LDS capacity and active-CTA diagnostic. Main kernel only, never model timing."""

import ctypes as ct
import json
from pathlib import Path

import torch
from bench_five import paired
from operator_base import Fixture
from pv_op import Candidate
from pv_stage import Native


def main():
    torch.set_num_threads(4)
    api = Native()
    info = api.lib.bw_capacity
    info.argtypes = [ct.c_int, ct.POINTER(ct.c_int)]
    info.restype = ct.c_int
    f = Fixture(vendor=False)
    op = Candidate(f, api, 256, 928)
    meter = torch.zeros(3, dtype=torch.int32, device=f.q.device)

    def offer(slot, observed=False):
        return api.launch(
            f.geometry, op.prepared, op.out, op.flags, 256, 936 + slot, cycles=meter if observed else None
        )

    ref = offer(0).clone()
    assert torch.isfinite(ref).all() and not int(torch.count_nonzero(op.flags))
    methods = {}
    counts = []
    for idx in range(14):
        p = (ct.c_int * 2)()
        rc = info(idx, p)
        assert p[0] > 0
        row = dict(bytes=p[0], api_status=rc, api_blocks_per_cu=p[1] if not rc else None, peaks=[])
        for trial in range(7):
            meter.zero_()
            out = offer(idx, True)
            left, high, total = meter.tolist()
            assert left == 0 and total == 2048 and high > 0
            assert torch.equal(out.view(torch.int16), ref.view(torch.int16)) and not int(
                torch.count_nonzero(op.flags)
            )
            row["peaks"].append(high)
        methods[str(p[0])] = lambda j=idx: offer(j)
        counts.append(row)
        print(row, flush=True)
    # Timed launches pass a null meter. No timed atomics.
    timing, _ = paired(methods, burst=3, rounds=19)
    data = dict(
        binary=api.digest,
        stage=api.source,
        cu=torch.cuda.get_device_properties(0).multi_processor_count,
        outputs_bitwise_equal=True,
        cta_count=2048,
        counts=counts,
        timing=timing,
    )
    Path("capacity.json").write_text(json.dumps(data, indent=2) + "\n")
    print(timing["median_us"])


if __name__ == "__main__":
    main()
