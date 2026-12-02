import json
import statistics
import sys

import numpy as np
import torch
import torch_npu
import triton

sys.path.insert(0, "/work")
from kernels import _cube
from projection_data import load_fixtures, load_projection_weight, prepare_projection


def timed(function, repeats=48):
    for _ in range(12):
        function()
    torch.npu.synchronize()
    values = []
    for _ in range(7):
        start = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)
        start.record()
        for _ in range(repeats):
            function()
        end.record()
        end.synchronize()
        values.append(start.elapsed_time(end) * 1000 / repeats)
    return {"median_us": statistics.median(values), "samples_us": values}


torch.npu.set_device(0)
weights = {
    "input": load_projection_weight("q.bf16.bin", output_width=3072, raw_dtype="bfloat16"),
    "post_attention": load_projection_weight("gate.bf16.bin", output_width=8192, raw_dtype="bfloat16"),
}
cases = prepare_projection(load_fixtures(["fixtures"]), weights)
report = []
for site in weights:
    w = torch.from_numpy(cases[site, 1].weight_i8.T.copy()).npu()
    for m in (1, 64):
        case = cases[site, m]
        source = torch.from_numpy(case.signed_input).npu()
        n = w.shape[1]
        target = torch.empty((m, n), dtype=torch.int32, device="npu")
        for bm, bn, bk in (
            (16, 128, 128), (16, 64, 256), (16, 128, 256), (16, 256, 256),
            (16, 128, 512), (32, 128, 256), (32, 128, 512), (64, 128, 256),
        ):
            if m == 1 and bm != 16:
                continue
            grid = (triton.cdiv(m, bm), triton.cdiv(n, bn))

            def dot():
                _cube[grid](source, w, target, m, n, bm, bn, bk)

            result = {"site": site, "rows": m, "tile": [bm, bn, bk]}
            try:
                dot()
                errors = int(np.count_nonzero(target.cpu().numpy() != case.raw_dot))
                result.update(errors=errors)
                if errors == 0:
                    result.update(timed(dot))
            except Exception as exc:
                result["failure"] = str(exc)[-400:]
            print(json.dumps(result), flush=True)
            report.append(result)
        scale = torch.ones(n, device="npu")

        def vendor():
            return torch_npu.npu_quant_matmul(source, w, scale, output_dtype=torch.int32)

        result = {"site": site, "rows": m, "tile": "vendor (ND input and ND weights)"}
        try:
            errors = int(np.count_nonzero(vendor().cpu().numpy() != case.raw_dot))
            result.update(errors=errors)
            if errors == 0:
                result.update(timed(vendor))
        except Exception as exc:
            result["failure"] = str(exc)[-400:]
        print(json.dumps(result), flush=True)
        report.append(result)
with open("cube_sweep.json", "w", encoding="utf-8") as stream:
    json.dump(report, stream, indent=2)
