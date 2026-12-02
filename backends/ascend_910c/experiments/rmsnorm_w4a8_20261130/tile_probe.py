import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch_npu
import triton

from kernels import _cube_w4
from projection_data import pack_w4_channel_pairs


torch.npu.set_device(0)
mode = sys.argv[1]
rng = np.random.default_rng(62)
weights = rng.integers(-7, 8, (8192, 3072), dtype=np.int8)
activation = rng.integers(-128, 128, (64, 3072), dtype=np.int8)

decode = [(16, 32, 32), (16, 32, 64), (16, 64, 64), (16, 64, 128),
          (16, 128, 128), (16, 64, 256), (16, 128, 256)]
prefill = [(32, 64, 64), (64, 64, 128), (64, 128, 128), (64, 128, 256)]
results = []
for m, n in ((1, 3072), (1, 8192), (64, 3072), (64, 8192)):
    a = torch.from_numpy(activation[:m]).npu()
    p = torch.from_numpy(pack_w4_channel_pairs(weights[:n])).npu()
    raw = torch.empty((m, n), dtype=torch.int32, device="npu")
    expected = activation[:m].astype(np.float64) @ weights[:n].astype(np.float64).T
    for bm, bn, bk in decode if m == 1 else prefill:
        item = {"m": m, "n": n, "tile": [bm, bn, bk], "mode": mode}
        grid = (triton.cdiv(m, bm), triton.cdiv(n, bn))
        try:
            def dot():
                return _cube_w4[grid](a, p, raw, m, n, bm, bn, bk, mode != "inline",
                                      multibuffer=False,
                                      enable_dynamic_cv_pipeline=mode == "cv")
            kernel = dot()
            item["mismatch"] = int(np.count_nonzero(raw.cpu().numpy() != expected))
            item["metadata"] = str(kernel.metadata)
            if item["mismatch"] == 0:
                for _ in range(5):
                    dot()
                torch.npu.synchronize()
                stream = torch.npu.Stream()
                with torch.npu.stream(stream):
                    dot()
                stream.synchronize()
                graph = torch.npu.NPUGraph()
                with torch.npu.graph(graph, stream=stream):
                    for _ in range(12):
                        dot()
                raw.zero_()
                graph.replay()
                torch.npu.synchronize()
                if np.count_nonzero(raw.cpu().numpy() != expected) != 0:
                    raise RuntimeError("graph output differs")
                start = torch.npu.Event(enable_timing=True)
                end = torch.npu.Event(enable_timing=True)
                start.record()
                graph.replay()
                end.record()
                end.synchronize()
                item["graph_us"] = start.elapsed_time(end) * 1000 / 12
        except Exception as exc:
            lines = str(exc).splitlines()
            useful = [line for line in lines if "error:" in line or "unsupported" in line]
            item["error"] = useful[-2:] or lines[-3:]
        results.append(item)
        print(json.dumps(item), flush=True)
        Path(f"probe_{mode}.json").write_text(json.dumps(results, indent=2))
