"""One untimed, private capture of the real paired expert chain. No model data in reports."""

from pathlib import Path
import shutil

import torch

from backends.hygon_bw1000 import graph_routing as routing


class Capture:
    def __init__(self):
        self.out = Path("moe-input")
        assert not self.out.exists() and shutil.disk_usage(".").free > 6 * (1 << 30)
        self.out.mkdir(mode=0o700)
        self.calls = 0
        self.selected = {0, 48 + 12, 96 + 24, 144 + 47}
        self.original = (routing.fused_gate_swiglu, routing.indexed_down, routing._combine_routes)
        assert self.original[0].__module__ == "bw1000_paired_gate_worker"
        self.row = None
        self.records = []

    def install(self):
        routing.fused_gate_swiglu, routing.indexed_down, routing._combine_routes = self.gate, self.down, self

    def gate(self, x, w, xs, ws, counts, **kwargs):
        assert self.row is None and getattr(w, "_bw1000_paired_columns", False)
        assert routing.pipeline._prefill_feature("paired_gate_up")
        mid, scale = self.original[0](x, w, xs, ws, counts, **kwargs)
        if self.calls in self.selected:
            assert kwargs["route_order"].shape == (65536,)
            self.row = dict(x=x, w=w, xs=xs, ws=ws, counts=counts,
                            order=kwargs["route_order"], mid=mid, scale=scale)
        return mid, scale

    def down(self, mid, w, scale, ws, counts, **kwargs):
        result = self.original[1](mid, w, scale, ws, counts, **kwargs)
        if self.row is not None:
            assert self.row["mid"].data_ptr() == mid.data_ptr()
            self.row.update(dw=w, dws=ws, down=result)
        return result

    def __getitem__(self, grid):
        def invoke(down, weights, inv, out, width, factor, **options):
            result = self.original[2][grid](down, weights, inv, out, width, factor, **options)
            if self.row is not None:
                assert self.row["down"].data_ptr() == down.data_ptr()
                self.row.update(weights=weights, inverse=inv, out=out)
                # Copy views into dedicated CPU tensors. Never serialize the
                # backing storage of a sliced model buffer.
                payload = {k: t.detach().to("cpu").contiguous().clone() for k, t in self.row.items()}
                path = self.out / f"block{self.calls//48+1}-layer{self.calls%48}.pt"
                torch.save(dict(**payload, factor=float(factor), call=self.calls), path)
                self.records.append(dict(call=self.calls, bytes=path.stat().st_size,
                                         routes=int(self.row["counts"].sum().item())))
                self.row = None
            self.calls += 1
            return result
        return invoke

    def finish(self):
        routing.fused_gate_swiglu, routing.indexed_down, routing._combine_routes = self.original
        assert self.calls == 192 and self.row is None and len(self.records) == 4
        assert all(x["routes"] == 65536 for x in self.records)
        return self.records
