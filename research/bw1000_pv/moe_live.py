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

class ExpertHooks:
    """Prefill-only, keeping the existing paired weights, route sort and graph captures."""

    def __init__(self):
        self.old_gate = routing.fused_gate_swiglu
        self.old_down = routing.indexed_down
        self.handles = {}
        self.digests = {}
        self.enabled = ()
        self.hits = {}

    def select(self, names):
        from down_stream import DOWN

        assert len(names) == len(set(names))
        self.enabled = tuple(names)
        import panel_contract as panels
        self.panel=next((k for k in names if k in panels.LAYOUTS),None)
        valid_down = (*DOWN, *panels.ROW_DOWN) if self.panel else tuple(DOWN)
        assert all(k in ("square", *valid_down, *panels.LAYOUTS) for k in names)
        assert not self.panel or panels.panel_chain(names)
        self.down_name = next((k for k in names if k in valid_down), None)
        assert sum(k in valid_down for k in names) <= 1
        routing.fused_gate_swiglu = self.gate if self.panel or "square" in names else self.old_gate
        routing.indexed_down = self.down if self.down_name else self.old_down
        return list(self.enabled)

    def begin(self):
        self.hits = dict.fromkeys(self.enabled, 0)
        self.panel_hits = {}

    def finish(self):
        assert self.hits == dict.fromkeys(self.enabled, 192)
        if self.panel:
            assert len(self.panel_hits)==48 and set(self.panel_hits.values())=={4}
        return dict(calls=self.hits, code={k: self.digests[k] for k in self.enabled})

    def register(self, name, handle):
        if name not in self.handles:
            from moe_next import binary_id
            self.digests[name] = binary_id(handle)
            self.handles[name] = handle
        assert handle is self.handles[name]
        self.hits[name] += 1

    def gate(self, x, w, xs, ws, counts, **kw):
        from moe_stream import gate

        assert routing.pipeline._prefill_feature("paired_gate_up")
        assert getattr(w, "_bw1000_paired_columns", False)
        assert x.shape == (8192, 2048) and kw["route_order"].shape == (65536,)
        if self.panel:
            import gate_panel
            from panel_contract import storage
            assert w._panel_arm==storage(self.panel)
            ptr=w.data_ptr()
            self.panel_hits[ptr]=self.panel_hits.get(ptr,0)+1
            codes,scales,kernel,transform = gate_panel.apply(
                x,w,xs,ws,counts,kw["route_order"],self.panel)
            assert transform is None
            self.register(self.panel,kernel)
        else:
            assert not hasattr(w,"_panel_arm")
            codes, scales, kernel = gate(x, w, xs, ws, counts, kw["route_order"], "square")
            self.register("square", kernel)
        routing.pipeline._record_feature("paired_gate_up")
        return codes, scales

    def down(self, x, w, xs, ws, counts, **kw):
        from down_stream import direct

        assert x.shape == (65536, 768) and kw.get("route_order") is None
        result, kernel = direct(x, w, xs, ws, counts, self.down_name)
        self.register(self.down_name, kernel)
        return result
