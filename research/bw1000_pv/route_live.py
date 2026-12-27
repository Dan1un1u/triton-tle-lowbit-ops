"""Capture the true 48 x 127 Decode router scores, then test a separate clean graph.

Trace mode is for validation only. Nothing is captured on the timing path.
"""
import json
import os
from pathlib import Path

import torch
from bw1000_decode_load_worker import Worker as Frozen
from moe_next import binary_id
from route_device import route


class Routing:
    def __init__(self, mode):
        self.trace = mode == "trace"
        self.mode = mode
        self.count = 0
        self.total = 48 * 127
        self.compiled = None
        # Several router front ends can bind the top-k functional early.
        # Observe only the actual native packet in this isolated worker.
        self.original = torch.ops._moe_C.topk_softmax
        self.trace_path = []
        torch.ops._moe_C.topk_softmax = self.launch
        from route_replay import alloc
        if self.trace:
            self.offset = torch.zeros(1, dtype=torch.long, device="cuda")
            self.count_t = torch.zeros_like(self.offset)
            self.buffers = (torch.empty((self.total, 128), dtype=torch.bfloat16, device="cuda"),
                            *alloc(self.total))
        else:
            assert mode == "key"
            audit = json.loads(Path("route-proof.json").read_bytes())
            assert audit["rows"] == self.total and audit["verified"]
            assert audit["bus"] == int(os.environ["BW1000_EXPECTED_PCI_BUS"])
            self.expected = audit["binary"]
            fake = torch.empty((1, 128), dtype=torch.bfloat16, device="cuda")
            handle = route(*alloc(1), fake, True, mode)
            assert binary_id(handle) == self.expected

    def launch(self, topk_weights, topk_ids, token_expert_indices, gating_output, renormalize=False,
               e_score_correction_bias=None):
        from bw1000_attention_wave_worker import pipeline
        w, ids, src = topk_weights, topk_ids, token_expert_indices
        x = gating_output
        if not (pipeline.shared._COUNT_CAPTURE and torch.cuda.is_current_stream_capturing()):
            return self.original(w, ids, src, x, renormalize, e_score_correction_bias)
        assert x.shape == (1, 128) and e_score_correction_bias is None
        if not self.trace_path:
            import traceback
            self.trace_path = [(Path(f.filename).name, f.name) for f in traceback.extract_stack(limit=9)]
            print("captured router", self.trace_path, tuple(x.shape), x.dtype, ids.dtype, renormalize, flush=True)
        if not renormalize or x.dtype != torch.bfloat16 or ids.dtype != torch.int32:
            raise RuntimeError(f"Unexpected Qwen3 router {(renormalize, x.dtype, ids.dtype)}")
        self.count += 1
        if self.trace:
            self.original(w, ids, src, x, renormalize, None)
            for dst, data in zip(self.buffers, (x, w, ids, src), strict=True):
                dst.index_copy_(0, self.offset, data)
            self.count_t.add_(1)
            self.offset.add_(1).remainder_(self.total)
        else:
            self.compiled = binary_id(route(w, ids, src, x, renormalize, self.mode))
            assert self.compiled == self.expected
        return None

    def begin(self):
        assert self.count == 48, ("Unexpected router graph calls", self.count)
        if self.trace:
            self.offset.zero_()
            self.count_t.zero_()

    def finish(self):
        return dict(mode=self.mode, captured=self.count, binary=self.compiled)

    def verify(self):
        from route_replay import alloc

        assert self.trace and self.count_t.item() == self.total and self.offset.item() == 0
        x, w, i, s = self.buffers
        assert torch.isfinite(x).all()
        y, j, z = alloc(self.total)
        kernels = set()
        for n in range(self.total):
            h = route(y[n:n+1], j[n:n+1], z[n:n+1], x[n:n+1], True, "key")
            if n < 4 or n % 48 == 0:
                kernel = binary_id(h)
                kernels.add(kernel["sha256"])
        stable = torch.argsort(x.float(), dim=-1, descending=True, stable=True)
        top = x.float().gather(1, stable[:, :8])
        ref = top.softmax(-1)
        def error(u, v):
            return float(((u-v).norm(dim=1) / v.norm(dim=1).clamp_min(1e-20)).max())
        result = dict(caller=self.trace_path, rows=self.total, bus=int(os.environ["BW1000_EXPECTED_PCI_BUS"]),
                      binary=kernel, same_binary=len(kernels) == 1, verified=False,
                      native_id_mismatch=int((i != j).any(dim=1).sum()),
                      stable_id_mismatch=int((stable[:, :8] != j).any(dim=1).sum()),
                      source_mismatch=int((s != z).any(dim=1).sum()),
                      exact_rows=int((w == y).all(dim=1).sum()),
                      ties_at_8=int((top[:, 7:8] == x.float().gather(1, stable[:, 8:9])).sum()),
                      worst_l2=error(y, ref), worst_native_l2=error(y, w),
                      relative_l2=float((y-ref).norm()/ref.norm()))
        result["verified"] = bool(result["same_binary"] and not any(result[k] for k in
            ("native_id_mismatch", "stable_id_mismatch", "source_mismatch"))
            and 0 <= result["worst_l2"] < .01 and 0 <= result["worst_native_l2"] < .01)
        return result


class Worker(Frozen):
    def load_model(self, *args, **kwargs):
        result = super().load_model(*args, **kwargs)
        plan = Path("/work/route-plan").read_text().strip().split("/")
        if len(plan) > 1:
            from qkv_live import Producer
            self._joint_producer = Producer(plan[1])
        self._wave_route = Routing(plan[0])
        return result
