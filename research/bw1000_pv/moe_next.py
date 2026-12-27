"""Routed expert chain optimizations, enabled only by explicit research selection."""

import torch
import triton
import triton.language as tl

from backends.hygon_bw1000 import graph_routing as routing
from backends.hygon_bw1000 import prefill_moe as expert
from moe_stream import STREAMS, gate
from down_stream import DOWN, direct, DOWN_PANELS, DIRECT_DOWN
import gate_panel


@triton.jit
def _mix(Down, Weight, Inverse, Out, Factor: tl.constexpr, C: tl.constexpr):
    # Keep the route reduction inside a single work group. Token-major
    # program IDs consume neighbouring columns before leaving the token.
    pid = tl.program_id(0)
    token = pid // (2048 // C)
    col = (pid % (2048 // C)) * C + tl.arange(0, C)
    route = token * 8 + tl.arange(0, 8)
    row = route if Inverse is None else tl.load(Inverse + route)
    x = tl.load(Down + row[:, None] * 2048 + col[None, :]).to(tl.float32)
    w = tl.load(Weight + route).to(tl.float32)
    y = tl.sum(x * w[:, None], axis=0)
    tl.store(Out + token * 2048 + col, y * Factor)


def combine(down, weights, inverse, factor, cols=0):
    result = torch.empty((8192, 2048), device=down.device, dtype=down.dtype)
    if cols == 0:
        routing._combine_routes[(8192, 2)](
            down, weights, inverse, result, 2048, factor,
            num_warps=4, num_stages=1, enable_fp_fusion=False,
        )
    else:
        mix_kernel(down, weights, inverse, result, factor, cols)
    return result


MODES = {
    "control": (False, 0),
    **dict.fromkeys(STREAMS, (False, 0)),
    **dict.fromkeys(DOWN, (False, 0)),
    **dict.fromkeys(DOWN_PANELS,(False,0)),
    **{f"{t}_mix": (False, 256) for t in DOWN_PANELS},
    "square_mix": (False, 256),
    **dict.fromkeys(gate_panel.PANELS, (False, 0)),
    **{f"{t}_mix": (False, 256) for t in gate_panel.PANELS},
    **{f"{t}_mix": (False, 256) for t in ("octet","wide8","tall8","square4_rows")},
    "scatter": (True, 0),
    "mix1024": (False, 1024),
    "mix256": (False, 256),
    "scatter256": (True, 256),
    "row32": (False, 0),
    "row64": (False, 0),
}


def chain(x, w, xs, ws, counts, order, dw, dws, weights, factor, name, *, mix=True):
    """1119 begins after sorting, includes inverse, tile maps, routing, and all intermediate tensors."""
    scatter, cols = MODES[name]
    assert order.numel() == 65536 and x.shape == (8192, 2048)
    inverse = None
    if not scatter and mix:
        inverse = torch.empty((65536,), device=x.device, dtype=torch.int32)
        routing._invert_routes[(128,)](order, inverse, 65536, 512, num_warps=4)
    arm = name.removesuffix("_mix")
    gate_name = "p16n" if arm in DOWN_PANELS else arm
    if arm in DIRECT_DOWN:
        gate_name = "pack4_kn"
    if gate_name in gate_panel.PANELS:
        mid, scale, _, _ = gate_panel.apply(
            x,w,xs,ws,counts,order,gate_name)
    elif name.removesuffix("_mix") in STREAMS:
        mid, scale, _ = gate(x, w, xs, ws, counts, order, name.removesuffix("_mix"))
    elif name in ("row32", "row64"):
        from moe_row import whole_row
        mid, scale = whole_row(x, w, xs, ws, counts, order, int(name[3:]))
    else:
        mid, scale = expert.fused_gate_swiglu(
            x, w, xs, ws, counts, tile_m=64, tile_n=128, tile_k=64, warps=4, stages=1,
            route_order=order, paired_weight=True, paired_dot=True,
        )
    if name in DOWN or arm in DOWN_PANELS:
        down, _ = direct(mid, dw, scale, dws, counts, arm)
    else:
        down = expert.indexed_down(
            mid, dw, scale, dws, counts, tile_m=128, tile_n=128, tile_k=128, warps=8, stages=2,
            route_order=order if scatter else None,
        )
    if not mix:
        return mid, scale, down
    return mid, scale, down, combine(down, weights, inverse, factor, cols)

def binary_id(kernel):
    """Read the actual Triton code object, including register allocation."""
    import hashlib

    data = kernel.asm["hsaco"]
    assert isinstance(data, (bytes, bytearray)) and data[:4] == b"\x7fELF"
    return dict(sha256=hashlib.sha256(data).hexdigest(), size=len(data),
                vgprs=getattr(kernel, "n_regs", None), spills=getattr(kernel, "n_spills", None))


class Mix:
    """Only the 8K Prefill mixer is replaced. The Decode graph was already captured."""

    def __init__(self):
        self.original = routing._combine_routes
        self.calls = 0
        self.binary = None
        self.cols = 0

    def select(self, cols):
        assert cols in (0, 256)
        self.calls = 0
        self.cols = cols
        routing._combine_routes = self if cols else self.original
        return cols

    def __getitem__(self, grid):
        assert grid == (8192, 2)
        def call(down, weights, inverse, out, width, factor, **kwargs):
            assert inverse is not None and width == 2048 and down.shape == (65536, 2048)
            handle = mix_kernel(down, weights, inverse, out, factor, self.cols)
            if self.binary is None:
                self.binary = binary_id(handle)
                self.handle = handle
            else:
                assert handle is self.handle
            self.calls += 1
            return handle
        return call


def mix_kernel(down, weights, inverse, result, factor, cols):
    return _mix[(8192 * (2048 // cols),)](
        down, weights, inverse, result, factor, cols,
        num_warps=max(1, cols // 256), num_stages=1, enable_fp_fusion=False,
    )
