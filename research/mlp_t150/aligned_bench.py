"""Interleaved graph timing at matched MoE boundaries, no added Profile nodes."""

import torch

import micro as m
import down_store
import tp_concurrent
import candidate as dev
import pipeline
import reference as ref
import triton
import triton.language as tl
from triton.language.extra.corex import libdevice
from portable.swiglu import _swiglu_store_pair
from mlp_kernels import _two_bf16


@triton.jit
def _act(g, u, MODE: tl.constexpr):
    if MODE == 1:
        t = g * (1.0 / (1.0 + libdevice.exp(-g)))
    else:
        t = tl.where(g == 0.78515625, 0.5392377376556396, g * tl.sigmoid(g))
    return (t * u).to(tl.bfloat16).to(tl.float32)


@triton.jit
def _pair(src, MODE: tl.constexpr):
    x, y = _two_bf16(src)
    u, v = _two_bf16(src + 192)
    return _act(x, u, MODE), _act(y, v, MODE)


@triton.jit
def _standalone(X, Q, S, MODE: tl.constexpr):
    r = 2 * tl.program_id(0) + tl.arange(0, 2)
    c = tl.arange(0, 64)
    src = X.to(tl.pointer_type(tl.uint32)) + r[:, None] * 384 + c[None, :]
    a, b = _pair(src, MODE)
    d, e = _pair(src + 64, MODE)
    f, g = _pair(src + 128, MODE)
    h = tl.maximum(tl.maximum(tl.abs(a), tl.abs(b)), tl.maximum(tl.abs(d), tl.abs(e)))
    peak = tl.max(tl.maximum(h, tl.maximum(tl.abs(f), tl.abs(g))), 1) * (1.0 / 127.0)
    dest = Q.to(tl.pointer_type(tl.uint16)) + r[:, None] * 192 + c[None, :]
    _swiglu_store_pair(dest, a, b, peak[:, None])
    _swiglu_store_pair(dest + 64, d, e, peak[:, None])
    _swiglu_store_pair(dest + 128, f, g, peak[:, None])
    tl.store(S + r[:, None] + c[None, :], peak[:, None], c[None, :] == 0)


def standalone(x, mode):
    if not mode:
        return m.swiglu_int8(x)
    assert x.shape == (65536, 768) and x.dtype == torch.bfloat16 and x.is_contiguous()
    q = torch.empty((65536, 384), device=x.device, dtype=torch.int8)
    s = torch.empty(65536, device=x.device, dtype=torch.float32)
    _standalone[(32768,)](x, q, s, mode, num_warps=2, enable_fp_fusion=False)
    return q, s


def matched(c, variant, gate_mode=0):
    old = m.frozen(c)
    vendor = m.vendor(c)
    gp = down_store.split(c.counts, 256)
    dp = gp if variant == "dual_square" else down_store.split(c.counts, 128)

    def produce():
        return dev.activation(
            c,
            c.ec,
            c.es,
            c.counts,
            torch.bfloat16,
            variant,
            plan=gp,
            gate_mode=gate_mode,
        )

    def consume(q, s):
        # Reuse the real X4 Down tile over all columns, without TP communication.
        if variant == "dual_square":
            y = torch.empty(
                (q.shape[0], c.w2_weight.shape[1]),
                device=q.device,
                dtype=torch.bfloat16,
            )
            width = y.shape[1]
            assert width == 2048
            tp_concurrent._tp_first[(dp[-1].numel() * (width // 256),)](
                q,
                c.w2_weight,
                s,
                c.w2_weight_scale,
                c.routes,
                y,
                *dp,
                width,
                num_warps=16,
                num_stages=2,
                enable_fp_fusion=False,
            )
            return y
        return dev.project_down(
            c, q, s, c.routes, c.counts, torch.bfloat16, variant, plan=dp
        )

    def prepared():
        return m.reduce(c, consume(*produce()))

    def physical():
        q, s = dev.activation(
            c, c.ec, c.es, c.counts, torch.bfloat16, variant, gate_mode=gate_mode
        )
        y = dev.project_down(c, q, s, c.routes, c.counts, torch.bfloat16, variant)
        return m.reduce(c, y)

    def dynamic():
        return pipeline.invoke(c, variant, gate_mode=gate_mode)

    q, s = produce()
    target = ref.quant(ref.activate(c.g)) if gate_mode else (c.q, c.s)
    for sub in ((q, s), standalone(c.g, gate_mode)):
        assert all(torch.equal(x, y) for x, y in zip(sub, target))
    y = m.down(c, *target)
    assert torch.equal(consume(q, s), y)
    target_out = m.reduce(c, y)
    assert all(torch.equal(fn(), target_out) for fn in (physical, prepared, dynamic))
    # A fused producer cannot separately expose a Gate or activation latency.
    # These two independent measurements are the existing unfused ABI only.
    forms = dict(
        swiglu=lambda: standalone(c.g, gate_mode),
        down=lambda: consume(*target),
        gate_act=produce,
        act_down=lambda: consume(*standalone(c.g, gate_mode)),
        sorted=prepared,
        # The production post-TopK boundary requires the second TP die.
    )
    out = {}
    for name in (
        "gate",
        "swiglu",
        "down",
        "gate_act",
        "act_down",
        "sorted",
        "reduce",
        "post_topk",
        "sorted_and_plan",
    ):
        block = {}
        if "fp_" + name in vendor:
            block["vendor_fp16"] = vendor["fp_" + name]
        if name in old:
            block["frozen"] = old[name]
        if name in forms:
            block[variant] = forms[name]
        out[name] = block
    return out


def main():
    p = m.arguments()
    p.add_argument("--gate-mode", type=int, choices=[0, 1, 2], default=2)
    p.add_argument("--variant", default="dual_square")
    args = p.parse_args()
    rows = []
    for ci in args.chunks.split(","):
        c = m.setup(m.prepare(m.load(args.rank, int(ci))))
        row = m.describe(c)
        row["bench"] = {}
        row["gate_mode"] = args.gate_mode
        for name, forms in matched(c, args.variant, args.gate_mode).items():
            b = m.paired(forms, args.repeats, args.inner)
            row["bench"][name] = b
            print(
                "RESULT",
                c.rank,
                c.layer,
                name,
                {k: round(v["ms"], 6) for k, v in b.items()},
            )
        rows.append(row)
        m.dump(rows)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
