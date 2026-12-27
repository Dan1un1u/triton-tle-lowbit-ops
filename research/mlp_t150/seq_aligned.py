"""Graph-interleaved matched local benchmarks for a token-owned MoE partition.

One die, full 768-wide FFN and 32,768 routed rows, the same logical shapes for
both arms. Weights, input scales and route metadata are already available.
The physical 2 x 384 layout is only used inside low-bit SwiGLU -> Down.
The FP16 path uses the installed vendor library, including scatter and merge.
The combined Gate+act boundaries are measured directly, not by summing kernels.
"""

import torch
import triton
import triton.language as tl

import micro as m
import aligned_bench as ab
import seq_tiles_test as tt
import seq_path
import seq_down as sd
import seq_pack
import seq_joint as sj
import mlp_kernels as mk
from portable.swiglu import _swiglu_store_pair


@triton.jit
def _half_pair(ptr):
    x, y = mk._two_bf16(ptr)
    u, v = mk._two_bf16(ptr + 384)
    return ab._act(x, u, 2), ab._act(y, v, 2)


@triton.jit
def _two_parts(G, Q, S):
    r = tl.program_id(0) * 2 + tl.arange(0, 2)
    c = tl.arange(0, 64)
    p = (
        G.to(tl.pointer_type(tl.uint32))
        + (r % 32768)[:, None] * 768
        + (r // 32768)[:, None] * 192
        + c[None, :]
    )
    x0, x1 = _half_pair(p)
    y0, y1 = _half_pair(p + 64)
    z0, z1 = _half_pair(p + 128)
    hi = tl.maximum(
        tl.maximum(tl.abs(x0), tl.abs(x1)), tl.maximum(tl.abs(y0), tl.abs(y1))
    )
    s = tl.max(tl.maximum(hi, tl.maximum(tl.abs(z0), tl.abs(z1))), 1) * (1.0 / 127.0)
    t = Q.to(tl.pointer_type(tl.uint16)) + r[:, None] * 192 + c[None, :]
    _swiglu_store_pair(t, x0, x1, s[:, None])
    _swiglu_store_pair(t + 64, y0, y1, s[:, None])
    _swiglu_store_pair(t + 128, z0, z1, s[:, None])
    tl.store(S + r, s)


def activate(gate):
    assert gate.shape == (32768, 1536) and gate.is_contiguous()
    q = torch.empty((65536, 384), device=gate.device, dtype=torch.int8)
    s = torch.empty(65536, device=gate.device, dtype=torch.float32)
    _two_parts[(32768,)](gate, q, s, num_warps=2, enable_fp_fusion=False)
    return q, s


def pair(a, b):
    x, y = a.chunk(2, 1)
    u, v = b.chunk(2, 1)
    return torch.cat([x, u, y, v], dim=1)


def cases(c, row, legacy=False):
    from seq_act import swiglu

    low_act = activate if legacy else swiglu
    row["activation"] = "initial" if legacy else "paired_lane"
    w13 = pair(c.a[0], c.b[0])
    s13 = pair(c.a[1], c.b[1])
    assert torch.equal(c.a[3], c.b[3])
    w2 = torch.cat([c.a[2], c.b[2]], dim=2)
    _, _, sizes, _ = m.ixf.moe_compute_token_index(c.ids.contiguous(), 128)
    sizes = sizes.cpu()
    assert sizes.view(-1).tolist() == c.sizes.view(-1).tolist()
    assert c.ix.numel() == 32768 and c.ix.is_contiguous()
    x = (c.x.float() * c.s.view(-1, 1).float()).half()
    w = (w13.float() * s13.view(128, 1536, 1).float()).half()
    d = (w2.float() * c.a[3].view(128, 2048, 1).float()).half()
    vendor = m.ixf.moe_w16a16_group_gemm

    def fp_gate():
        return vendor(x, w, torch.float16, sizes, format="TN")

    def fp_down(z):
        return vendor(z, d, torch.float16, sizes, dst_to_src=c.ix, format="TN")

    act = m.ixf.silu_and_mul

    def fp_merge(z):
        return m.ixf.moe_output_reduce_sum(
            input=z.view(4096, 8, 2048),
            topk_weight=c.w.view(4096, 8),
            scaling_factor=1.0,
        )

    def gate():
        t = m.tm
        return t.blocked_expert_gemm(
            c.x,
            w13,
            c.s,
            s13,
            c.gp[:2],
            output_dtype=torch.bfloat16,
            block_shape=t.PREFILL_GATE_BLOCK_SHAPE,
            num_stages=t.PREFILL_GATE_STAGES,
            num_warps=t.PREFILL_GATE_WARPS,
            read_full_tiles=True,
            direct_tile_lookup=True,
            short_m=128,
        )

    def down(q, s):
        return sj.launch(c, (q, s), (128, 256, 64, 8, 2, 4))

    def merge(y):
        z = torch.empty((4096, 2048), dtype=torch.bfloat16, device=y.device)
        sd._pair_reduce[(16384,)](
            y, c.w, z, 16, 32, True, False, num_warps=4, enable_fp_fusion=False
        )
        return z

    def sorted_compute():
        return merge(seq_path.core(c.x, c.s, c.ix, c.gp, c.dp, c.a, c.b, late=True))

    def fused():
        return seq_pack.gate(c, (c.x, c.s), (c.a[0], c.b[0]), (0, 0, 0), quant=True)

    gx = gate()
    fg = fp_gate()
    assert gx.shape == fg.shape == (32768, 1536)
    for q, s in (low_act(gx), fused()):
        assert torch.equal(c.q, q) and torch.equal(c.t, s)
    h = act(fg)
    y = fp_down(h)
    z = down(c.q, c.t)
    assert y.shape == z.shape == (32768, 2048)
    assert torch.equal(merge(z), sorted_compute())
    assert torch.isfinite(fp_merge(y)).all()
    # Check vendor destination ordering on the full input, not just the size.
    raw = vendor(h, d, torch.float16, sizes, format="TN")
    assert torch.equal(raw, y[c.ix.long()])
    row["fp16_shapes"] = [list(t.shape) for t in (x, w, d, fg, h, y)]
    row["class"] = str(sizes.dtype)
    fp = dict(
        gate=fp_gate,
        swiglu=lambda: act(fg),
        down=lambda: fp_down(h),
        merge=lambda: fp_merge(y),
        gate_act=lambda: act(fp_gate()),
        act_down=lambda: fp_down(act(fg)),
        sorted=lambda: fp_merge(fp_down(act(fp_gate()))),
    )
    ours = dict(
        gate=gate,
        swiglu=lambda: low_act(gx),
        down=lambda: down(c.q, c.t),
        merge=lambda: merge(z),
        gate_act=fused,
        act_down=lambda: down(*low_act(gx)),
        sorted=sorted_compute,
    )
    return {k: dict(fp16=fp[k], late=ours[k]) for k in fp}


if __name__ == "__main__":
    parser = m.arguments()
    parser.add_argument("--legacy", action="store_true")
    a = parser.parse_args()
    rows = []
    with torch.inference_mode():
        for ch in map(int, a.chunks.split(",")):
            c = tt.case(a.rank, ch)
            row = tt.sample(c)
            for name, ops in cases(c, row, a.legacy).items():
                b = m.paired(ops, a.repeats, a.inner)
                row["bench"][name] = b
                print(
                    "ALIGNED",
                    a.rank,
                    c.layer,
                    name,
                    b["fp16"]["ms"] / b["late"]["ms"],
                    flush=True,
                )
            rows.append(row)
            m.dump(rows)
