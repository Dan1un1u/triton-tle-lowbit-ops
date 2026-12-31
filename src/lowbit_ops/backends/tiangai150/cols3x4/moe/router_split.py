"""Inspect the production 16-way BF16 GEMV accumulation order."""

import torch
import triton
import triton.language as tl
from triton.language.extra.corex import libdevice


@triton.jit
def _splits(X, W, Y, BN: tl.constexpr, BK: tl.constexpr, STRIDE: tl.constexpr):
    pid = tl.program_id(0)
    n = pid % (128 // BN) * BN + tl.arange(0, BN)
    s = pid // (128 // BN) % 16
    batch = pid // (16 * 128 // BN)
    k = tl.arange(0, BK)
    acc = tl.full((BN, 16), 0.0, tl.float32)
    for i in tl.static_range(128 // BK):
        if STRIDE:
            col = (s + 16 * i) * BK + k
        else:
            col = s * 128 + i * BK + k
        coeff = tl.load(W + n[:, None] * 2048 + col[None, :])
        x = tl.load(X + batch * 2048 + col)
        acc = tl.dot(
            coeff, tl.broadcast_to(x[:, None], BK, 16), acc, out_dtype=tl.float32
        )
    # Only column zero is used. All columns are mathematically identical.
    j = tl.arange(0, 16)
    tl.store(Y + batch * 2048 + s * 128 + n[:, None] + j[None, :], acc, j[None, :] == 0)


def partials(x, w, bn=16, bk=128, stride=False, warps=1):
    y = torch.empty((len(x), 16, 128), dtype=torch.float32, device=x.device)
    _splits[(len(x) * 16 * 128 // bn,)](
        x, w, y, bn, bk, stride, num_warps=warps, enable_fp_fusion=False
    )
    return y


@triton.jit
def _merge(S, Y, MODE: tl.constexpr):
    row = tl.program_id(0)
    j = tl.arange(0, 128)
    p = S + row * 2048 + j
    if MODE == 0:
        out = tl.load(p)
        for i in tl.static_range(1, 16):
            out += tl.load(p + i * 128)
    elif MODE == 1:
        out = tl.sum(tl.load(p[None, :] + tl.arange(0, 16)[:, None] * 128), 0)
    else:
        a = tl.load(p)
        b = tl.load(p + 128)
        c = tl.load(p + 256)
        d = tl.load(p + 384)
        for i in tl.static_range(1, 4):
            a += tl.load(p + i * 512)
            b += tl.load(p + i * 512 + 128)
            c += tl.load(p + i * 512 + 256)
            d += tl.load(p + i * 512 + 384)
        out = ((a + b) + c) + d
    tl.store(Y + row * 128 + j, out)


def finish(y, mode=0):
    res = torch.empty((len(y), 128), dtype=torch.bfloat16, device=y.device)
    _merge[(len(y),)](y, res, mode, num_warps=1, enable_fp_fusion=False)
    return res


@triton.jit
def _router_select(partials, logits, weights, indices):
    cols = tl.arange(0, 128)
    val = tl.load(partials + cols)
    for t in tl.static_range(1, 16):
        val += tl.load(partials + t * 128 + cols)
    saved = val.to(tl.bfloat16)
    tl.store(logits + cols, saved)
    v = saved.to(tl.float32)
    x = libdevice.exp(v - tl.max(v, 0))
    lo, hi = tl.split(tl.reshape(x, (64, 2)))
    a, c = tl.split(tl.reshape(lo, (32, 2)))
    b, d = tl.split(tl.reshape(hi, (32, 2)))
    score = x * (1.0 / tl.sum(((a + b) + c) + d, 0))
    out = tl.arange(0, 8)
    vals = tl.full((8,), 0.0, tl.float32)
    ids = tl.full((8,), 0, tl.int32)
    key = score.to(tl.int32, bitcast=True).to(tl.int64) * 128 + (127 - cols).to(
        tl.int64
    )
    for j in tl.static_range(8):
        m = tl.max(key, 0)
        index = 127 - (m.to(tl.int32) & 127)
        maximum = (m >> 7).to(tl.int32).to(tl.float32, bitcast=True)
        vals = tl.where(out == j, maximum, vals)
        ids = tl.where(out == j, index, ids)
        key = tl.where(cols == index, -1, key)
    tl.store(weights + out, vals / tl.sum(vals, 0))
    tl.store(indices + out, ids)


def combined(x, w, settings=(16, 128, False, 1)):
    assert (
        x.shape == (1, 2048)
        and w.shape == (128, 2048)
        and w.is_contiguous()
        and x.is_contiguous()
    )
    assert x.dtype == w.dtype == torch.bfloat16
    partial = partials(x, w, *settings)
    logits = torch.empty((1, 128), device=x.device, dtype=x.dtype)
    top = torch.empty((1, 8), device=x.device, dtype=torch.float32)
    ids = torch.empty_like(top, dtype=torch.int32)
    _router_select[(1,)](partial, logits, top, ids, num_warps=1, enable_fp_fusion=False)
    return logits, top, ids


# One in-flight tensor per TP process, used only while constructing the graph.
pending = None


def require_empty():
    if pending is not None:
        raise RuntimeError("routing tuple was not consumed by the intended router")


def install(window=False, local_rank=None):
    selected = combined
    if window:
        import top8

        selected = top8.combined
    from vllm.model_executor.models.qwen3_moe import Qwen3MoeSparseMoeBlock
    from vllm_fl.ops.fused_moe import router

    original = router.fused_topk
    init = Qwen3MoeSparseMoeBlock.__init__

    def set_gate(self, *args, **kwargs):
        init(self, *args, **kwargs)
        gate = self.gate
        forward = gate.forward

        def project(x):
            global pending
            if local_rank is not None and x.shape == (8192, 2048):
                rank = local_rank()
                if rank is not None:
                    require_empty()
                    assert rank in (0, 1) and gate.bias is None and gate.return_bias
                    logits, bias = forward(x.narrow(0, rank * 4096, 4096))
                    assert logits.shape == (4096, 128) and bias is None
                    assert logits.dtype == torch.bfloat16
                    from decode_routing import matched

                    w, ids = matched(logits, 2)
                    pending = logits, w, ids
                    return logits, None
            if x.shape != (1, 2048):
                return forward(x)
            require_empty()
            if gate.bias is not None or not gate.return_bias:
                raise ValueError("unexpected routing ABI")
            logits, w, ids = selected(x, gate.weight)
            pending = logits, w, ids
            return logits, None

        gate.forward = project

    def routed(hidden_states, gating_output, topk, renormalize, indices_type=None):
        global pending
        if pending is not None and pending[0].shape == (4096, 128):
            if (
                gating_output.shape != (4096, 128)
                or hidden_states.shape != (8192, 2048)
                or local_rank is None
                or local_rank() not in (0, 1)
            ):
                raise RuntimeError("wrong sequence owner for local routing")
        elif gating_output.shape != (1, 128):
            return original(
                hidden_states, gating_output, topk, renormalize, indices_type
            )
        if (
            not renormalize
            or topk != 8
            or indices_type not in (torch.int32, None)
            or pending is None
            or pending[0].data_ptr() != gating_output.data_ptr()
        ):
            raise RuntimeError("the split router did not feed this top-eight selector")
        _, w, ids = pending
        pending = None
        return w, ids, torch.empty_like(ids)

    Qwen3MoeSparseMoeBlock.__init__ = set_gate
    router.fused_topk = routed
