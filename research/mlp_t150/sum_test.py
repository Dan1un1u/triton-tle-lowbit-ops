"""Infer the effective arithmetic in the Decode and Prefill reductions."""

from pathlib import Path
from collections import Counter
import re
import json
import torch
import triton
import triton.language as tl
from ixformer.inference import functions as ixf
import decode_packet as dp
import micro as m
from sum_contract import host_sums
from tp_codec import _local


@triton.jit
def _batched(X, W, Out):
    idx = (
        tl.program_id(0) * 512
        + tl.arange(0, 16)[:, None] * 32
        + tl.arange(0, 32)[None, :]
    )
    tl.store(Out + idx, _local(X, W, idx, 16, 32, True))


@triton.jit
def _single(X, W, Y):
    i = tl.program_id(0) // 32
    j = tl.program_id(0) % 32
    cols = j * 64 + tl.arange(0, 64)
    tl.store(
        Y + i * 2048 + cols, dp._local_eight(X + i * 8 * 2048, W + i * 8, cols, 64)
    )


def ops(obj):
    ir = obj.asm["llir"]
    return dict(
        mul=len(re.findall(r"\bfmul\b", ir)),
        add=len(re.findall(r"\bfadd\b", ir)),
        fma=len(re.findall(r"fma|fmuladd", ir)),
        flags=dict(Counter(re.findall(r"f(?:mul|add) ([a-z]+) float", ir))),
        regs=obj.n_regs,
        spills=obj.n_spills,
    )


def probe(x, w):
    n = x.numel() // (2048 * 8)
    assert n >= 1 and w.numel() == n * 8
    gold = host_sums(x, w)
    f = ixf.moe_output_reduce_sum(
        input=x.reshape(n, 8, 2048), topk_weight=w, scaling_factor=1.0
    )
    results = dict(vendor=f.cpu())
    meta = {}
    for name in ("packet", "packed"):
        for fuse in [False, True]:
            y = torch.empty_like(f)
            key = name + str(int(fuse))
            if name == "packet":
                obj = _single[(n * 32,)](x, w, y, num_warps=1, enable_fp_fusion=fuse)
            else:
                obj = _batched[(n * 4,)](x, w, y, num_warps=4, enable_fp_fusion=fuse)
            meta[key] = ops(obj)
            results[key] = y.cpu()
    # Direct call of the exact launch in the diagnostics for a row subset.
    results["actual"] = torch.cat(
        [dp.local(t, v) for t, v in zip(x.view(-1, 8, 2048)[:32], w[:32])]
    ).cpu()
    assert torch.equal(results["actual"], results["packet0"][: len(results["actual"])])
    result = {}
    for op, z in results.items():
        result[op] = {
            k: int((z != v[: len(z)]).sum())
            for k, v in {**gold, "vendor": results["vendor"]}.items()
        }
    return dict(n=n * 2048, mismatch=result, meta=meta)


def main():
    a = m.arguments().parse_args()
    torch.manual_seed(74 + a.rank)
    torch.set_num_threads(2)
    out = {}
    for group in ("synthetic", "real"):
        if group == "real":
            c = m.setup(m.prepare(m.load(a.rank, 3)))
            x = c.y[: 4096 * 8]
            w = c.weights[:4096]
        else:
            x = torch.randn(4096 * 8, 2048, device="cuda").bfloat16()
            w = torch.softmax(torch.randn(4096, 8, device="cuda"), 1).contiguous()
        out[group] = probe(x, w)
        print("RESULT", group, out[group]["mismatch"], flush=True)
    Path("/reports/rows.json").write_text(json.dumps(out))


if __name__ == "__main__":
    with torch.inference_mode():
        main()
