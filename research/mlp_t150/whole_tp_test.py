"""End-to-end expert replay after top-k on the same two real tensor-parallel ranks.

Inputs are token-major, with top-k already available but no routing plan.
Outputs include weighted combination and cross-rank reconstruction. The FP16
path uses ixFormer with checkpoint weights expanded to FP16 once before timing.
The timed path includes the host size vector required for variable expert work.
"""

import json
from datetime import timedelta
from pathlib import Path
import torch
import torch.distributed as dist
import micro as m
import candidate
import owner_split
from peer_combine import Pair
from seg_tp import measure, diagnose
import seq_path
import tp_concurrent
import tp_modes


def add(x):
    dist.all_reduce(x)
    return x


def trial(c, pair, options):
    rank = pair.rank
    ids = c.ids
    w = c.weights
    device = c.codes.device
    # Original two-rank input and eight routes, independent of output format.
    assert all(t.is_contiguous() for t in (c.codes, c.scales, ids, w))
    for t in (c.codes, c.scales, ids, w):
        y = t.clone()
        dist.broadcast(y, src=0)
        assert torch.equal(y, t)
    m.prepare(c)
    x = (c.codes.float() * c.scales.float().view(-1, 1)).half()
    wu = (c.w13_weight.float() * c.w13_weight_scale.float().view(128, 768, 1)).half()
    wd = (c.w2_weight.float() * c.w2_weight_scale.float().view(128, 2048, 1)).half()
    local = slice(4096 * rank, 4096 * (rank + 1))
    gate_indices = torch.arange(128, dtype=torch.int32, device=device)
    seq_path.mirror.clear()
    left, right = seq_path.buffers(c, 0, rank, dist.group.WORLD)
    parts = left, right
    assert torch.equal(left[3], right[3])

    def fp(dynamic=True):
        # Even the supplemental cached-size version computes destinations and
        # expands tokens during timing. The only difference is the host sizes.
        inv, idx, sizes, _ = m.ixf.moe_compute_token_index(ids, 128)
        expanded = m.ixf.moe_expand_input(x, idx, 65536, 8, inv)
        rows = sizes.cpu() if dynamic else c.sizes
        g = m.ixf.moe_w16a16_group_gemm(expanded, wu, torch.float16, rows, format="TN")
        h = m.ixf.silu_and_mul(g)
        z = m.ixf.moe_w16a16_group_gemm(
            h, wd, torch.float16, rows, dst_to_src=idx, format="TN"
        )
        return add(m.reduce(c, z))

    def frozen():
        return add(m.chain(c))

    def columns():
        p = candidate.products(
            c,
            c.codes,
            c.scales,
            ids,
            None,
            torch.bfloat16,
            "dual_square",
            gate_mode=2,
            columns=True,
        )
        return tp_concurrent.run(pair, p.args, w, tp_modes.COLUMNS["cols3"])

    def wide():
        q, s, route, dp = owner_split.run(
            pair,
            c.codes,
            c.scales,
            ids[local],
            parts[rank],
            parts[1 - rank],
            gate_indices,
            tp_modes.gate_policy("seq48wide"),
            False,
        )
        p = seq_path.DownInputs((q, left[2], right[2], s, left[3], route, *dp), None)
        return p.run(pair, w[local], "seq48wide")

    fp_input = m.ixf.moe_expand_input(x, c.ix, 65536, 8, c.inv)
    ref_input = x[c.routes.long() // 8]
    assert (
        torch.isfinite(x).all()
        and torch.isfinite(wu).all()
        and torch.isfinite(wd).all()
    )
    assert torch.equal(fp_input, ref_input), (
        (fp_input.shape, fp_input.dtype),
        (ref_input.shape, ref_input.dtype),
        (fp_input.view_as(ref_input) != ref_input).sum().item(),
    )
    ops = {
        "vendor_fp16": fp,
        "vendor_known_counts": lambda: fp(False),
        "frozen": frozen,
        "cols3": columns,
        "seq48wide": wide,
    }
    want = {k: op() for k, op in ops.items()}
    assert torch.equal(want["vendor_fp16"], want["vendor_known_counts"])
    drift = {}
    for key, y in want.items():
        assert y.shape == (8192, 2048) and torch.isfinite(y).all()
        ref = y.clone()
        dist.broadcast(ref, src=0)
        assert torch.equal(y, ref)
        if key in ("cols3", "seq48wide"):
            base = want["frozen"].float()
            u = (y.float() - base).norm(dim=-1)
            v = base.norm(dim=-1)
            drift[key] = dict(
                l2=float((u.norm() / v.norm().clamp_min(1e-25)).item()),
                token=float((u / v.clamp_min(1e-25)).max().item()),
            )
            assert drift[key]["l2"] < 0.01 or c.scenario != "real"
    bench = measure(ops, options.repeats)
    for key, op in ops.items():
        assert torch.equal(op(), want[key]), key
    row = dict(
        chunk=c.chunk,
        layer=c.layer,
        rank=rank,
        scenario=c.scenario,
        bench=bench,
        drift=drift,
        token_pairs=8192,
        checks=True,
    )
    if options.trace:
        row["trace"] = {k: diagnose(rank, op, k) for k, op in ops.items()}
    print(
        "WHOLE",
        rank,
        c.chunk,
        {key: round(v["ms"], 5) for key, v in bench.items()},
        flush=True,
    )
    return row


def main(rank, a):
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl",
        init_method="file:///reports/all-experts.init",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=300),
    )
    try:
        pair = Pair()
        rows = []
        for ch in map(int, a.chunks.split(",")):
            for case in a.scenarios.split(","):
                rows.append(trial(m.load(rank, ch, case), pair, a))
                Path(f"/reports/rows{rank}.json").write_text(
                    json.dumps(rows, allow_nan=False)
                )
        pair.close()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    p = m.arguments()
    p.add_argument("--trace", action="store_true")
    torch.multiprocessing.spawn(main, args=(p.parse_args(),), nprocs=2, join=True)
