"""Separate measurement of a non-fused ABI, including quantized Down data."""

from functools import partial
import torch
import micro as m
import seq_aligned as sa
import seq_act as act
import seq_tiles_test as tt
import reference as ref
import seq_joint as sj
from qwen3_int8 import t150_moe as tm


def gate(c):
    return tm.blocked_expert_gemm(
        c.x,
        sa.pair(c.a[0], c.b[0]),
        c.s,
        sa.pair(c.a[1], c.b[1]),
        c.gp[:2],
        output_dtype=torch.bfloat16,
        block_shape=tm.PREFILL_GATE_BLOCK_SHAPE,
        num_stages=tm.PREFILL_GATE_STAGES,
        num_warps=tm.PREFILL_GATE_WARPS,
        read_full_tiles=True,
        direct_tile_lookup=True,
        short_m=128,
    )


def trial(c, a):
    x = gate(c)
    p, q, u, v = x.chunk(4, dim=1)
    mat = torch.cat([torch.cat([p, u], dim=1), torch.cat([q, v], dim=1)], dim=0)
    gold = ref.quant(ref.activate(mat))
    assert all(torch.equal(t, y) for t, y in zip(gold, (c.q, c.t)))
    fx = x.half()
    row = tt.sample(c)
    jobs = {
        "v_fp16": partial(m.ixf.silu_and_mul, fx),
        "control": partial(sa.activate, x),
        "layout_oracle": partial(sa.ab.standalone, mat, 2),
    }
    specs = [(n, 1, k, s, n) for n in (1, 2, 4, 8) for k in (0, 3) for s in (0, 1)]
    specs.extend([(2, q, 1, 1, 2) for q in (2, 8, 32, 128, 512)])
    specs.extend([(n, 1, 2, 1, n) for n in (1, 2, 4)])
    specs.extend([(n, 1, 3, 1, n // 2) for n in (2, 4, 8)])
    if a.specs:
        specs = [tuple(map(int, q.split("x"))) for q in a.specs.split(",")]
    for spec in specs:
        key = "x".join(map(str, spec))
        info = row["resource"][key] = {}
        test = act.run(x, spec, info)
        assert all(torch.equal(y, t) for y, t in zip(gold, test)), spec
        jobs[key] = partial(act.run, x, spec)
    if a.counters:
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        for k, f in jobs.items():
            f()
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
        return row
    # The CoreX expandable allocator reserves a large virtual segment per graph.
    # Keep repeated references in every rotation instead of pinning 30 graphs.
    controls = ["v_fp16", "control", "layout_oracle"]
    opts = [name for name in jobs if name not in controls]
    row["batches"] = []
    for i in range(0, len(opts), 6):
        keys = controls + opts[i : i + 6]
        batch = m.paired({key: jobs[key] for key in keys}, a.repeats)
        row["batches"].append(batch)
        row["bench"].update(batch)
        torch.cuda.empty_cache()
    if a.follow:
        assert len(opts) <= 6

        def end(fn):
            return sj.launch(c, fn(), (128, 256, 64, 8, 2, 4))

        row["act_down"] = m.paired(
            {
                name: partial(end, f)
                for name, f in jobs.items()
                if name not in ("v_fp16", "layout_oracle")
            },
            a.repeats,
        )
    print(
        "ACT",
        c.layer,
        c.rank,
        sorted([(round(y["ms"], 5), k) for k, y in row["bench"].items()])[:5],
        flush=True,
    )
    return row


if __name__ == "__main__":
    p = m.arguments()
    p.add_argument("--specs")
    p.add_argument("--counters", action="store_true")
    p.add_argument("--follow", action="store_true")
    a = p.parse_args()
    rows = []
    with torch.inference_mode():
        for ch in map(int, a.chunks.split(",")):
            rows.append(trial(tt.case(a.rank, ch), a))
            m.dump(rows)
