"""Both TP ranks, complete routed tensors, independent PyTorch quantizers.

Diagnostics only. The frozen route permutation and candidate permutation may
differ. Compare in the same logical order; do not reorder the actual reduction.
"""

from datetime import timedelta
import json
from pathlib import Path
import torch
import torch.distributed as dist
import candidate
import micro as m
import reference as ref
import tp_modes
import tp_codec
import tp_float
import tp_precision
import tp_reference
from seg_tp import allreduce


def error(x, y):
    assert x.shape == y.shape and torch.isfinite(x).all() and torch.isfinite(y).all()
    numerator = (x.float() - y.float()).norm(dim=-1)
    denom = y.float().norm(dim=-1)
    assert not ((denom == 0) & (numerator != 0)).any()
    row = numerator / denom.clamp_min(1e-30)
    return dict(
        l2=ref.compare(x, y),
        worst=float(row.max()),
        row=int(row.argmax()),
        mismatch=int((x != y).sum()),
    )


def transfer(x):
    return allreduce(x.clone())


def test(c, args):
    inv, routes, counts, x, xs, q, s, y = candidate.products(
        c,
        c.codes,
        c.scales,
        c.ids,
        m.ixf.moe_compute_token_index,
        torch.bfloat16,
        args.variant,
        debug=True,
        gate_mode=args.gate_mode,
    )
    idx = inv.reshape(-1)[c.routes.long()].long()
    assert torch.equal(routes[idx].long(), c.routes.long())
    assert torch.equal(counts.flatten(), c.counts.flatten())
    assert torch.equal(x[idx], c.ec) and torch.equal(xs[idx].flatten(), c.es.flatten())
    sq = q[idx]
    ss = s[idx].flatten()
    local = m.reduce(c, y)
    reference = []
    check = ref.verify(c, variant=(sq, ss, y, local), fail=False, sink=reference.append)
    check.pop("expert_l2")
    out = dict(
        rank=c.rank,
        chunk=c.chunk,
        layer=c.layer,
        scenario=c.scenario,
        empty=int((counts == 0).sum()),
        max_count=int(counts.max()),
        impl=check,
        drift=dict(
            q_mismatch=int((sq != c.q).sum()),
            s_mismatch=int((ss != c.s.flatten()).sum()),
            down=error(y, c.y),
            local=error(local, c.out),
        ),
        tp={},
    )
    base = transfer(c.out)
    uncompressed = transfer(local)
    for mode in args.modes.split(","):
        if mode == "none":
            actual = uncompressed

            def endpoint(value):
                return transfer(value)
        elif mode == tp_modes.STRIPED:
            assert args.variant == "dual_square"
            import stripe

            special = candidate.products(
                c,
                c.codes,
                c.scales,
                c.ids,
                m.ixf.moe_compute_token_index,
                torch.bfloat16,
                args.variant,
                gate_mode=args.gate_mode,
                striped=True,
            )
            assert torch.equal(stripe.restore(special, None, 256, 6), y)
            layout = stripe.encode(special, c.weights, None, 256, 6)
            assert torch.equal(layout, tp_float.send(y, c.weights, 2, 32))
            actual = tp_float.receive(layout, transfer(layout), 2, 32)

            def endpoint(value):
                return allreduce(tp_reference.float_reference(value, 2, 32)).bfloat16()
        elif mode == tp_modes.NINE:
            import tp_nine

            actual = tp_nine.run(y, c.weights, 32, transfer)

            def endpoint(value):
                return allreduce(tp_nine.reference(value, 32)).bfloat16()
        elif mode in tp_modes.FLOAT:
            bits, g = tp_modes.FLOAT[mode]
            actual = tp_float.run(y, c.weights, bits, g, transfer)

            def endpoint(value):
                return allreduce(
                    tp_reference.float_reference(value, bits, g)
                ).bfloat16()
        elif mode in tp_modes.BITPLANE:
            bits, g, sb = tp_modes.BITPLANE[mode]
            actual = tp_precision.run(y, c.weights, bits, g, sb, transfer)

            def endpoint(value):
                term, clipped = tp_reference.reference(value, bits, g, sb)
                assert clipped == 0
                return (allreduce(term) * (1.0 / ((1 << (bits - 1)) - 1))).bfloat16()
        else:
            raise ValueError(mode)
        disagree = int((transfer(actual.float()) != actual.float() * 2).sum())
        row = out["tp"][mode] = dict(
            torch_chain=error(actual, endpoint(reference[0])),
            torch_local=error(actual, endpoint(local)),
            frozen=error(actual, base),
            uncompressed=error(actual, uncompressed),
            disagree=disagree,
        )
        row["pass_impl"] = bool(
            check["pass_all"]
            and row["torch_chain"]["l2"] < 0.01
            and row["torch_local"]["mismatch"] == 0
            and disagree == 0
        )
        row["pass_algorithm"] = row["frozen"]["l2"] < 0.01
        print(
            c.rank,
            c.chunk,
            c.scenario,
            mode,
            row["pass_impl"],
            row["pass_algorithm"],
            row["frozen"]["l2"],
            row["frozen"]["worst"],
            flush=True,
        )
    return out


def worker(rank, args):
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl",
        init_method="file:///reports/pair.init",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=180),
    )
    rows = []
    try:
        tp_codec.check_bytes(rank, torch.device("cuda", rank), transfer)
        for case in args.scenarios.split(","):
            for k in args.chunks.split(","):
                c = m.setup(m.prepare(m.load(rank, int(k), case)))
                rows.append(test(c, args))
                del c
                Path(f"/reports/rows{rank}.json").write_text(
                    json.dumps(rows, allow_nan=False)
                )
        assert all(t["pass_impl"] for r in rows for t in r["tp"].values())
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    p = m.arguments()
    p.add_argument("--variant", default="dual_plan")
    p.add_argument("--gate-mode", type=int, default=2, choices=[0, 1, 2])
    p.add_argument("--modes", default="none,q9g16,e2g32,e3g512")
    torch.multiprocessing.spawn(worker, args=(p.parse_args(),), nprocs=2, join=True)
