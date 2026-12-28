"""M78: paired Down projection and real P2P transport with protected FP16 staging.

Each solution is compared against the same exact INT8 dots and its own PyTorch
epilogue. Full independent requantization from the original inputs is conducted
separately in seq_panel. The phase under test starts with quantized activations.
"""

from datetime import timedelta
from pathlib import Path
from functools import partial
import json
import torch
import torch.distributed as dist
from seq_interleave_test import prepare
from seg_tp import measure
from peer_combine import Pair
import seq_contiguous as cc
import seq_precision as sp
import seq_guard_reference as gr
import reference as ref
import seq_shard
import tp_reference
import micro as m


def ordered(y, w):
    r = y.view(4096, 8, 2048)
    v = torch.zeros((4096, 2048), device=y.device, dtype=torch.float32)
    for i in range(8):
        v = torch.addcmul(v, r[:, i].float(), w.view(4096, 8)[:, i, None])
    return v.bfloat16()


def truth(args, w):
    x, a, b, s, d, ids, ends, *_ = args
    u, v = torch.empty((2, 32768, 2048), dtype=torch.float32, device=x.device)
    common = torch.empty_like(u)
    start = 0
    for e, stop in enumerate(ends.tolist()):
        if stop <= start:
            continue
        for j, (out, weights) in enumerate(((u, a), (v, b))):
            subset = slice(start + j * 32768, stop + j * 32768)
            out[start:stop] = (
                ref.exact_dot(x[subset], weights[e]).float() * s[subset, None]
            )
        common[start:stop] = d[e].float().view(1, -1)
        start = stop
    assert start == 32768
    aux = torch.empty_like(u, dtype=torch.bfloat16)
    partial = []
    for v0 in (u, v):
        aux[ids.long()] = (v0 * common).bfloat16()
        partial.append(ordered(aux, w))
    frozen = seq_shard.gather((partial[0].float() + partial[1].float()).bfloat16())
    return frozen, (u, v), common


def test(rank, pair, c, opt):
    args, w, _ = prepare(c, rank)
    if opt.large:
        s = args[3].clone()
        # Stress the range guard with a 2^24 perturbation, shared within a route.
        # Exclude the BF16 staging controls because these are synthetic inputs.
        s[::4] *= 2.0**24
        s[1::4] *= 2.0 ** (-32)
        args = (*args[:3], s, *args[4:])
    peak = sp.verify_weight(args[4])
    frozen, parts, common = truth(args, w)
    ids = args[5].long()
    scales = args[3].reshape(2, -1).unbind()
    ops = {}
    data = {}
    infos = {}
    for mode in map(int, opt.modes.split(",")):
        for floor in (0, -80) if mode >= 6 else (0,):
            y, gain = gr.merge(parts, scales, common, mode, floor)
            tgt = torch.empty_like(y)
            tgt[ids] = y
            weights = w.clone()
            weights[ids] = w[ids] * gain
            target = ordered(tgt, weights)
            if mode >= 6:
                protected, ww = sp.rescale(args, w, floor)
                assert torch.equal(weights, ww)
                assert torch.equal(
                    protected[3].view(2, -1), args[3].view(2, -1) / gain[None, :]
                )
            packed = tp_reference.float_reference(target, 2, 32).bfloat16()
            key = str(mode) + ("n" if floor else "")
            cfg = (1536, 128, 16, 2, 0, 0)
            f = ops[key] = partial(cc.run, pair, args, w, cfg, math=mode, floor=floor)
            out, t = f(info=infos.setdefault(key, {}), retain=True)
            oracle = seq_shard.gather(packed)
            error = ref.compare(out, oracle)
            down = ref.compare(t, tgt)
            old = ref.compare(out, frozen)
            assert error < 0.01 and down < 0.01, (key, error, down)
            assert torch.equal(ordered(t, weights), target) or not torch.equal(t, tgt)
            data[key] = dict(
                l2=error,
                down=down,
                frozen=old,
                staging_peak=float(t.float().abs().max()),
                gain_min=float(gain.min()),
                gain_max=float(gain.max()),
                down_diff=int((t != tgt).sum()),
                output_diff=int((out != oracle).sum()),
            )
    timings = measure(ops, opt.repeats)
    print(
        "PREC",
        rank,
        c.chunk,
        c.scenario,
        peak,
        {k: round(v["ms"], 4) for k, v in timings.items()},
        flush=True,
    )
    return dict(
        rank=rank,
        chunk=c.chunk,
        layer=c.layer,
        scenario=c.scenario,
        large=opt.large,
        peak=peak,
        bench=timings,
        regs=infos,
        errors=data,
    )


def main(rank, a):
    torch.cuda.set_device(rank)
    torch.backends.cuda.matmul.allow_tf32 = False
    dist.init_process_group(
        "nccl",
        init_method="file:///reports/dual.init",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=240),
    )
    try:
        pair = Pair()
        rows = []
        for ch in map(int, a.chunks.split(",")):
            for scenario in a.scenarios.split(","):
                rows.append(test(rank, pair, m.load(rank, ch, scenario), a))
            Path(f"/reports/rows{rank}.json").write_text(json.dumps(rows))
        pair.close()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    p = m.arguments()
    p.add_argument("--modes", default="4,5,6,7")
    p.add_argument("--large", action="store_true")
    torch.multiprocessing.spawn(main, args=(p.parse_args(),), nprocs=2, join=True)
