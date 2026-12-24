"""One layer, prepared-input graph replay. No cache preparation or guard fallback timing."""

import json
from statistics import median

import torch

from head import Replay, once
from online import FROZEN_HASH, PLANS, OnlinePV, base, resolve
from transfer import inputs
from verify_online import reference


@torch.inference_mode()
def run(n, rank, layer, repeat=12):
    assert base._is_t150(torch.device("cuda")) and base.SOURCE_SHA256 == FROZEN_HASH
    with torch.cuda.stream(torch.cuda.Stream()):
        _, _, scale, codes, center, _ = inputs(n, rank, layer)
        tier = resolve("select", layer, n)
        plan = PLANS[tier]
        o = Replay(n, rank, layer)
        graphs = {}
        samples = {}
        holders = []
        for name in "ABCDEG":
            p = (
                plan
                if name in "ABC"
                else plan._replace(phase=int(name == "D"), debias=False)
            )
            y = torch.empty((8192, 16, 128), device="cuda", dtype=torch.bfloat16)
            bits = torch.full((256,), -1, device="cuda", dtype=torch.int8)
            op = OnlinePV(o, p)
            op.stage()
            args = list(op.args(bits, y))
            if name not in "AG":
                c = center if name != "B" else torch.zeros_like(center)
                residual = (
                    (codes - c)
                    .reshape(-1, 128, 2, 128)
                    .permute(0, 2, 3, 1)
                    .contiguous()
                )
                v = residual.clamp(-128, 127).to(torch.int8)
                op.edge.copy_(residual)
                args[4] = v
                args[5] = torch.stack((scale, c))
                args.append(True)
                op.sums.copy_(v.sum(-1, dtype=torch.int32) * 128)
                if p.debias:
                    offset = (torch.arange(128, device="cuda") * 5 % 16) * 16 - 120
                    op.sums.sub_(((v * offset).sum(-1).float() / 1024).round().int())
            cfg = op.config(args)
            kernel = op.launch(args, cfg)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                op.launch(args, cfg)
            holders.append((op, args, kernel))
            graph.replay()
            assert int(bits.abs().sum()) == 0
            graphs[name] = graph
            samples[name] = []
            print(
                json.dumps(
                    {"arm": name, "regs": kernel.n_regs, "spills": kernel.n_spills}
                )
            )
        for i in range(4 + repeat):
            for name in "ABCDEG" if i % 2 == 0 else "GEDCBA":
                t = once(graphs[name])
                if i >= 4:
                    samples[name].append(t)
        print(
            json.dumps(
                {
                    "n": n,
                    "rank": rank,
                    "layer": layer,
                    "tier": tier,
                    "ms": {k: median(v) for k, v in samples.items()},
                    "runs": samples,
                }
            )
        )
        for name, (op, args, kernel) in zip("ABCDEG", holders):
            graphs[name].replay()
            assert int(args[9].abs().sum()) == 0
            static = (codes, scale, args[5][1]) if name not in "AG" else None
            ref, ideal = reference(o, op.plan, static_v=static)
            y = args[10].float()
            err = float((y - ref).norm() / ref.norm())
            print(
                json.dumps(
                    {
                        "arm": name,
                        "contract": err,
                        "vs_ideal": float((y - ideal).norm() / ideal.norm()),
                    },
                    allow_nan=False,
                )
            )
            assert err < 0.01
