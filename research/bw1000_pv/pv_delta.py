"""On the same post-Softmax inputs distinguish rounding P, V, clipping, and their interaction.

Use group masks from the exact causal protection rule. Retain complete per-head
energies; these terms are vectors and their L2 norms are not an additive split.
"""
import argparse
import json
from pathlib import Path

import torch

from fixtures import request
import pv_stage as stage
from pv_ref import reference, per_head


class Delta:
    def __init__(self):
        self.parts = {}
        self.covered = 0
        self.active = 0
        self.nzero = 0

    def __call__(self, inner, codes, step_p, offset, quant, step, mass, left, right,
                 cuts, isolated):
        p = inner.reshape(4, 1024, -1)
        code = codes.view_as(inner)
        dq = (code * step_p).view_as(p)
        v = offset[:, left:right]
        w = quant[:, left:right]
        # Inactive INT8 regions have exactly zero contribution to these
        # contrasts. Their floating roundoff is kept as a separate residual.
        mask = torch.ones((4, right-left), device=p.device, dtype=torch.bool)
        for h, cut in cuts:
            if cut < right:
                mask[h, cut-left:cut-left+128 if isolated else right-left] = False
        self.covered += mask.numel()
        self.active += mask.sum()
        active = mask[:, None, :]
        residual = (dq - p).masked_fill_(~active, 0)
        truth = p.masked_fill(~active, 0)
        self.nzero += ((dq == 0) & (p > 0) & active).sum()
        rounding = v.round()-v
        clipping = w-v.round()
        def save(k, a, b):
            out = torch.bmm(a, b) / mass * step[:, None, :]
            self.parts.setdefault(k, []).append(out.view(4, 128, 8, 128).transpose(0, 1).reshape(128, 32, 128))
        save("p", residual, v)
        save("round_v", truth, rounding)
        save("clip_v", truth, clipping)
        save("both", residual, w-v)
        # Test groupwise probability mass compensation. For reference only.
        pg = p.view_as(inner)
        qg = dq.view_as(inner)
        numerator = (qg * (pg.sum(-1, keepdim=True) / qg.sum(-1, keepdim=True).clamp_min(1e-28)))
        delta_mass = (numerator - qg).view_as(p).masked_fill_(~active, 0)
        save("mass_adjustment", delta_mass, w)
        # Least-squares scale for existing codes, with no future K/V.
        cg = code.float()
        best = (cg * pg).sum(-1, keepdim=True) / (cg*cg).sum(-1, keepdim=True).clamp_min(1)
        delta_ls = (cg * best - qg).view_as(p).masked_fill_(~active, 0)
        save("fit_adjustment", delta_ls, w)

    def finish(self, mixed, new, lead):
        buf = {}
        for k, vals in self.parts.items():
            out = buf[k] = torch.zeros_like(mixed)
            out[lead:] = torch.cat(vals)
        total = new-mixed
        known = sum(buf[k] for k in ("p", "round_v", "clip_v", "both"))
        results = dict(total=total, p=buf["p"], round_v=buf["round_v"],
                       clip_v=buf["clip_v"], interaction=buf["both"], rest=total-known,
                       if_p_exact=total-buf["p"]-buf["both"],
                       if_v_exact=total-buf["round_v"]-buf["clip_v"]-buf["both"],
                       if_mass=total+buf["mass_adjustment"], if_fit=total+buf["fit_adjustment"])
        for name in getattr(self,"names",()):
            results[name] = total + buf[name]
        for name in ("raw_v", "row_v_center", "share_2", "wide_p", "wide_raw_v"):
            if name in buf:
                results[name] = buf[name] + (total-known)
        return dict(active=int(self.active), possible=self.covered, zero=int(self.nzero),
                    relative={k: per_head(mixed+y, mixed) for k, y in results.items()},
                    l2={k: float(y.norm()/mixed.norm()) for k,y in results.items()})


@torch.no_grad()
def evaluate(v, n, l):
    delta = Delta()
    raw = request(l, n, torch.bfloat16)
    lead = stage.FRONT[v] if n == 8192 else 0
    _, _, _, mixed, new, _ = reference(
        raw, stage.policy(v)[2], 256, stage.edge_width(v), stage.k_correction(v),
        stage.exp_mode(v), stage.p_levels(v), stage.centered_fit(v), stage.refit(v),
        False, stage.shift_limits(v, n), [], stage.aligned_v(v), lead, stage.range_factor(v, n),
        [] if stage.isolated(v, n) else None, variant=v, decomposition=delta)
    out = delta.finish(mixed, new, lead)
    h = max(range(32), key=out["relative"]["total"].__getitem__)
    print(n, l, v, h, {k: round(t[h]*100, 4) for k,t in out["relative"].items()}, flush=True)
    return dict(keys=n, layer=l, variant=v, **out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layers", type=int, nargs="+", default=[0, 1, 45, 47])
    parser.add_argument("--variants", type=int, nargs="+", default=[1153, 1157])
    args = parser.parse_args()
    torch.set_num_threads(4)
    assert Path("/cases/inputs.json").exists() and Path("/first/inputs.json").exists()
    data = dict(complete=False, tests=[])
    for l in args.layers:
        for n in (8192, 16384, 24576, 32768):
            for v in args.variants:
                data["tests"].append(evaluate(v, n, l))
                Path("delta.json").write_text(json.dumps(data, allow_nan=False) + "\n")
    data["complete"] = True
    Path("delta.json").write_text(json.dumps(data, allow_nan=False) + "\n")
