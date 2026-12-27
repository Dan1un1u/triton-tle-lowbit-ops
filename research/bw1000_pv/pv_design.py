"""Independent math screen. Never activate an unverified operator in vLLM."""
import argparse
import json
from pathlib import Path

import torch
from fixtures import encode, request
from pv_delta import Delta
from pv_ref import reference
import pv_stage as stage


class Screen(Delta):
    def __init__(self, values):
        super().__init__()
        code, scale = encode(values)
        self.raw = code.transpose(0, 1).contiguous().float()
        self.scale = scale.T.contiguous().float()

    def __call__(self, inner, codes, step_p, offset, quant, step, mass, left, right, cuts, isolated):
        super().__call__(inner, codes, step_p, offset, quant, step, mass, left, right, cuts, isolated)
        probability = inner.view(4, 1024, -1)
        cache = self.raw[:, left:right]
        scale = self.scale[:, None, left:right]
        active = torch.ones((4, 1, right-left), dtype=torch.bool, device=inner.device)
        for h, cut in cuts:
            if cut < right:
                active[h, :, cut-left:cut-left+128 if isolated else right-left] = False
        def keep(name, value):
            self.parts.setdefault(name, []).append(value.view(4, 128, 8, 128).transpose(
                0, 1).reshape(128, 32, 128))
        # Move the physical V row scale to P instead of re-rounding V.
        # When a scale differs by more than 2x, the rounded probabilities
        # can be much sparser than the original P127 codes.
        target = probability * scale
        def narrow(grid, bits=7):
            peak = grid.amax(dim=-1, keepdim=True).clamp_min_(1e-30)
            levels = float((1 << bits)-1)
            return (grid * (levels / peak)).round_() * (peak * (1./levels))
        scaled = narrow(target.view_as(inner)).view_as(target)
        vs = 128
        def from_cache(tag, approx):
            error = (approx-target).masked_fill_(~active, 0)
            keep(tag, torch.bmm(error, cache) / mass)
        from_cache("raw_v", scaled)
        # Center in physical coordinates. Refit one signed code per physical
        # token before multiplication. Reference uses visible prefix only.
        actual = cache * scale.transpose(1, 2)
        center = actual[:, :1] - offset[:, left:left+1] * step[:, None]
        centered = actual - center
        val_step = centered.abs().amax(-1, keepdim=True).clamp_min_(1e-5) * (1. / 127.)
        val_code = (centered / val_step).round_().clamp_(-127., 127.)
        coeff = narrow((probability * val_step.transpose(1, 2)).view_as(inner)).view_as(probability)
        truth = torch.bmm(probability.masked_fill(~active, 0), centered)
        keep("row_v_center", (torch.bmm(coeff.masked_fill(~active, 0), val_code) - truth) / mass)
        # Adjacent P groups share one step. Pair consecutive active groups
        # and protect the existing partial end independently.
        w = codes.view_as(inner) * step_p
        groups = w.shape[2]
        pair_count = (groups//2)*2
        if pair_count:
            pair = inner[:, :, :pair_count].reshape(4, 1024, -1, 2*vs)
            w[:, :, :pair_count] = narrow(pair).reshape(4, 1024, -1, vs)
        alt = w.view_as(probability)
        diff = (alt - probability).masked_fill_(~active, 0)
        v = quant[:, left:right]
        keep("share_2", (torch.bmm(diff, v) + torch.bmm(probability.masked_fill(~active,0),
             v-offset[:, left:right])) / mass * step[:,None,:])
        # Unsigned arithmetic upper bound. A production INT8 realization
        # would have to compensate the -128 offset per group.
        fine = narrow(inner, 8).view_as(probability)
        keep("wide_p", (torch.bmm((fine-probability).masked_fill_(~active, 0), v) +
             torch.bmm(probability.masked_fill(~active,0), v-offset[:, left:right])) / mass * step[:,None,:])
        from_cache("wide_raw_v", narrow(target.view_as(inner), 8).view_as(target))


@torch.no_grad()
def evaluate(n, l):
    v = 1153
    raw = request(l, n, torch.bfloat16)
    delta = Screen(raw[2])
    lead = stage.FRONT[v] if n == 8192 else 0
    _, _, _, mixed, new, _ = reference(
        raw, 128, 256, stage.edge_width(v), stage.k_correction(v), stage.exp_mode(v),
        127, stage.centered_fit(v), stage.refit(v), False, stage.shift_limits(v, n),
        [], stage.aligned_v(v), lead, stage.range_factor(v, n),
        [] if stage.isolated(v, n) else None, variant=v, decomposition=delta)
    out = delta.finish(mixed, new, lead)
    print(n, l, {k: round(max(t)*100, 4) for k,t in out["relative"].items()
                 if k in ("total","raw_v","row_v_center","share_2","wide_p","wide_raw_v")}, flush=True)
    return dict(keys=n, layer=l, **out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layers", type=int, nargs="+", default=[0, 1, 45, 47, 12, 24, 36])
    args = parser.parse_args()
    torch.set_num_threads(4)
    assert Path("/cases/inputs.json").exists() and Path("/first/inputs.json").exists()
    data = dict(complete=False, diagnostic=True, tests=[])
    path = Path("design.json")
    for l in args.layers:
        for n in (8192, 16384, 24576, 32768):
            data["tests"].append(evaluate(n,l))
            path.write_text(json.dumps(data, allow_nan=False) + "\n")
    data["complete"] = True
    path.write_text(json.dumps(data, allow_nan=False) + "\n")
