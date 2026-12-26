"""Full first-chunk counterfactuals. Data never leave private accelerator memory.

Each contribution is a vector added to the same unrounded FP32 reference.
Their norms generally do not add. The P term uses integer V, so the
interaction between rounding V and rounding P belongs to that last term.
"""

import argparse
import json
import math
from pathlib import Path

import torch
from fixtures import encode, request
from pv_ref import edge_sum, fast_weight
from survey import score_block


@torch.no_grad()
def decompose(layer, lead, headroom=1.0, guard=64):
    raw = request(layer, 8192, torch.bfloat16)
    q, qs = encode(raw[0])
    k, ks = encode(raw[1])
    ks = ((ks.view(torch.int32) + 2) & -4).view(torch.float32)
    v, vs = encode(raw[2])
    vf = (v.float() * vs[..., None]).transpose(0, 1).contiguous()
    past = vf[:, 256:lead]
    mean = past.mean(1, keepdim=True)
    bound = torch.maximum(past.abs().amax(1, keepdim=True), (past - mean).abs().amax(1, keepdim=True))
    step = (bound * headroom).clamp_min(1.0e-5) * (1.0 / 127.0)
    center = (mean / step).round()
    a = vf / step - center
    clipped = a.clamp(-127, 127)
    qv = clipped.round()
    active = a[:, lead : 8192 - 256].abs().reshape(4, -1, 4096)
    n = (active > 127.5).sum(-1)
    high = active.amax(-1)
    stats = {}
    for limit, ratio in ((64, 381.0), (16, 254.0), (4, 190.5), (1, 127.5)):
        invalid = (n >= limit) | (high > ratio)
        stats[str(limit)] = [
            int(ids[0] * 32 + lead) if len(ids := h.nonzero().flatten()) else None for h in invalid
        ]
    total = {}
    count = 0

    # Counterfactual holds the original precision outside the interior.
    # An expansion would change both the operands and the exponential.
    def add(tag, t):
        values = t.float().square().sum((1, 2), dtype=torch.float64)
        total[tag] = values + total.get(tag, 0.0)

    for start in range(0, 8192, 128):
        stop = start + 128
        rows = torch.arange(start, stop, device=q.device)
        logits = score_block(q, qs, k, ks, rows)[:, :, :stop]
        w = torch.exp2(logits - 16.0)
        if start >= lead:
            w[:, :, 256 : stop - 256] = fast_weight(logits[:, :, 256 : stop - 256], 2)
            for h, cut in enumerate(stats[str(guard)]):
                if cut is not None and cut // 128 * 128 < stop - 256:
                    span = slice(cut // 128 * 128, stop - 256)
                    w[h, :, span] = torch.exp2(logits[h, :, span] - 16.0)
        mass = w.sum(-1, keepdim=True)
        answer = torch.bmm(w, vf[:, :stop]) / mass
        add("norm", answer)
        count += answer.numel()
        if start < lead:
            err = edge_sum(w.contiguous(), vf[:, :stop], 128) / mass - answer
            add("edge", err)
            add("all", err)
            continue
        mid = slice(256, stop - 256)
        inside = w[:, :, mid].contiguous()
        for h, cut in enumerate(stats[str(guard)]):
            if cut is not None:
                inside[h, :, cut // 128 * 128 - 256 :] = 0.0
        grouped = inside.view(4, 1024, -1, 128)
        width = grouped.amax(-1, keepdim=True).clamp_min(1.0e-28)
        recon = (grouped * (127.0 / width)).round() * (width * (1.0 / 127.0))

        def dot(p, x):
            return torch.bmm(p, x[:, mid]) * step / mass

        c = dot(inside, clipped - a)
        r = dot(inside, qv - clipped)
        p = dot(recon.view_as(inside) - inside, qv)
        edge = w.clone()
        edge[:, :, mid] -= inside
        e = (edge_sum(edge, a[:, :stop], 128) - torch.bmm(edge, a[:, :stop])) * step / mass
        for key, delta in (
            ("clip", c),
            ("round", r),
            ("P", p),
            ("V", c + r),
            ("edge", e),
            ("all", c + r + p + e),
        ):
            add(key, delta)
    assert count == 8192 * 32 * 128
    norm = total.pop("norm")
    result = {k: math.sqrt(float(x.sum() / norm.sum())) for k, x in total.items()}
    by_head = {k: (x / norm).sqrt().tolist() for k, x in total.items()}
    assert all(math.isfinite(v) for v in result.values())
    return dict(
        layer=layer,
        lead=lead,
        headroom=headroom,
        guard=guard,
        elements=count,
        incremental_l2=result,
        per_kv_head=by_head,
        earliest=stats,
        max_count=n.amax(-1).tolist(),
        max_code=high.amax(-1).tolist(),
    )


if __name__ == "__main__":
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    parser = argparse.ArgumentParser()
    parser.add_argument("--layers", type=int, nargs="+", required=True)
    parser.add_argument(
        "--lead", type=int, nargs="+", choices=(512, 1024, 2048, 4096), default=[1024, 2048]
    )
    parser.add_argument("--headroom", type=float, nargs="+", default=[1.0])
    parser.add_argument("--guard", type=int, nargs="+", choices=[1, 4, 16, 64], default=[64])
    args = parser.parse_args()
    result = []
    for layer in args.layers:
        for lead in args.lead:
            for room in args.headroom:
                for guard in args.guard:
                    item = decompose(layer, lead, room, guard)
                    print(layer, lead, room, guard, item["incremental_l2"], flush=True)
                    result.append(item)
    Path("front-error.json").write_text(
        json.dumps(dict(keys=8192, tests=result), indent=2, allow_nan=False) + "\n"
    )
