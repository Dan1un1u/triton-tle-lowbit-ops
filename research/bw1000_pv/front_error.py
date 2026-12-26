"""Full PV counterfactuals on replayed first chunks or a live 1099 request. Data never leave private accelerator memory.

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
def decompose(layer, lead, headroom=1.0, guard=64, *, raw=None, loss_budget=None):
    live = raw is not None
    if not live:
        raw = request(layer, 8192, torch.bfloat16)
    prior = len(raw[1]) - 8192
    if live:
        assert prior in (0, 8192, 16384, 24576)
        assert (lead, headroom, guard) == ((0, 1.0, 64) if prior else (2048, 1.25, 4))
    q, qs = encode(raw[0])
    k, ks = encode(raw[1])
    ks = ((ks.view(torch.int32) + 2) & -4).view(torch.float32)
    v, vs = encode(raw[2])
    tv = v.float() * vs[..., None]
    vf = tv.transpose(0, 1).contiguous()
    past = vf[:, 256 : prior or lead]
    # Live production uses the same reduction order as pv_ref.reference.
    mean = tv[256 : prior or lead].mean(0)[:, None] if live else past.mean(1, keepdim=True)
    bound = torch.maximum(past.abs().amax(1, keepdim=True), (past - mean).abs().amax(1, keepdim=True))
    step = (bound * headroom).clamp_min(1.0e-5) * (1.0 / 127.0)
    center = (mean / step).round()
    a = vf / step - center
    clipped = a.clamp(-127, 127)
    qv = clipped.round()
    active = a[:, prior + lead : prior + 8192 - 256].abs().reshape(4, -1, 4096)
    n = (active > 127.5).sum(-1)
    high = active.amax(-1)
    stats = {}
    for limit, ratio in ((64, 381.0), (16, 254.0), (4, 190.5), (1, 127.5)):
        invalid = (n >= limit) | (high > ratio)
        stats[str(limit)] = [
            int(ids[0] * 32 + lead + prior) if len(ids := h.nonzero().flatten()) else None for h in invalid
        ]
    lost = ((active + 0.5).floor().clamp(127, 255) - 127).to(torch.int32)
    energy = (lost * lost).sum(-1)
    if loss_budget is not None:
        assert live and loss_budget == 4096
        guard = "loss4096"
        stats[guard] = [
            int(ids[0] * 32 + lead + prior) if len(ids := h.nonzero().flatten()) else None
            for h in (energy >= loss_budget)
        ]
    total = {}
    alignment = {}
    count = 0

    # Counterfactual holds the original precision outside the interior.
    # An expansion would change both the operands and the exponential.
    def add(tag, t):
        values = t.float().square().sum((1, 2), dtype=torch.float64)
        total[tag] = values + total.get(tag, 0.0)

    def contribution(parts):
        combined = sum(parts.values())
        for k, term in parts.items():
            add(k, term)
            if live:
                # Signed inner product with the combined output error.
                # Unlike relative L2 magnitudes, these contributions sum to 1.
                dot = (term * combined).sum((1, 2), dtype=torch.float64)
                alignment[k] = alignment.get(k, 0.0) + dot
        add("all", combined)

    for start in range(0, 8192, 128):
        stop = prior + start + 128
        rows = torch.arange(start, start + 128, device=q.device)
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
            contribution({"edge": err})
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
        contribution({"clip": c, "round": r, "P": p, "edge": e})
        add("V", c + r)
    assert count == 8192 * 32 * 128
    norm = total.pop("norm")
    result = {k: math.sqrt(float(x.sum() / norm.sum())) for k, x in total.items()}
    by_head = {k: (x / norm).sqrt().tolist() for k, x in total.items()}
    assert all(math.isfinite(v) for v in result.values())
    extra = {}
    if live:
        projected = {k: float(x.sum() / total["all"].sum()) for k, x in alignment.items()}
        assert abs(sum(projected.values()) - 1) < 1.0e-5
        extra = dict(projection=projected, keys=8192 + prior)
    return dict(
        **extra,
        layer=layer,
        lead=lead,
        headroom=headroom,
        guard=guard,
        elements=count,
        incremental_l2=result,
        per_kv_head=by_head,
        earliest=stats,
        max_lost_energy=energy.amax(-1).tolist(),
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
