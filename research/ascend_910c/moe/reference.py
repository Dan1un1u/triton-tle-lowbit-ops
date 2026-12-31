"""Independent CPU PyTorch audit of recorded expert routes and TP=2 reduction.

Read only private, locally generated tensor captures. Emit aggregate statistics.
An explicit CPU integer reference (exact FP32 subproducts of 512) avoids the
backend-specific CPU int8 saturation of some GEMM paths.
"""
from __future__ import annotations

import argparse
from math import frexp
from pathlib import Path
import json

import torch


def int_mm(x, w):
    assert x.dtype == w.dtype == torch.int8
    n = x.shape[1]
    assert n == w.shape[0] and n * 128 * 128 < 2**31
    # 512 * 128**2 <= 2**23. All partial sums and products are exact binary32.
    out = torch.zeros((len(x), w.shape[1]), dtype=torch.int32)
    for start in range(0, n, 512):
        part = x[:, start:start+512].float() @ w[start:start+512].float()
        out.add_(part.int())
    return out


def measure(a, ref):
    a, ref = a.float(), ref.float()
    assert a.shape == ref.shape
    assert torch.isfinite(a).all() and torch.isfinite(ref).all()
    return {"l2": float((a-ref).norm()/ref.norm().clamp_min(1.e-30)),
            "different": int((a != ref).sum()), "size": a.numel(),
            "max_abs": float((a-ref).abs().max())}


def factor(folded, maximum):
    limit = 49152 * maximum * (1 + 1/256)
    power = frexp(((1 << 27) - 32) / limit)[1] - 1
    assert limit * 2**(power + 1) <= 2**28 - 64
    peak = folded.abs().amax(1)
    exp = torch.frexp(peak)[1]
    shift = torch.where(peak == 0, 28, (power + 1 - exp).clamp_max(28))
    return torch.ldexp(torch.ones_like(peak), shift)


def as_cpu(path):
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def single(d, witness):
    indices = witness["indices"]
    t, experts = d["topk_ids"].shape
    assert (t, experts) == (32768, 8)
    assert d["counts"].sum() == t*experts
    sorted_assignments = d["sorted"].flatten().long()
    inv = sorted_assignments.argsort().view(t, experts)
    assert torch.equal(sorted_assignments[inv.flatten()], torch.arange(t*experts))
    assert torch.equal(d["ends"].reshape(-1), d["counts"].cumsum(0))
    assert torch.equal(witness["ids"].view(-1).long(), sorted_assignments//experts)
    positions = inv[indices].flatten()
    ids = d["topk_ids"][indices].flatten().long()
    assert torch.equal(ids, torch.searchsorted(d["ends"].view(-1), positions, right=True))
    codes = d["x"][positions]
    input_scale = d["xs"].reshape(-1)[positions]
    assert torch.equal(codes.view(len(indices), experts, -1),
                       codes.view(len(indices), experts, -1)[:, :1].expand(-1, experts, -1))
    packed = d["gate_packed"].int().view(torch.float32)
    fields = {"channel_scale": measure(packed, d["gate_ws"].float()/d["gain"])}
    raw = d["raw"][indices].float()
    ref_scale = raw.abs().amax(1) / 127.
    ref_x = (raw / ref_scale[:, None].clamp_min(1.e-30)).round().clamp(-127, 127)
    fields["dispatch_scale"] = measure(input_scale.view(-1, 8)[:, 0], ref_scale)
    fields["dispatch_code"] = measure(codes.view(len(indices), 8, -1)[:, 0], ref_x)
    gate = torch.empty(len(ids), 768)
    down = torch.empty(len(ids), 2048)
    original_q = d["q"][positions]
    original_scale = d["s"].view(-1)[positions]
    folded = original_scale * d["probs"][indices].float().flatten() * 128.
    fields["folded"] = measure(witness["folded"][positions], folded)
    for e in ids.unique().tolist():
        sel = torch.where(ids == e)[0]
        gu = int_mm(codes[sel], d["gate_w"][e])
        gate[sel] = (gu.float()*packed[e]).half().float()
        w = d["down_packed"][e].permute(1, 3, 0, 2).reshape(384, 2048)
        z = (int_mm(original_q[sel], w).float()/128.).half().float()
        down[sel] = z*folded[sel, None]*d["down_ws"][e].float()
    fields["gate_fixpipe"] = measure(d["hidden"][positions], gate)
    pg, pu = (gate * (d["gain"]*input_scale[:, None])).chunk(2, dim=1)
    activation = ((pg*pu)/(torch.exp(-pg)+1.)).half().float()
    peak = activation.abs().amax(dim=1)
    code = (activation * (127./peak.clamp_min(2.**-24))[:, None]).round().clamp(-127, 127)
    scale = peak*(1./127.)
    fields["swiglu_code"] = measure(original_q, code)
    fields["swiglu_scale"] = measure(original_scale, scale)
    fields["swiglu_restored"] = measure(original_q.float()*original_scale[:, None], code*scale[:, None])
    down = down.view(len(indices), 8, -1)
    fields["down_route"] = measure(witness["route_output"].transpose(0, 1), down)
    gain = factor(folded.reshape(-1, 8), float(d["down_ws"].float().abs().amax()))
    q32 = (down * gain[:, None, None]).round()
    assert q32.abs().max() < 2**28
    total = q32.long().sum(1)
    assert total.abs().max() < 2**31
    part = (total.float() / gain[:, None]).bfloat16()
    fields["eight_way"] = measure(d["partial"][indices], part)
    return fields, part


def audit(a, layer):
    results = []
    outputs, parts = [], []
    expected = []
    per_rank = []
    for rank in (0, 1):
        d = as_cpu(a.routes / f"rank{rank}/layer{layer}.pt")
        ex = as_cpu(a.replay / f"down-rank{rank}-layer{layer}.pt")
        assert d["x"].shape == (262144,2048)
        fields, estimate = single(d, ex)
        expected.append(estimate)
        outputs.append(d["output"])
        parts.append(d["partial"])
        idx = ex["indices"]
        per_rank.append(dict(rank=rank, expert_min=int(d["counts"].min()), expert_max=int(d["counts"].max()),
                             active_experts=int(d["counts"].count_nonzero()), gain=d["gain"],
                             same_storage=d["tp_in_place"], in_place=d["tp_changes_partial"]))
        results.append(fields)
    assert torch.equal(outputs[0], outputs[1])
    assert torch.equal(outputs[0].view(torch.int16), (parts[0]+parts[1]).view(torch.int16))
    final = measure(outputs[0][idx], expected[0]+expected[1])
    errors = [v["l2"] for row in results for v in row.values()] + [final["l2"]]
    return dict(layer=layer, tokens=len(idx), all_tp_exact=True, ranks=per_rank,
                stages=results, tp=final, worst_l2=max(errors))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("routes", type=Path)
    p.add_argument("replay", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--layers", nargs="+", type=int, default=[0, 2, 20, 47])
    args = p.parse_args()
    report = []
    for layer in args.layers:
        item = audit(args, layer)
        print(layer, item["worst_l2"], item["tp"]["l2"], flush=True)
        report.append(item)
        args.output.write_text(json.dumps(report, indent=2))
    assert max(row["worst_l2"] for row in report) < .01


if __name__ == "__main__":
    main()
