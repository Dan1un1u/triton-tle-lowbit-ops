"""Full TopK comparison with true rank-local inputs, coincident scores and rare tails."""

import argparse
import json
from pathlib import Path
import torch
import torch.nn.functional as F
import micro as m
import decode_routing as dr
from router_bench import run


def check(logits, ref=None, rounds=23):
    frozen = run(logits, "torch")
    if ref is not None:
        assert all(torch.equal(a, b) for a, b in zip(frozen, ref)), (
            float((frozen[0] - ref[0]).abs().max()),
            int((frozen[1] != ref[1]).sum()),
        )
    candidate = dr.matched(logits, 2)
    prob = torch.softmax(logits.float(), -1)
    index = torch.sort(prob, dim=1, descending=True, stable=True).indices[:, :8]
    values = prob.gather(1, index)
    expected = values / values.sum(1, keepdim=True)
    a, b = candidate
    w, i = frozen
    differences = i != b
    absolute = (w - a).abs()
    stats = dict(
        rows=len(a),
        rank_diff=int(differences.sum()),
        wt_diff=int((w != a).sum()),
        max_abs=float(absolute.max()),
        frozen_l2=float(absolute.norm() / w.norm()),
        pytorch_l2=float((a - expected).norm() / expected.norm()),
        pytorch_id_diff=int((index != b).sum()),
        worst_relative=float(
            (((a - expected) ** 2).sum(1) / (expected**2).sum(1)).max().sqrt()
        ),
    )
    if rounds:
        vals = m.paired(
            {
                mode: lambda mode=mode: run(logits, mode)
                for mode in ("torch", "matched1", "matched2")
            },
            rounds,
        )
        stats["us"] = {k: 1000 * v["ms"] for k, v in vals.items()}
    return stats


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rank", type=int, required=True)
    a = p.parse_args()
    torch.manual_seed(916 + a.rank)
    layers = torch.load(
        f"/fixtures/decode-r{a.rank}.pt", weights_only=True, map_location="cpu"
    )
    tests = {}

    def record(label, *args, **kwargs):
        report = check(*args, **kwargs)
        print("CHECK", label, report)
        tests[label] = report
        Path("/reports/rows.json").write_text(
            json.dumps(dict(rank=a.rank, tests=tests))
        )

    def cat(k):
        return torch.cat([d[k] for d in layers]).cuda()

    record("decode", cat("logits"), (cat("weights"), cat("ids")), 0)
    for j in range(4):
        c = m.load(a.rank, j)
        logits = F.linear(c.x, layers[c.layer]["router_weight"].cuda())
        record(str(c.layer), logits, (c.weights, c.ids))
    for test, x in [
        ("rand", torch.randn(32768, 128, device="cuda") * 3),
        ("large", torch.randn(8192, 128, device="cuda") * 32),
        ("ties", torch.randint(-3, 4, (8192, 128), device="cuda")),
        ("equal", torch.zeros((16, 128), device="cuda")),
    ]:
        record(test, x.bfloat16(), rounds=0)


if __name__ == "__main__":
    main()
