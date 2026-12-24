"""T150 matched input, change K/V one at a time; no re-quantization of dynamic codes."""

import json
import sys

import torch

from kv_910 import encode, tables
from pv_policy import CONTEXTS
from transfer import load


def raw(root, n, rank, lid, key):
    return torch.cat(
        [load(root, i, rank, lid)[key].cuda() for i in CONTEXTS if i <= n]
    ).float()


def screen(rank, lid, n, sk, sv, local):
    d = load("fixtures", n, rank, lid)
    k = raw("fixtures", n, rank, lid, "raw_k")
    v = raw("fixtures", n, rank, lid, "projected")
    pos = torch.tensor(d["positions"], device="cuda")
    q = d["raw_q"].cuda().index_select(0, pos).float().reshape(-1, 2, 8, 128)
    mask = (
        torch.arange(n, device="cuda")[None, :]
        > (n - 8192 + pos.repeat_interleave(8))[:, None]
    )

    def codes(key):
        return d[key].cuda().float()

    qd = (codes("q") * codes("qs").unsqueeze(-1)).permute(1, 0, 2, 3)
    kd = (codes("k") * codes("ks").unsqueeze(-1)).transpose(1, 2).reshape_as(k)
    vd = (codes("v") * codes("vs")[:, :, None, :]).permute(0, 3, 1, 2).reshape_as(v)
    mismatch = torch.stack(
        [(a - b).norm() / b.norm() for a, b in ((qd, q), (kd, k), (vd, v))]
    )
    assert mismatch.max() < 0.04, mismatch

    # Measure both static and dynamic choices against the same pre-quantization BF16 values.
    def matrix(query, keys):
        qs = query.transpose(0, 1).reshape(2, -1, 128).contiguous()
        s = torch.bmm(qs, keys.permute(1, 2, 0).contiguous()) * d["scale"]
        return s.masked_fill(mask, -torch.inf).softmax(-1)

    def pv(p, x):
        return torch.bmm(p, x.transpose(0, 1).contiguous())

    pf = matrix(q, k)
    pd = matrix(qd, kd)
    truth = pv(pf, v)
    norm = truth.square().sum()

    def sse(p, x):
        return (pv(p, x) - truth).square().sum()

    results = {"dynamic": sse(pd, vd), "v_only_dynamic": sse(pf, vd)}
    clips = {}
    scales = {"ascend": (sk, sv)}
    if local:
        scales["local"] = tuple(
            raw("cal", 32768, rank, lid, key)
            .abs()
            .amax(0)
            .clamp_min(1.0e-12)
            .div(127)
            .bfloat16()
            .float()
            for key in ("raw_k", "projected")
        )
    for name, (a, b) in scales.items():
        qf = q * a[:, None, :]
        sq = qf.abs().amax(-1, keepdim=True) / 127
        sq = torch.where(sq == 0, 1.0, sq)
        ps = matrix(encode(qf, sq).float() * sq, encode(k, a).float())
        vs = encode(v, b).float() * b
        results[name + "_K"] = sse(ps, vd)
        results[name + "_V"] = sse(pd, vs)
        results[name + "_KV"] = sse(ps, vs)
        results[name + "_v_only"] = sse(pf, vs)
        clips[name] = torch.stack(
            [((x / y).round().abs() > 127).float().mean() for x, y in ((k, a), (v, b))]
        ).tolist()
    # Detect a possible wrong TP rank or KV head order. Compare per-channel log-ranges.
    return {
        "n": n,
        "rank": rank,
        "lid": lid,
        "norm": float(norm),
        "errors": {k: float(x) for k, x in results.items()},
        "clip": clips,
        "check": mismatch.tolist(),
        "log_ranges": [
            x.abs().amax(0).clamp_min(1.0e-12).div(127).log().tolist() for x in (k, v)
        ],
    }


def run(n, local):
    rows = []
    scales = [tables("/kv", i) for i in range(2)]
    for lid in range(48):
        for r, (a, b) in enumerate(scales):
            rows.append(screen(r, lid, n, a[lid], b[lid], local))
    scores = {}
    for idx, name in enumerate(("K", "V")):
        x = torch.tensor([z["log_ranges"][idx] for z in rows]).reshape(48, 4, 128)
        y = torch.cat([s[idx].cpu() for s in scales], 1).log()
        scores[name] = (
            (x[:, :, None] - y[:, None, :]).square().mean((0, 3)).sqrt()
        ).tolist()
    for row in rows:
        row.pop("log_ranges")
    print(json.dumps({"n": n, "cases": rows, "head_dist": scores}, allow_nan=False))


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    for n in sys.argv[2:]:
        run(int(n), sys.argv[1] == "local")
