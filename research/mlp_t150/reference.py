"""Independent PyTorch reference. Do not read hidden codes or scales from a candidate."""

import math
import torch


def exact_dot(x, w):
    # Each product of INT8 codes is exactly representable. A 512-term partial is
    # bounded by 512*128*128=2**23, exact in FP32 even under reassociation.
    # Partial sums are combined in INT32. Rounding can only occur in the epilogue.
    assert x.dtype == w.dtype == torch.int8 and x.shape[1] == w.shape[1]
    out = torch.zeros((len(x), len(w)), device=x.device, dtype=torch.int32)
    for a, b in zip(x.split(512, dim=1), w.split(512, dim=1)):
        out.add_((a.float() @ b.float().T).int())
    return out


def project(x, w, s, sw):
    return (
        exact_dot(x, w).float() * s.float().reshape(-1, 1) * sw.float().reshape(1, -1)
    ).bfloat16()


def activate(g):
    gate, up = g.float().chunk(2, dim=1)
    return (gate * torch.reciprocal(1.0 + torch.exp(-gate)) * up).bfloat16().float()


def quant(y):
    peak = y.abs().amax(1)
    scale = peak * (1.0 / 127.0)
    denominator = torch.where(scale > 0, scale, 1.0)
    return (y / denominator[:, None]).round().clamp(-127, 127).to(torch.int8), scale


def stats(a, b):
    assert a.shape == b.shape, (a.shape, b.shape)
    d = a.float() - b.float()
    return torch.stack(
        [
            d.square().sum(),
            b.float().square().sum(),
            (a != b).sum().float(),
            d.abs().amax(),
        ]
    )


def l2(x):
    if not math.isfinite(x[0]) or not math.isfinite(x[1]):
        raise ValueError("nonfinite numerator or denominator")
    if x[1] == 0:
        if x[0] != 0:
            raise ValueError("nonzero error for all-zero reference")
        return 0.0
    return math.sqrt(x[0] / x[1])


def compare(a, b):
    return l2(stats(a, b).tolist())


def verify(
    c, *, variant=None, quantizer=quant, dnproject=project, fail=True, sink=None
):
    torch.backends.cuda.matmul.allow_tf32 = False
    row = 0
    metrics = {}
    valid = []

    def record(key, actual, expected):
        metrics.setdefault(key, []).append(stats(actual, expected))

    qout, sout, down, total = (c.q, c.s, c.y, c.out) if variant is None else variant
    restore = torch.empty_like(down)
    for expert, count in enumerate(c.sizes.flatten().tolist()):
        if not count:
            continue
        valid.append(expert)
        rows = slice(row, row + count)
        row += count
        route = c.routes[rows].long()
        token = route // 8
        x = c.codes[token]
        w = c.w13_weight[expert]
        if len(valid) == 1:
            tor = exact_dot(x[:2], w[:32])
            assert torch.equal(tor.cpu(), x[:2].cpu().int() @ w[:32].cpu().int().T)
        g = project(x, w, c.scales[token], c.w13_weight_scale[expert])
        y = activate(g)
        q, s = quantizer(y)
        z = dnproject(q, c.w2_weight[expert], s, c.w2_weight_scale[expert])
        restore[route] = z
        record("gate", c.g[rows], g)
        record("codes", qout[rows], q)
        record("scale", sout[rows], s)
        record(
            "swiglu",
            qout[rows].float()
            * sout[rows]
            .view(count, -1, 1)
            .expand(-1, -1, 384 // (s.numel() // count))
            .reshape(count, 384),
            q.float()
            * s.reshape(count, -1, 1)
            .expand(-1, -1, 384 // (s.numel() // count))
            .reshape(count, 384),
        )
        record("down", down[route], z)
    assert row == 65536
    ref = (
        (restore.view(8192, 8, 2048).float() * c.weights.float().reshape(8192, 8, 1))
        .sum(1)
        .bfloat16()
    )
    record("reduce", total, ref)
    if sink is not None:
        sink(ref)
    report = dict(
        relative_l2={},
        mismatch={},
        max_abs={},
        worst_expert={},
        expert_l2={},
        pass_all=True,
    )
    for name, parts in metrics.items():
        numbers = torch.stack(parts).cpu().double()
        diag = [l2(x) for x in numbers.tolist()]
        worst = max(diag)
        report["relative_l2"][name] = l2(numbers.sum(0).tolist())
        report["mismatch"][name] = int(numbers[:, 2].sum().item())
        report["max_abs"][name] = float(numbers[:, 3].max().item())
        if name != "reduce":
            report["worst_expert"][name] = dict(
                expert=valid[diag.index(worst)], relative_l2=worst
            )
            report["expert_l2"][name] = dict(zip(valid, diag))
        if max(report["relative_l2"][name], worst) >= 0.01:
            report["pass_all"] = False
    if fail and not report["pass_all"]:
        raise AssertionError(
            (c.rank, c.layer, report["relative_l2"], report["worst_expert"])
        )
    return report
