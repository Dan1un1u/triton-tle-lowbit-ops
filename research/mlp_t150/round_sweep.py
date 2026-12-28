"""Post-hoc Down counterfactuals. No model-visible modification, timing or raw tensor export."""

import torch
import tp_reference


class Partitions:
    def __init__(self, routes, weights):
        self.w = weights
        self.rows = [torch.empty_like(routes, dtype=torch.float32) for _ in range(3)]
        assert routes.shape == (32768, 2048) and weights.shape == (4096, 8)

    def insert(self, idx, pieces, d, scale):
        self.rows[0][idx] = pieces[0] * scale
        self.rows[1][idx] = pieces[1] * scale
        self.rows[2][idx] = d

    def report(self, ref, actual, predicted, ordered):
        """One half-token partition per rank. Compare every arm on the SAME inputs."""
        z0, z1, late = self.rows
        w = self.w
        assert ref.shape == actual.shape == (4096, 2048)
        # Match the original 16-bit restore for each output channel, then
        # distinguish summing across experts first from summing across TP first.
        a = z0.bfloat16()
        b = z1.bfloat16()
        a0 = ordered(a, w)
        b0 = ordered(b, w)
        base = a0 + b0
        early = a.float() + b.float()
        ref = ref.float()
        den = ref.square().sum(1)
        root = den.clamp_min(1e-30).sqrt()

        def row_square(x):
            return x.float().square().sum(1)

        cond_tp = (row_square(a0) + row_square(b0)).sqrt() / root
        cond_route = torch.zeros_like(den)
        for i in range(8):
            cond_route += row_square(late[i::8]) * w[:, i].square()
        cond_route = cond_route.sqrt() / root
        cases = {}

        def measure(key, x, raw):
            sq = row_square(x.float() - ref)
            norm = sq.sqrt() / root
            idx = norm.argmax()
            diff = row_square(x.float() - raw.float())
            values = torch.stack(
                [
                    (sq.sum() / den.sum()).sqrt(),
                    norm[idx],
                    idx.float(),
                    (norm >= 0.01).sum().float(),
                    cond_tp[idx],
                    cond_route[idx],
                    root[idx],
                    (diff.sum() / row_square(raw).sum().clamp_min(1e-30)).sqrt(),
                    (diff.sqrt() / row_square(raw).sqrt().clamp_min(1e-30)).max(),
                ]
            )
            cases[key] = values

        def pair(key, x):
            assert x.dtype == torch.bfloat16
            measure(key + "_bf", x, x)
            measure(key + "_e2", tp_reference.float_reference(x, 2, 32).bfloat16(), x)

        pair("separate", base)
        pair("early32", ordered(early, w))
        pair("early16", ordered(early.bfloat16(), w))
        pair("late32", ordered(late, w))
        pair("late16", ordered(late.bfloat16(), w))
        peak, over = zip(
            *((x.abs().amax(), (x.abs() > 65504).sum().float()) for x in (early, late))
        )
        fp = (
            torch.stack(
                [
                    *peak,
                    *over,
                    cond_tp.max(),
                    cond_route.max(),
                    (early != 0).sum().float(),
                    (late != 0).sum().float(),
                ]
            )
            .cpu()
            .tolist()
        )
        if not any(fp[2:4]):
            for label, t in (("early", early), ("late", late)):
                h = t.half()
                fp.append(int(((t != 0) & (h == 0)).sum()))
                pair(label + "fp16", ordered(h, w))
        pair("kernel", predicted)
        measure("actual", actual, predicted)
        result = {}
        for key, vals in zip(cases, torch.stack(list(cases.values())).cpu().tolist()):
            result[key] = dict(
                l2=vals[0],
                worst=vals[1],
                row=int(vals[2]),
                bad=int(vals[3]),
                split_cancellation=vals[4],
                expert_cancellation=vals[5],
                reference_norm=vals[6],
                transport_l2=vals[7],
                transport_worst=vals[8],
            )
        return dict(
            cases=result,
            peak=fp[:2],
            over=fp[2:4],
            max_cancellation=fp[4:6],
            nonzero=fp[6:8],
            lost=fp[8:],
        )
