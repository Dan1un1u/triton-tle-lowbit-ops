"""Numerical PV controls for sharing a row grid across 128-key groups.

A group is always in the already visible interior. Use the original numerator
on protected columns and replayed rows, keep the original FP denominator.
No speed inference: a two-group oracle needs both score panels to be live.
"""
import torch


def panels(value, width):
    """Pad at the far end of the *interior* only. No look-ahead to FP edges."""
    size = value.size(-1)
    return torch.nn.functional.pad(value, (0, -size % width)).unflatten(-1, (-1, width))


def scales(peak):
    groups = peak.size(-1)
    for width in (1, 2, 4, 8, 32, groups):
        blocks = panels(peak, width)
        def extend(x):
            return x.repeat_interleave(width, -1)[..., :groups]
        envelope = blocks.amax(-1)
        yield ("all" if width == groups else "max" + str(width)), extend(envelope)
        if width == 2:
            # No look-ahead. The first group of a pair supplies a capped grid.
            for multiplier in (1., 1.5, 2.):
                yield "first" + str(multiplier), extend(blocks[..., 0] * multiplier)
            frac, exponent = torch.frexp(envelope)
            for mantissa in (0, 1, 2):
                units = 1 << (mantissa + 1)
                yield "ceil" + str(mantissa), extend(torch.ldexp(
                    torch.ceil(frac * units), exponent - mantissa - 1))


class Sharing:
    def __init__(self, prototype):
        self.ids = (torch.arange(7, 128, 16, device=prototype.device)[:, None] * 8 +
                    torch.arange(8, device=prototype.device)).flatten()
        self.parts = {}
        self.count = {}
        self.pairs = []

    def add(self, first, left, right, weights, codes, spacing, center_offset, quant,
            step, local, cuts, mass, redo):
        assert right % 128 == left % 128 == first % 128 == 0 and right > left
        groups = (right - left) // 128
        assert groups > 32 and local is not None
        raw = weights[:, :, left:right].index_select(1, self.ids).reshape(4, 64, groups, 128)
        grid = spacing.index_select(1, self.ids)
        old = codes.index_select(1, self.ids).reshape_as(raw) * grid
        grow = local[:, left//128:right//128, 0, 0][:, None, :, None]
        x, base = raw * grow, old * grow
        for h, cut in cuts:
            assert cut >= left and cut % 128 == 0
            if cut < right:
                x[h, :, (cut-left)//128:] = 0
                base[h, :, (cut-left)//128:] = 0
        gain = step[:, None, :] / mass.index_select(1, self.ids)
        if redo is not None:
            gain = torch.where(redo.index_select(1, self.ids), 0., gain)
        peaks = x.amax(-1)
        pairs = panels(peaks, 2)
        active = (pairs.amin(-1) > 0) & (gain.abs().sum(-1, keepdim=True) > 0)
        equal = (torch.frexp(pairs)[1].diff(dim=-1).squeeze(-1) == 0)
        self.pairs.append(torch.stack((active.sum(), (active & equal).sum())))
        for key, top in scales(peaks):
            top = top[..., None].clamp_min(1.e-28)
            new = (x * (127. / top)).round_().clamp_(0, 127) * (top * (1. / 127))
            diff = (new - base).flatten(-2)
            out = torch.bmm(diff, quant[:, left:right]) * gain
            index = first // 16
            if key not in self.parts:
                self.parts[key] = out.new_zeros(512, 32, 128)
                self.count[key] = []
            self.parts[key][index:index+8].copy_(out.view(4,8,8,128).transpose(0,1).reshape(8,32,128))
            self.count[key].append(((peaks > top.squeeze(-1)) & (gain.abs().sum(-1,keepdim=True)>0)).sum())

    def finish(self, expected, actual):
        target = expected[7::16].float()
        diff = actual[7::16].float() - target
        axes = (0, 2)
        norm = target.square().sum(axes).clamp_min(1.e-30)
        def metrics(d):
            energy = d.square().sum(axes)
            return dict(l2=float((energy.sum()/norm.sum()).sqrt()), head=(energy/norm).sqrt().tolist())
        out = {name:dict(**metrics(diff+delta), clipping_groups=int(torch.stack(self.count[name]).sum()))
               for name,delta in self.parts.items()}
        out['control'] = metrics(diff)
        out['max1_delta'] = metrics(self.parts['max1'])
        assert max(out['max1_delta']['head']) < 0.0002
        pairs, equal = torch.stack(self.pairs).sum(0).tolist()
        return dict(schemes=out, pairs=pairs, same_exponent=equal, sampling="7::16")
