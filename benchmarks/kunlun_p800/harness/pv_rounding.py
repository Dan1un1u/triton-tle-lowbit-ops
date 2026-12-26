"""CPU PyTorch reference for P800's banked fast-exponent path."""
import functools
import torch


@functools.lru_cache(maxsize=1)
def exp_table():
    # Enumerate the complete binary16 input space. A uint16 index stored
    # through int16 wraps correctly through PyTorch negative indexing.
    codes = torch.arange(65536, dtype=torch.int32).short().view(torch.half)
    grid = torch.arange(1024,dtype=torch.float64) / 32. - 20.8125
    values = grid.exp().clamp_max(65504.).half()
    x = (codes.float()*32.).nan_to_num().clamp_(0.,1023.)
    slot = x.long()
    frac = x-slot
    # Measured with constant, even- and odd-only tables. The largest
    # interpolation weight is one half ULP below 1. Round both products.
    a = (1.-frac).clamp_max(1.-2.**-11).half()
    b = frac.clamp_max(1.-2.**-11).half()
    return (a*values[slot]) + (b*values[(slot+1).clamp_max(1023)])


def fast_weights(raw, qs, ks, anchors, causal, gain, live):
    # Check the scale multiplication order independently with round_probe.py.
    x = (raw/160000.).half()
    x.mul_((qs*160000.).half()).mul_(ks.half())
    lo = torch.where(causal, (anchors+gain-20.8125).half(), (anchors-20.8125).half())
    x.sub_(lo)
    weights = exp_table()[x.view(torch.int16).int()]
    return weights.masked_fill_(~live,0.).float()
