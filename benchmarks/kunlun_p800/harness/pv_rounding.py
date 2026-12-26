"""CPU PyTorch reference for P800's banked fast-exponent path."""
import functools
import hashlib
from pathlib import Path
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


@functools.lru_cache(maxsize=1)
def wide_table():
    # The SDK stores all even samples first. Never manufacture this table
    # from an ideal exponential: rounding and interpolation matter for P.
    root = Path(__file__).resolve().parent
    table = root / "exp-table.dat"
    if not table.is_file():
        table = root.parents[2] / "baselines/kunlun_p800/qwen3-30b-20261211/workload/exp-table.dat"
    raw = bytearray(table.read_bytes())
    if hashlib.sha256(raw).hexdigest() != "6f0036b3cd7e670792e797aee79295552140cbac0aef89e331052f7ff5ecdf23":
        raise ValueError("Use the unmodified P800 type-2 production exponent table")
    return torch.frombuffer(raw, dtype=torch.float32).view(2,512).T.contiguous().flatten()


def wide_weights(raw, qs, ks, anchors, causal, gain, live):
    """Type-2 EW. Half matrix store, FP32 interpolation, half P store."""
    grid = wide_table()
    x = (raw/160000.).half().float()
    x.mul_((qs*160000.).half().float()).mul_(ks.half().float())
    x.sub_(torch.where(causal, anchors+gain-72., anchors-72.)).mul_(8.).clamp_(0.,1023.)
    i = x.long()
    r = x-i
    # Separate products match all device probes; torch.lerp differs at half-way ties.
    weights = ((1.-r)*grid[i]+r*grid[(i+1).clamp_max_(1023)]).half().float()
    return weights.masked_fill_(~live,0.)
