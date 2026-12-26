"""Generate the per-layer integer window budget, using only prefill calibration.

Inputs come from layer_screen.py and band_variants.py on the separate unscored
warmup. Never look at task labels or the 384 evaluation outputs here.
"""
import argparse
import hashlib
import json
from pathlib import Path
import math

SIZES=(0,1,2,4,8,12,16)
LIMITS=(0.005,0.007,0.009)


def energy(rows):
    e,n=rows[:2]
    assert 0<=e<1.e12 and 0<n<1.e12
    return math.sqrt(e/n)


def derive(first, second):
    layers=[]
    for index in range(48):
        row=[]
        for head,(a,b) in enumerate(zip(first[str(index+144)],second[str(index)],strict=True)):
            assert a["kv"]==b["head"]==head and a["vg"]==b["vg"]
            estimates=[]
            for width in SIZES[1:]:
                x=energy(a["raw"][f"head_{width}"])
                y=energy(b["stats"][f"actual_{width}"]) if width>1 else None
                # The disjoint screen covers 2,4,... panels. Be conservative
                # when only the 2-panel screen is available for one panel.
                proxy=y if width>1 else energy(b["stats"]["actual_2"])*.7
                estimates.append((x,proxy))
            budgets=[max([0]+[t for t,stats in zip(SIZES[1:],estimates) if max(stats)<=bound])
                     for bound in LIMITS]
            row.append(dict(estimate=estimates,panels=budgets))
        assert len(row)==4
        layers.append(row)
    return layers


def export(data):
    lines=['"""Generated with research/pv_p800/calibrate_caps.py. Qwen3 30B, TP1 only."""','',
           f'LIMITS={LIMITS!r}','BY_PLAN=(']
    for i,limit in enumerate(LIMITS):
        values=[tuple(x["panels"][i] for x in row) for row in data]
        lines.append('    (  # sampled relative L2 limit '+str(limit))
        for j in range(0,48,4):
            lines.append('        '+', '.join(str(v) for v in values[j:j+4])+',')
        lines.append('    ),')
    return '\n'.join(lines+['    ((0,0,0,0),)*48,  # Negative control, same binary and staging.',')',''])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("first",type=Path)
    p.add_argument("second",type=Path)
    p.add_argument("module",type=Path)
    p.add_argument("summary",type=Path)
    args=p.parse_args()
    read=lambda f:json.loads(f.read_bytes())
    data=derive(read(args.first),read(args.second))
    args.module.write_bytes(export(data).encode())
    info=dict(sizes=SIZES,targets=LIMITS,data=data,
        source=[hashlib.sha256(f.read_bytes()).hexdigest() for f in (args.first,args.second)])
    args.summary.write_bytes((json.dumps(info,allow_nan=False,separators=(',',':'))+'\n').encode())
