"""Approximate sensitivity under pilot discordance, before validation.

Uses a normal approximation for the equal-task macro change, not a sample
size guarantee or a test of equivalence. Assumes independent questions,
stable discordance and the chosen task mixture. The input is diagnostic.
"""
from pathlib import Path
from statistics import NormalDist
import argparse
import json
import math

from stats import DOMAINS

SIZES = {"hotpot":240, "squad":84, "lookup":252}


def estimate(by_domain):
    p = {k:(v["lost"]+v["gained"])/v["n"] for k,v in by_domain.items()}
    assert set(p)==set(SIZES) and all(0<=x<=1 for x in p.values())
    # Under a symmetric paired null, differences -1, 0, 1 have variance
    # Pr(nonzero). At small nonzero effects this estimate is conservative
    # for a fixed discordance, but the future discordance is itself unknown.
    var = sum(p[k]/SIZES[k] for k in DOMAINS)/9
    normal = NormalDist()
    z95 = normal.inv_cdf(.975)
    z80 = normal.inv_cdf(.8)
    se = math.sqrt(var)
    mde = se*(z95+z80)
    return dict(discordance=p, approx_null_se=se, approx_half_width_95=z95*se,
                approx_detection_80=mde,
                n_same_task_mix_80={str(d): math.ceil(sum(SIZES.values())*(mde/d)**2)
                                    for d in (.005,.01,.02)})


def plan(decisions):
    assert decisions["n"] == 384 and decisions["n_task"]==dict(hotpot=192,squad=96,lookup=96)
    return dict(n_unseen=SIZES,
                primary="EF",
                contrasts={k:estimate(v["by_domain"]) for k,v in decisions["contrasts"].items()})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("diagnostic",type=Path)
    root=parser.parse_args().diagnostic
    report=plan(json.loads((root/"decision.json").read_bytes()))
    (root/"resolution.json").write_bytes((json.dumps(report,indent=2,allow_nan=False)+"\n").encode())
    print(report["contrasts"]["EF"])
