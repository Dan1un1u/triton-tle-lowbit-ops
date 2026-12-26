"""Untimed center / exponent-phase sweep on frozen projection replays of the remaining layers."""
import argparse
import json
import math
from pathlib import Path

import torch

from graph import HISTORY, TAIL, read
from float_path import FloatWorkspace
import seal
from runtime import Workspace


def scan(history, dest):
    proof=seal.verify(history)
    libs=[p/'candidate.so' for p in seal.paths(history)]
    result={'proof':proof, 'cases':[]}
    for layer in (4,14,45):
        shared=None
        for ctx in (16384,24576,32768):
            data=read(ctx,layer)
            make=lambda: torch.full_like(data[0].codes,float("nan"),dtype=torch.bfloat16)
            ref=FloatWorkspace(data,HISTORY,TAIL).run(make()).float()
            norm=ref.square().sum()
            assert torch.isfinite(norm) and norm>0
            ws=Workspace(data,*libs,history.name,proof['block'],proof['cols'])
            assert ws.e4 and ws.epi
            if shared is None:
                ws.calibrate()
                shared=ws.meta.clone()
            record=dict(layer=layer,context=ctx,norm=float(norm),results=[])
            for alpha in (0.,.25,.5,.75,1.):
                # 1x is the original range. Other choices cover one full
                # significand cycle with at least 16x exponent headroom.
                for factor in (1.,16.,16*2**.25,16*2**.5,16*2**.75):
                    params=shared.clone()
                    params[:512].mul_(alpha)
                    params[512:].mul_(factor)
                    val=ws.run(make(),params)
                    err=(val.float()-ref).square().sum()
                    record['results'].append([alpha,factor,float(err)])
            assert all(math.isfinite(t[2]) and t[2]>=0 for t in record['results'])
            result['cases'].append(record)
            print(layer,ctx,min(math.sqrt(e/record['norm']) for _,_,e in record['results']),flush=True)
    with dest.open('x') as f:
        json.dump(result,f,indent=2,allow_nan=False)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('history',type=Path)
    cli.add_argument('output',type=Path)
    args=cli.parse_args()
    scan(args.history,args.output)
