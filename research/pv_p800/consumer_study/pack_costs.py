"""Pack aggregated counts and errors. No prompts or model tensors."""
from argparse import ArgumentParser
from pathlib import Path
import json

import numpy as np
from row_compensation import TRAIN,CHECK,NAMES,choices

ALL=TRAIN+CHECK


def read(p):
    return json.loads(p.read_bytes())


def pack(folder,output):
    count=np.zeros((96,10,4),dtype=np.int16)
    power=np.zeros_like(count,dtype=np.float64)
    hist=np.zeros((96,10,len(NAMES),5),dtype=np.int32)
    coefficients=np.zeros((96,4,64,2),dtype=np.int8)
    data={}
    dense={}
    for blk in range(2):
        d=len(choices((25,38)[blk]))
        errors=np.empty((48,10,len(NAMES),4,d),dtype=np.float64)
        n=(24,37)[blk]
        grid=np.empty((48,10,4,n*(n+1)//2),np.float64)
        for j in range(48):
            i=blk*48+j
            row=read(folder/f"gain-{96+i}.json")
            assert row["idx"]==i+96 and row["banks"]==32
            assert tuple(row["fit"]["trained"])==TRAIN and row["fit"]["banks"]==16
            coefficients[i]=row["fit"]["coeff"]
            for z,k in enumerate(ALL):
                r=row["items"][k]
                power[i,z]=r["energy"]
                count[i,z]=r["count"]
                grid[j,z]=r["dense"]
                for m,tag in enumerate(NAMES):
                    errors[j,z,m]=r["cost"][tag]
                    hist[i,z,m]=r["hist"][tag]
        data[f"cost{blk}"]=errors
        dense[f"grid{blk}"]=grid
    full=output.with_name('consumer_dense.npz')
    assert not output.exists() and not full.exists()
    np.savez_compressed(full,**dense)
    np.savez_compressed(output,count=count,power=power,hist=hist,coeff=coefficients,**data)


if __name__=="__main__":
    ap=ArgumentParser()
    ap.add_argument("--folder",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    args=ap.parse_args()
    assert __debug__
    pack(args.folder,args.output)
    print("GAIN_PACKED",args.output.stat().st_size)
