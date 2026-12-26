"""Group selected rows from multiple windows. Compare against production repairs."""
import json
from pathlib import Path
import torch
import vllm_xpu._C

from compact_sparse_repair import build
from pv_repair import grouped
from check_mixed_stripes_k512 import measure


def run():
    torch.set_num_threads(4)
    frame=torch.load("/input/tail-layer-191.pt",map_location="cpu",weights_only=True)
    q,k,v,qs,ks=(frame[name].cuda().contiguous() for name in ("q","k","v","qs","ks"))
    summary={}
    for n in [1,3,6,13,16,48,64,112]:
        plan=tuple((w*512,tuple(((w+i*11)%32,(w+i)%4) for i in range(max(1,n//16))))
                   for w in range(min(n,16)))
        a=torch.zeros((8192,32,128),device="cuda",dtype=torch.bfloat16)
        b=torch.zeros_like(a)
        orig=build(q,k,v,qs,ks,128,256,512,plan,a,selected_tiles=True,packed_metadata=True,copy_block=8192)
        grouped_impl=grouped(q,k,v,qs,ks,plan,b,bucketed=True)
        orig()
        grouped_impl()
        aa,bb=a.cpu().float(),b.cpu().float()
        error=float((aa-bb).norm()/aa.norm())
        print("CORRECT",n,error,int((aa!=bb).sum()))
        assert error<.001
        timing=measure({"per_window":orig,"group":grouped_impl})
        print("REPAIR",n,{k:v["ms"] for k,v in timing.items()})
        summary[n]=dict(time=timing,l2=error,different=int((aa!=bb).sum()))
        Path("repair.json").write_text(json.dumps(summary))


if __name__=="__main__":
    run()
