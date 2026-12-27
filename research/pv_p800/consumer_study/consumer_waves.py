"""Test the two sets of physical V consumers with the original pair of launches.

Every descriptor in one launch uses one control table. The other launch
gets a separate table precomputed outside the graph. No warp/task
permutation, additional device kernel, timing of table changes or mixed V
representation. Validate the contents of each disjoint write set.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path

from time_bank import BINARY,STEM,reference_sequence,control_words,consumer_counts

NAMES=("off","current","history","union")


def partition(i):
    order=reference_sequence(i)
    consumer_counts(order)
    tasks=[]
    for group in (order[:192],order[192:]):
        part=[]
        for k in group:
            part.extend([2*(~k),2*(~k)+1] if k<0 else [k])
        tasks.append(sorted(part))
    assert sorted(sum(tasks,[]))==list(range(512))
    assert list(map(len,tasks))==[384,128]
    return tasks


def label(left,right):
    if left==right=="off":
        return "zero"
    if left==right=="current":
        return "127"
    return left+"-"+right


class Swap:
    def __init__(self,op,left,right):
        self.op=op
        self.codes=(left,right)
        self.buffers=[None,None]
        self.seen=[]

    def __call__(self,*args,clusters,cores):
        import torch
        offset=args[14]
        assert (int(offset),int(clusters),int(cores)) in ((0,192,8),(192,96,8))
        index=int(offset==192)
        if self.buffers[index] is None:
            assert len(self.seen)==index
            self.seen.append(int(offset))
            base=args[-1]
            assert tuple(base.shape)==(12,) and base.dtype==torch.float32
            b=base.clone()
            b[8:].copy_(torch.tensor(self.codes[index],device=b.device,dtype=b.dtype))
            assert b[8:].cpu().tolist()==self.codes[index]
            self.buffers[index]=b
        self.op(*args[:-1],self.buffers[index],clusters=clusters,cores=cores)


def receipts(tensors,tasks):
    out=[]
    for indices in tasks:
        ref=sha256()
        for v in tensors:
            ref.update(v.reshape(512,-1).numpy()[indices].tobytes())
        out.append(ref.hexdigest())
    return out


def check(row):
    shares={**row["arms"],"zero":row["zero"]}
    assert set(shares)=={label(a,b) for a in NAMES for b in NAMES}
    for x in NAMES:
        for y in NAMES:
            data=shares[label(x,y)]
            assert data["invalid"]==[0,0,0]
            assert data["consumer_receipt"]==[shares[label(z,z)]["consumer_receipt"][j]
                                               for j,z in enumerate((x,y))]
    assert row["arms"]["127"]["vs_capture"]==0 and row["before_after"]
    assert row["zero"]["production_energy"]>0.


def run(opt):
    import torch
    from confirm_layer import setup,full,cfg,measure_layer,SdnnKernel
    assert not opt.out.exists() and not opt.out.is_symlink()
    opt.out.mkdir()
    setup()
    full.DIRECT_NORMALIZE_MODE="direct"
    os.environ["FLAGOS_P800_PREFILL_CALIBRATION_PIPELINE"]="1"
    kernel=SdnnKernel(STEM,Path("long_variant")/(STEM+".xpubin"))
    assert sha256(kernel.blob).hexdigest()==BINARY and cfg.POLICY==29 and cfg.P_TARGET==127.
    raw=opt.plans.read_bytes()
    p=json.loads(raw)
    assert set(p)==set(NAMES)
    ref=json.loads(Path("region_inputs.json").read_bytes())
    assert p["current"]==ref["active"] and p["off"]==[[0]*4]*96
    board=sha256(os.environ["P800_EXPECTED_UUID"].encode()).hexdigest()[:12]
    with torch.cuda.stream(torch.cuda.Stream()):
        for idx in opt.ids:
            j=idx-96
            assert 0<=j<96
            state=opt.states/f"tail-layer-{idx}.pt"
            assert sha256(state.read_bytes()).hexdigest()==ref["sources"][j]
            original=list(cfg.layer_budget(idx%48))
            c={}
            for name in NAMES:
                v=p[name][j]
                assert v in ref["bank"][j]
                c[name]=control_words([[0]*4,v] if any(v) else [v],original,idx)[-1]
            assert c["current"]==original
            tasks=partition(idx)
            ops={"127":kernel}
            copy={}
            for a in NAMES:
                for b in NAMES:
                    key=label(a,b)
                    if key not in ("zero","127"):
                        ops[key]=Swap(kernel,c[a],c[b])
                        copy[key]=original
            data=measure_layer(idx,opt.states,ops,windows=copy,safe_capture=True,check_production=True,
                               inspect_raw=lambda vs:receipts(vs,tasks))
            assert all(z.seen==[0,192] for k,z in ops.items() if k!="127")
            check(data)
            row=dict(idx=idx,board=board,binary=BINARY,plan=sha256(raw).hexdigest(),record=data)
            with (opt.out/f"wave-{idx}.json").open("x") as f:
                json.dump(row,f,separators=(",",":"),allow_nan=False)
            print("WAVE_DONE",idx,len(ops)+1,flush=True)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--plans",type=Path,default=Path("common_plans.json"))
    p.add_argument("--states",type=Path,default=Path("/states"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--ids",nargs="+",type=int,default=list(range(96,192)))
    assert __debug__
    run(p.parse_args())
