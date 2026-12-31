"""D263. Same graph, same real eight expert outputs, independent reduction-order check."""
from pathlib import Path
import ctypes as c
import json
import hashlib
import torch

from expert_tail import cases_from_graph, reference, run, swiglu_int8, paired


def load():
    lib=Path("down_tail.so").resolve(strict=True)
    fn=c.CDLL(str(lib)).tail
    fn.argtypes=[c.c_void_p]*10+[c.c_float,c.c_int,c.c_int,c.c_void_p]
    fn.restype=c.c_int
    return fn,hashlib.sha256(lib.read_bytes()).hexdigest()


def launch(fn,case,mode,tree,check=False):
    gate,w,ws,ids,prob,factor=case
    assert gate.shape==(8,1536) and gate.dtype==torch.bfloat16
    assert w.shape==(128,2048,768) and w.dtype==torch.int8
    assert ws.numel()==128*2048 and ws.dtype==torch.float32
    assert ids.numel()==prob.numel()==8 and ids.dtype==torch.int32 and prob.dtype==torch.float32
    assert all(x.is_cuda and x.device==gate.device and x.is_contiguous() for x in case[:5])
    y=torch.empty((1,2048),device=gate.device,dtype=gate.dtype)
    if mode<10:
        code,scale=swiglu_int8(gate)
    elif check:
        code=torch.empty((8,768),device=gate.device,dtype=torch.int8)
        scale=torch.empty(8,device=gate.device,dtype=torch.float32)
    else:
        code,scale=None,None
    x,s=(code,scale) if mode<10 else (None,None)
    u,v=(code,scale) if mode>=10 and check else (None,None)
    status=fn(*(None if x is None else x.data_ptr() for x in (gate,x,s,w,ws,ids,prob,y,u,v)),
              factor,mode,tree,torch.cuda.current_stream().cuda_stream)
    if status:
        raise RuntimeError(f"tail HIP status {status}")
    return (y,code,scale) if check else y


def reductions(fn,cases):
    # Test only the reduction order. Every tree receives exactly the same
    # rounded Down values, original quantizer and scalar routing weights.
    counts=torch.zeros(6,device="cuda",dtype=torch.int32)
    variants=[]
    for _ in range(32):
        for case in cases:
            gate,w,ws,ids,prob,f=case
            g=torch.randn_like(gate)
            p=torch.randn_like(prob).softmax(0)
            variants.append((g,w,ws,ids,p,f))
    for d in variants:
        y=run(d,None)
        for tree in range(6):
            counts[tree]+=torch.count_nonzero(y!=launch(fn,d,2,tree))
    return dict(rounds=len(variants),changed=counts.tolist())


def stress(fn,cases,mode,tree):
    # Same selected experts and weight layouts. Additional activations
    # exercise exact zero, half-way rounding, normal and wide logits.
    checked=0
    counts=torch.zeros(4,dtype=torch.int64,device="cuda")
    worst=torch.zeros(3,device="cuda")
    for i in range(1024):
        x,*rest=cases[i%len(cases)]
        g=torch.randn_like(x)*[1.,.125,4.,16.,0.,1.,.5,8.][(i//4)%8]
        if (i//4)%8==5:
            g[:,0:256]=x[:,0:256]
        data=(g,*rest)
        y=launch(fn,data,mode,tree,True)
        ref=run(data,None,True)
        exact=launch(fn,data,mode,tree)
        errors=torch.stack([(u!=v).sum() for u,v in zip(y,ref,strict=True)]+[(exact!=y[0]).sum()])
        counts+=errors
        delta=torch.stack([(u.float()-v.float()).norm()/v.float().norm().clamp_min(1.e-20)
                           for u,v in zip(y,ref,strict=True)])
        worst=torch.maximum(worst,delta)
        checked+=1
    return dict(rows=checked*8,changed=counts.tolist(),worst_l2=worst.tolist(),mode=mode)


def main():
    torch.manual_seed(263)
    torch.set_num_threads(4)
    cases,layers=cases_from_graph()
    fn,sha=load()
    probe=reductions(fn,cases)
    print(probe,flush=True)
    tree=min(range(6),key=lambda i:probe["changed"][i])
    control=[run(data,None,True) for data in cases]
    refs=[reference(data) for data in cases]
    modes=[0,24,26,27,29,30,31]
    checks={}
    def error(a,b):
        return float((a.float()-b.float()).norm()/b.float().norm().clamp_min(1.e-20))
    def invoke(mode):
        if not mode:
            return tuple(run(data,None) for data in cases)
        return tuple(launch(fn,d,mode,tree) for d in cases)
    for mode in modes:
        group=checks[str(mode)]=[]
        for data,base,ref in zip(cases,control,refs,strict=True):
            value=launch(fn,data,mode,tree,True) if mode else run(data,None,True)
            assert all(torch.isfinite(y).all() for y in value)
            group.append(dict(changed=[int((x!=y).sum()) for x,y in zip(value,base,strict=True)],
                              l2=[error(x,y) for x,y in zip(value,ref,strict=True)]))
        print(mode,[r["changed"] for r in group],flush=True)
    timing,outputs=paired({str(m):lambda m=m:invoke(m) for m in modes},rounds=65,burst=12)
    for k,row in outputs.items():
        for y,known,test,ref in zip(row,outputs["0"],checks[k],refs,strict=True):
            test.update(timed=int((y!=known).sum()),timed_l2=error(y,ref[0]))
        print(k,round(timing["median_us"][k]/4,5),max(r["timed"] for r in checks[k]),flush=True)
    tests={}
    state=torch.cuda.get_rng_state()
    for m in (24,26,27,29,30,31):
        torch.cuda.set_rng_state(state)
        tests[str(m)]=stress(fn,cases,m,tree)
        print("stress",tests[str(m)],flush=True)
    extra=tests["24"]
    from tail_grid import check as check_activation
    activation=check_activation()
    print("activation grid",activation,flush=True)
    report=dict(complete=True,library=sha,activation=activation,probe=probe,tree=tree,layers=layers,timing=timing,tests=checks,
                stress=extra,math_stress=tests)
    Path("wave-tail.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    with torch.no_grad():
        main()
