"""Can S296 amdhip graphs switch two hand-coded kernels without a second engine?"""
import ctypes as ct
from functools import lru_cache
import json
from pathlib import Path
import statistics
import torch
from ffn_native import library,sha


@lru_cache(maxsize=1)
def api():
    lib,digest=library("ffn_graph")
    mark=lib.ffn_graph_mark
    mark.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_int]
    mark.restype=ct.c_int
    update=lib.ffn_graph_update
    update.argtypes=[ct.c_void_p]*4+[ct.c_int,ct.c_int,ct.POINTER(ct.c_int)]
    update.restype=ct.c_int
    return mark,update,digest


def graph(fn):
    q=torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(q):
        data=fn()
    q.instantiate()
    assert q.raw_cuda_graph() and q.raw_cuda_graph_exec()
    return q,data


def patch(target,a,b,n,mode):
    info=(ct.c_int*4)()
    rc=api()[1](target.raw_cuda_graph(),target.raw_cuda_graph_exec(),a.raw_cuda_graph(),
                b.raw_cuda_graph(),n,mode,info)
    if rc or info[2]!=n or info[3]!=(0 if mode<0 else n):
        raise RuntimeError(("graph parameter update",rc,mode,list(info)))
    return list(info)


def probe():
    mark=api()[0]
    value=torch.zeros((3,),device="cuda",dtype=torch.int32)
    def call(i,k):
        rc=mark(torch.cuda.current_stream().cuda_stream,value[i:i+1].data_ptr(),k)
        if rc: raise RuntimeError(("probe",rc))
    call(0,0)
    call(0,1)
    torch.cuda.synchronize()
    a,_=graph(lambda:call(0,0))
    b,_=graph(lambda:call(0,1))
    dst,_=graph(lambda:(call(1,0),call(2,0)))
    info=[]
    for mode in (-1,1,0,1,0):
        value.zero_()
        torch.cuda.synchronize()
        data=patch(dst,a,b,2,mode)
        dst.replay()
        got=value.tolist()
        expect=1+int(mode==1)
        assert got==[0,expect,expect],(mode,got)
        info.append((mode,data,got))
    return info


def libraries():
    from ffn_decode import prepare,load_tail,candidate
    old=prepare()
    post,ref=load_tail()
    alt,gate_sha=candidate()
    more,tail_sha=library("ffn_tail")
    extra=more.ffn_tail
    extra.restype,extra.argtypes=post.restype,post.argtypes
    return (old,post,alt,extra),dict(ffn_rank=gate_sha,ffn_tail=tail_sha,ffn_graph=api()[2])


def instances(site,fns,head=10,tail=18):
    from ffn_decode import gate
    from ffn_epilogue import dispatch
    f,a,g,b=fns
    def z(k):
        return dispatch(a,b,site,k)
    steps=[lambda:gate(site,0,f),lambda:gate(site,head,g),lambda:z(31),lambda:z(tail)]
    for op in steps: op()
    torch.cuda.synchronize()
    # Retain all graphs and tensor references for the lifetime of the experiment.
    return [graph(op) for op in steps]


def switch(dst,pairs,n,top,tail):
    torch.cuda.synchronize()
    a,b,c,d=[g for g,_ in pairs]
    return [patch(dst,a,b,n,top),patch(dst,c,d,n,tail)]


def study(cases,paths,plan,r,args):
    from ffn_decode import decode_rows,gate,norm
    from ffn_epilogue import dispatch
    def save():
        Path("ffn-replay.json").write_text(json.dumps(r,allow_nan=False)+"\n")
    r["diagnostic"]=True
    for name,h in plan["decode"].items(): assert sha(Path(name+".so"))==h
    print("Begin HIP graph isolated update",flush=True)
    r["controls"]=plan["decode"]
    r["marker"]=probe()
    print("markers",r["marker"],flush=True)
    save()
    fns,r["libraries"]=libraries()
    f,a,g,b=fns
    rows=decode_rows(cases,paths)
    sub=[rows[i,t] for t in (0,43,86,126) for i in (0,12,24,47)]
    pairs=instances(sub[0],fns)
    def call(d,alt):
        mid=gate(d,10 if alt else 0,g if alt else f,norm(d))
        return dispatch(a,b,d,18 if alt else 31,triple=mid)
    def launch(alt):
        return [call(d,alt) for d in sub]
    def check(out):
        assert all(torch.equal(x.view(torch.int16),d["output"].view(torch.int16))
                   for x,d in zip(out,sub,strict=True))
    for j in (0,1):
        check(launch(j))
        for v in rows.values():
            assert torch.equal(call(v,j).view(torch.int16),v["output"].view(torch.int16))
    r["checks"]=dict(per_path=len(rows),exact=True,batch=len(sub))
    print("all live sites",r["checks"],flush=True)
    save()
    torch.cuda.synchronize()
    target,out=graph(lambda:launch(False))
    # Compare with separately captured candidate. S296 inputs and output allocation
    # locations remain unchanged through all parameter update calls.
    candidate,alt=graph(lambda:launch(True))
    print("captured",flush=True)
    r["original"]=switch(target,pairs,len(sub),-1,-1)
    configs={"s296":(0,0),"rank":(1,0),"tail":(0,1),"both":(1,1),"direct":None}
    rec=r["settings"]={}
    t={k:[] for k in configs}
    for i in range(r["rounds"]):
        for key in (list(configs)[::-1] if i%2 else configs):
            modes=configs[key]
            if modes is not None:
                info=switch(target,pairs,len(sub),*modes)
                assert rec.setdefault(key,info)==info
                q,y=target,out
            else:
                q,y=candidate,alt
            for v in y: v.fill_(float("nan"))
            q.replay()
            check(y)
            q.replay()
            begin=torch.cuda.Event(enable_timing=True)
            end=torch.cuda.Event(enable_timing=True)
            begin.record()
            for _ in range(args.burst): q.replay()
            end.record()
            end.synchronize()
            t[key].append(1000.*begin.elapsed_time(end)/args.burst/len(sub))
            check(y)
    switch(target,pairs,len(sub),0,0)
    target.replay()
    check(out)
    r["timings"]=dict(samples_us=t,median_us={k:statistics.median(v) for k,v in t.items()})
    del r["tests"]
    print("independent graph, switched graph per layer",r["timings"]["median_us"],flush=True)
    r["verified"]=True
    save()
