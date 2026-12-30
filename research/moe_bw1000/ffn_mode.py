"""M195. A diagnostic device choice shared by Gate and Tail in one graph.

The primary timing objects are unchanged. These are two *new* kernel objects
with a uniform runtime choice; their paired difference is a sensitivity test.
"""
import ctypes as ct
import json
import hashlib
from pathlib import Path


def check_counts(raw,mode,steps):
    assert mode in (0,1,2,3) and type(steps)==int and steps>=0
    counts=[0,0]
    if mode&2: counts[mode&1]=steps
    assert list(raw)==[mode,*counts,*counts],(raw,mode,steps)
    return counts


def order(i):
    # Within prompt ABBA/BAAB, with the same first/second moment for both
    # policies over two prompts. Keep the prompt as the resampling unit.
    return [(i+x)%2 for x in (0,1,1,0)]


def attach_choice(plan,td):
    raw=json.loads((td/"ffn-handoff.json").read_bytes())
    c=raw["choice"]
    assert raw["verified"] and c["diagnostic"] and c["verified"] and c["same_graph"]
    assert c["control"]=="10/64" and c["product"]=="13/164"
    assert c["sites"]==508 and c["selected"]==16 and c["rounds"]>=16
    assert set(c["libraries"])==set(c["build"])=={"ffn_modegate","ffn_modetail"}
    for name,h in c["libraries"].items():
        b=c["build"][name]
        assert b["source"]==plan["overlay"][name+".hip"]
        assert h==b["binary"]==hashlib.sha256((td/(name+".so")).read_bytes()).hexdigest()
    assert c["exact"]=={"0":[0]*8,"1":[0]*8}
    assert c["mode_counts"]=={"0":[1016,0,1524,0],"1":[0,1016,0,1524]}
    plan["proof"]["libraries"].update(c["libraries"])
    plan["device_crossover"]=dict(libraries=c["libraries"],diagnostic=True)


class Choice:
    def __init__(self,g,t):
        import torch
        from ffn_native import library
        self.state=torch.zeros(5,device="cuda",dtype=torch.int32)
        self.policy=0
        self.libs={}
        def linked(key,sig):
            dll,h=library(key)
            self.libs[key]=h
            fn=getattr(dll,key)
            fn.argtypes=[*sig.argtypes,ct.c_void_p]
            fn.restype=sig.restype
            return lambda *a: fn(*a,self.state.data_ptr())
        self.head=linked("ffn_modegate",g)
        self.tail=linked("ffn_modetail",t)
        self.set(1)

    def set(self,mode):
        import torch
        assert type(mode)==int and mode in range(4)
        assert not torch.cuda.is_current_stream_capturing()
        self.state.zero_()
        self.state[0].fill_(mode)
        self.policy=mode
        assert self.state.tolist()==[mode,0,0,0,0]
        return mode

    def checked(self,n):
        return check_counts(self.state.tolist(),self.policy,n)


def settings(r,args):
    # The host stores rounds in the lab plan. Only the burst is a worker flag.
    rounds=r["rounds"]
    assert type(rounds)==int and rounds>=16
    assert type(args.burst)==int and args.burst>=1
    return rounds,args.burst


def lab(r,args,data,selected,ref,normal,tail,old,grid,front,step):
    import statistics
    import torch
    from bench_five import capture
    from ffn_decode import gate
    from ffn_epilogue import dispatch
    from ffn_router import bitdiff
    obj=Choice(normal,tail)
    rounds,burst=settings(r,args)
    rec=dict(diagnostic=True,libraries=obj.libs,control="10/64",product="13/164",
             mode_counts={},exact={},samples={},rounds=rounds,burst=burst,
             sites=len(data),selected=len(selected),same_graph=True)
    def chain(d):
        tri=gate(d,13,obj.head,front(d))
        return dispatch(old,obj.tail,d,164,triple=tri)
    for z in (0,1):
        obj.set(2+z)
        err=torch.zeros(8,dtype=torch.long,device="cuda")
        for i,d in data.items():
            tri=gate(d,13,obj.head,front(d))
            x,idx,w=tri
            entire=dispatch(old,obj.tail,d,164,True,triple=tri)
            out=(x[:,:768] if z else x,idx,w,*entire,chain(d),
                 dispatch(old,obj.tail,d,164,triple=tri))
            want=(grid(d["gates"]) if z else d["gates"],d["ids"],d["prob"],*ref[i],d["output"],ref[i][0])
            for k,(a,b) in enumerate(zip(out,want,strict=True)):
                assert a.shape==b.shape and a.dtype==b.dtype
                err[k]+=bitdiff(a,b)
        # Two Gate calls and three Tail calls per site. Independently
        # account for every producer and consumer even when outputs match.
        count=[0,0,0,0]
        for k,n in ((z,2),(2+z,3)): count[k]=n*len(data)
        assert obj.state.tolist()==[2+z,*count]
        rec["exact"][z]=err.tolist()
        assert not any(rec["exact"][z])
        rec["mode_counts"][z]=count
    obj.set(1)
    switch,outs=capture(lambda:tuple(chain(data[i]) for i in selected))
    outside=[capture(lambda k=k:tuple(step(data[i],*k) for i in selected))
             for k in ((10,64),(13,164))]
    def valid(out):
        for i,v in zip(selected,out,strict=True):
            assert not bitdiff(v,data[i]["output"]).item()
    for _,y in outside: valid(y)
    # Same graph, same buffers. Activate stamps in checks only.
    for z in (2,3,1,0):
        obj.set(z)
        switch.replay()
        obj.checked(len(selected))
        valid(outs)
    start,end=(torch.cuda.Event(enable_timing=True) for _ in range(2))
    order=("old","new","a","b")
    values=rec["samples"]={k:[] for k in order}
    for i in range(rounds):
        for offset in (0,1,3,2):
            q=(i+offset)%4
            obj.set(q%2)
            graph=outside[q][0] if q<2 else switch
            start.record()
            for _ in range(burst):
                graph.replay()
            end.record()
            end.synchronize()
            values[order[q]].append(start.elapsed_time(end)*1000/(len(selected)*burst))
            obj.checked(len(selected)*burst)
    valid(outs)
    rec["us_per_layer"]={k:statistics.median(v) for k,v in values.items()}
    rec["verified"]=True
    rec["build"]={k:json.loads(Path(k+"-build.json").read_bytes()) for k in obj.libs}
    r["choice"]=rec
    print("M195",rec["us_per_layer"],flush=True)
