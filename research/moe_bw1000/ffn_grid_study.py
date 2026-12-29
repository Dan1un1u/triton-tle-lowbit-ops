"""M142. HIP graph microprobe for a cross-block dependency, not a GEMV result."""
import ctypes as ct
import json
from pathlib import Path
import statistics as st

import torch

from ffn_native import library


def reference(src, route):
    # Each 16-lane output consumes 16 x 16 x uint4.
    left=src.reshape(len(src),16,2048,16,4)
    for axis in (4,3,1):
        while left.shape[axis]>1:
            a,b=left.chunk(2,dim=axis)
            left=a^b
        left=left.squeeze(axis)
    assert left.shape==(len(src),2048)
    v=route^(left[:,:1024]^left[:,1024:])[:,None,:]
    right=v.reshape(len(src),128,4,4,64).sum(dim=(2,4)).int()
    return left.contiguous(),right


def study(report):
    n=16
    lib,stamp=library("ffn_grid")
    report["libraries"]["ffn_grid"]=stamp
    attr="enabled units regs private_bytes blocks_per_unit begin issue end read_node attr cooperative instantiate launch sync".split()
    val=(ct.c_int*len(attr))(*([-1]*len(attr)))
    marker=torch.zeros(128,dtype=torch.int32,device="cuda")
    torch.cuda.synchronize()
    probe=lib.grid_probe
    probe.argtypes=[ct.POINTER(ct.c_int),ct.c_void_p]
    probe.restype=ct.c_int
    rc=probe(val,marker.data_ptr())
    assert rc==0,rc
    attrs=dict(zip(attr,list(val)))
    attrs["valid_blocks"]=int(marker.sum())
    enabled=attrs["enabled"]==1 and attrs["cooperative"]==1 and attrs["valid_blocks"]==128
    if enabled:
        assert attrs["blocks_per_unit"]*attrs["units"]>=128
        assert all(attrs[k]==0 for k in ("begin","issue","end","read_node","attr","instantiate","launch","sync"))
    modes={0:"split",1:"independent"}
    if enabled:
        modes[3]="grid"
    print("capture",attrs,flush=True)
    report.update(probe=attrs,graphs=n,note="synthetic dependency only; independent reads a prepared copy")
    file=Path("ffn-grid.json")
    file.write_text(json.dumps(report,allow_nan=False)+"\n")
    torch.manual_seed(142)
    def rnd(*s):
        return torch.randint(-2**30,2**30,(n,*s),dtype=torch.int32,device="cuda")
    src=rnd(2048,1024)
    route=rnd(128,1024)
    mock,expected=reference(src,route)
    mid=torch.empty_like(mock)
    out=torch.empty_like(expected)
    fn=lib.grid_run
    fn.restype=ct.c_int
    fn.argtypes=[ct.c_void_p,ct.c_int]+[ct.c_void_p]*5
    stream=torch.cuda.Stream()
    addresses=[[x[i].data_ptr() for x in (src,route,mid,out,mock)] for i in range(n)]
    torch.cuda.synchronize()
    graphs={}
    with torch.cuda.stream(stream):
        for mode,name in modes.items():
            graph=graphs[name]=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,stream=stream,capture_error_mode="thread_local"):
                for p in addresses:
                    rc=fn(stream.cuda_stream,mode,*p)
                    assert rc==0,(mode,rc)
            for seed in (-1,0,142):
                mid.fill_(seed)
                out.fill_(seed)
                graph.replay()
                assert torch.equal(mock,mid) and torch.equal(expected,out), name
        times={name:[] for name in graphs}
        marks=[]
        for i in range(report["rounds"]+5):
            order=list(graphs)
            order=order[i%len(order):]+order[:i%len(order)]
            if i//len(order)%2:
                order.reverse()
            for name in order:
                a,b=(torch.cuda.Event(enable_timing=True) for _ in range(2))
                a.record()
                graphs[name].replay()
                b.record()
                if i>=5:
                    marks.append((name,a,b))
        stream.synchronize()
        for name,a,b in marks:
            times[name].append(a.elapsed_time(b)*1000/n)
    report.update(verified=True,us=times,median={k:st.median(v) for k,v in times.items()})
    file.write_text(json.dumps(report,allow_nan=False)+"\n")
    print(report["median"])
