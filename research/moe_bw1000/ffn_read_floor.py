"""M157. Matched-footprint checksums for Decode projections.

These probes consume the selected experts on device but get the IDs for
free. They do not generate model outputs. The fastest checksum is an
achieved service point, not a lower bound on a GEMV or a valid model arm.
"""
import torch
import triton
import triton.language as tl
from bench_five import paired

# Number of routes sharing one workgroup, KiB per route and workgroup.
CASES=((1,3),(1,6),(1,12),(4,12),(8,12))


@triton.jit
def _touch(W,Ids,Out,E:tl.constexpr,R:tl.constexpr,B:tl.constexpr):
    cols:tl.constexpr=E//(3*B)
    p=tl.program_id(0)
    route=p//cols*R+tl.arange(0,R)
    e=tl.load(Ids+route).to(tl.int32)
    start=e*E+(p%cols)*(3*B)
    addr=W+start[:,None]+tl.arange(0,B)[None,:]
    a=tl.load(addr)
    b=tl.load(addr+B)
    c=tl.load(addr+(2*B))
    z=tl.xor_sum(a^b^c,axis=1)
    tl.store(Out+route*cols+p%cols,z)


def reference(words,ids,n):
    a=words.view(128,-1).index_select(0,ids.long().flatten()).view(8,-1,3,n)
    y=a[:,:,0,:]^a[:,:,1,:]^a[:,:,2,:]
    while y.shape[-1]>1:
        u,v=y.chunk(2,-1)
        y=u^v
    return y.squeeze(-1)


def probe(data,gate_fn,down_fn,report,args):
    from moe_next import binary_id
    rows=len(data)
    assert rows==16
    report["read_control"]="preselected weights, checksum only"
    report["read_probes"]={}
    for label,wname,size,compute in (("gate","w",3<<20,gate_fn),("down","dw",3<<19,down_fn)):
        values=[d[wname].view(torch.int32).view(128,-1) for d in data]
        assert all(w.is_contiguous() and w.shape[1]*4==size for w in values)
        ids=[d["ids"].contiguous().view(8) for d in data]
        for ix in ids:
            assert ix.unique().numel()==8 and int(ix.min())>=0 and int(ix.max())<128
        meta=report["read_probes"][label]=dict(bytes_per_layer=8*size,objects={})
        expected={}
        funcs={"compute":lambda:tuple(compute(d) for d in data)}
        def launch(r,b,index,record=False):
            words=values[index]
            cols=words.shape[1]//(3*b)
            assert words.shape[1]==cols*(3*b)
            y=words.new_empty((8,cols))
            h=_touch[(8//r*cols,)](words,ids[index],y,words.shape[1],r,b,
                                 num_warps=r,num_stages=1,enable_fp_fusion=False)
            if record:
                obj=dict(kernel=binary_id(h),groups=8//r*cols,output_bytes=y.numel()*4,
                         shared=h.metadata.shared)
                key=f"r{r}_b{3*b//256}"
                assert meta["objects"].setdefault(key,obj)==obj
            return y
        for r,k in CASES:
            b=k*256//3
            key=f"r{r}_b{k}"
            if k not in expected:
                expected[k]=[reference(w,i,b) for w,i in zip(values,ids,strict=True)]
            for index,goal in enumerate(expected[k]):
                assert torch.equal(launch(r,b,index,True),goal)
            funcs[key]=lambda r=r,b=b:tuple(launch(r,b,i)for i in range(rows))
        t,results=paired(funcs,rounds=report["rounds"],burst=args.burst)
        for k,v in results.items():
            want=([d["gates" if label=="gate" else "output"] for d in data] if k=="compute"
                  else expected[int(k.split("_b")[1])])
            assert all(torch.equal(y,goal) for y,goal in zip(v,want,strict=True)),(label,k)
        t["us_per_layer"]={k:v/rows for k,v in t["median_us"].items()}
        report["times"]["read_"+label]=t
        print("M157",label,t["us_per_layer"],flush=True)
