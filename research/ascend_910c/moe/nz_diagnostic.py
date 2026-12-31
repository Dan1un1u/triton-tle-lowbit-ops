"""Isolate Down input storage, addressing and aggregation. No timings or tensor export."""
from __future__ import annotations

import ctypes
from pathlib import Path


def physical_audit(weight,host):
    """Read one owned allocation synchronously. Never serialize device pointers or model data."""
    import torch
    from moe_nz import assert_nz,EXPERTS,K,N
    assert_nz(weight)
    size=EXPERTS*K*N
    assert host.device.type=="cpu" and host.dtype==torch.int8 and host.numel()==size
    # Format casts can round trip correctly while a handwritten address formula is wrong.
    # Use ACL to copy bytes rather than asking a layout-aware CPU conversion for values.
    dst=torch.empty(size,device="cpu",dtype=torch.int8)
    acl=ctypes.CDLL("libascendcl.so")
    raw=acl.aclrtMemcpy
    raw.restype=ctypes.c_int
    raw.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.c_void_p,ctypes.c_size_t,ctypes.c_int]
    torch.npu.synchronize()
    code=raw(dst.data_ptr(),size,weight.data_ptr(),size,2)
    if code:
        raise RuntimeError(f"private NZ byte check failed, ACL {code}")
    nd=host.permute(0,2,4,1,3).reshape(EXPERTS,K,N)
    def as_nz(width):
        return nd.reshape(EXPERTS,K,N//width,width).transpose(1,2).contiguous().view(-1)
    result=dict(size=size,physical_bytes=weight.untyped_storage().nbytes())
    for width in (32,16):
        result[f"wrong_{width}"]=int((as_nz(width)!=dst).sum())
    result["wrong_nd"]=int((nd.reshape(-1)!=dst).sum())
    return result,nd


def one_hot(device,nd):
    # Eight rows select the same feature and the same expert. With scale_row
    # 128 and scale_col 1 each contributor is an exact signed byte, so the
    # expected INT32 sum of the eight routes is 8 times that byte.
    import torch
    from moe_nz import K
    n=32768
    tokens=torch.arange(n)
    expert=tokens//256
    feature=(tokens%256+128*(expert%3))%K
    lhs=torch.zeros((n,K),dtype=torch.int8)
    lhs[tokens,feature]=1
    x=lhs.repeat_interleave(8,dim=0).to(device)
    ids=tokens.to(torch.int32).repeat_interleave(8).to(device)
    rows=torch.full((n*8,),128.,dtype=torch.float32,device=device)
    ws=torch.ones((128,2048),dtype=torch.bfloat16,device=device)
    start=torch.arange(0,n*8,128,dtype=torch.int32)
    plan=tuple(a.to(device) for a in (start,start+128,start//2048,torch.tensor(len(start),dtype=torch.int32)))
    expected=nd[expert,feature].to(torch.int32)*8
    return (x,rows,ws,plan,ids),expected


def diff(a,b):
    if a.shape!=b.shape or a.dtype!=b.dtype:
        raise ValueError("mismatch in the output contract")
    delta=(a!=b)
    changed=int(delta.sum())
    if not changed:
        return dict(changed=0,values=a.numel())
    import torch
    columns=delta.sum(0).view(-1,32).sum(1)
    per_row=delta.sum(1)
    ref=b.float()
    return dict(changed=changed,values=a.numel(),l2=float((a.float()-ref).norm()/ref.norm().clamp_min(1)),
                per_32_columns=columns.tolist(),first_column=int((delta.any(0)).nonzero()[0]),
                rows=int(torch.count_nonzero(per_row)),first_row=int((per_row>0).nonzero()[0]))


def run(data,xs,layer,args,rank):
    import torch
    from moe_columns import load,prepare
    from moe_nz import replay_nz,Panel
    import dma_runtime

    arms=args.down_panel
    if not arms or "base" not in arms or any(not k.isalnum() for k in arms):
        raise ValueError("diagnostic needs a base and named builds")
    if args.trace or args.operator_graph or len(args.layers)!=1:
        raise ValueError("inspect a single layer outside timed graphs")
    physical=replay_nz(xs[1])
    storage,nd=physical_audit(physical,data["down_packed"])
    print("CHECK_NZ_BYTES",rank,storage,flush=True)
    if storage["wrong_32"]!=0:
        # Preserve the physical diagnosis, do not run a kernel on the wrong view.
        return dict(layer=layer,storage=storage,ok=False)
    result=dict(layer=layer,storage=storage,binaries={},cases={},ok=True)
    hot,goal=one_hot(xs[0].device,nd)
    prepared,_=prepare(xs)
    x,w,r,ws,plan,ids,acc=prepared
    # Initialize the plain control and the mixed objects for the same input ABI.
    kernels={}
    for arm in arms:
        kernel,_,meta=load(Path("/columns")/arm,512,prepared)
        if (arm=="base")==("weight_layout" in meta):
            raise ValueError("wrong panel control")
        result["binaries"][arm]=meta
        kernels[arm]=kernel

    def project(arm,args):
        x,rows,scale,plan,ids=args
        y=torch.zeros((4,32768,512),device=x.device,dtype=torch.float32)
        for index in range(4):
            first=index*512
            weight=w[:,index*2:index*2+2] if arm=="base" else Panel(physical,first,512)
            dma_runtime.launch({"half":kernels[arm]},"half",x,weight,rows,
                               scale[:,first:first+512],plan,ids,y[index])
        torch.npu.synchronize()
        # Compare on the CPU and keep the original signs of all int32 codes.
        return y.view(torch.int32).cpu().transpose(0,1).reshape(32768,2048)
    live=(x,r,ws,plan,ids)
    for label,operands in (("unit",hot),("routes",live)):
        ref=goal if label=="unit" else project("base",live)
        case=result["cases"][label]={}
        for arm in arms:
            trial=project(arm,operands)
            obs=case[arm]=diff(trial,ref)
            result["ok"] &= obs["changed"]==0
            print("CHECK_NZ_OUTPUT",rank,label,arm,obs["changed"],obs.get("l2",0),flush=True)
    return result
