"""Replay exactly the Router activations and tiny BF16 projection from this model."""
import json
from pathlib import Path
from statistics import median
import torch
import torch_npu

from moe_router import select


def weight(layer,device):
    import safetensors
    root = Path("/model")
    key = f"model.layers.{layer}.mlp.gate.weight"
    name = json.loads((root/"model.safetensors.index.json").read_bytes())["weight_map"][key]
    assert name == Path(name).name
    with safetensors.safe_open(root/name,framework="pt",device="cpu") as f:
        w = f.get_tensor(key)
        assert w.shape==(128,2048) and w.dtype==torch.bfloat16
        return w.to(device)


def original(logits):
    from vllm_ascend.device.device_op import DeviceOperator
    prob,ids,_ = DeviceOperator.moe_gating_top_k(
        logits,k=8,k_group=1,group_count=1,group_select_mode=1,renorm=1,norm_type=0,out_flag=False,
        routed_scaling_factor=1.,eps=1.e-20,bias_opt=None)
    return prob,ids


def compare(pair,ref):
    q,i = [x.cpu() for x in pair]
    p,j = ref
    assert (p.dtype, p.shape, j.dtype, j.shape)==(q.dtype,q.shape,i.dtype,i.shape)
    assert torch.isfinite(q).all() and i.min()>=0 and i.max()<128
    ranked,idx = i.sort(dim=1)
    assert (ranked[:,1:]!=ranked[:,:-1]).all()
    return dict(id=(i!=j).sum().item(),membership=(ranked!=j.sort(dim=1).values).any(dim=1).sum().item(),
                prob=(q.view(torch.int16)!=p.view(torch.int16)).sum().item(),
                rel_l2=float((q.float()-p.float()).norm()/p.float().norm()),
                max_abs=float((p.float()-q.float()).abs().max()))


def run(data,layer,args,rank,measure,collect):
    import vllm_ascend.utils as u
    u.bootstrap_custom_op_env(include_vendor_lib=True)
    assert u.enable_custom_op()
    dev=f"npu:{rank}"
    w=weight(layer,dev)
    y=torch.nn.functional.linear(data["raw"].to(dev),w)
    expected=(data["probs"],data["topk_ids"])
    funcs={"base":lambda m:original(y)}
    for method in args.router:
        funcs[method]=lambda m,k=method:select(k,y)
    diffs={}
    for name,fn in funcs.items():
        diffs[name]=compare(fn(None),expected)
        print("ROUTER_COMPARE",rank,layer,name,diffs[name],flush=True)
        if name=="base":
            assert diffs[name]["prob"]==diffs[name]["id"]==0, "router input mismatch"
    rows=measure(funcs,args.reps,args.inner)
    if args.trace:
        collect(funcs,layer)
    for name,fn in funcs.items():
        assert compare(fn(None),expected)==diffs[name]
    result={key:round(median(r["ms"]/r["inner"] for r in rows if r["name"]==key),6) for key in funcs}
    print("ROUTER_MS",rank,layer,result,flush=True)
    return dict(layer=layer,samples=rows,differences=diffs,summarized=result)
