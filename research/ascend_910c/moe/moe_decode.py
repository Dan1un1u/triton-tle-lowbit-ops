"""Decode experiments. Keep the live NZ weight and exact INT32 output."""
import torch
import torch_npu
from moe_bins import invoke

DOWN = ("full128","full160","stripe128","stripe160")


def router(name,x,w):
    """The 128 router logits are BF16. No copy of a matrix is permitted here."""
    assert name in ("v2048","nd","vsnake","vweave")
    assert x.shape==(1,2048) and w.shape==(128,2048)
    assert w.dtype==x.dtype==torch.bfloat16 and x.device==w.device
    assert x.is_contiguous() and w.is_contiguous()
    assert torch_npu.get_npu_format(w) in (0,2)
    values=torch.empty((1,128),dtype=x.dtype,device=x.device)
    invoke("moe_dot","moe_dot_"+name,8,x,w,values)
    return values


def decode_down(name,x,w,ids):
    assert name in DOWN and x.is_contiguous() and x.shape==(8,384)
    assert w.shape==(128,384,2048) and x.dtype==w.dtype==torch.int8
    assert torch_npu.get_npu_format(w)==29
    assert ids.dtype==torch.int32 and ids.is_contiguous() and ids.numel()==8
    y=torch.empty((8,2048),device=x.device,dtype=torch.int32)
    invoke("moe_cube","moe_down_"+name,24,x,w,ids,y)
    return y


PICKS = {"one":2, "pair":3, "wide":9}
OFFSETS = {}


def table(device):
    if device not in OFFSETS:
        keys = list(range(128)) + list(range(0,64,8)) + list(range(4,64,8))
        OFFSETS[device] = torch.tensor(keys, dtype=torch.int32, device=device)
    return OFFSETS[device]


def pick(name,x,logits):
    assert x.is_contiguous() and x.shape==(1,2048)
    assert logits.is_contiguous() and logits.shape==(1,128)
    assert x.dtype==logits.dtype==torch.bfloat16 and x.device==logits.device
    def buf(shape,dtype):
        return torch.empty(shape,dtype=dtype,device=x.device)
    p=buf((1,8),torch.bfloat16)
    ids=buf((1,8),torch.int32)
    act=buf((8,2048),torch.int8)
    order=buf(8,torch.int32)
    ends=buf(128,torch.int64)
    scale=buf(8,torch.float32)
    sorted_ids=buf(8,torch.int32)
    result=(p,ids,act,order,ends,scale,sorted_ids)
    invoke("moe_pick","moe_pick_"+name,PICKS[name],x,logits,table(x.device),*result)
    return result


def act(raw,ids,s,weights):
    assert raw.shape==(8,768) and raw.dtype==torch.int32
    assert weights.shape==(128,768) and weights.dtype==torch.float32
    assert ids.shape==(8,) and ids.dtype==torch.int32
    assert s.numel()==8 and s.dtype==torch.float32
    assert all(v.is_contiguous() for v in (raw,ids,s,weights))
    q=torch.empty((8,384),dtype=torch.int8,device=raw.device)
    scale=torch.empty(8,dtype=torch.float32,device=raw.device)
    invoke("moe_pick","moe_gate_act",8,raw,ids,s,weights,q,scale)
    return q,scale


GATE_VARIANTS=("row","row2","tile2")

def decode_gate(x,w,ids,method="stream"):
    assert x.shape==(8,2048) and x.is_contiguous() and x.dtype==torch.int8
    assert w.shape==(128,2048,768) and w.dtype==torch.int8 and torch_npu.get_npu_format(w)==29
    assert ids.shape==(8,) and ids.is_contiguous() and ids.dtype==torch.int32
    raw=torch.empty((8,768),device=x.device,dtype=torch.int32)
    if method=="stream":
        invoke("moe_cube","moe_gate_stream",24,x,w,ids,raw)
    elif method in ("gate2","gate3","gate4","gate6"):
        invoke("moe_read","moe_read_"+method,24,x,w,ids,raw)
    else:
        assert method in GATE_VARIANTS
        invoke("moe_gemv","moe_gate_"+method,24,x,w,ids,raw)
    return raw


def extend(methods,expected,r,w,gw,gs,dw,ds,candidates):
    for name in candidates:
        if name in DOWN:
            methods["down:"+name]=lambda n=name:decode_down(n,r["down_input"],dw,r["experts"])
        elif name in PICKS:
            expected["pick"]=expected["topk"]+expected["route"]
            methods["pick:"+name]=lambda n=name:pick(n,r["input"],r["logits"])
        elif name=="gate":
            methods["gate:stream"]=lambda:decode_gate(r["x"],gw,r["experts"])
        elif name in GATE_VARIANTS:
            methods["gate:"+name]=lambda n=name:decode_gate(r["x"],gw,r["experts"],n)
        elif name=="act":
            methods["act:direct"]=lambda:act(r["gate_raw"],r["experts"],r["rs"],gs)
        else:
            raise ValueError(name)
