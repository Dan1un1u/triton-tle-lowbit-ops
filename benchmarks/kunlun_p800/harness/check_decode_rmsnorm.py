"""Isolate the per-token BF16 residual, RMS and W8A8 output stages on P800."""
import json
from functools import partial
from pathlib import Path
from statistics import median

import torch
import vllm_xpu._C

from backends.kunlun_p800.raw_prefill import _gather_norm_kernel
from portable.rmsnorm import _rmsnorm
from backends.kunlun_p800.decode_rmsnorm import _rmsnorm_decode_packed


def l2(actual, expected):
    return float((actual.float()-expected.float()).norm()/expected.float().norm().clamp_min(1e-20))


def reference(x, r, weight, eps):
    total=x.float() if r is None else x.float()+r.float()
    normalized=((total*torch.rsqrt(total.square().mean(-1,keepdim=True)+eps)).bfloat16().float()
                *weight.float()).bfloat16()
    peak=normalized.float().abs().amax(-1)
    inverse=127.0/torch.where(peak>0.0,peak,1.0)
    codes=(normalized.float()*inverse[:,None]).round().clamp(-127,127).to(torch.int8)
    return normalized, total.bfloat16(), codes, peak*(1/127.0)


def samples(fn, setup):
    copies=24
    setup()
    fn(0)
    torch.cuda.synchronize()
    setup()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for i in range(copies):
            fn(i)
    for _ in range(3):
        setup()
        graph.replay()
    torch.cuda.synchronize()
    result=[]
    for _ in range(13):
        setup()
        a,b=(torch.cuda.Event(enable_timing=True) for _ in range(2))
        a.record()
        graph.replay()
        b.record()
        b.synchronize()
        result.append(a.elapsed_time(b)*1000/copies)
    return result


def run_case(path, has_residual):
    d=torch.load(path,map_location="cpu",weights_only=True)
    ix=torch.linspace(0,8191,24).long()
    x=d["input"][ix].bfloat16().contiguous()
    res=d["residual"][ix].bfloat16().contiguous() if has_residual else None
    w=d["weight"].reshape(2048).bfloat16().contiguous()
    eps=float(d["eps"])
    x[-1].zero_()
    if has_residual:
        x[-2] = -res[-2]
        res[-1].zero_()
    ex=reference(x,res,w,eps)
    xd,w=x.cuda(),w.cuda()
    rd=res.cuda() if has_residual else None
    y=torch.empty_like(xd)
    out_res=torch.empty_like(xd)
    q=torch.empty_like(xd,dtype=torch.int8)
    scale=torch.empty(24,device=xd.device,dtype=torch.float32)

    def reset():
        y.copy_(xd)
        if has_residual:
            out_res.copy_(rd)

    def norm_vendor(i):
        if has_residual:
            torch.ops._C.fused_add_rms_norm(y[i:i+1],out_res[i:i+1],w,eps)
        else:
            torch.ops._C.rms_norm(y[i:i+1],xd[i:i+1],w,eps)

    def quant_vendor(i):
        norm_vendor(i)
        torch.ops._C.dynamic_scaled_int8_quant(q[i:i+1],y[i:i+1],scale[i:i+1,None],
                                              None,False,None)

    def triton_generic(i, quantize):
        _rmsnorm[(1,)](xd[i],rd[i] if has_residual else None,w,q[i],scale[i],out_res[i],y[i],
                       2048,eps,has_residual,quantize,True,False,EXPLICIT_RNE=True,num_warps=4,
                       enable_fp_fusion=False)

    def packed(i, quantize, warps):
        _rmsnorm_decode_packed[(1,)](xd[i],rd[i] if has_residual else None,w,y[i],out_res[i],q[i],scale[i],
                                     eps,has_residual,quantize,num_warps=warps,
                                     enable_fp_fusion=False,per_op_decision=False)

    def raw(i):
        _gather_norm_kernel()[(1,)](xd[i],rd[i],w,y[i],out_res[i],q[i],scale[i],
                                    1,1,eps,True,enable_fp_fusion=False)

    def no_setup():
        pass

    arms=[("vendor_bf16",norm_vendor,False,reset),("vendor_quant",quant_vendor,True,reset),
          ("generic_full",partial(triton_generic,quantize=True),True,no_setup),
          ("generic_bf16",partial(triton_generic,quantize=False),False,no_setup)]
    arms += [(f"packed_full_w{warps}",partial(packed,quantize=True,warps=warps),True,no_setup)
             for warps in (4,1,8)]
    arms.append(("packed_bf16",partial(packed,quantize=False,warps=4),False,no_setup))
    if has_residual:
        arms.append(("current_prefill_raw_single_row",raw,True,no_setup))

    result={}
    baseline=None
    for name,fn,quantized,setup in arms:
        try:
            elapsed=samples(fn,setup)
            actual=(y.cpu(),out_res.cpu(),q.cpu(),scale.cpu())
            q_ref=ex[2].float()*ex[3][:,None]
            err=dict(normalized=l2(actual[0],ex[0]))
            if has_residual:
                err["residual"]=l2(actual[1],ex[1])
            if quantized:
                out_q=actual[2].float()*actual[3][:,None]
                if name=="vendor_quant":
                    err["restored"]=min(l2(out_q,q_ref),l2(out_q/127.0,q_ref))
                else:
                    err["restored"]=l2(out_q,q_ref)
                    rows=(out_q-q_ref).square().sum(1).sqrt()/q_ref.square().sum(1).sqrt().clamp_min(1e-20)
                    err["max_row_restored"]=float(rows.max())
            exact={}
            if name=="generic_full":
                baseline=actual
            if name.startswith("packed_full") or name.endswith("single_row"):
                exact={label:torch.equal(a,b) for label,a,b in zip(
                    ("y","residual","codes","scale"),actual,baseline) if label!="residual" or has_residual}
            result[name]=dict(us=median(elapsed), samples_us=elapsed,l2=err,
                              exact_vs_generic=exact, passed=all(x<.01 for x in err.values()))
        except Exception as error:
            result[name]=dict(error=str(error)[-900:])
        compact={k:v for k,v in result[name].items() if k!="samples_us"}
        print("DECODE_NORM",path.stem,has_residual,name,compact,flush=True)
    assert result["generic_full"]["passed"], result
    return result


def main():
    torch.set_num_threads(4)
    d={}
    for name,add in (("input_norm",True),("post_attention_norm",True),("input_norm",False)):
        key=f"{name}_{'add' if add else 'no_residual'}"
        d[key]=run_case(Path("/input")/f"{name}.pt",add)
        Path("decode-rmsnorm-results.json").write_text(json.dumps(d,indent=2)+"\n")


if __name__=="__main__":
    main()
