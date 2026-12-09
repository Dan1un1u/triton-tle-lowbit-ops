"""Measure the five portable operators on BW1000 against the same-card FP16 path."""

import argparse
import json
import math
from pathlib import Path
import statistics
import traceback

import torch
import triton

from lowbit_ops.ops.gemm.kernels import scaled_int8_gemm
from lowbit_ops.ops.attention.kernels import low_bit_paged_attention
from lowbit_ops.ops.attention.cache import allocate_paged_kv, quantize_token_heads, write_paged_kv
from lowbit_ops.validation.reference import attention_reference, relative_l2, softmax_reference
from lowbit_ops.ops.softmax.kernels import low_bit_softmax
from lowbit_ops.quantization.tensors import QuantizedRows, quantize_rows
from lowbit_ops.backends.hygon_bw1000.production.row_kernels import encode_rows, rmsnorm_rows, swiglu_rows


DEVICE = torch.device("cuda:0")
EPS = 1e-6
FP16 = torch.float16
OPTIONS = dict(num_warps=4, enable_fp_fusion=False)
CHECK_LIMIT = 0.01


def capture(launch, check=torch.equal):
    eager = launch()
    eager = (eager,) if isinstance(eager, torch.Tensor) else eager
    frozen = tuple(value.detach().clone() for value in eager)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = launch()
    graph.replay()
    torch.cuda.synchronize()
    replay = (out,) if isinstance(out, torch.Tensor) else out
    if not all(check(x, y) for x, y in zip(frozen, replay, strict=True)):
        raise RuntimeError("Graph outputs differ from the pre-capture check")
    return graph, out


def paired(functions, *, burst=4, rounds=9, graph_check=torch.equal):
    graphs = {key:capture(fn, check=graph_check) for key, fn in functions.items()}
    order = list(graphs)
    timings = {key:[] for key in order}
    start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for graph, _ in graphs.values():
        graph.replay()
    torch.cuda.synchronize()
    for repeat in range(rounds):
        for key in order if repeat % 2 == 0 else reversed(order):
            graph, _ = graphs[key]
            start.record()
            for _ in range(burst):
                graph.replay()
            stop.record()
            stop.synchronize()
            timings[key].append(start.elapsed_time(stop) * 1000.0 / burst)
    outputs = {key:out for key, (_,out) in graphs.items()}
    return dict(median_us={key:statistics.median(arr) for key,arr in timings.items()},
                samples_us=timings, graph_batch=burst, graph_replay_verified=True), outputs


def record(data, baseline="fp16", candidate="candidate"):
    meds = data["median_us"]
    data["speedup"] = meds[baseline] / meds[candidate]
    return data


def rms_reference(x, gamma):
    v = x.float()
    unit = (v * torch.rsqrt(v.square().mean(dim=-1, keepdim=True) + EPS)).half()
    return (unit.float() * gamma.float()).half()


def fp16_encode(x):
    v=x.float()
    scale=v.abs().amax(dim=-1)/127.0
    codes=(v/torch.where(scale>0.0,scale,1.0)[:,None]).round().clamp(-127,127).to(torch.int8)
    return codes.float()*scale[:,None]


def validate(name, actual, expected):
    result=relative_l2(actual.cpu(),expected.cpu())
    if not math.isfinite(result) or result >= CHECK_LIMIT:
        raise RuntimeError(f"{name} PyTorch relative L2 {result}")
    return result


def gemm():
    m,n,k = 8192,2048,2048
    gen=torch.Generator().manual_seed(781)
    a=torch.randint(-76,77,(m,k),generator=gen,dtype=torch.int8)
    w=torch.randint(-75,76,(n,k),generator=gen,dtype=torch.int8)
    sa=torch.rand(m,generator=gen)*.012+.013
    sw=torch.rand(n,generator=gen)*.012+.013
    a16=(a.float()*sa[:,None]).half().to(DEVICE)
    w16=(w.float()*sw[:,None]).half().to(DEVICE)
    qa,qw,dsa,dsw=(x.to(DEVICE) for x in (a,w,sa,sw))
    native=torch.empty((m,n),device=DEVICE,dtype=FP16)
    ours=torch.empty_like(native)
    result, out = paired({
        "fp16": lambda: torch.mm(a16,w16.T,out=native),
        "candidate": lambda: scaled_int8_gemm(qa,qw,dsa,dsw,out=ours),
    })
    rows=torch.arange(0,m,127)
    reference=((a[rows].double()@w.double().T).float()*sa[rows,None]*sw).half()
    err=validate("GEMM",out["candidate"].index_select(0,rows.to(DEVICE)),reference)
    return record(dict(result, shape=[m,n,k], l2=err, base_symbol="DTK torch.mm FP16",
                       kernel="scaled_int8_gemm", timing="prepared input to FP16 output"))


def softmax():
    rows,width=256,32768
    gen=torch.Generator().manual_seed(848)
    code=torch.randint(-94,95,(rows,width),generator=gen,dtype=torch.int8)
    scale=torch.linspace(.012,.080,rows,dtype=torch.float32)
    ref_quant=QuantizedRows(code,scale,width,8)
    q=QuantizedRows(code.to(DEVICE),scale.to(DEVICE),width,8)
    x=(code.float()*scale[:,None]).half().to(DEVICE)
    y=torch.empty_like(x)
    result,out=paired({
        "fp16": lambda: torch.softmax(x,dim=-1),
        "candidate": lambda: low_bit_softmax(q,out=y),
    })
    ref=softmax_reference(ref_quant,output_dtype=FP16)
    err=validate("Softmax",out["candidate"],ref)
    return record(dict(result,shape=[rows,width],l2=err,base_symbol="DTK aten::_softmax FP16",
                       kernel="low_bit_softmax",timing="prepared logits to FP16 probability"))


def row_op(kind,width):
    from vllm import _custom_ops
    from aiter import silu_and_mul

    is_norm = kind == "rmsnorm"
    n = 8192 if is_norm else 65536
    gen=torch.Generator().manual_seed(8518)
    host=(torch.randn(n,width if is_norm else 2*width,generator=gen)*0.5).half()
    host[0].zero_()
    x=host.to(DEVICE)
    gamma=torch.linspace(.7,1.3,width).half() if is_norm else None
    dg=gamma.to(DEVICE) if is_norm else None
    fp=torch.empty((n,width),device=DEVICE,dtype=FP16)
    row_tile_options=(1,4,8)
    configs=[]
    ids=torch.linspace(0,n-1,65).long()
    did=ids.to(DEVICE)
    if is_norm:
        ref=rms_reference(host[ids],gamma)
        basetext="vLLM _C.rms_norm FP16"
        def vendor():
            _custom_ops.rms_norm(fp,x,dg,EPS)
            return fp
    else:
        gate,up=host[ids].float().chunk(2,dim=-1)
        ref=(torch.nn.functional.silu(gate)*up).half()
        basetext="AITER silu_and_mul FP16"
        def vendor():
            silu_and_mul(fp,x)
            return fp

    ref_q=fp16_encode(ref)
    bcode=torch.empty((n,width),device=DEVICE,dtype=torch.int8)
    bs=torch.empty(n,device=DEVICE,dtype=torch.float32)
    cols=triton.next_power_of_2(width)

    def base_int8():
        vendor()
        encode_rows[(triton.cdiv(n,4),)](fp,bcode,bs,n,width,4,cols,**OPTIONS)
        return bcode,bs

    for tile in row_tile_options:
        float_out=torch.empty_like(fp)
        code=torch.empty_like(bcode)
        scale=torch.empty_like(bs)
        def candidate(quant=False):
            dst=code if quant else float_out
            grid=(triton.cdiv(n,tile),)
            if is_norm:
                rmsnorm_rows[grid](x,dg,dst,scale,n,width,tile,EPS,quant,**OPTIONS)
            else:
                swiglu_rows[grid](x,dst,scale,n,width,tile,cols,quant,**OPTIONS)
            return (code,scale) if quant else dst

        result,out=paired({
            "fp16": vendor,
            "candidate": candidate,
            "same_int8_output_baseline": base_int8,
            "candidate_int8": lambda: candidate(True),
        })
        l2=validate(kind,out["candidate"][did],ref)
        base_l2=validate(f"{kind} baseline",out["fp16"][did],ref)
        codes,scales=out["candidate_int8"]
        l2_quant=validate(f"{kind} quant",codes[did].float()*scales[did,None],ref_q)
        assert not codes[0].any().item() and not scales[0].item()
        record(result)
        t=result["median_us"]
        configs.append(dict(result, tile=tile,l2=l2,base_l2=base_l2,l2_quant=l2_quant,
                            speedup_same_int8_output=t["same_int8_output_baseline"]/t["candidate_int8"]))
    best=min(configs,key=lambda a:a["median_us"]["candidate"])
    return dict(best, shape=list(host.shape),output_shape=[n,width],
                base_symbol=basetext, kernel="rmsnorm_rows" if is_norm else "swiglu_rows",
                timing="FP16 input ready to FP16 output; independent same-INT8-output arm",configs=configs)


def attention(heads):
    from vllm_hcu.v1.attention.backends.fa_utils import vllm_flash_attn_varlen_func, get_flash_attn_version

    queries,keys,page,dim=8192,32768,64,128
    kv_heads=heads//8
    pages=keys//page
    gen=torch.Generator().manual_seed(20261209)
    q,k,v=(torch.randn(shape,generator=gen).half() for shape in
           ((queries,heads,dim),(keys,kv_heads,dim),(keys,kv_heads,dim)))
    dq,dk,dv=(x.to(DEVICE) for x in (q,k,v))
    table=torch.arange(pages-1,-1,-1,device=DEVICE,dtype=torch.int32).reshape(1,pages)
    slots=(table.T*page+torch.arange(page,device=DEVICE,dtype=torch.int32)).reshape(-1).long()
    length=torch.tensor([keys],device=DEVICE,dtype=torch.int32)
    qoffs=torch.tensor([0,queries],device=DEVICE,dtype=torch.int32)
    fp_cache_k=torch.empty((pages,kv_heads,page,dim),device=DEVICE,dtype=FP16)
    fp_cache_v=torch.empty((pages,kv_heads,dim,page),device=DEVICE,dtype=FP16)
    pc,pv=allocate_paged_kv(pages,page,kv_heads,dim,dim,bits=8,device=DEVICE)
    native=torch.empty_like(dq)
    ours=torch.empty_like(dq)
    one=torch.ones(1,device=DEVICE,dtype=torch.float32)
    history=keys-queries

    def writer(a,b,physical_slots):
        torch.ops.hcu_ops.reshape_and_cache(a,b,fp_cache_k,fp_cache_v,physical_slots,"auto",one,one)

    writer(dk[:history],dv[:history],slots[:history])
    write_paged_kv(dk[:history],dv[:history],slots[:history],pc,pv)
    ver=get_flash_attn_version(head_size=dim)

    def vendor():
        writer(dk[history:],dv[history:],slots[history:])
        vllm_flash_attn_varlen_func(
            q=dq,k=fp_cache_k,v=fp_cache_v,out=native,cu_seqlens_q=qoffs,max_seqlen_q=queries,
            seqused_k=length,max_seqlen_k=keys,softmax_scale=dim**-0.5,causal=True,
            alibi_slopes=None,window_size=[-1,-1],block_table=table,softcap=0.0,
            scheduler_metadata=None,fa_version=ver,q_descale=None,k_descale=one,v_descale=one,s_aux=None,
            is_prefix_cache=True,
        )
        return native

    def candidate():
        write_paged_kv(dk[history:],dv[history:],slots[history:],pc,pv)
        codes=quantize_token_heads(dq)
        return low_bit_paged_attention(
            codes,pc,pv,table,length,qoffs,max_query_len=queries,max_seq_len=keys,
            pv_int8=False,block_queries=32,block_keys=64,output_dtype=FP16,out=ours,
            num_stages=1,use_tuned_tile=False,
        )

    result,out=paired({"fp16":vendor,"candidate":candidate},burst=2,rounds=7)
    points=[0,queries//2,queries-1]
    qheads=torch.tensor([0,heads//2])
    kv=qheads//8
    kfp=k[:,kv].permute(1,0,2).unsqueeze(0).contiguous()
    vfp=v[:,kv].permute(1,0,2).unsqueeze(0).contiguous()
    kq,vq=quantize_rows(kfp),quantize_rows(vfp)
    qc=quantize_rows(q[points][:,qheads].permute(1,0,2).unsqueeze(0).contiguous())
    refs,vendor_refs=[],[]
    for i,row in enumerate(points):
        single=QuantizedRows(qc.codes[:,:,i:i+1].contiguous(),qc.scales[:,:,i:i+1].contiguous(),dim,8)
        refs.append(attention_reference(single,kq,vq,causal=True,query_start=history+row,pv_int8=False,
                                         fp16_pv_operands=True,block_keys=page,output_dtype=FP16)[0,:,0])
        last=history+row+1
        qfp=q[row,qheads].float()
        score=(qfp[:,None,:]@kfp[0,:,:last].float().transpose(-1,-2)).mul(dim**-0.5)
        vendor_refs.append((score.softmax(-1)@vfp[0,:,:last].float()).squeeze(1).half())
    obs=[out[name][torch.tensor(points,device=DEVICE)][:,qheads.to(DEVICE)] for name in ("candidate","fp16")]
    err=validate("Attention",obs[0],torch.stack(refs))
    err_fp=validate("Attention FP16",obs[1],torch.stack(vendor_refs))
    return record(dict(result,shape=dict(queries=queries,keys=keys,heads=heads,kv_heads=kv_heads,page=page,dim=dim),
                       l2=err,base_l2=err_fp,base_symbol="HCU custom FP16 FlashAttention + reshape_and_cache",
                       kernel="_attention Q32×K64 INT8 QK, FP32 Softmax, FP16 PV",
                       timing="history cached; projection outputs ready; includes new KV writes on both paths"))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=Path("/work/five.json"))
    parser.add_argument("ops",nargs="+")
    args=parser.parse_args()
    assert torch.cuda.device_count()==1
    torch.set_num_threads(4)
    target=triton.runtime.driver.active.get_current_target()
    assert target.arch=="gfx936", target
    checks={"gemm":gemm,"softmax":softmax,"rmsnorm":lambda:row_op("rmsnorm",2048),
            "swiglu":lambda:row_op("swiglu",384),"attention":lambda:attention(16),
            "attention_tp1":lambda:attention(32),"swiglu_tp1":lambda:row_op("swiglu",768)}
    result=dict(device=torch.cuda.get_device_name(0),target=str(target),torch=torch.__version__,
                compiler=triton.__version__,compiler_path=triton.__file__,
                common_source="e667b4d1158cd14b64529f79ba93d18e26810671",
                rows_source="threechip-five-kernels-20261206/row_kernels.py",results={},errors={})
    print("BW1000_FIVE_START",json.dumps({k:v for k,v in result.items() if k not in ("results","errors")}),flush=True)
    for name in args.ops:
        try:
            row=checks[name]()
            result["results"][name]=row
            print("BW1000_OPER",name,json.dumps({k:v for k,v in row.items() if k not in ("configs","samples_us")}),flush=True)
        except Exception as exc:
            result["errors"][name]=f"{type(exc).__name__}: {exc}"
            traceback.print_exc()
        args.out.write_text(json.dumps(result,indent=2)+"\n")
    print("BW1000_FIVE_COMPLETE",list(result["results"]),list(result["errors"]),flush=True)


if __name__=="__main__":
    main()
