"""Untimed physical-page intervention on the deployed Decode Attention entry.

Use the last 128 prompt positions of each vendor 32K capture as single-row
queries. Keep all logical Q/K/V and attainable context lengths unchanged.
Replay the graph on permutations of PHYSICAL storage. The second graph fixes
the page weights after inverse permutation to isolate the downstream sum.
"""
import os
from pathlib import Path
from hashlib import sha256
from argparse import ArgumentParser
from dataclasses import replace
from unittest.mock import patch
import json

import torch
import vllm_xpu._C  # noqa

from backends.kunlun_p800 import raw_decode as raw
from backends.kunlun_p800 import decode_attention_o_quant as producer
from quant_attention import cache, kunlun_decode as dec
from quant_attention.tensors import quantize_rows
from quant_attention.decode_pv_handoff import pv_one_launch


FLAGS={
    "NATIVE_DECODE_QK":"1","INT8_SDNN":"1","DECODE_QK_BATCH4":"1",
    "DECODE_QK_PIPELINE":"1","DECODE_PAIR_VECTOR":"1","FOLD_DECODE_V":"1",
    "DECODE_VECTOR_OPERAND":"1","DECODE_FP16_SCORE_BRIDGE":"1",
    "DECODE_FP16_BRIDGE_VARIANT":"group8_stats_shared","NATIVE_DECODE_PAGE_COUNTS":"0",
    "DECODE_PV_HANDOFF":"combined","DECODE_MERGE_O_QUANT":"1",
    "DECODE_O_ACT_QUANT":"1","DECODE_DIRECT_TILE":"1",
}
for k,v in FLAGS.items():
    os.environ["FLAGOS_P800_"+k]=v


def placements():
    ids=torch.arange(260)
    yield "original",ids
    yield "within",ids.view(-1,4).roll(1,dims=1).flatten()
    yield "groups",torch.cat(((ids[:256]+8)%256,ids[256:]))
    yield "shift", (ids+3)%260
    yield "random",torch.randperm(260,generator=torch.Generator().manual_seed(126))
    yield "repeat",ids.clone()


def graph(call):
    call()
    torch.cuda.synchronize()
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g,stream=torch.cuda.current_stream()):
        call()
    g.replay()
    torch.cuda.synchronize()
    return g


def digest(y):
    return sha256(y.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def page_view(raw):
    return cache.view_reserved_kv_page(raw.view(torch.bfloat16),8,scale_head_major=True)


def inputs(frame):
    arrays=[]
    for label in ("k","v"):
        logical=frame["logical_"+label].bfloat16().reshape(32768,4,128)
        assert torch.equal(logical[-8192:],frame[label].bfloat16().reshape(8192,4,128))
        kv=quantize_rows(logical)
        raw=torch.zeros((260,128,4,256),dtype=torch.uint8)
        enc=page_view(raw)
        enc.codes[:256].copy_(kv.codes.reshape(256,128,4,128))
        enc.scales[:256].copy_(kv.scales.reshape(256,128,4))
        assert torch.equal(enc.codes[:256].reshape_as(kv.codes),kv.codes)
        assert torch.equal(enc.scales[:256].reshape_as(kv.scales),kv.scales)
        arrays.append(raw)
    return arrays


def pipeline(frame,host):
    work=[t.cuda() for t in host]
    k,v=map(page_view,work)
    q_base=quantize_rows(frame["q"][-1:].bfloat16())
    q=replace(q_base,codes=q_base.codes.cuda(),scales=q_base.scales.cuda())
    length=torch.tensor([32768],dtype=torch.int32,device="cuda")
    table=torch.arange(260,dtype=torch.int32,device="cuda")
    out=torch.zeros((1,32,128),dtype=torch.bfloat16,device="cuda")
    hold={}
    actual=raw.try_prepare_decode_pv
    def tap(scores,qs,ks,vs,counts,scale,**kw):
        assert kw["bridge_variant"]==FLAGS["DECODE_FP16_BRIDGE_VARIANT"] and kw["resident_scales"]
        p,w=actual(scores,qs,ks,vs,counts,scale,**kw)
        assert scores.shape==(260,4,8,128) and scores.dtype==torch.float16
        assert p.shape==(4,8,260,128) and w.shape==(32,260)
        hold.update(counts=counts,score=scores,coeff=p,weights=w)
        return p,w
    original=producer.publish_decode_o_activation
    def observe(product,output):
        assert product.shape==(32,33,128)
        original(product,output)
        hold["parts"]=product
    def run():
        dec.physical_decode(q,k,v,table,length,float(frame["scale"]),out)
        enc=producer.take_decode_o_activation(out.reshape(1,4096))
        assert enc is not None
        hold.update(bf16=out,code=enc.codes,scale=enc.scales)
    with patch.object(raw,"try_prepare_decode_pv",tap),patch.object(producer,"publish_decode_o_activation",observe):
        main=graph(run)
    assert set(hold)=={"counts","score","coeff","weights","parts","bf16","code","scale"}
    weight=torch.empty_like(hold["weights"])
    weight.copy_(hold["weights"])
    fixed=dict(parts=torch.empty_like(hold["parts"]),bf16=torch.empty_like(out))
    def pv():
        pv_one_launch[(4,33)](hold["coeff"],v.codes,weight,fixed["parts"],v.codes.stride(0),
                               enable_fp_fusion=False,num_stages=1)
        original(fixed["parts"],fixed["bf16"])
        enc=producer.take_decode_o_activation(fixed["bf16"].reshape(1,4096))
        fixed.update(code=enc.codes,scale=enc.scales)
    replay=graph(pv)

    def setup(order):
        assert torch.equal(torch.sort(order).values,torch.arange(260))
        inverse=order.argsort()
        for src,dst in zip(host,work):
            image=src[inverse].contiguous()
            dst.copy_(image)
            assert torch.equal(dst.cpu()[order],src)
        table.copy_(order.int())
        assert torch.equal(table.cpu(),order.int())

    def query(pos,order,reference):
        encoded=quantize_rows(frame["q"][pos-1:pos].bfloat16())
        q.codes.copy_(encoded.codes)
        q.scales.copy_(encoded.scales)
        n=24576+pos
        length.fill_(n)
        main.replay()
        counts=hold["counts"].cpu()[order].reshape(-1)
        assert torch.equal(counts, (torch.arange(counts.numel())<n).float())
        scores=hold["score"].cpu()[order]
        coeff=hold["coeff"].cpu().index_select(2,order)
        weights=hold["weights"].cpu().index_select(1,order)
        assert torch.isfinite(weights).all() and torch.isfinite(coeff).all()
        assert torch.isfinite(scores).all()
        partial=hold["parts"].cpu()
        assert torch.isfinite(partial).all()
        def snapshot(values):
            state={key:values[key].cpu() for key in ("bf16","code","scale")}
            assert torch.isfinite(state["bf16"]).all() and state["scale"].item()>0.
            return state
        final=snapshot(hold)
        expected=weights if reference is None else reference["weights"]
        weight.copy_(expected.index_select(1,order.argsort()))
        replay.replay()
        frozen=snapshot(fixed)
        fixed_parts=fixed["parts"].cpu()
        if torch.equal(weights,expected):
            assert torch.equal(partial,fixed_parts)
            assert all(torch.equal(final[key],frozen[key]) for key in final)
        return dict(score=digest(scores),coeff=digest(coeff),weights=weights,
                    final=final,frozen=frozen,parts=partial,fixed_parts=fixed_parts)

    # Keep references alive during both replays.
    return setup,query,(k,v,q,table,out,length,work,hold,weight,fixed,main,replay)


def compare(a,b,label):
    assert a["score"]==b["score"] and a["coeff"]==b["coeff"]
    result=dict(qk_same=True,coeff_same=True)
    def metrics(prefix,x,y):
        assert x.shape==y.shape and x.dtype==y.dtype
        n=int((x!=y).sum().item())
        delta=(x.float()-y.float()).abs()
        result[prefix+"_neq"]=n
        result[prefix+"_max"]=delta.max().item()
        if label=="repeat":
            assert n==0
        if prefix.endswith("bf16"):
            result[prefix+"_l2"]=float(delta.norm()/x.float().norm())
    metrics("weights",a["weights"],b["weights"])
    # Integer output differences can occur due to different binary32
    # reductions despite identical QK, FP16 PV operands and logical V.
    for key in a["final"]:
        metrics(key,a["final"][key],b["final"][key])
        metrics("freeze_"+key,a["final"][key],b["frozen"][key])
        metrics("replace_"+key,b["final"][key],b["frozen"][key])
    if label in ("within","groups","repeat"):
        ids=torch.arange(33)
        if label=="groups":
            ids[:32]=(ids[:32]+1)%32
        metrics("parts",a["parts"],b["parts"].index_select(1,ids))
        metrics("freeze_parts",a["parts"],b["fixed_parts"].index_select(1,ids))
    return result


def evaluate(layer,count):
    path=Path(f"/pages/c32768-l{layer}.pt")
    frame=torch.load(path,map_location="cpu",weights_only=True)
    assert frame["enable_te"] and frame["context"]==32768
    host=inputs(frame)
    setup,query,buffers=pipeline(frame,host)
    reference={}
    result={}
    for label,order in placements():
        setup(order)
        observations=[]
        for pos in range(8192-count+1,8193):
            state=query(pos,order,reference.get(pos))
            if not reference.get(pos):
                reference[pos]=state
            else:
                observations.append(dict(length=pos+24576,**compare(reference[pos],state,label)))
        if observations:
            result[label]=observations
            print("PERMUTED",layer,label,count,
                  [sum(r[k+"_neq"]>0 for r in observations)
                   for k in ("weights","bf16","code","freeze_code")],flush=True)
    return dict(layer=layer,pages=[digest(t) for t in host],source=sha256(path.read_bytes()).hexdigest(),
                observations=result)


if __name__=="__main__":
    args=ArgumentParser(description=__doc__)
    args.add_argument("--count",type=int,choices=(2,8,128),default=2)
    args.add_argument("--out",type=Path,required=True)
    opt=args.parse_args()
    assert not opt.out.exists()
    torch.set_num_threads(4)
    with torch.inference_mode(),torch.cuda.stream(torch.cuda.Stream()):
        rows=[evaluate(i,opt.count) for i in (0,47)]
    board=sha256(os.environ["P800_EXPECTED_UUID"].encode()).hexdigest()[:12]
    data=dict(board=board,flags=FLAGS,rows=rows,queries=opt.count,untimed=True)
    opt.out.write_text(json.dumps(data,allow_nan=False,separators=(",",":"))+"\n")
