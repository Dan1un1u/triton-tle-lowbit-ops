"""Untimed intervention in real Decode. Compare different page permutations.

Keep a graph's actual query and activation encoding, then replay a single
operator on the same integer KV values and scales with a different physical
order. Emit only differences after returning tensors to logical order.
"""
from contextlib import contextmanager
from dataclasses import replace
import re

import torch

from backends.kunlun_p800 import portable_runtime as rt, decode_attention_o_quant as oq, raw_decode
from p800_chunk_profile_worker import PackedDecodeWorker
from quant_attention.kunlun_decode import physical_decode, share_decode_page_counts

FOCUS = (0,23,35,45,47)


def copy_rows(x):
    return replace(x,codes=x.codes.clone(),scales=x.scales.clone())


class InspectDecode(PackedDecodeWorker):
    def load_model(self,*args,**kw):
        self._orders=[]
        self._replay_records={}
        self._snapshots={}
        self._focused=None
        attention,write,take=rt._attention,rt.quantize_qkv_to_paged,rt.take_decode_o_activation

        def observe(op,layer,query,key,value,kv_cache,attn_metadata,*args,**kw):
            if (attn_metadata is not None and attn_metadata.num_prefill_tokens==0 and
                    torch.cuda.is_current_stream_capturing()):
                layer_num=int(re.search(r"layers\.(\d+)\.",layer.layer_name).group(1))
                self._focused=layer_num
                self._replay_records[layer_num]={"kv":kv_cache,"scale":op.scale}
            return attention(op,layer,query,key,value,kv_cache,attn_metadata,*args,**kw)

        def capture_write(*args,**kw):
            q=write(*args,**kw)
            if self._focused is not None:
                self._replay_records[self._focused]["q"]=copy_rows(q)
            return q

        def capture_encoding(t):
            x=take(t)
            if self._focused is not None:
                assert x is not None and x.codes.shape==(1,4096)
                self._replay_records[self._focused].update(y=t.clone(),o=copy_rows(x))
                self._focused=None
            return x

        rt._attention,rt.quantize_qkv_to_paged,rt.take_decode_o_activation=observe,capture_write,capture_encoding
        return super().load_model(*args,**kw)

    def remember_query(self,step):
        if step not in (1,7,19,64,127):
            return
        assert set(self._replay_records)==set(range(48))
        assert step not in self._snapshots
        self._snapshots[step]={
            layer:dict(q=copy_rows(pair["q"]),o=copy_rows(pair["o"]),
                       y=pair["y"].clone(),kv=pair["kv"],scale=pair["scale"])
            for layer,pair in self._replay_records.items() if step in (1,19) or layer in FOCUS}

    def replay_placements(self):
        assert len(self._orders)==4
        actual=self._audit_pages[2][-1].cpu().tolist()
        assert actual in self._orders
        slot=self._orders.index(actual)
        out=[]
        cache={}
        assert sorted(self._snapshots)==[1,7,19,64,127]
        with torch.inference_mode():
            for step,views in self._snapshots.items():
                for layer,record in views.items():
                    cache[step,layer]=[record["q"].codes.cpu(),record["q"].scales.cpu(),
                                       record["y"].cpu(),record["o"].codes.cpu(),record["o"].scales.cpu()]
                    original=measure(record,step,actual,actual)
                    o=record["o"]
                    assert torch.equal(original["context"],record["y"].reshape(-1).cpu()), (step,layer,"BF16")
                    assert torch.equal(original["encoding"],o.codes.reshape(-1).cpu()), (step,layer,"INT8")
                    assert torch.equal(original["scale"],o.scales.cpu()), (step,layer,"scale")
                    for i,order in enumerate(self._orders):
                        if order==actual:
                            continue
                        variant=measure(record,step,actual,order)
                        fixed=measure(record,step,actual,order,fixed=original["weight"])
                        changes=statistics(original,variant)
                        control=statistics(original,fixed)
                        assert control["weight"]["number"]==0
                        out.append(dict(step=step,layer=layer,original=slot,slot=i,
                                        changed=changes,fixed_weight=control))
        self._snapshots.clear()
        return out,cache


@contextmanager
def checkpoints(d,fixed,lookup):
    bridge=raw_decode.try_prepare_decode_pv
    publish=oq.publish_decode_o_activation
    def tap(scores,*args,**kw):
        assert scores.shape==(260,4,8,128)
        ready,weights=bridge(scores,*args,**kw)
        d["scores"]=scores
        d["ready"]=ready
        if fixed is not None:
            filled=torch.zeros(32,260,dtype=fixed.dtype)
            filled[:,lookup]=fixed
            weights=filled.to(weights.device)
        d["weights"]=weights
        return ready,weights

    def sink(partial,out):
        d["partial"]=partial
        return publish(partial,out)

    raw_decode.try_prepare_decode_pv=tap
    oq.publish_decode_o_activation=sink
    try:
        yield
    finally:
        raw_decode.try_prepare_decode_pv=bridge
        oq.publish_decode_o_activation=publish


def measure(record,step,original,target,fixed=None):
    q,kv=record["q"],record["kv"]
    dev=q.codes.device
    assert kv.shape==(2,260,128,4,128)
    length=32768+step
    assert len(target)==len(set(target))==257
    table=torch.tensor([target],dtype=torch.int32,device=dev)
    sizes=torch.tensor([length],dtype=torch.int32,device=dev)
    if original!=target:
        # Move complete raw pages, including their scales. Never edit vLLM's cache.
        perm=torch.arange(260,dtype=torch.long)
        perm[target]=torch.tensor(original,dtype=torch.long)
        remainder=sorted(set(range(260))-set(target))
        perm[remainder]=torch.tensor(sorted(set(range(260))-set(original)),dtype=torch.long)
        assert torch.equal(perm.sort().values,torch.arange(260))
        kv=kv.index_select(1,perm.to(dev))
    k,v=[rt.view_reserved_kv_page(m,8,scale_head_major=True) for m in kv.unbind(0)]
    d={}
    out=torch.empty((1,32,128),device=dev,dtype=torch.bfloat16)
    with share_decode_page_counts(),checkpoints(d,fixed,target):
        physical_decode(q,k,v,table,sizes,record["scale"],out)
    enc=oq.take_decode_o_activation(out.view(1,4096))
    assert enc is not None and d["partial"].shape==(32,33,128)
    y=d["scores"].cpu()[target].permute(1,2,0,3).reshape(32,-1)[:,:length]
    p=d["ready"].cpu().reshape(32,260,128)[:,target].reshape(32,-1)[:,:length]
    w=d["weights"].cpu()[:,target]
    # FP64 is used only to separate error in each part from the final merge.
    partial=d["partial"].cpu().double().sum(1).reshape(-1)
    return dict(score=y,operand=p,weight=w,before_merge=partial,context=out.cpu().view(-1),
                encoding=enc.codes.cpu().view(-1),scale=enc.scales.cpu())


def statistics(a,b):
    changes={}
    for k,x in a.items():
        y=b[k]
        n=int((x!=y).sum())
        if not n:
            changes[k]=dict(number=0,relative=0.,peak=0.)
            continue
        if x.dtype!=torch.float64:
            x,y=x.float(),y.float()
        assert x.isfinite().all() and y.isfinite().all()
        changes[k]=dict(number=n,relative=float((x-y).norm()/x.norm().clamp_min(1.e-16)),
                        peak=float((x-y).abs().max()))
    return changes
