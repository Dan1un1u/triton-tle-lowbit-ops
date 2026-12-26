"""Capture a real vector of pre-Norm BF16 QKV and the untouched INT8 writeback.

Only in a separate, untimed trajectory request. Do not commit the tensors.
"""
from pathlib import Path

import torch

from backends.mthreads_s5000.native_qkv_writeback import pending


def snapshot(layer, args, directory=Path("/results/projected")):
    q,k,v,table,seq,offsets,ctx,scale=args
    inputs=pending.get()
    assert inputs is not None and tuple(inputs.qkv.shape)==(8192,5120)
    assert inputs.qkv.dtype==torch.bfloat16 and inputs.qkv.is_contiguous()
    assert k.page_head_major and v.page_transposed and q.bits==k.bits==v.bits==8
    ids=table[0,:ctx//64].long()
    assert ids.unique().numel()==ctx//64
    assert torch.equal(inputs.positions.cpu().view(-1),torch.arange(ctx-8192,ctx))
    def save(x):
        # Materialize the logical tensor and avoid serializing the backing cache.
        return x.detach().to("cpu").contiguous().clone()
    d=dict(context=ctx,layer=layer,softmax_scale=float(scale),eps=float(inputs.eps),
           page_capacity=k.codes.size(0),page_ids=save(ids),table=save(table),lengths=save(seq),
           offsets=save(offsets),qkv=save(inputs.qkv),positions=save(inputs.positions),
           q_weight=save(inputs.q_weight),k_weight=save(inputs.k_weight),
           # Only the causal prefix is needed. The cache is [max_position,128].
           cos_sin_cache=save(inputs.cos_sin_cache[:ctx]),
           q=save(q.codes),q_scale=save(q.scales))
    for name,x in (("k",k),("v",v)):
        d[name]=save(x.codes.index_select(0,ids))
        d[name+"_scale"]=save(x.scales.index_select(0,ids))
    directory.mkdir(exist_ok=True,mode=0o700)
    name=f"prefill-kv{ctx}-layer{layer}.pt"
    with (directory/name).open("xb") as file:
        torch.save(d,file)
    return name
