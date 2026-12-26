"""Replay actual unrounded QKV. No raw activations leave the private scratch."""
from pathlib import Path

import torch

from backends.mthreads_s5000.native_qkv_writeback import WritebackInputs, write


def prepare(data):
    q,k,v,pt,lengths,offsets,ctx,scale=data
    dev=q.codes.device
    fk,fv=[torch.zeros(x.codes.shape,device=dev,dtype=torch.float16) for x in (k,v)]
    def load(end,layer):
        return torch.load(Path(f"/fixtures/prefill-kv{end}-layer{layer}.pt"),
                          map_location="cpu",weights_only=True)
    def setup(layer):
        for end in range(8192,ctx+1,8192):
            h=load(end,layer)
            assert h["context"]==end and h["layer"]==layer
            assert torch.equal(pt[0,:end//64].cpu(),h["page_ids"])
            obj=WritebackInputs(None,*(h[key].to(dev) for key in
                  ("qkv","positions","cos_sin_cache","q_weight","k_weight")),h["eps"])
            qr,kr,vr=obj.qkv.split((4096,512,512),dim=1)
            q0,k0=obj.normalize(qr,kr)
            v0=vr.reshape(8192,4,128).contiguous()
            assert q0.shape==(8192,32,128) and k0.shape==(8192,4,128)
            assert q0.dtype==k0.dtype==v0.dtype==torch.bfloat16
            coords=torch.arange(end-8192,end,dtype=torch.long,device=dev)
            slot=pt[0].index_select(0,coords//64).long()*64+coords%64
            if end<ctx:
                fk.flatten(0,1).index_copy_(0,slot,k0.half())
                fv.flatten(0,1).index_copy_(0,slot,v0.half())
        query=qr.view(8192,32,128)
        def fused():
            x=write(obj,query,slot,k,v,head_major_scales=False)
            assert x is not None
            return x
        ids=h["page_ids"].to(dev)
        # Deliberately poison the live portion before checking the writer.
        for x in (k,v):
            x.codes.index_fill_(0,ids[-128:],-128)
            x.scales.index_fill_(0,ids[-128:],-1.)
        got=fused()
        assert torch.equal(q.codes,got.codes) and torch.equal(q.scales,got.scales)
        for x,key in ((k,"k"),(v,"v")):
            assert torch.equal(x.codes.index_select(0,ids).cpu(),h[key]),key
            assert torch.equal(x.scales.index_select(0,ids).cpu(),h[key+"_scale"]),key
        print("unrounded replay",layer,ctx,"QKV writer bit-exact")
        return q0.contiguous(),k0.contiguous(),v0,fk,fv,fused
    return setup
