"""M99. Preserve a logical [8192,2048] view but distribute the token starts.
The writer is the same audited HCU 8K post-attention RMSNorm as in M81b.
"""
import torch
from ffn_pitch import normalize
from ffn_recipe import PITCH
from portable.rmsnorm import rmsnorm_bf16
from moe_next import binary_id


def audited(x,b,g,pitch,marker=None,launcher=None):
    y,u,(p,s)=normalize(x,b,g,pitch,marker,launcher)
    assert p.stride()==(pitch,1)
    return y,u,(p[:,:2048],s)


def prepare(d,arm,st):
    # For the input-ready boundary the real writer runs before the clock,
    # just as S296 receives the codes from the very same captured input.
    from ffn_budget import _lab_post
    y,u,(a,s)=audited(d["post_x"],d["post_res"],d["post_gamma"],PITCH[arm],st,
                      _lab_post if arm=="p_duet" else None)
    assert torch.equal(y,d["gate_input"])
    assert torch.equal(u,(d["post_x"].float()+d["post_res"].float()).bfloat16())
    assert torch.equal(a,d["x"]) and torch.equal(s,d["xs"].reshape(-1))
    return dict(d,x=a,xs=s)


class Writer:
    def __init__(self,worker,arm,verify):
        self.pitch=PITCH[arm]
        self.verify=verify
        self.handle=None
        self.calls=0
        self.old=[]
        self.across=getattr(worker,"_pv_across",None)
        self.layers=[block.post_attention_layernorm for block in worker.model_runner.model.modules()
                     if hasattr(block,"post_attention_layernorm") and
                     hasattr(getattr(block,"mlp",None),"gate")]
        assert len(self.layers)==48

    def wrap(self,i,layer,base):
        from backends.hygon_bw1000.graph_routing import shared
        def change(value,residual=None):
            if value.shape!=(8192,2048):
                return base(value,residual)
            assert residual is not None and value.is_contiguous() and residual.is_contiguous()
            assert value.dtype==residual.dtype==layer.weight.dtype==torch.bfloat16
            assert layer._flagos_w8a8_output and layer.variance_epsilon==1.e-6
            assert i==self.calls%48 and not torch.cuda.is_current_stream_capturing()
            stamp={}
            y,u,(a,s)=audited(value,residual,layer.weight,self.pitch,stamp)
            if self.verify:
                f,r,(c,t)=rmsnorm_bf16(value,layer.weight,1.e-6,residual=residual,quantize=True)
                for left,right in ((y,f),(u,r),(a,c),(s,t.reshape(-1))):
                    assert torch.equal(left.view({4:torch.int32,2:torch.int16,1:torch.int8}[left.element_size()]),
                                       right.view({4:torch.int32,2:torch.int16,1:torch.int8}[right.element_size()]))
            assert y.data_ptr() not in shared._NORM_CODES
            shared._NORM_CODES[y.data_ptr()]=(a,s)
            shared._count("rmsnorm_int8",8192)
            if self.handle is None: self.handle=stamp["rms"]
            assert self.handle is stamp["rms"]
            self.calls+=1
            return y,u
        return change

    def install(self):
        for i,layer in enumerate(self.layers):
            base=layer.forward
            self.old.append(base)
            change=self.wrap(i,layer,base)
            # The S296 shadow installs AcrossLayers.save around the normal
            # post-attention RMSNorm. Our 8K path replaces its inner producer
            # and must preserve that skip handoff for the first 47 layers.
            if self.across is not None and i<47:
                assert self.across.layers[i].post_attention_layernorm is layer
                change=self.across.save(i,change)
            layer.forward=change

    def finish(self):
        for layer,base in zip(self.layers,self.old,strict=True):
            layer.forward=base
        self.old.clear()
        assert self.calls==192
        return binary_id(self.handle)
