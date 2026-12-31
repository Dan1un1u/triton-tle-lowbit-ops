"""Post-Attention RMSNorm for real 32K inputs only. Preserve both BF16 rounds."""
import torch
import moe_bins

M,D=32768,2048
EPS={}


def prime(device,eps):
    key=(device,float(eps))
    if key not in EPS:
        EPS[key]=torch.full((8,),float(eps),device=device,dtype=torch.float32)
    return EPS[key]


def run(method,x,residual,w,eps):
    if method not in ("direct","rounded","single","packed"):
        raise ValueError(method)
    assert x.shape==residual.shape==(M,D) and w.shape==(D,)
    assert all(t.dtype==torch.bfloat16 and t.device==x.device and t.is_contiguous()
               for t in (x,residual,w))
    y=torch.empty_like(x)
    z=torch.empty_like(x)
    stat=torch.empty((M,1),device=x.device,dtype=torch.float32)
    scale=prime(x.device,eps)
    moe_bins.invoke("moe_norm","moe_norm_"+method,48,x,residual,w,scale,y,stat,z)
    return y,stat,z

def normal_view(x):
    """Used only by the non-timed verifier for the four-column buffer."""
    return x.view(4,M,D//4).transpose(0,1).contiguous().view(M,D)


class Handoff:
    """Join each post-Attention activation and each completed TP result.

    The hook lives only within one full 32K request. The model is compiled
    with a residual view and add-norm between consecutive MoEs. Reject a
    changed consumer or a missing link. Decode uses the frozen graph.
    """
    def __init__(self,mode,audit):
        assert mode in ("post","both","packed")
        self.mode,self.audit=mode,audit
        self.next_input=None
        self.ready=None
        self.used={}
        self.calls={"post":[],"after_tp":[]}
        self.inputs=[]
        import qkv_native_prefill_pass as qkv
        self.qkv=qkv
        self.prepare,self.pin=qkv.prepare,qkv.pin
        self.reference_pin=self.pin()
        def qkv_input(x,residual,gamma):
            assert self.next_input is not None and self.ready is None
            layer,addr=self.next_input
            assert x.data_ptr()==addr and x.shape==(M,D) and x.is_contiguous()
            self.next_input=None
            self.inputs.append(layer)
            if mode!="packed":
                return self.prepare(x,residual,gamma)
            assert qkv.MODE=="native" and x.device==residual.device==gamma.device
            assert x.dtype==residual.dtype==gamma.dtype==torch.bfloat16
            assert residual.shape==x.shape and residual.is_contiguous()
            assert gamma.shape==(D,) and gamma.is_contiguous()
            codes=torch.empty_like(x,dtype=torch.int8)
            scales=torch.empty(M,dtype=torch.float32,device=x.device)
            dest=torch.empty_like(x)
            out=(codes,scales,dest)
            moe_bins.invoke("moe_qkv","moe_qkv_packed",48,x,residual,gamma,*out)
            self.used["moe_qkv_packed"]=moe_bins.CACHE["moe_qkv","moe_qkv_packed",48][1]
            if audit:
                gold=self.prepare(normal_view(x),residual,gamma)
                for key,y,z in zip(("codes","scale","residual"),out,gold,strict=True):
                    assert y.dtype==z.dtype and y.shape==z.shape
                    if not torch.equal(y.view(torch.uint8),z.view(torch.uint8)):
                        raise ValueError(f"QKV handoff mismatch {layer} {key}")
                self.checked+=1
            return out
        qkv.prepare=qkv_input
        if mode=="packed":
            qkv.pin=lambda: self.used["moe_qkv_packed"]
        self.checked=0
        self.ops=torch.ops._C_ascend
        self.old=self.ops.npu_add_rms_norm_bias
        def tap(x1,x2,gamma,beta=None,epsilon=1.e-6):
            if x1.shape!=(M,D):
                return self.old.default(x1,x2,gamma,beta,epsilon)
            assert beta is None
            if self.next_input is None:
                assert self.ready is None
                kind="post"
                which="direct"
                layer=len(self.calls[kind])
            else:
                kind="after_tp"
                layer,addr=self.next_input
                assert addr==x1.data_ptr() and x1.is_contiguous(), "different TP consumer"
                self.next_input=None
                if mode=="post":
                    return self.old.default(x1,x2,gamma,beta,epsilon)
                which="packed" if mode=="packed" else "direct"
            out=run(which,x1,x2,gamma,epsilon)
            symbol="moe_norm_"+which
            self.used[symbol]=moe_bins.CACHE["moe_norm",symbol,48][1]
            if audit:
                ref=normal_view(x1) if which=="packed" else x1
                gold=self.old.default(ref,x2,gamma,beta,epsilon)
                for key,y,z in zip(("norm","rstd","residual"),out,gold,strict=True):
                    assert y.shape==z.shape and y.dtype==z.dtype
                    if not torch.equal(y.view(torch.uint8),z.view(torch.uint8)):
                        raise ValueError(f"add norm mismatch {kind} {layer} {key}")
                self.checked+=1
            self.calls[kind].append(layer)
            if kind=="post":
                self.ready=(layer,out[0].data_ptr())
            return out
        tap.default=tap
        self.ops.npu_add_rms_norm_bias=tap

    def link(self,layer,x):
        assert self.ready==(layer,x.data_ptr()), "post norm output did not reach MoE"
        self.ready=None

    def publish(self,layer,value):
        assert self.next_input is None and self.ready is None
        self.next_input=(layer,value.data_ptr())
        return value

    def finish(self,expected,plan):
        self.ops.npu_add_rms_norm_bias=self.old
        self.qkv.prepare,self.qkv.pin=self.prepare,self.pin
        assert self.next_input is None and self.ready is None
        assert self.calls["post"]==expected
        # 47 fusions into the next QKV. Only the final model norm is separate.
        assert self.inputs==expected[:-1]
        assert self.calls["after_tp"]==([] if self.mode=="post" else expected[-1:])
        pins={plan["objects"]["moe_norm.o"]}
        if self.mode=="packed":
            pins.add(plan["objects"]["moe_qkv.o"])
        assert self.used and set(self.used.values())==pins
        return dict(mode=self.mode,post=len(self.calls["post"]),after_tp=len(self.calls["after_tp"]),
                    qkv_links=len(self.inputs),qkv_reference=self.reference_pin,
                    verified=self.checked,objects=self.used)
