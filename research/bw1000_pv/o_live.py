"""Transparent optional O input producer with a separate full-graph audit."""
import torch
from moe_next import binary_id
from o_rows import encode


class OutputRows:
    def __init__(self, pipe, owner, trace):
        self.pipe=pipe
        self.owner=owner
        self.trace=trace
        self.control=pipe.encode_o_projection
        self.captured=self.calls=0
        self.known={}
        self.direct=self.pending=None
        if trace:
            self.counters=torch.zeros(3,device="cuda",dtype=torch.int64)
        # No JIT compilation or hardware input preparation during graph capture.
        encode(torch.zeros((1,4096),device="cuda",dtype=torch.bfloat16))
        pipe.encode_o_projection=self.dispatch

    def attach(self,model):
        """Only replace the captured single-row O pair. Never intercept a Prefill row."""
        from o_direct import issue
        from o_contract import DIRECT
        from backends.hygon_bw1000 import graph_gemv
        assert self.direct is None and self.pipe is graph_gemv.pipeline
        layers=[m for m in model.modules() if hasattr(m,"input_layernorm") and
                hasattr(getattr(m,"self_attn",None),"o_proj")]
        assert len(layers)==48
        self.direct=DIRECT
        proj=layers[0].self_attn.o_proj
        probe=(torch.zeros((1,4096),device="cuda",dtype=torch.bfloat16),
               proj.weight,proj._flagos_weight_scale,{},self.direct)
        issue(*probe)
        if self.trace:
            issue(*probe,check=True)
            self.checks=torch.zeros(5,device="cuda",dtype=torch.int64)
        dense=self.pipe._scaled_int8_gemm

        def project(x,w,xs,ws,*,output_dtype,out=None):
            if self.pending is None:
                return dense(x,w,xs,ws,output_dtype=output_dtype,out=out)
            raw,self.pending=self.pending,None
            assert self.pipe.shared._COUNT_CAPTURE and torch.cuda.is_current_stream_capturing()
            assert output_dtype==torch.bfloat16 and (self.trace or (xs is None and x is raw))
            def audit(h):
                d=binary_id(h)
                assert d==self.known.setdefault(1,d)
            args=(raw,w,ws,{},self.direct)
            pred=issue(*args,out=None if self.trace else out,observe=audit)
            if not self.trace:
                graph_gemv._count("o_gemv")
                return pred
            ref=dense(x,w,xs,ws,output_dtype=output_dtype,out=out)
            y,c,s=issue(*args,check=True)
            self.checks[0].add_(1)
            for j,(a,b) in enumerate(((pred,ref),(y,ref),(c,x),(s,xs)),1):
                assert a.numel()==b.numel()
                self.checks[j].add_((a.flatten()!=b.flatten()).sum())
            return ref
        self.pipe._scaled_int8_gemm=project

    def begin(self):
        self.calls=0
        if self.trace:
            self.counters.zero_()
            if self.direct:
                self.checks.zero_()

    def dispatch(self,x,**kwargs):
        shared=self.pipe.shared
        tracing=shared._COUNT_CAPTURE and torch.cuda.is_current_stream_capturing()
        n=len(x)
        if not ((n==1 and tracing) or (n==8192 and shared._RECORD_PREFILL)):
            return self.control(x,**kwargs)
        assert x.shape==(n,4096) and x.is_contiguous() and x.dtype==torch.bfloat16
        assert kwargs.get("num_warps",4)==4
        def audit(handle):
            digest=binary_id(handle)
            assert digest==self.known.setdefault(n,digest)
        if n==1 and self.direct:
            assert self.pending is None
            self.pending=x
            if not self.trace:
                from mv_live import DeferredRow
                self.captured+=1
                return DeferredRow(x)
            # Record the fused GEMV binary, not this shadow-only row encoder.
            result=encode(x)
        else:
            result=encode(x,_report=audit if self.owner.check or n not in self.known or n==1 else None)
        if n==1:
            self.captured+=1
            if self.trace:
                old=self.control(x,**kwargs)
                self.counters[0].add_(1)
                self.counters[1].add_((result.codes!=old.codes).sum())
                self.counters[2].add_((result.scales!=old.scales).sum())
        else:
            self.calls+=1
            if self.owner.check:
                old=self.control(x,**kwargs)
                assert torch.equal(result.codes,old.codes) and torch.equal(result.scales,old.scales)
        return result

    def report(self):
        assert self.captured==48 and self.calls==192 and set(self.known)=={1,8192}
        detail=dict(binary={str(k):v for k,v in self.known.items()},calls=self.calls,captured=self.captured,
                    checked=self.owner.check,shadow=self.trace)
        if self.trace:
            seq=self.counters.tolist()
            assert seq==[48*127,0,0],seq
            detail.update(rows=seq[0],code_differences=seq[1],scale_differences=seq[2])
        assert self.pending is None
        if self.direct:
            detail["direct_mode"]=list(self.direct)
            if self.trace:
                v=self.checks.tolist()
                assert v==[48*127,0,0,0,0],v
                detail.update(direct_rows=v[0],direct_changes=v[1:])
        return detail
