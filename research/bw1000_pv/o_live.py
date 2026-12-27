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
        if trace:
            self.counters=torch.zeros(3,device="cuda",dtype=torch.int64)
        # No JIT compilation or hardware input preparation during graph capture.
        encode(torch.zeros((1,4096),device="cuda",dtype=torch.bfloat16))
        pipe.encode_o_projection=self.dispatch

    def begin(self):
        self.calls=0
        if self.trace:
            self.counters.zero_()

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
        return detail
