"""One forward pass, two independently calibrated FP8 schedules.

Untimed only. Compare all BF16 bits right after each Attention call. Both
paths see the exact same upstream Q, page table and physical K/V. Only the
outer arm's output is fed into the next layer. A second full prefill is
still needed to measure generation repeatability for each order.
"""
from pathlib import Path
import torch

from .serving import native, portable
from .sharing56 import snapshot


class Twin:
    def __init__(self):
        self.saved=0

    def begin(self,main,other,protect):
        assert main.active and not other.active and main is not other
        assert main.fp_hashes==other.fp_hashes and main.hashes[1]==other.hashes[1]
        assert main.hashes[0]!=other.hashes[0] and main.adaptive and other.adaptive
        assert portable.prefill_paged_attention is main
        self.main,self.other=main,other
        other.begin("candidate",protect)
        self.counts={}
        self.captures=[]
        portable.prefill_paged_attention=self

    def __call__(self,q,k,v,table,seq,offsets,out,ctx,scale):
        pos=native.history_calls.get(ctx,0)
        assert pos==len(self.counts.setdefault(ctx,[])) and pos<48
        assert out.is_contiguous() and out.dtype==torch.bfloat16
        assert out.numel()==8192*32*128
        args=(q,k,v,table,seq,offsets)
        ok=self.main(*args,out,ctx,scale)
        assert ok
        assert native.history_calls[ctx]==pos+1
        native.history_calls[ctx]=pos
        shadow=torch.empty_like(out)
        ok=self.other(*args,shadow,ctx,scale)
        assert ok
        assert native.history_calls[ctx]==pos+1
        count=(out.view(torch.int16)!=shadow.view(torch.int16)).sum(dtype=torch.int32)
        self.counts[ctx].append(count)
        if self.saved<3 and count.item():
            folder=f"twin-diff-{self.saved:02d}"
            snapshot((*args,ctx,scale),pos,Path("/results")/folder)
            self.captures.append([ctx,pos,folder])
            self.saved+=1
        return True

    def finish(self):
        assert portable.prefill_paged_attention is self
        portable.prefill_paged_attention=self.main
        other=self.other.finish()
        assert list(self.counts)==[8192,16384,24576,32768]
        assert all(len(x)==48 for x in self.counts.values())
        return dict(other=other,captures=self.captures,
                    changes={k:torch.stack(v).cpu().tolist() for k,v in self.counts.items()})
