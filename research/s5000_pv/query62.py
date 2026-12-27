"""Untimed intervention on query positions, for the old retrieval set only.

Apply the real FP16 and FP8 attention libraries to the same hidden states in
the last chunk. Replacement by query index happens *before* the O projection.
The physical cache, preceding chunks, graph replay and all data stay fixed.
This is a causal accuracy intervention, not a proposed implementation or
a latency measurement.
"""
import torch

from .serving import native, portable


class QueryGuard:
    def __init__(self,binding,rows):
        assert rows in (128,8192) and binding.active and binding.guard
        assert portable.prefill_paged_attention is binding
        self.wrapped=binding
        self.rows=rows
        self.layers=[]
        self.counts=[]
        portable.prefill_paged_attention=self

    def __call__(self,q,k,v,table,seq,offsets,out,ctx,scale):
        pos=native.history_calls.get(ctx,0)
        args=(q,k,v,table,seq,offsets)
        fn=self.wrapped
        result=fn(*args,out,ctx,scale)
        assert result and native.history_calls[ctx]==pos+1
        if ctx==32768 and pos not in fn.protect:
            assert out.dtype==torch.bfloat16 and out.is_contiguous() and out.numel()==8192*32*128
            ws=fn.fp_ws((*args,ctx,scale),*fn.guard_paths)
            assert ws.parts is fn.fplib
            fp=torch.empty_like(out)
            ws.run(fp)
            src=fp.view(8192,32,128)[-self.rows:]
            dst=out.view(8192,32,128)[-self.rows:]
            self.counts.append((dst.view(torch.int16)!=src.view(torch.int16)).sum(dtype=torch.int32))
            dst.copy_(src)
            self.layers.append(pos)
        return result

    def finish(self):
        assert portable.prefill_paged_attention is self
        portable.prefill_paged_attention=self.wrapped
        assert self.layers==[i for i in range(48) if i not in (4,14,45)]
        return dict(rows=self.rows,ctx=32768,layers=self.layers,
                    prior_differences=torch.stack(self.counts).cpu().tolist(),
                    hashes=self.wrapped.fp_hashes)
