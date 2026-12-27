"""Per-step MUSA events on the already-captured Decode graph. Diagnostic only.

There is no device synchronization inside replay, except for whatever
vLLM normally does. Timestamps in the same stream bracket the full graph
and the gap to the next replay, not individual operators. No clock control.
"""
from functools import wraps
import time


class GraphSteps:
    def __init__(self,worker):
        import torch
        self.device=torch.musa
        self.worker=worker
        self.pairs=[(self.event(),self.event()) for _ in range(127)]
        for a,b in self.pairs:
            a.record()
            b.record()
        self.device.synchronize()
        self.active=False
        self.seen=[]
        self.depth=0
        types={torch.cuda.CUDAGraph}
        for n in ("MUSAGraph","CUDAGraph"):
            cls=getattr(self.device,n,None)
            if cls is not None:
                types.add(cls)
        for tp in types:
            tp.replay=self.wrap(tp.replay)

    def event(self):
        return self.device.Event(enable_timing=True)

    def begin(self):
        assert not self.active and self.depth==0
        self.which=[]
        self.active=True

    def wrap(self,func):
        @wraps(func)
        def replay(graph,*args,**kw):
            if not self.active or self.depth:
                return func(graph,*args,**kw)
            self.depth+=1
            try:
                i=len(self.which)
                if i==0:
                    self.epoch_first=time.time()
                if not any(graph is obj for obj in self.seen):
                    self.seen.append(graph)
                self.which.append(next(j for j,g in enumerate(self.seen) if g is graph))
                begin,end=self.pairs[i]
                begin.record()
                ret=func(graph,*args,**kw)
                end.record()
                return ret
            finally:
                self.depth-=1
        return replay

    def end(self):
        assert self.active and len(self.which)==self.worker.replays==127
        self.active=False
        self.pairs[-1][-1].synchronize()
        kernels=[a.elapsed_time(b) for a,b in self.pairs]
        gaps=[b.elapsed_time(c) for (_,b),(c,_) in zip(self.pairs,self.pairs[1:])]
        full=self.pairs[0][0].elapsed_time(self.pairs[-1][1])
        assert min(kernels)>0 and min(gaps)>=0
        assert abs(sum(kernels)+sum(gaps)-full)<.5
        return dict(first_ts=self.epoch_first,replay_ms=kernels,gap_ms=gaps,graph_index=self.which,total_ms=full)
