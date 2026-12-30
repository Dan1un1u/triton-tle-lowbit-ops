"""M211. Events strictly outside replay, diagnostic graph only.

The per-request timers exist only inside the isolated worker. The normal arm
retains its original replay call. Never query or synchronize per token.
"""
import time

STEPS=127


def sequence(i):
    # Across four prompts each of the four cells occurs equally often at
    # every position. Each arm appears four times per prompt, twice with
    # events and twice without. Both subsequences follow ABBA and BAAB.
    order=tuple((i+j)%2 for j in (0,1,1,0))
    return [(z,(j+pos+i//2)%2==1) for j,z in enumerate(order) for pos in range(2)]


class ReplayClock:
    def __init__(self,graph,device):
        # Allocate and record every HIP event once before timed requests.
        self.graph=graph
        self.device=device
        self.pairs=[(device.Event(enable_timing=True),device.Event(enable_timing=True)) for _ in range(STEPS)]
        self.active=False
        for a,b in self.pairs:
            a.record()
            b.record()
        self.pairs[-1][-1].synchronize()

    def start(self):
        assert not self.active and not self.device.is_current_stream_capturing()
        self.records=[]
        self.active=True
        self.cls=type(self.graph)
        self.old=self.cls.replay
        self.local="replay" in self.cls.__dict__
        def record(target,*args,**kwargs):
            if target is not self.graph:
                return self.old(target,*args,**kwargs)
            assert self.active and len(self.records)<STEPS
            stream=self.device.current_stream()
            a,b=self.pairs[len(self.records)]
            a.record(stream)
            t=time.perf_counter_ns()
            y=self.old(target,*args,**kwargs)
            u=time.perf_counter_ns()
            b.record(stream)
            self.records.append((t,u,stream.cuda_stream))
            return y
        self.temporary=record
        self.cls.replay=record
        return True

    def end(self,*,cancel=False):
        assert self.active and self.cls.replay is self.temporary
        if self.local: self.cls.replay=self.old
        else: del self.cls.replay
        self.active=False
        assert self.cls.replay is self.old
        if cancel: return None
        assert len(self.records)==STEPS and len({r[-1] for r in self.records})==1
        self.pairs[-1][-1].synchronize()
        start,stop=self.pairs[0][0],self.pairs[-1][1]
        d=[a.elapsed_time(b) for a,b in self.pairs]
        between=[b.elapsed_time(next_a) for (_,b),(next_a,_) in zip(self.pairs,self.pairs[1:])]
        total=start.elapsed_time(stop)
        assert min(d)>0 and min(between)>=0 and abs(total-sum(d)-sum(between))<0.25
        t=self.records
        # No pointer or absolute timestamp leaves the worker.
        return dict(steps=len(t),window_ms=total,events_ms=d,between_ms=between,
                    host_api_ms=[(u-v)/1.e6 for v,u,_ in t],cpu_span_ms=(t[-1][1]-t[0][0])/1.e6)


def control(pair,op,mode):
    import torch
    assert pair.choice is not None and pair.choice.policy==mode and mode in (0,1)
    assert pair.check()["slot"]==1
    if not hasattr(pair,"replay_clock"):
        assert op=="event_begin"
        pair.replay_clock=ReplayClock(pair.graphs[1],torch.cuda)
    timer=pair.replay_clock
    assert timer.graph is pair.graphs[1]
    if op=="event_begin": return timer.start()
    assert op in ("event_cancel","event_end")
    return timer.end(cancel=op=="event_cancel")
