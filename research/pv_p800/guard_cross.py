"""Isolate host risk-bit scheduling. Staged in a private evaluation directory only."""
from hashlib import sha256
from itertools import chain
from portable_timeline_worker import PortableTimelineWorker

STEM="p800_history_640_depth3"
BINARY="0aafa313f2fc7967a8ab4fd2955444754f886aad0511792ddd7fe36fd6397d72"
ORDERS=((0,0,1,1),(1,1,0,0),(0,1,0,1),(1,0,1,0),(0,1,1,0),(1,0,0,1))


class LayerProbe(PortableTimelineWorker):
    def switch_readback(self,early):
        import compact_live
        import pv_features as cfg
        assert cfg.MERGE and cfg.TARGETED==8 and cfg.BIND_ROWS and cfg.POLICY==29
        assert int(early) in (0,1)
        compact_live.GUARD_OVERLAP=cfg.GUARD_OVERLAP=int(early)
        return sha256(self._p800_late_long_stripes["kernels"][STEM].blob).hexdigest()


def pairs(cases,engine,rpc,report,ask,warmup,factorial=False):
    import pv_features as cfg
    from domain_capture import KINDS,make
    assert not factorial and cfg.POLICY==29 and cfg.GUARD_OVERLAP
    report.update(switchback=True,guard_cross=True)
    def arm(early):
        assert tuple(rpc(engine,"switch_readback",early))==(BINARY,)
        cfg.GUARD_OVERLAP=int(early)
    stream=iter(cases)
    first=next(stream)
    for prompt in (warmup, make(first[0],KINDS.index("memo")),make(first[0],KINDS.index("citations"))):
        for mode in (0,1):
            arm(mode)
            ask(prompt,0)
    for j,case in enumerate(chain((first,),stream)):
        initial=ORDERS[j%6]
        for mode in initial+tuple(1-a for a in initial):
            arm(mode)
            yield case
            r=report["samples"][-1]
            assert r["async_copies"]==[48*mode]*4
            assert r["qk_calls"]==192 and set(r["long_history_sha256"].values())=={BINARY}
            assert all(s["policy"]==29 and s["bind_rows"] and s["targeted"]==8 and
                       int(s.get("guard_overlap",0))==mode for s in r["pv_dispatch"].values())
    arm(1)
