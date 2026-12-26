"""Single loaded binary. Interleave late/early readback and PV disabled/enabled."""
from hashlib import sha256
from itertools import chain

from pv_budget_probe import LayerProbe as Budget
from portable_timeline_worker import PortableTimelineWorker

STEM="p800_history_640_depth3"
BINARY="0aafa313f2fc7967a8ab4fd2955444754f886aad0511792ddd7fe36fd6397d72"


class LayerProbe(PortableTimelineWorker):
    def start_joint_test(self):
        return Budget.start_pv_switch(self)

    def use_joint_test(self,policy,early):
        import compact_live
        import pv_features as cfg
        assert cfg.MERGE and cfg.TARGETED==8 and cfg.BIND_ROWS
        assert early in (0,1)
        tag=Budget.set_pv_switch(self,policy,1)
        compact_live.GUARD_OVERLAP=cfg.GUARD_OVERLAP=early
        return tag,sha256(self._p800_late_long_stripes["kernels"][STEM].blob).hexdigest()

    def verify_joint_test(self):
        policy,count=Budget.audit_pv_switch(self)
        stage=self._p800_late_long_stripes
        assert stage["calls"]=={24576:96,32768:96}
        assert stage["chosen"]=={24576:STEM,32768:STEM}
        return policy,count


def pairs(cases,engine,rpc,report,ask,warmup,factorial=False):
    from domain_capture import make,KINDS
    import pv_features as cfg
    assert cfg.POLICY==29 and cfg.GUARD_OVERLAP==1
    (tags,)=rpc(engine,"start_joint_test")
    assert set(tags)=={24,29} and len(set(tags.values()))==2
    report.update(switchback=True,guard_budget=True,table_hashes=tags,binaries=[BINARY,BINARY])

    def start(index):
        policy,early=(24,29)[index%2],index//2
        (receipt,)=rpc(engine,"use_joint_test",policy,early)
        assert tuple(receipt)==(tags[policy],BINARY)
        cfg.POLICY,cfg.GUARD_OVERLAP=policy,early
        return policy,early

    def end(policy):
        (info,)=rpc(engine,"verify_joint_test")
        assert tuple(info)==(policy,96)

    stream=iter(cases)
    first=next(stream)
    for data,order in ((warmup,(0,1,2,3)),
                       (make(first[0],KINDS.index("memo")),(0,1,3,2)),
                       (make(first[0],KINDS.index("citations")),(2,3,1,0))):
        for index in order:
            policy,_=start(index)
            ask(data,0)
            end(policy)
    for i,case in enumerate(chain([first],stream)):
        for offset in (0,1,3,2):
            policy,early=start((i+offset)%4)
            yield case
            end(policy)
            sample=report["samples"][-1]
            assert sample["async_copies"]==[48*early]*4
            assert all(v["policy"]==policy and v["merge"] and v["targeted"]==8
                       and v["bind_rows"] and int(v.get("guard_overlap",0))==early
                       for v in sample["pv_dispatch"].values())
            assert sample["long_history_sha256"]=={24576:BINARY,32768:BINARY}
            sample.update(experiment_index=i,experiment_policy=policy,experiment_early=early)
