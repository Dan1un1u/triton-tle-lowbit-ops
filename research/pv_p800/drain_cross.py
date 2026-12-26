"""Timed, within-engine 2 x 2 experiment. Only used by the natural probe.

Changing the history binary does not alter the 128-token captured decode
graph. Choose at request boundaries. Require the expected digest on both
the driver and the worker, in addition to counts and the policy checks.
"""
from hashlib import sha256
from itertools import chain
from pathlib import Path

from crossover import LayerProbe, stamp
from portable_timeline_worker import PortableTimelineWorker

ROOT = Path(__file__).resolve().parent
STEM = "p800_history_640_depth3"
BINS = (ROOT / "long_variant", ROOT / "drain_variant")
EXPECTED = ("d7022af7b6166cb1ec7d3f99f42dd3ef1e5423756f3beead6dcc2bfd1b925d68",
            "0aafa313f2fc7967a8ab4fd2955444754f886aad0511792ddd7fe36fd6397d72")
selected = 0
REPEAT = (ROOT / "repeat_writebacks").is_file()
# All six ways of choosing two slots out of four. Adjacent rows are complements.
ORDERS = ((0,1,2,3),(2,3,0,1),(0,2,1,3),(2,0,3,1),(0,2,3,1),(2,0,1,3))


def current_root():
    return BINS[selected]


def driver_checks():
    assert tuple(sha256((p/(STEM+".xpubin")).read_bytes()).hexdigest() for p in BINS)==EXPECTED


def pairs(cases,engine,rpc,report,ask,warmup,factorial=False):
    from domain_capture import make, KINDS
    import pv_features as cfg
    assert factorial and cfg.POLICY==29 and cfg.MERGE and cfg.TARGETED==8 and cfg.BIND_ROWS
    driver_checks()
    policies={i:stamp(cfg.budget_matrix(i)) for i in (24,29)}
    (digests,)=rpc(engine,"start_drain_cross")
    assert tuple(digests)==EXPECTED
    report.update(drain_experiment=True,repeat_writebacks=REPEAT,table_hashes=policies,binaries=EXPECTED)
    def arm(index):
        global selected
        selected=index//2
        policy=29 if REPEAT else (24,29)[index%2]
        receipt=rpc(engine,"select_drain_cross",policy,selected)
        assert len(receipt)==1 and tuple(receipt[0])==(policies[policy],EXPECTED[selected])
        cfg.POLICY=policy
        return policy
    def verify(policy):
        (info,)=rpc(engine,"read_drain_cross")
        assert tuple(info)==(policy,96,EXPECTED[selected],96,96)
    for index in range(4):
        policy=arm(index)
        ask(warmup,0)
        verify(policy)
    stream=iter(cases)
    first=next(stream)
    for kind,order in (("memo",(0,1,3,2)),("citations",(2,3,1,0))):
        ids=make(first[0],KINDS.index(kind))
        for index in order:
            policy=arm(index)
            ask(ids,0)
            verify(policy)
    for j,case in enumerate(chain((first,),stream)):
        order = ORDERS[j%6] if REPEAT else tuple((j+off)%4 for off in (0,1,3,2))
        for idx in order:
            policy=arm(idx)
            yield case
            verify(policy)
            r=report["samples"][-1]
            assert all(v["policy"]==policy and v["merge"] and v["targeted"]==8 and v["bind_rows"]
                       for v in r["pv_dispatch"].values())
            assert r["long_history_sha256"]=={24576:EXPECTED[selected],32768:EXPECTED[selected]}
            r.update(experiment_index=j,experiment_policy=policy,experiment_drain=selected)


class DrainProbe(PortableTimelineWorker):
    def start_drain_cross(self):
        from launch_sdnn import SdnnKernel
        from pv_features import TARGETED,BIND_ROWS
        board=self._p800_late_long_stripes
        assert board["mode"]=="k512_sram_down_wide_history" and BIND_ROWS and TARGETED==8
        self._drain_ops=(board["kernels"][STEM],SdnnKernel(STEM,BINS[1]/(STEM+".xpubin")))
        assert len({op.function.value for op in self._drain_ops})==2
        binary=tuple(sha256(op.blob).hexdigest() for op in self._drain_ops)
        assert binary==EXPECTED
        LayerProbe.start_pv_switch(self)
        return binary

    def select_drain_cross(self,policy,index):
        assert index in (0,1)
        signature=LayerProbe.set_pv_switch(self,policy,1)
        cache=self._p800_late_long_stripes["kernels"]
        op=cache[STEM]=self._drain_ops[index]
        return signature,sha256(op.blob).hexdigest()

    def read_drain_cross(self):
        policy,n=LayerProbe.audit_pv_switch(self)
        stage=self._p800_late_long_stripes
        assert stage["chosen"]=={24576:STEM,32768:STEM}
        assert stage["calls"]=={24576:96,32768:96}
        digest=sha256(stage["kernels"][STEM].blob).hexdigest()
        return policy,n,digest,stage["calls"][24576],stage["calls"][32768]
