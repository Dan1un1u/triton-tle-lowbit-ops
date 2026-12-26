"""Single-binary diagnostic. Every measured request runs a production candidate.

The 24 (zero) and 26/29 (guarded) tables have identical shapes and timing
boundaries. Nothing changes in Decode. The switch and audit are outside the
request, no profiler and no second replay in the measured request.
"""
import hashlib
import json


def stamp(matrix):
    return hashlib.sha256(json.dumps(matrix,separators=(",",":")).encode()).hexdigest()


def start(engine,rpc):
    # Installed as worker extension, on the same engine as the warmup.
    signatures=rpc(engine,"start_pv_switch")
    assert len(signatures)==1
    tags=signatures[0]
    assert set(tags) in ({24,26},{24,29}) and len(set(tags.values()))==2
    return tags


def pairs(cases,engine,rpc,report,ask,warmup,factorial=False):
    import pv_features as cfg
    active=cfg.POLICY
    assert active in (26,29)
    report["switchback"]=True
    report["table_hashes"]=start(engine,rpc)
    default=int(getattr(cfg,"MERGE",0))
    assert not factorial or (default==1 and active==29)
    report["factorial"]=bool(factorial)
    targeted=int(getattr(cfg,"TARGETED",0))
    if targeted:
        report["targeted_threshold"]=targeted
    def set_policy(policy,merge=default):
        assert rpc(engine,"set_pv_switch",policy,merge)==[report["table_hashes"][policy]]
        if targeted:
            cfg.MERGE=1
            cfg.TARGETED=targeted*merge
        else:
            cfg.MERGE=merge
        cfg.POLICY=policy
    for policy in (24,active):
        set_policy(policy)
        ask(warmup,0)
        check=rpc(engine,"audit_pv_switch")
        assert len(check)==1 and tuple(check[0])==(policy,96),check
    # The fixed warm-up does not exercise larger repair buckets. Expose
    # them under both policies before the 96 paired, naturally decoded items.
    # The two prompts are synthetic and disjoint from all scored tasks.
    from itertools import chain
    from domain_capture import make, KINDS
    cases=iter(cases)
    first=next(cases)
    report["switch_preheat"]=[]
    for kind,order in (("memo",(active,24)), ("citations",(24,active))):
        ids=make(first[0],KINDS.index(kind))
        for policy,merge in ([(a,b) for a in order for b in (0,1)] if factorial else [(a,default) for a in order]):
            set_policy(policy,merge)
            row=ask(ids,0)
            check=rpc(engine,"audit_pv_switch")
            assert len(check)==1 and tuple(check[0])==(policy,96),check
            report["switch_preheat"].append([kind,policy,row["wall_s"]]+([merge] if factorial else []))
    for pos,case in enumerate(chain([first],cases)):
        # Balance odd/even and earlier/later trials within adjacent pairs.
        order=(24,active) if pos%4 in (0,3) else (active,24)
        if factorial:
            # Williams design: each of the 4 arms occurs once per position,
            # each arm precedes each other once per four consecutive inputs.
            ids=[(pos+v)%4 for v in (0,1,3,2)]
            sequence=[((24,active)[j%2],j//2) for j in ids]
        else:
            sequence=[(policy,default) for policy in order]
        for policy,merge in sequence:
            set_policy(policy,merge)
            yield case
            check=rpc(engine,"audit_pv_switch")
            assert len(check)==1 and tuple(check[0])==(policy,96),check
            rec=report["samples"][-1]
            assert all(value["policy"]==policy for value in rec["pv_dispatch"].values())
            rec["experiment_policy"]=policy
            rec["experiment_index"]=pos
            if targeted:
                assert all(value["merge"]==1 and value.get("targeted",0)==targeted*merge
                           for value in rec["pv_dispatch"].values())
                rec["experiment_targeted"]=merge
            else:
                assert all(value.get("merge",0)==merge for value in rec["pv_dispatch"].values())
                rec["experiment_merge"]=merge


# This module also runs inside the model worker.
from portable_timeline_worker import PortableTimelineWorker


class LayerProbe(PortableTimelineWorker):
    def start_pv_switch(self):
        import compact_full as full
        import pv_features as cfg
        assert cfg.MODE==3 and cfg.POLICY==full.POLICY and cfg.POLICY in (26,29) and not hasattr(self,"_switched")
        self._switched=False
        original=full._budgets
        def tagged(device,policy):
            assert self._switched and policy==self._selected
            self._seen+=1
            return original(device,policy)
        full._budgets=tagged
        self._original=cfg.POLICY
        self._targeted=int(getattr(cfg,"TARGETED",0))
        return {key:stamp(cfg.budget_matrix(key)) for key in (24,self._original)}

    def set_pv_switch(self,policy,merge):
        import compact_full as full
        import pv_features as cfg
        assert not self._switched and policy in (24,self._original)
        self._switched=True
        self._seen=0
        self._selected=cfg.POLICY=full.POLICY=policy
        if merge or hasattr(cfg,"MERGE"):
            import compact_live
            assert merge in (0,1)
            if self._targeted:
                cfg.TARGETED=self._targeted*merge
                cfg.MERGE=compact_live.MERGE=1
            else:
                cfg.MERGE=compact_live.MERGE=merge
        return stamp(cfg.budget_matrix(policy))

    def audit_pv_switch(self):
        assert self._switched and self._seen==96
        self._switched=False
        return self._selected,self._seen
