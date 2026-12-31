"""Capture a real final decode step with device copies in a separate, untimed graph.

Instrument only the down graph. Python runs at capture; the copies in the
graph refresh the data on every replay. Persist only private activation data.
"""
from pathlib import Path
import torch

ROWS = []
PENDING = None
ACTIVE = False
DUMPS = 0


def clone(kw):
    return {k:v.clone() for k,v in kw.items()}


def install(worker):
    from vllm_ascend.device.device_op import DeviceOperator
    from vllm_ascend.ascend_forward_context import _EXTRA_CTX
    import single_route_worker

    global ACTIVE
    assert not ACTIVE and not ROWS
    ACTIVE=True
    def on():
        return ACTIVE and getattr(_EXTRA_CTX,"capturing",False)

    original = DeviceOperator.moe_gating_top_k
    def top(x,**kw):
        out=original(x,**kw)
        if on() and x.shape==(1,128):
            ROWS.append(clone(dict(logits=x,prob=out[0],ids=out[1])))
        return out
    DeviceOperator.moe_gating_top_k=staticmethod(top)

    router=single_route_worker.split_route_indexed
    def route(x,ids):
        ans=router(x,ids)
        if on():
            assert ROWS and "input" not in ROWS[-1]
            ROWS[-1].update(input=x.clone(),route_ids=ids.clone())
        return ans
    single_route_worker.split_route_indexed=route

    gate=worker._indexed_gate
    gate_original=gate.run
    def indexed(x,w,prefix,rs,ws,ids):
        out=gate_original(x,w,prefix,rs,ws,ids)
        if on():
            assert "gate_code" not in ROWS[-1]
            ROWS[-1].update(clone(dict(x=x,prefix=prefix,rs=rs,experts=ids,gate_code=out[0],
                                       gate_scale=out[1],gate_raw=out[2])))
        return out
    gate.run=indexed

    down=worker._native_down
    observe=down.observe
    def record(x,w,raw,order,row_scale,scale,probabilities,output):
        global PENDING
        if on():
            assert PENDING is None and "down_raw" not in ROWS[-1]
            PENDING=ROWS[-1]
            PENDING.update(clone(dict(down_raw=raw,down_input=x,order=order,down_scale=row_scale,
                                      weights=probabilities,local=output)))
        return observe(x,w,raw,order,row_scale,scale,probabilities,output)
    down.observe=record
    owner=type(worker.flagos_tp_sum.direct)
    original_tp=owner.__call__
    def tap(self,*args,**kw):
        global PENDING
        out=original_tp(self,*args,**kw)
        if on() and PENDING is not None:
            PENDING["output"]=out.clone()
            PENDING=None
        return out
    owner.__call__=tap

    def restore():
        global ACTIVE
        ACTIVE=False
        DeviceOperator.moe_gating_top_k=staticmethod(original)
        single_route_worker.split_route_indexed=router
        gate.run=gate_original
        down.observe=observe
        owner.__call__=original_tp
        assert len(ROWS)==48 and PENDING is None, len(ROWS)
        assert all(len(r)==19 and "output" in r for r in ROWS), [sorted(ROWS[0])]
    return restore


def dump(rank):
    global DUMPS
    assert len(ROWS)==48
    cpu=[{k:v.detach().cpu().contiguous().clone() for k,v in row.items()} for row in ROWS]
    root=Path("/result")/("decode" if DUMPS==0 else f"decode-{DUMPS:04d}")
    root.mkdir(exist_ok=True)
    for data in cpu:
        assert torch.equal(data["ids"],data["route_ids"])
        assert torch.equal(data["weights"],data["prob"])
        assert torch.equal(data["gate_code"],data["down_input"])
        assert torch.equal(data["gate_scale"].reshape(-1),data["down_scale"].reshape(-1))
        assert data["x"].shape==(8,2048) and data["gate_raw"].numel()==6144
        assert data["input"].shape==(1,2048) and data["output"].numel()==2048
        assert torch.equal(data["experts"],data["ids"].flatten().sort().values)
        assert torch.count_nonzero(data["x"])>0 and torch.count_nonzero(data["gate_raw"])>0
        assert torch.isfinite(data["output"]).all()
    dest=root/f"rank{rank}.pt"
    assert not dest.exists()
    torch.save(cpu,dest)
    DUMPS+=1
    print("FINAL_DECODE_INPUTS",rank,len(cpu),dest.stat().st_size,flush=True)
    return dict(rows=len(cpu),shapes={k:list(x.shape) for k,x in cpu[0].items()})
