"""Check a private capture on CPU or verify every scan decision from the compact log."""
import json
import math
from pathlib import Path
import sys

from alerts85 import CONTROL, LIMIT, classify, write_new


def verify(path, op, ir, name):
    from audit import read
    from layer_audit import records, summary
    from proof_chain import identities, sha
    h, rows = read(path)
    assert h["alert_scan"] and h["layer_audit"] and h["gpu"] == op["gpu"]
    assert h["alert_control"] == (name == "alerts-control")
    assert h["warmup"] == 2 and h["first"] == 0
    expected = {"alerts-first":48, "alerts-rest":336, "alerts-control":1}[name]
    assert h["indices"] == [r["index"] for r in rows] == sorted(set(h["indices"]))
    assert h["count"] == len(rows) == expected
    if h["alert_control"]:
        assert h["indices"] == [CONTROL[0]]
    ids = Path(__file__).with_name("request_ids.txt").read_text().splitlines()
    identity = identities(h, rows, op)
    for k, variant in (("fp8","variant"),("fp16","guard")):
        assert identity[k][0] == ir[identity[variant]]["sha256"]
    all_points, alarms, saved = [], [], 0
    for row in rows:
        i = row["index"]
        w = row["worker"]["alert85"]
        assert 0 <= i < 384 and i == w["index"]
        assert w["checked"] == 192 and w["input_hash"] == row["input_hash"] == ids[i]
        points = sorted(records([row]), key=lambda z:(z["context"],z["layer"]))
        all_points.extend(points)
        events = []
        for p in points:
            l, ctx = p["layer"], p["context"]
            reason, l2 = classify(p["err"],p["norm"])
            control = h["alert_control"] and (i,l,ctx) == CONTROL
            if reason=="ok" and not control:
                continue
            event = dict(layer=l, context=ctx, fp8=p["fp8"], reason=reason,
                         l2=l2, control=control, saved=saved<LIMIT)
            if event["saved"]:
                event["folder"] = f"{i}-{l}-{ctx}"
                saved += 1
            events.append(event)
        assert events == w["events"], "missing, relabeled, reordered or spurious event"
        alarms.extend(dict(e,index=i) for e in events)
    return dict(gpu=h["gpu"],sha256=sha(path),n=len(rows),identity=identity,
                alerts=alarms,saved=saved,summary=summary(all_points))


def inspect(folder, history, fp):
    import torch
    from witness73 import digest
    from reference import reference
    info=json.loads((folder/"record.json").read_bytes())
    pos,ctx=info["layer"],info["context"]
    assert folder.name == f'{info["index"]}-{pos}-{ctx}'
    assert Path(__file__).with_name("request_ids.txt").read_text().splitlines()[info["index"]]==info["input_hash"]
    data=torch.load(folder/f"prefill-kv{ctx}-layer{pos}.pt",weights_only=True,map_location="cpu")
    out=torch.load(folder/"outputs.pt",weights_only=True,map_location="cpu")
    assert (data["layer"],data["context"]) == (pos,ctx)
    assert all(info[k]==data[k] for k in ("softmax_scale","page_capacity"))
    assert info["inputs"]=={k:digest(v.reshape(-1)) for k,v in data.items() if isinstance(v,torch.Tensor)}
    assert info["outputs"]=={k:digest(v) for k,v in out.items()}
    mixed=ctx>8192 and pos not in (4,14,45)
    assert mixed == info["fp8"] and mixed == ("meta" in out)
    assert info["variant"] == (history if mixed else fp)
    assert info["v_factor"] == (16 if mixed and pos in (22,23,24,25) else 1)
    assert info["zero_center"] == (mixed and pos==0)
    for key in ("candidate","frozen"):
        assert out[key].shape==(8192,32,128) and out[key].dtype==torch.bfloat16
    bad=[key for group in (data,out) for key,x in group.items()
         if isinstance(x,torch.Tensor) and x.is_floating_point() and not torch.isfinite(x).all()]
    result=dict(info, nonfinite=bad, cpu_reference_ok=False)
    if bad:
        return result
    x,y=out["candidate"].float(),out["frozen"].float()
    err2,norm2=(x-y).square().double().sum().item(),y.square().double().sum().item()
    _,l2=classify(err2,norm2)
    result["recomputed_drift"]=l2
    if info["l2"] is not None:
        assert math.isclose(info["l2"],l2,rel_tol=5e-5,abs_tol=1e-8)
    err=norm=count=0
    for head,rows,ref in reference(data,info["variant"],32,info["v_factor"],info["zero_center"]):
        err+=(x[rows,head]-ref.float()).square().double().sum().item()
        norm+=ref.float().square().double().sum().item()
        count+=ref.numel()
    reason, check = classify(err,norm)
    assert count==33554432
    return dict(result,elements=count,reference_l2=check,cpu_reference_ok=reason=="ok")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    mode,directory,*args=sys.argv[1:]
    base=Path(directory)
    if mode=="verify":
        name,=args
        obj=verify(base/(name+".jsonl.gz"),json.loads((base/"op.json").read_bytes()),
                   json.loads((base/"ir.json").read_bytes()),name)
        write_new(base/("verified-"+name+".json"),obj)
        print(name, obj["summary"]["n"],"checked",obj["saved"],"saved")
    else:
        import torch
        assert mode=="cpu" and len(args)==2
        torch.set_num_threads(5)
        with torch.no_grad():
            captures=[inspect(p.parent,*args) for p in sorted(base.glob("*/record.json"))]
        assert len(captures)<=LIMIT
        write_new(base/"cpu.json",captures)
        print("captures",len(captures),"PyTorch L2",[r.get("reference_l2") for r in captures])
        if not all(r["cpu_reference_ok"] for r in captures):
            raise RuntimeError("Check private cpu.json before resuming")
