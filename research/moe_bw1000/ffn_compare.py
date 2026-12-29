"""One projection ablations, with a common exact end-to-end routed subgraph."""
import json
from pathlib import Path
import torch
import ffn_ops as ops
import ffn_candidate as variants
from ffn_native import bucket
from ffn_isa import inspect
from moe_next import binary_id
from bench_five import paired


def probes(paths,report,args,load,oracle,check,changes,gate,label):
    # Interfaces use *exact* S296 codes or return the same BF16 gated value.
    # Every choice is timed with the same new dispatch and the same other op.
    assert "tier61" in report["arms"]
    name="gate" if gate else "down"
    report.update(diagnostic=True,changed=name,control="tier61",
                  meaning="Ready projection and complete TopK-through-merge timing.")
    path_out=Path(f"ffn-{label}.json")
    def save(): path_out.write_text(json.dumps(report,allow_nan=False)+"\n")

    for fn in paths:
        d=load(fn)
        stats=dict(site=d["call"],checks={},bits={})
        truth=oracle(d)
        meta=variants.mapped(ops.maps(d["counts"]),"tier61")
        expected=ops.gate(d,ops.maps(d["counts"])) if gate else d["down"]

        def piece(case,batch,info,c,s,record=None):
            if case=="tier61":
                if gate: return variants.project(batch,info,"tier61",record)
                return variants.restore(c,s,d["dw"],d["dws"],info,"tier61",record)
            return changes[case](batch,info,c,s,record)

        def single(case,record=None):
            return piece(case,d,meta,d["mid"],d["scale"],record)

        def complete(case):
            order,cnt,inv,*maps=bucket(d["ids"],2)
            g=dict(d,order=order)
            h=piece(case,g,maps,None,None) if gate else variants.project(g,maps,"tier61")
            c,s=ops.encode(h)
            y=(variants.restore(c,s,d["dw"],d["dws"],maps,"tier61") if gate else
               piece(case,d,maps,c,s))
            return c,s,y,ops.merge(y,d["weights"],inv,d["factor"])

        choices=["tier61",*changes]
        for case in choices:
            ptr={}
            y=single(case,ptr)
            assert torch.equal(y.view(torch.int16),expected.view(torch.int16)),(case,fn)
            stats["bits"][case]=y.numel()
            k=ptr[name]
            stamp=binary_id(k)
            assert report["binaries"].setdefault(case,stamp)==stamp
            if stamp["sha256"] not in report["isa"]:
                report["isa"][stamp["sha256"]]=inspect(k)
            chk=check(d,truth,complete(case))
            assert chk["exact"] and chk["ok"],(case,chk)
            stats["checks"][case]=chk
            del y

        for key,func in ((name,single),("from_topk",complete)):
            trials,result=paired({x:lambda c=x:func(c) for x in choices},
                                 rounds=report["rounds"],burst=args.burst)
            for case,value in result.items():
                if key==name:
                    assert torch.equal(value.view(torch.int16),expected.view(torch.int16)),case
                else:
                    assert check(d,truth,value)==stats["checks"][case],case
            stats[key]=trials
            print(label,d["call"],key,trials["median_us"],flush=True)
            del result,value
        report["tests"].append(stats)
        save()
        del d,expected,truth
    report["verified"]=True
    save()
