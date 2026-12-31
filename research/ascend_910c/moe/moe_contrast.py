"""Natural crossover for transport. All arms share a single Decode graph.

Only the recovery and collective differ. The original score panel receives
the output of the selected arm; every other arm must match all 128 tokens.
Labels and scoring code are unavailable to this module.
"""
from itertools import permutations

EXTRA=("each","grouped")


def view(plan,arm):
    if arm not in EXTRA:
        return plan,arm
    if "transport_panel" not in plan or "tp_x4" not in plan or plan["mode"]!="panel":
        raise ValueError("control available only in the transport panel")
    p=dict(plan)
    p.pop("tp_x4")
    if arm=="grouped":
        p["tp_groups"]=plan["transport_panel"]
    return p,p["candidate"]


def rotations(name):
    return tuple(permutations((*EXTRA,name)))


def run(name,plan,request,set_prompt,generated):
    from check_model import validate,KEYS
    import moe_panel
    seq=rotations(name)
    items=[]
    current=[]
    def crossover(arm,label,*,free):
        assert arm==name and free
        order=seq[len(items)%len(seq)]
        result={}
        selected=None
        for key in order:
            row=request(key,label,free=True)
            tokens=list(generated())
            validate(row,plan,key,False)
            assert len(tokens)==128 and moe_panel.token_hash(tokens)==row["output_token_sha256"]
            workers=[w["moe"] for w in row["pv_workers"]]
            assert all(w["probe"]=="off" for w in workers)
            result[key]=dict(output=row["output_token_sha256"],
                             times_ms=[round(row[k]*1000,6) for k in KEYS],
                             graph=row["host_proof"],
                             peak_bytes=[[w["max_allocated"],w["max_reserved"]] for w in workers])
            if key==name:
                selected=row
                current[:]=tokens
        assert selected is not None
        if len({v["output"] for v in result.values()})!=1:
            raise RuntimeError(f"unforced outputs differ at position {len(items)}")
        items.append(dict(order=list(order),result=result))
        return selected

    report=moe_panel.fusion(name,plan,crossover,set_prompt,lambda:current)
    assert report["requests"]==len(items)>0 and len(items)%len(seq)==0
    report["transport_pairs"]=items
    return report
