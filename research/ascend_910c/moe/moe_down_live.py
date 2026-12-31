"""Per-request selection of an independently built Prefill mixed kernel."""
from pathlib import Path
from hashlib import sha256

HERE=Path(__file__).resolve().parent
CONTROL=None
NEW=None
ACTIVE=None
STRIPE=None
REFERENCE=None
JOINS=[]


def choose(rank,arm,plan):
    global CONTROL,ACTIVE,STRIPE
    import ordered_down as od
    import route_worker as rw
    assert rw.KIND=="scaled"
    assert REFERENCE is None
    JOINS.clear()
    STRIPE=None
    if CONTROL is None:
        # The scheduler always runs the unmodified arm's audit first.
        if arm!="base":
            raise RuntimeError("the original Down must be initialized by the base arm")
        ACTIVE=None
        return
    if arm=="base":
        ACTIVE=None
        od.BINDINGS[rw.KIND]=CONTROL
        rw.DIGEST=rw.SPEC["binaries"][rw.KIND]
    else:
        assert arm==plan["candidate"] or (arm=="parent" and plan.get("down_control"))
        settings=plan["down_control" if arm=="parent" else "mixed_down"]
        root=HERE/("parent_parts" if arm=="parent" else "moe_parts")
        ACTIVE=(rank,settings["binary"])
        rw.DIGEST=ACTIVE[1]
        if settings.get("parts",1)>1:
            from vllm.distributed import get_tp_group
            import moe_columns
            assert not rw.SPEC["audit"]
            assert sha256((root/"index.json").read_bytes()).hexdigest()==settings["manifest"]
            assert sha256(Path(moe_columns.__file__).read_bytes()).hexdigest()==plan["staged"]["moe_columns.py"]
            count=settings["parts"]
            group=get_tp_group()
            assert group.world_size==2 and group.rank_in_group==rank
            # Fresh counters per request. Object handles are cached by width and source root.
            if arm!="parent" and plan.get("tp_x4"):
                from moe_x4 import PackedExchange
                assert plan.get("epilogue")=="packed" and not plan.get("tp_groups")
                STRIPE=PackedExchange(root,[2048//count]*count,group.device_group,plan,rank)
            else:
                STRIPE=moe_columns.Stripe(root,[2048//count]*count,group.device_group,
                                          "overlap",packed=plan.get("epilogue")=="packed",
                                          groups=None if arm=="parent" else plan.get("tp_groups"),
                                          policy=settings.get("policy"),
                                          blocked=arm==plan["candidate"] and bool(plan.get("layout")),
                                          reuse=settings.get("plane",{}).get("mode"))
        if NEW is not None:
            od.BINDINGS[rw.KIND]=NEW


def run(operation,kind,inputs,probe,*,hist=None,ticket=None):
    global CONTROL,NEW,REFERENCE
    import ordered_down as od
    import route_worker as rw
    import dma_runtime as dm
    import torch
    assert kind=="scaled" and (ticket is None or (hist is not None and STRIPE is not None))
    if CONTROL is None:
        CONTROL=od.BINDINGS[kind]
        assert sha256(CONTROL.asm["npubin"]).hexdigest()==rw.SPEC["binaries"][kind]
    if ACTIVE is None:
        assert hist is None
        assert od.BINDINGS[kind] is CONTROL
        return operation(kind,*inputs)
    if STRIPE is not None:
        # The baseline verifier is isolated from the custom communication.
        # keep=True makes its copies before HCCL can modify a partial.
        assert REFERENCE is None and od.BINDINGS[kind] is CONTROL
        if probe=="audit":
            if inputs[1].ndim==3:
                from moe_nz import repack
                codes=inputs[0]
                if STRIPE.blocked:
                    from moe_policy import unpack_for_audit
                    codes=unpack_for_audit(codes)
                expected=operation(kind,codes,repack(inputs[1]),*inputs[2:])
            else:
                expected=operation(kind,*inputs)
            partial,answer=STRIPE.run(inputs,keep=True,hist=hist,ticket=ticket)
            assert torch.equal(expected.view(torch.int16),partial.view(torch.int16))
            REFERENCE=expected
            return answer
        return STRIPE.run(inputs,hist=hist,ticket=ticket)
    assert hist is None
    if NEW is None:
        from triton.compiler import CompiledKernel
        from moe_columns import prepare
        args,_=prepare(inputs)
        x,w,s,ws,mapping,ids,dest=args
        src=dm.grouped_live.warmup(x,w,s,ws,*mapping,ids,dest,384,2048,
            *dm.LAYOUTS["half"],dm.BK,False,grid=dm.GRID,**dm.CONFIG)
        assert sha256(src.asm["npubin"]).hexdigest()==dm.FACTORY["half"]
        metadata={k:v for k,v in src.metadata_group.items() if k.endswith(".json")}
        assert len(metadata)==1
        rank,pin=ACTIVE
        path=Path("/result")/f"mixed-down-r{rank}.npubin"
        buf=(HERE/"moe_mixed_down.o").read_bytes()
        assert sha256(buf).hexdigest()==pin
        with path.open("xb") as f:
            f.write(buf)
        NEW=CompiledKernel(src.src,{**metadata,path.name:str(path)},pin)
        assert NEW.asm["npubin"]==buf
        od.BINDINGS[kind]=NEW
    assert od.BINDINGS[kind] is NEW and rw.DIGEST==ACTIVE[1]
    value=operation(kind,*inputs)
    if probe=="audit":
        try:
            od.BINDINGS[kind]=CONTROL
            other=operation(kind,*inputs)
            if not torch.equal(value.view(torch.uint8),other.view(torch.uint8)):
                raise ValueError("changed local BF16 Down")
        finally:
            od.BINDINGS[kind]=NEW
    return value

def pre_reduced():
    return ACTIVE is not None and STRIPE is not None


def consume(layer, result, baseline, probe):
    global REFERENCE
    import torch
    assert pre_reduced() and STRIPE.calls==layer+1
    assert STRIPE.waited==STRIPE.launched
    if probe=="audit":
        expected=baseline(REFERENCE)
        if STRIPE.packed:
            from moe_norm import normal_view
            physical=normal_view(result)
        else:
            physical=result
        assert torch.equal(expected.view(torch.int16),physical.view(torch.int16))
        REFERENCE=None
    JOINS.append(layer)
    return result


def witness(layers, plan, arm):
    assert pre_reduced() and REFERENCE is None
    spec=plan["down_control" if arm=="parent" else "mixed_down"]
    if spec["settings"].get("load_mode","").startswith("tiles")!=bool(getattr(STRIPE,"blocked",False)):
        raise RuntimeError("Down did not use the expected layout")
    info=STRIPE.summary()
    if plan.get("fold") and (arm!="parent" or plan.get("comparison") in ("tp_only","weight_only","policy_only")):
        import moe_bins
        assert STRIPE.folds==len(layers)
        key=("moe_fold","moe_fold_tokens",moe_bins.G)
        pin=moe_bins.CACHE[key][1]
        assert pin==plan["objects"]["moe_fold.o"]
        info["fold"]=dict(kind=plan["fold"],hits=STRIPE.folds,binary=pin,
                          exact=STRIPE.checked_folds)
    else:
        assert STRIPE.folds==0
    assert JOINS==layers and info["layers"]==len(layers)
    groups=plan.get("tp_groups") if arm!="parent" else None
    if groups:
        assert info["transport"]==dict(groups=groups,sent=[len(layers)]*len(groups),
                                      elements=len(layers)*32768*2048)
    if spec.get("policy"):
        import moe_policy
        assert sha256(Path(moe_policy.__file__).read_bytes()).hexdigest()==plan["staged"]["moe_policy.py"]
        moe_policy.validate(spec,info,len(layers))
        for obj in info["objects"]:
            live=STRIPE.objects[obj["width"]][0].asm["npubin"]
            assert sha256(live).hexdigest()==obj["down"]
        return info["objects"][0]["down"],info
    assert info["complete"]==len(layers)*(len(groups) if groups else spec["parts"])
    assert len(info["objects"])==1
    obj=info["objects"][0]
    digest=sha256(STRIPE.objects[obj["width"]][0].asm["npubin"]).hexdigest()
    transport=plan.get("tp_x4") if arm!="parent" else None
    restore=transport["objects"]["x4_fused.o"] if transport else spec["restore"]
    assert digest==obj["down"]==spec["binary"] and obj["restore"]==restore
    assert ("x4" in info)==bool(transport)
    return digest,info
