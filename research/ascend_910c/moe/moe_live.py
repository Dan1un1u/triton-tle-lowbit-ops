"""Per-rank execution witness and development hooks for the guard path."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import torch

HERE = Path(__file__).resolve().parent
PLAN = json.loads((HERE / "moe_plan.json").read_text())
F = 48
T = 32768
R = 8 * T
STATE = None
D = None
VERIFIED = {}


def digest(b):
    return hashlib.sha256(b).hexdigest()


def check_sources():
    import moe_variant
    import route_worker
    for obj in (moe_variant, route_worker, sys.modules[__name__]):
        path = Path(obj.__file__).resolve()
        assert path.parent == HERE and digest(path.read_bytes()) == PLAN["staged"][path.name]
    for name in ("runtime_overlay", "tle_moe_runtime", "gate_half_vllm_overlay",
                 "c8_pipeline_runtime", "ordered_down", "tp_gather_sum", "decode_host_compat"):
        path = Path(sys.modules[name].__file__).resolve()
        assert path.parent == HERE and digest(path.read_bytes()) == PLAN["staged"][path.name], name
    return dict(plan=digest((HERE / "moe_plan.json").read_bytes()),
                worker=PLAN["staged"]["moe_live.py"],
                candidate=PLAN["staged"]["moe_variant.py"],
                modules={n: PLAN["staged"][n] for n in PLAN["staged"]
                         if n.startswith("moe_") and n[:-3] in sys.modules})


def live_down_sources(loaded,actual):
    """Record late imports only for the arm that produced this request."""
    columns=actual.get("columns")
    if not columns:
        return loaded
    more=["moe_down_live","moe_columns"]
    if columns.get("fold"):
        more.append("moe_fold")
    if "per_width" in columns:
        more.append("moe_policy")
    modules=dict(loaded["modules"])
    for name in more:
        # choose(), begin() and witness() have already read and checked each
        # file against staged. Do not import a missing module to fill a log.
        obj=sys.modules.get(name)
        file=name+".py"
        if (obj is None or file not in PLAN["staged"] or
                (Path(obj.__file__)!=HERE/file and Path(obj.__file__).resolve()!=HERE/file)):
            raise RuntimeError("missing or shadowed late module "+name)
        modules[file]=PLAN["staged"][file]
    return dict(loaded,modules=modules)


def begin(rank, mode, choice, probe):
    global STATE, D
    if STATE is not None:
        raise RuntimeError("previous request did not finish")
    if mode != "guard":
        return
    import moe_variant
    if not VERIFIED:
        VERIFIED.update(check_sources())
    if PLAN.get("mixed_down"):
        import moe_down_live
        assert digest(Path(moe_down_live.__file__).read_bytes()) == PLAN["staged"]["moe_down_live.py"]
        parent_down="parent" if PLAN.get("down_control") else "base"
        down_choice={"parent":parent_down,"previous":PLAN["candidate"]}.get(choice,choice)
        active_plan=PLAN
        if PLAN.get("transport_panel"):
            import moe_contrast
            assert digest(Path(moe_contrast.__file__).read_bytes())==PLAN["staged"]["moe_contrast.py"]
            active_plan,down_choice=moe_contrast.view(PLAN,down_choice)
        moe_down_live.choose(rank, down_choice, active_plan)
    algo=PLAN["candidate"] if choice in ("parent","previous") else choice
    if PLAN.get("transport_panel"):
        algo=moe_contrast.view(PLAN,algo)[1]
    D = moe_variant.make(algo, rank, probe, PLAN)
    if PLAN.get("fold") and choice!="base" and (choice!="parent" or PLAN.get("comparison") in ("tp_only","weight_only","policy_only")):
        D.fold=True
        import moe_fold
        assert digest(Path(moe_fold.__file__).read_bytes()) == PLAN["staged"]["moe_fold.py"]
    if probe != "off":
        print("MOE_START", rank, choice, probe, VERIFIED, flush=True)
    STATE = dict(choice=choice, rank=rank, probe=probe, gate=[], down=[], tp=[],
                 dispatch=[], pending=None, input_shapes={}, captured=[], payload=None)
    if PLAN.get("mixed_down",{}).get("policy") and choice!="base":
        import moe_policy
        policy=moe_policy.select(PLAN,choice)
        if not policy or not D.fold:
            raise RuntimeError("unknown column policy")
        STATE["ahead"]=policy["ahead"]
    if PLAN.get("epilogue") and choice!="base":
        import moe_norm
        assert digest(Path(moe_norm.__file__).read_bytes()) == PLAN["staged"]["moe_norm.py"]
        policy=PLAN["epilogue"]
        if choice=="parent" and policy=="packed" and not PLAN.get("down_control"):
            policy="both"
        STATE["handoff"]=moe_norm.Handoff(policy,probe=="audit")
    if probe=="norm":
        import moe_norm_probe
        STATE["norm"] = moe_norm_probe.Capture(rank, PLAN["layers"])
    torch.npu.reset_peak_memory_stats()


def dispatch(layer, original, x, ids, kwargs):
    if STATE is None:
        return original(x, ids, row_idx_type=1, **kwargs)
    STATE["dispatch"].append(layer)
    if "norm" in STATE:
        STATE["norm"].link(layer,x)
    if "handoff" in STATE:
        STATE["handoff"].link(layer,x)
    out = D.dispatch(layer, original, x, ids, kwargs)
    if STATE.get("ahead"):
        assert "early_counts" not in STATE and "ticket" not in STATE
        STATE["early_counts"]=(layer,out[2])
    if capture(layer):
        expanded, order, counts, scales = out
        # vLLM resizes the expanded Gate/Up input storage to zero on return.
        # Preserve the actual codes before the grouped projection releases them.
        STATE["payload"] = {"raw": x, "topk_ids": ids, "sorted": order, "counts": counts,
                            "x": expanded.clone(),
                            "dispatch_kw": {k: v for k, v in kwargs.items() if not torch.is_tensor(v)},
                            "tensor_keys": sorted(k for k, v in kwargs.items() if torch.is_tensor(v))}
        for key, value in kwargs.items():
            if torch.is_tensor(value):
                STATE["payload"]["dispatch_" + key] = value.clone()
    return out


def capture(layer):
    return STATE["probe"] == "capture" and layer in PLAN["layers"]


def activation(op,mode,choice):
    if not PLAN.get("activation"):
        return
    import moe_activation as act
    assert digest(Path(act.__file__).read_bytes())==PLAN["staged"]["moe_activation.py"]
    live=mode=="guard" and choice not in ("base","previous")
    spec=PLAN["activation"]
    if PLAN.get("layout") and live:
        from moe_policy import activation_spec
        spec=activation_spec(PLAN,choice)
    ref,selected=act.choose(op,spec,live)
    if STATE is not None:
        STATE["act"]=(ref,selected,live)
        STATE["act_spec"]=spec
        if live and spec is PLAN.get("layout"):
            STATE["blocked_hits"]=[]
        STATE["act_hits"]=[]
        STATE["act_exact"]=[]


def gate(layer, pipeline, x, w, channels, ends, xs):
    if STATE is None:
        return pipeline.run(x, w, channels, ends, xs)
    if layer == 0:
        STATE["input_shapes"].update(gate=list(x.shape), gate_weight=list(w.shape),
                                    end_dtype=str(ends.dtype))
    STATE["gate"].append(layer)
    if STATE.get("ahead"):
        import moe_fold
        from tle_moe_runtime import BM,CLEAR_TILE
        step,counts=STATE.pop("early_counts")
        if step!=layer or "ticket" in STATE:
            raise RuntimeError("unconsumed Down plan")
        STATE["ticket"]=(layer,moe_fold.early(counts,BM,CLEAR_TILE,pipeline.side))
    hidden, gain, q, s = D.gate(layer, pipeline, x, w, channels, ends, xs)
    if "act" in STATE:
        ref,current,live=STATE["act"]
        assert current is pipeline.vector
        STATE["act_hits"].append(layer)
        if "blocked_hits" in STATE:
            if "blocked_input" in STATE:
                raise RuntimeError("previous blocked activation was not consumed")
            STATE["blocked_input"]=(layer,q.data_ptr(),s.data_ptr())
        if live and STATE["probe"]=="audit":
            from moe_activation import verify
            codes=q
            if "blocked_hits" in STATE:
                from moe_policy import unpack_for_audit
                codes=unpack_for_audit(q)
            verify(layer,ref,pipeline,hidden,xs,gain,ends,codes,s)
            STATE["act_exact"].append(layer)
    if capture(layer):
        import torch_npu
        # These tensors stay on the private 910C host. Never save a view of
        # another allocation, or the model's storage would follow a tiny slice.
        packed, _ = pipeline.serial.packed_scales(x, channels)
        assert torch.equal(x, STATE["payload"]["x"])
        STATE["payload"].update(gate_w=torch_npu.npu_format_cast(w, 2),
                                gate_ws=channels, ends=ends, xs=xs, gain=gain,
                                gate_packed=packed, hidden=hidden, q=q, s=s)
    return hidden, gain, q, s


def down(layer, original, kind, xs):
    if STATE is None:
        return original(kind, *xs)
    x, w, scales, ws, counts, prob, order, bm, clear = xs
    if layer == 0:
        STATE["input_shapes"].update(down=list(x.shape), packed=list(w.shape),
                                     scales=str(scales.dtype), weight_scale=str(ws.dtype),
                                     route=list(prob.shape), route_dtype=str(prob.dtype))
    if STATE["pending"] is not None:
        raise RuntimeError("previous MoE result did not reach TP reduction")
    if "blocked_hits" in STATE:
        if STATE.pop("blocked_input")!=(layer,x.data_ptr(),scales.data_ptr()):
            raise RuntimeError("routed bytes or scales were copied before Down")
        STATE["blocked_hits"].append(layer)
    STATE["down"].append(layer)
    if PLAN.get("mixed_down"):
        import moe_down_live
        hist=None
        if getattr(D,"fold",False):
            step,keys,hist=D.hist
            assert step==layer and keys.device==order.device and keys.data_ptr()==order.data_ptr()
            D.hist=None
        ticket=None
        if STATE.get("ahead"):
            step,ticket=STATE.pop("ticket")
            if step!=layer:
                raise RuntimeError("Down consumer does not match the producing layer")
        result = moe_down_live.run(original, kind, xs, STATE["probe"], hist=hist,ticket=ticket)
    else:
        result = D.down(layer, original, kind, xs)
    STATE["pending"] = (layer, result)
    if capture(layer):
        assert torch.equal(order.flatten(), STATE["payload"]["sorted"].flatten())
        assert torch.equal(x, STATE["payload"]["q"]) and torch.equal(scales.reshape(-1), STATE["payload"]["s"].reshape(-1))
        STATE["payload"].update(down_packed=w, down_ws=ws, probs=prob,
                                counts=counts, bm=bm, clear=clear, partial=result.clone())
    return result


def reduce(partial, baseline):
    if STATE is None or STATE["pending"] is None:
        return baseline(partial)
    layer, local = STATE["pending"]
    assert tuple(partial.shape) == (T, 2048) and partial.dtype == torch.bfloat16
    assert partial.data_ptr() == local.data_ptr(), (layer, partial.shape)
    STATE["pending"] = None
    STATE["tp"].append(layer)
    if PLAN.get("mixed_down"):
        import moe_down_live
        if moe_down_live.pre_reduced():
            out=moe_down_live.consume(layer,partial,baseline,STATE["probe"])
            return STATE["handoff"].publish(layer,out) if "handoff" in STATE else out
    answer = D.reduce(layer, baseline, partial)
    if "handoff" in STATE:
        STATE["handoff"].publish(layer,answer)
    if capture(layer):
        data = STATE["payload"]
        data["output"] = answer
        data["tp_in_place"] = answer.data_ptr() == partial.data_ptr()
        data["tp_changes_partial"] = not torch.equal(data["partial"], partial)
        folder = Path("/result") / "routes" / f"rank{STATE['rank']}"
        folder.mkdir(exist_ok=True, parents=True)
        path = folder / f"layer{layer}.pt"
        assert not path.exists()
        cpu = {k: t.detach().to("cpu", copy=True).contiguous() if torch.is_tensor(t) else t
               for k, t in data.items()}
        assert cpu["x"].shape == (R, 2048)
        torch.save(cpu, path)
        STATE["captured"].append(layer)
        STATE["payload"] = None
        print("MOE_CAPTURE", STATE["rank"], layer, path.stat().st_size, flush=True)
    return answer


def finish(rank, pipeline):
    global STATE, D
    if STATE is None:
        return None
    import ordered_down
    if STATE["rank"] != rank or STATE["pending"] or STATE["payload"]:
        raise RuntimeError("unfinished rank or communication")
    for key in ("dispatch", "gate", "down", "tp"):
        if STATE[key] != list(range(F)):
            raise RuntimeError(f"rank {rank}: incomplete {key} coverage {STATE[key]}")
    if STATE["probe"] == "capture":
        assert sorted(STATE["captured"]) == sorted(PLAN["layers"])
    shapes = STATE["input_shapes"]
    assert shapes["gate"] == [R, 2048] and shapes["down"] == [R, 384] and shapes["route"] == [T, 8]
    if "cube" not in VERIFIED:
        VERIFIED.update(cube=digest(pipeline.cube.binary), vector=digest(pipeline.vector.binary),
                        down=digest(ordered_down.BINDINGS["scaled"].asm["npubin"]))
    loaded = VERIFIED
    assert "early_counts" not in STATE and "ticket" not in STATE
    extra = D.finish()
    if "handoff" in STATE:
        extra["epilogue"]=STATE["handoff"].finish(STATE["tp"],PLAN)
    if "norm" in STATE:
        extra["norm"] = STATE["norm"].finish()
    if PLAN.get("mixed_down"):
        import route_worker
        import moe_down_live
        if moe_down_live.pre_reduced():
            config,key=PLAN,STATE["choice"]
            if PLAN.get("transport_panel"):
                import moe_contrast
                config,key=moe_contrast.view(PLAN,key)
            actual,extra["columns"]=moe_down_live.witness(STATE["tp"],config,key)
        else:
            actual = digest(ordered_down.BINDINGS["scaled"].asm["npubin"])
        assert actual == route_worker.DIGEST
        loaded = dict(VERIFIED, down=actual)
        if STATE["probe"] == "audit" and STATE["choice"] != "base" and (
            STATE["choice"] != "parent" or PLAN.get("down_control")
        ):
            extra["down_exact"] = list(STATE["down"])
    if PLAN.get("activation"):
        spec=STATE["act_spec"]
        if "blocked_hits" in STATE:
            if STATE["blocked_hits"]!=STATE["gate"] or "blocked_input" in STATE:
                raise RuntimeError("missing blocked handoff")
            extra["layout"]=dict(shape=spec["shape"],same_storage=STATE["blocked_hits"])
        ref,current,live=STATE["act"]
        assert current is pipeline.vector and STATE["act_hits"]==STATE["gate"]
        binary=digest(current.binary)
        assert binary==spec["binary" if live else "reference"]
        loaded=dict(loaded,vector=binary)
        extra["activation"]=dict(symbol=spec["symbol"] if live else "flagos_swiglu_band_div",
                                 binary=binary,layers=STATE["act_hits"],verified=STATE["act_exact"])
    if PLAN.get("graph"):
        import moe_graph
        extra["graph"]=moe_graph.status(*STATE["graph"])
    if STATE["probe"] == "decode":
        import moe_decprobe
        extra["decode"]=moe_decprobe.dump(rank)
    if PLAN.get("nz_storage"):
        import moe_nz
        assert digest(Path(moe_nz.__file__).read_bytes())==PLAN["staged"]["moe_nz.py"]
        extra["nz_storage"]=moe_nz.status(PLAN,STATE)
    loaded=live_down_sources(loaded,extra)
    ret = dict(rank=rank, choice=STATE["choice"], probe=STATE["probe"], loaded=loaded,
               layers={k: len(STATE[k]) for k in ("dispatch", "gate", "down", "tp")},
               captured=STATE["captured"], shapes=shapes, actual=extra,
               max_allocated=torch.npu.max_memory_allocated(),
               max_reserved=torch.npu.max_memory_reserved())
    D = STATE = None
    return ret
