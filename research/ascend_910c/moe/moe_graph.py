"""Add a second private FULL_DECODE_ONLY graph, scoped to this worker.

The down graph remains the exact original control. The extra graph has a
separate pool, params and handles. Both graphs write the same KV pages.
Only a Python graph-capture stub is patched. None of these hooks run in a
timed replay. The counter checks refer to model layers, not device launches.
"""
from __future__ import annotations
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch

HERE=Path(__file__).resolve().parent


def verify(mod,plan):
    path=Path(mod.__file__).resolve()
    assert path.parent==HERE and sha256(path.read_bytes()).hexdigest()==plan["staged"][path.name]


def install(ctx,worker,plan):
    from vllm_ascend.device.device_op import DeviceOperator
    from vllm_ascend.ops.fused_moe import experts_selector
    from vllm_ascend.ascend_forward_context import _EXTRA_CTX
    import single_route_worker
    import indexed_gate_overlay
    import moe_decode
    import moe_bins

    for mod in (moe_bins,moe_decode,indexed_gate_overlay,single_route_worker):
        verify(mod,plan)
    cfg=plan["graph"]
    seen={}
    selected={}
    pending=None
    sample=None

    def watch(group,unit,symbol):
        count=seen.setdefault(group,0)
        assert count<48
        seen[group]=count+1
        selected[unit,symbol]=True

    def active():
        return getattr(_EXTRA_CTX,"capturing",False)

    if cfg.get("router"):
        # Record only the gate projection in this private worker's extra
        # capture. Depending on FX lowering this is an ATen mm or linear.
        # Guard the input/output links against a different matrix of the
        # same shape. Use the original ATen overload for every other call.
        from torch.utils._python_dispatch import TorchDispatchMode
        import vllm.forward_context as forward_context
        from collections import deque
        recent=deque(maxlen=12)
        router_forms=set()
        method=cfg["router"]
        assert cfg.get("pick")
        stash=[]
        def project_gate(x,w):
            assert not stash
            y=moe_decode.router(method,x,w)
            watch("router","moe_dot","moe_dot_"+method)
            stash.append((x,y))
            return y
        class RouterMode(TorchDispatchMode):
            def __torch_dispatch__(self,func,types,args=(),kwargs=None):
                # Capture setup allocates tensors outside set_forward_context.
                # Only consult the transparent Ascend proxy within a model call.
                if forward_context._forward_context is not None and active():
                    form=func._schema.name
                    if "router" not in seen:
                        recent.append((form,[tuple(x.shape) for x in args[:3] if torch.is_tensor(x)]))
                    if form in ("aten::mm","aten::linear","aten::matmul") and len(args)>=2:
                        x,w=args[:2]
                        if x.shape==(1,2048) and w.shape in ((2048,128),(128,2048)):
                            assert not kwargs and (len(args)==2 or (len(args)==3 and args[2] is None))
                            router_forms.add(form)
                            return project_gate(x,w if form=="aten::linear" else w.T)
                return func(*args,**(kwargs or {}))
        # Captured only on the private extra graph. The dispatcher receives
        # the decomposed operator even when FX has cached a callable.
        ctx.enter_context(RouterMode())

    if cfg.get("pick"):
        name=cfg["pick"]
        assert name in moe_decode.PICKS
        moe_decode.table(torch.device("npu",torch.npu.current_device()))
        inner=experts_selector._select_experts_with_fusion_ops
        orig=DeviceOperator.moe_gating_top_k
        split=single_route_worker.split_route_indexed

        def select(*a,**kw):
            nonlocal sample
            if not active():
                return inner(*a,**kw)
            assert sample is None and "hidden_states" in kw
            sample=kw["hidden_states"]
            try:
                return inner(*a,**kw)
            finally:
                sample=None

        def top(x,**kw):
            nonlocal pending
            if not active():
                return orig(x,**kw)
            assert pending is None and sample is not None
            assert kw["k"]==8 and kw["renorm"]==1 and kw["norm_type"]==0 and not kw["out_flag"]
            assert kw.get("bias_opt") is None and kw.get("routed_scaling_factor",1.)==1.
            assert kw.get("eps",1.e-20)==1.e-20 and kw.get("group_count") in (1,None)
            assert kw.get("k_group") in (1,None)
            if cfg.get("router"):
                if not stash:
                    print("MOE_ROUTER_UNBOUND",list(recent),flush=True)
                    raise RuntimeError("captured router did not consume the candidate projection")
                hidden,logits=stash.pop()
                assert sample.data_ptr()==hidden.data_ptr() and x.data_ptr()==logits.data_ptr()
            p,ids,rows,order,ends,s,ex=moe_decode.pick(name,sample,x)
            watch("pick","moe_pick","moe_pick_"+name)
            pending=sample,ids,((rows,order,ends,s),ex)
            return p,ids,None

        def dispatch(x,ids):
            nonlocal pending
            if not active():
                return split(x,ids)
            h,i,outputs=pending
            assert h.data_ptr()==x.data_ptr() and x.shape==h.shape and x.dtype==h.dtype
            assert i.data_ptr()==ids.data_ptr() and ids.dtype==i.dtype
            pending=None
            return outputs
        ctx.enter_context(patch.object(experts_selector,"_select_experts_with_fusion_ops",select))
        ctx.enter_context(patch.object(DeviceOperator,"moe_gating_top_k",staticmethod(top)))
        ctx.enter_context(patch.object(single_route_worker,"split_route_indexed",dispatch))

    if cfg.get("act"):
        old_act=indexed_gate_overlay.epilogue

        def activation(raw,prefix,scale,channels):
            if not active():
                return old_act(raw,prefix,scale,channels)
            watch("act","moe_pick","moe_gate_act")
            return moe_decode.act(raw,worker._indexed_sorted_experts,scale,channels)
        ctx.enter_context(patch.object(indexed_gate_overlay,"epilogue",activation))

    if cfg.get("gate"):
        instance=worker._indexed_gate.native
        original_gate=type(instance).__call__

        def project(self,method,x,w,ids):
            if self is not instance or not active():
                return original_gate(self,method,x,w,ids)
            assert method=="pipe"
            variant=cfg["gate"]
            if variant is True:
                watch("gate","moe_cube","moe_gate_stream")
                return moe_decode.decode_gate(x,w,ids)
            watch("gate","moe_read","moe_read_"+variant)
            return moe_decode.decode_gate(x,w,ids,variant)
        ctx.enter_context(patch.object(type(instance),"__call__",project))

    if cfg.get("down"):
        narrow=cfg["down"]
        assert narrow in moe_decode.DOWN
        original=worker._native_down.native.raw

        def cube(tile,x,w,ids):
            if not active():
                return original(tile,x,w,ids)
            if plan.get("nz_storage"):
                import moe_nz
                moe_nz.capture(seen.get("down",0),w)
            watch("down","moe_cube","moe_down_"+narrow)
            return moe_decode.decode_down(narrow,x,w,ids)
        ctx.enter_context(patch.object(worker._native_down.native,"raw",cube))

    def finish():
        assert set(seen)==set(cfg) and all(n==48 for n in seen.values()),seen
        assert pending is None and sample is None
        assert not cfg.get("router") or not stash
        used={symbol:digest for (unit,symbol,_),(_,digest) in moe_bins.CACHE.items()
              if (unit,symbol) in selected}
        assert len(used)==len(selected) and all(used[symbol]==plan["objects"][obj+".o"]
                                              for obj,symbol in selected)
        return dict(options=cfg,layers=seen,objects=used,
                    router_forms=sorted(router_forms) if cfg.get("router") else [])
    return finish


def capture(worker,report):
    import moe_live
    plan=moe_live.PLAN
    if not plan.get("graph"):
        return report
    import sys
    verify(sys.modules[__name__],plan)
    link=plan.get("decode_link")
    worker._moe_capture_proofs={}
    if plan.get("parent_graph"):
        if not link or plan["comparison"]!="policy_only":
            raise ValueError("need two linked graphs")
        control=dict(plan,graph=plan["parent_graph"])
        report=_capture(worker,report,control,"moe",link)
    elif link and plan.get("down_pairs") and plan.get("comparison")!="policy_only":
        report=_capture(worker,report,plan,"moe",None)
    return _capture(worker,report,plan,"moe_link" if link else "moe",link)


def _capture(worker,report,plan,tag,link):
    from vllm_ascend.compilation import acl_graph
    import token_runtime
    worker.flagos_pair_select_graph("down")
    runner=worker.model_runner
    model=runner.model
    base,params,pool,gate=worker._flagos_pair_graphs["down"]
    down=worker._native_down
    reducer=worker.flagos_tp_sum
    assert tag not in worker._flagos_pair_graphs and down.enabled
    # Keep the two sets of counts and graph bindings independent.
    reference=token_runtime.captures
    assert len(reference)==48 and not token_runtime.down_capture
    model.concrete_aclgraph_entries={}
    model.graph_pool=torch.npu.graph_pool_handle()
    acl_graph._graph_params=None
    acl_graph.set_graph_params([1])
    reducer.calls["moe"]=0
    reducer.captured["moe"]=[]
    original_calls=(gate.captured,down.captured)
    try:
        with ExitStack() as ctx:
            for target,key,value in [(token_runtime,"captures",[]),(token_runtime,"down_capture",True),
                                     (reducer,"capture_mode","moe")]:
                ctx.enter_context(patch.object(target,key,value))
            finish=install(ctx,worker,plan)
            if link:
                import moe_link
                for mod in (moe_link,moe_link.moe_token,moe_link.moe_peer):
                    verify(mod,plan)
                token_finish=moe_link.install(ctx,worker,link,secondary=(tag=="moe"))
            if plan["mode"]=="decode":
                import moe_decprobe
                ctx.callback(moe_decprobe.install(worker))
            used=runner.capture_model()
            observed=finish()
            if link:
                observed["link"]=token_finish()
            assert all(len(seq)==48 for seq in (reference,token_runtime.captures))
            for (a,d),(b,e) in zip(reference,token_runtime.captures,strict=True):
                assert a is b and d==e
            entries=model.concrete_aclgraph_entries
            binding=acl_graph.get_graph_params()
            assert binding is not params and set(entries)==set(base)
            assert all(entries[k].aclgraph is not base[k].aclgraph for k in base)
            assert len(binding.attn_params[1])==len(params.attn_params[1])==48
            assert reducer.calls["moe"]==reducer.calls["down"]
            assert (gate.captured-original_calls[0],down.captured-original_calls[1])==(48,48)
            worker._flagos_pair_graphs[tag]=(entries,binding,model.graph_pool,gate)
            observed.update(tp=reducer.calls["moe"],attention_layers=len(binding.attn_params[1]),
                            entries=len(entries),separate_pool_bytes=int(used),extra_weight_bytes=0)
            worker._moe_capture_proofs[tag]=observed
            print("MOE_GRAPH_CAPTURE",worker.rank,observed,flush=True)
    finally:
        worker.flagos_pair_select_graph("direct")
    return dict(report,**{tag+"_graph":observed})


def select(worker,arm):
    import moe_live
    if not moe_live.PLAN.get("graph"):
        return
    tag="down" if arm=="base" else "moe"
    if moe_live.PLAN.get("decode_link") and (arm==moe_live.PLAN["candidate"] or
            (arm=="parent" and moe_live.PLAN.get("comparison")=="policy_only"
             and not moe_live.PLAN.get("parent_graph"))):
        tag="moe_link"
    info=worker.flagos_pair_select_graph(tag)
    assert info["rank"]==worker.rank and info["entries"]==1
    moe_live.STATE["graph"]=(worker,tag)


def status(worker,tag):
    from vllm_ascend.compilation import acl_graph
    model=worker.model_runner.model
    entries,params,pool,_=worker._flagos_pair_graphs[tag]
    assert model.concrete_aclgraph_entries is entries and acl_graph.get_graph_params() is params
    assert model.graph_pool is pool
    return dict(tag=tag,proof=worker._moe_capture_proofs.get(tag))
