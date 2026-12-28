"""Frozen QKV snapshots through page append, packing, guards, PV and BF16 output.

One graph prepares pages, another runs the compact core. A repair graph is
captured on the actual replay buffers when needed. Measure both device replay
and host-inclusive replay with guard reads and plan selection. Graph allocation
and repair metadata creation are measured in the real model, not here.
"""
import argparse
import hashlib
import json
import os
import statistics
import time
from pathlib import Path
from threading import get_ident
from types import SimpleNamespace

import torch
import pv_features as _policy
SHORT_IO = int(getattr(_policy,"PREFIX_IO",0)) & 3
if SHORT_IO:
    # Same public bootstrap as p800_portable_progress.main(). Loading XPUWorker
    # first can recurse through xvLLM's _custom_ops and fa_utils import hooks.
    # Do not create a model or run graph-capture setup in the timed path.
    from vllm import LLM, SamplingParams  # noqa
    from vllm.platforms import current_platform
    current_platform.import_kernels()
    from backends.kunlun_p800 import portable_runtime as _counter
import vllm_xpu._C  # noqa

from backends.kunlun_p800.raw_prefill import try_prefill_query_pack
from backends.kunlun_p800.query_scale_native import prepare_query_scale_native
from backends.kunlun_p800.prefill_scale_guard import scale_guard_device
from quant_attention import cache
from quant_attention.tensors import quantize_rows
from q_pack_vector import pack_prefill_query_vector
from expand_paged_kv import expand_paged_kv
from expand_paged_pv import expand_paged_pv, resident_paged_pv
from late_mixed_stripes import configure_long_stripes
from compact_live import _select_repairs_vectorized
from compact_sparse_repair import build as build_repair
from pv_features import GROUP_REPAIRS
JOIN_SHORT = getattr(_policy, 'JOIN_SHORT', False)
TOKEN_LONG = getattr(_policy, 'TOKEN_LONG', False)
import cohort_plan_position64 as cal
import compact_full as full
from check_mixed_stripes_k512 import SYMBOL

STEM = "p800_history_640_depth3"


def setup():
    torch.set_num_threads(6)
    cal.USE_VISIBLE_PREFIX = True
    cal.USE_VECTOR_BUCKETS = True
    cal.PREFIX_SAMPLE_KEYS = 64
    cal.HISTORY_SAMPLE_KEYS = 192
    cal.PEAK_ONLY_SAMPLE_BY_CONTEXT = {16384: 64}
    from pv_features import PEAK_MASS
    cal.PEAK_MASS_MULTIPLIER = PEAK_MASS
    full.USE_DENSE_DENOMINATOR = True
    full.USE_CONTIGUOUS_GUARD = True
    full.LONG_EXP_PRESET = True
    full.LONG_TAIL_COST_ORDER = True
    full.SHORT_LONG_FIRST = True
    full.PV_NORMALIZE_CONTEXTS = (24576, 32768)
    full.LONG_KEY_TILE_CONTEXTS = frozenset((24576, 32768))
    full.COMPACT_PREFILL_K_SCALE = True


CONTEXTS = (8192, 16384, 24576, 32768)
SHORT = CONTEXTS[:2]


def configure():
    setup()
    os.environ["FLAGOS_P800_PREFILL_CALIBRATION_PIPELINE"]="1"
    full.PACKED_GUARD_CONTEXTS=SHORT
    full.USE_VECTOR_GUARD=True
    full.RESIDENT_WORKSPACE_CONTEXTS=CONTEXTS
    full.SHORT_P_SHIFT=8
    full.PAIRED_V_CONTEXTS=SHORT
    full.PV_NORMALIZE_CONTEXTS=CONTEXTS
    full.PERSISTENT_EVENT_CONTEXTS=SHORT
    full.EARLY_KV_CONTEXTS=SHORT
    full.DIRECT_NORMALIZE_MODE="direct"
    worker = SimpleNamespace(rank=0)
    configure_long_stripes(worker, "k512_sram_down_wide_history")
    return worker


def vendor(frame, tensors, table, ids, slots, dtype):
    use_te = dtype==torch.bfloat16
    qkv=[x.to(dtype) for x in tensors]
    shape=frame["raw_cache_shape"][0]
    assert tuple(shape)==tuple(frame["raw_cache_shape"][1])
    pages=torch.empty((2,*shape),device="cuda",dtype=dtype)
    for buf,name in zip(pages,("k","v")):
        raw=frame["raw_"+name] if use_te else frame["logical_"+name].reshape(-1,128,4,128).transpose(1,2)
        buf.index_copy_(0, ids, raw.contiguous().to(device="cuda",dtype=dtype))
    qh,kh=(frame[n].int().contiguous() for n in ("actual_query_start","kv_start"))
    qd,kd=qh.cuda(),kh.cuda()
    ctx=int(frame["context"])
    history=(*pages.unbind(),table,kd,kh) if ctx>8192 else (None,)*5
    te=tuple(torch.empty_like(x) for x in qkv) if use_te else qkv
    y,result=(torch.empty_like(te[0]) for _ in range(2))

    def op():
        torch.ops._C_cache_ops.split_reshape_and_cache(
            qkv[1],qkv[2],pages,4,128,slots,"auto",1.,1.,use_te)
        if use_te:
            for value,buf in zip(qkv,te):
                torch.ops._C.init_te(value,buf)
        torch.ops._C.flash_attention_context_vllm(
            *te,y if use_te else result,qd,qh,8192,ctx,frame["scale"],None,*history,
            True,None,None,None,None,use_te,None)
        if use_te:
            torch.ops._C.deinit_te(y,result)

    op()
    ref=frame["out"].float()
    check=float((result.cpu().float()-ref).norm()/ref.norm())
    # Cross-precision sanity detail only, not the PyTorch implementation gate.
    print("VENDOR",ctx,dtype,check)
    assert check < (.001 if dtype==torch.bfloat16 else .08)
    return op,result,check


def capture(call):
    call()
    torch.cuda.synchronize()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):
        call()
    graph.replay()
    torch.cuda.synchronize()
    return graph


class Segments:
    def __init__(self,pages,attention,repair,known,guard,plan):
        self.pages=pages
        self.attention=attention
        self.repair=repair
        self.known=known
        self.guard=guard
        self.plan=plan

    def replay(self):
        self.pages.replay()
        self.attention.replay()
        if self.repair is not None:
            self.repair.replay()

    def with_host(self):
        self.pages.replay()
        certificate=int(self.known["certificate"].item())
        assert certificate==31, (self.known["context"],certificate)
        self.attention.replay()
        current=_select_repairs_vectorized(self.guard.cpu())
        assert current==self.plan
        if current:
            self.repair.replay()


def candidate(frame, tensors, ids, slots, layer, *, fused_short=False, token_layout=False, vector=False):
    ctx=int(frame["context"])
    short=ctx in SHORT
    shape=frame["raw_cache_shape"][0]
    assert tuple(shape[1:])==(4,128,128)
    host_ids=ids.cpu()
    caches=[]
    for name in ("k","v"):
        host=torch.zeros((shape[0],128,4,128),dtype=torch.bfloat16)
        view=cache.view_reserved_kv_page(host,8,scale_head_major=True)
        encoded=quantize_rows(frame["logical_"+name].bfloat16())
        view.codes.index_copy_(0,host_ids,encoded.codes.reshape(-1,128,4,128))
        view.scales.index_copy_(0,host_ids,encoded.scales.reshape(-1,128,4))
        raw=host.view(torch.uint8).cuda().view(torch.bfloat16)
        caches.append(cache.view_reserved_kv_page(raw,8,scale_head_major=True))
    out=torch.empty_like(tensors[0])
    guard=torch.empty((16,32),device="cuda",dtype=torch.int32)
    actual_check=cache._complete_kunlun_page_slots
    assert actual_check(slots,shape[0]*128)
    pack=pack_prefill_query_vector if short or vector else try_prefill_query_pack
    # Graph replay uses raw addresses. None of the cached projection
    # inputs, slot indices or physical KV views can be freed after capture.
    # Retain them until the final four-context replay and bytewise audit.
    known={"context":ctx,"page_inputs":(tensors,ids,slots,caches)}

    def record_reuse(key,count):
        assert key == f"prefill_k_redundant_copy_elided_{ctx}" and count==8192
        known["shared_k"]=True

    def pages():
        # Check the exact physical map once, like vLLM's per-forward reuse.
        def certified(s,capacity):
            if s is slots and capacity==shape[0]*128:
                return True
            return actual_check(s,capacity)
        cache._complete_kunlun_page_slots=certified
        try:
            enc=pack(tensors[0])
            assert enc is not None
            cache.quantize_qkv_to_paged(*tensors,slots,*caches,encoded_query=enc)
        finally:
            cache._complete_kunlun_page_slots=actual_check
        q=enc.codes.transpose(0,1)
        if not short and not token_layout:
            q=q.contiguous()
        qs=prepare_query_scale_native(enc.scales,frame["scale"],groups=32)
        pv=resident_paged_pv(q.device,ctx)
        if short and fused_short:
            k=torch.empty((4,ctx,128),dtype=torch.int8,device=q.device)
            ks,vs,v=expand_paged_kv(*caches,ids,*pv,k)
        elif short:
            k=caches[0].codes.index_select(0,ids).view(ctx,4,128).transpose(0,1).contiguous()
            ks,vs,v=expand_paged_pv(*caches,ids,*pv)
        else:
            stream=torch.cuda.current_stream(q.device).cuda_stream
            k=full._resident_workspace(q.device,ctx,ctx-8192,ctx,stream,get_ident())[0]
            ks,vs,v=expand_paged_kv(*caches,ids,*pv,k)
        from backends.kunlun_p800.prefill_scale_guard import prefix_workspace
        prefix=prefix_workspace(vs,v) if not short else None
        known["certificate"]=scale_guard_device(qs,ks,vs,values=v,prefix=prefix)
        known["keep"]=(q,k,v,qs,ks)
        known["pv"]=pv
        known["prefix"]=prefix

    def compute():
        q,k,v,qs,ks=known["keep"]
        pv,prefix=known["pv"],known["prefix"]
        name="p800_compact_writeback_bank_anchor" if short else SYMBOL
        from pv_features import recent_layer
        work=full.build_compact(q,k,v,qs,ks,out,guard,name,certified_v_gain=True,prepared_pv=pv,on_k_reuse=record_reuse,refine_peak=recent_layer(layer,ctx),layer=layer,prefix=prefix)
        work()
        known["launch"]=work

    page_graph=capture(pages)
    if short and SHORT_IO:
        # Measure actual dispatch during warmup + capture. A device replay
        # must never call a Python hook or add new counter events.
        assert not _counter._audit_prefill
        _counter._audit_prefill=True
        try:
            before=_counter._prefill.copy()
            core_graph=capture(compute)
            delta=_counter._prefill-before
            expected={name:2 for bit,name in ((1,"prefill_scale_layout"),(2,"prefill_local_regroup"))
                      if SHORT_IO & bit}
            assert dict(delta)==expected,(dict(delta),expected)
            known["short_io"]=dict(delta)
            print("P800_SHORT_IO_GRAPH",ctx,dict(delta),flush=True)
        finally:
            _counter._audit_prefill=False
    else:
        core_graph=capture(compute)
    fix_graph=None
    assert short or known["shared_k"]
    known["decision"]=guard.cpu()
    assert int(known["certificate"].item())==31
    plan=_select_repairs_vectorized(known["decision"])
    if plan:
        q,k,v,qs,ks=known["keep"]
        sparse=len(plan)>=3 and sum(len(t) for _,t in plan)<=2*len(plan)
        if GROUP_REPAIRS and (GROUP_REPAIRS==2 or sparse):
            from pv_repair import grouped
            from pv_features import TARGETED
            fix=None
            if TARGETED and not short:
                from pv_targeted import choose
                fix=choose(known["launch"],q,k,v,qs,ks,plan,out)
            known["correct"]=fix or grouped(q,k,v,qs,ks,plan,out,bucketed=GROUP_REPAIRS==2)
        else:
            known["correct"]=build_repair(q,k,v,qs,ks,128,256,512,plan,out,selected_tiles=True,
                                          packed_metadata=True,copy_block=8192)
        fix_graph=capture(known["correct"])
    graphs=Segments(page_graph,core_graph,fix_graph,known,guard,plan)
    graphs.with_host()
    reference=out.cpu()
    assert torch.isfinite(reference).all()
    def audit():
        assert int(known["certificate"].item())==31
        assert torch.equal(guard.cpu(),known["decision"])
        assert torch.equal(out.cpu(),reference)
    def verify():
        from validate_live import compare_compact
        q,k,v,qs,ks=known["keep"]
        launch=known["launch"]
        center,inverse=launch.shift_reference
        if center.numel()==q.numel()//(64*128):
            center=center.repeat_interleave(64)
        assert center.numel()==32*8192 and inverse.numel()==32*8192
        import pv_features as cfg
        extra=cfg.target_audit(launch) if hasattr(cfg,'target_audit') else {}
        ref=compare_compact(dict(q=q.cpu(), k=k.cpu(), v=v.cpu(), qs=qs.cpu(),
            ks=ks.cpu(), output=out.cpu(), center=center.cpu(), inverse=inverse.cpu(),
            factors=launch.compact_factor.cpu(), layer=layer, repair_plan=plan, key_tile=full.key_tile(ctx), **extra))
        print("PYTORCH_FULL", ctx, ref["l2"],ref["max_head_l2"],ref["checked_values"])
        if not (ref["checked_values"]==32*8192*128 and ref["l2"]<.01):
            raise AssertionError(ref)
        return ref
    return graphs,out,audit,sum(len(group) for _,group in plan),verify


def prepare(ctx,layer):
    frame=torch.load(f"/pages/c{ctx}-l{layer}.pt",map_location="cpu",weights_only=True)
    assert frame["enable_te"] and int(frame["context"])==ctx
    values=tuple(frame[x].cuda() for x in ("q","k","v"))
    assert values[0].dtype==torch.bfloat16 and values[0].shape==(8192,32,128)
    table=frame["table"].int().cuda()
    ids=table[0,:ctx//128].long().contiguous()
    assert ids.unique().numel()==ids.numel()
    slots=(ids[-64:,None]*128+torch.arange(128,device="cuda")).flatten()
    calls={}
    checks={}
    held=[]
    for dtype,name in ((torch.bfloat16,"bf16"),(torch.float16,"fp16")):
        calls[name],dest,checks[name]=vendor(frame,values,table,ids,slots,dtype)
        held.append(dest)
    custom,dest,audit,repairs,verify=candidate(frame,values,ids,slots,layer,
                                                    fused_short=JOIN_SHORT, token_layout=TOKEN_LONG,
                                                    vector=TOKEN_LONG)
    held.append(dest)
    graphs={}
    for name,fn in calls.items():
        graphs[name]=capture(fn)
    graphs["custom"]=custom
    custom.replay()
    audit()
    meta=dict(repairs=repairs,vendor_bf16_cross_l2=checks)
    if "short_io" in custom.known:
        meta["short_io"]=custom.known["short_io"]
    return graphs,audit,held,calls,verify,meta


def timing(groups,host=False):
    rows={name:[] for name in groups}
    tags=list(groups)
    for i in range(9):
        shift=i%len(tags)
        for name in tags[shift:]+tags[:shift]:
            if host:
                torch.cuda.synchronize()
                begin=time.perf_counter_ns()
                for graph in groups[name]:
                    if name=="custom":
                        graph.with_host()
                    else:
                        graph.replay()
                torch.cuda.synchronize()
                rows[name].append((time.perf_counter_ns()-begin)/1.e6)
            else:
                start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                start.record()
                for graph in groups[name]:
                    graph.replay()
                end.record()
                end.synchronize()
                rows[name].append(start.elapsed_time(end))
    ms={k:statistics.median(v) for k,v in rows.items()}
    result=dict(ms=ms,relative={k:v/ms["custom"] for k,v in ms.items()},samples=rows)
    if not host:
        result["host"]=timing(groups,True)
    return result


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--tail", action="store_true")
    cli.add_argument("--layer",type=int,default=0)
    cli.add_argument("--verify", action="store_true",help="Full PyTorch replay per block, outside timing")
    args=cli.parse_args()
    torch.set_num_threads(6)
    worker=configure()
    blocks={}
    result=dict(uuid=os.environ["P800_EXPECTED_UUID"],layer=args.layer,by_context={})
    with torch.cuda.stream(torch.cuda.Stream()):
        for ctx in ((32768,) if args.tail else CONTEXTS):
            print("BEGIN_BOUNDARY",ctx)
            blocks[ctx]=prepare(ctx,args.layer)
            metrics=timing({k:[g] for k,g in blocks[ctx][0].items()})
            result["by_context"][ctx]={**metrics,**blocks[ctx][-1]}
            print("BOUNDARY",ctx,metrics["ms"],metrics["relative"])
        result["aggregate"]=timing({k:[v[0][k] for v in blocks.values()] for k in blocks[32768][0]})
        for v in blocks.values():
            v[1]()
        result["after_aggregate_audit"]=True
    if args.verify:
        for ctx, block in blocks.items():
            result["by_context"][ctx]["pytorch"]=block[-2]()
    loaded=configure_long_stripes(worker,"read_history_sha256")
    digest=hashlib.sha256((Path("long_variant")/(STEM+".xpubin")).read_bytes()).hexdigest()
    assert loaded=={ctx:digest for ctx in blocks if ctx not in SHORT}
    result["history"]=loaded
    result["short_sha"]=hashlib.sha256(Path("p800_critical_early_kv.xpubin").read_bytes()).hexdigest()
    print("AGGREGATE",result["aggregate"]["ms"],result["aggregate"]["relative"])
    Path(f"boundary-{'tail' if args.tail else 'four'}-{args.layer}.json").write_text(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
