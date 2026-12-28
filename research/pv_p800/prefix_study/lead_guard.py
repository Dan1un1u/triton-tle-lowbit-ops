"""Isolated producer/guard scheduling ablation for the first two chunks.

Prepare only input gathers, scale-order arithmetic and empty scratch. Index
tensors depend on shape, never on a score or a not-yet-validated scale. All
calibration, QK and consumer launches remain AFTER the range check. No new
kernel, event bank, cache write, or change in guards and fallback policy.
"""
from hashlib import sha256
from pathlib import Path
import json
import sys

MODE=0
ISSUED=0
USED=0
CONTEXTS=(8192,32768)
# Consume pages through regular requests only. The first three slots
# reproduce length_check. With 259 free pages, releasing in reverse
# order after this eight-request sequence restores the initial order.
# Never assume a match: compare every observed page digest and logit.
WITNESS=(8192,16384,32768,16384,32768,32768,8192,32768)
NAMES=("serial","gather_first","mask_first","pinned")


def switch(mode):
    global MODE,ISSUED,USED
    assert type(mode) is int and mode in range(4)
    old=dict(mode=MODE,issued=ISSUED,used=USED)
    MODE,ISSUED,USED=mode,0,0
    return old


class Lead:
    def __init__(self,q,k,v,qs,ks,layer):
        self.operands=q,k,v,qs,ks
        self.layer=layer
        self.mode=MODE
        self.plan=None

    def issue(self):
        global ISSUED
        import compact_live as path
        import compact_full as op
        from pv_features import recent_layer
        q,k,v,qs,ks=self.operands
        n=k.size(1)
        assert self.plan is None and self.mode in (1,2,3)
        assert path.USE_SPLIT_WRITEBACK and n in (8192,16384)
        self.relative=(n in path.OVERLAP_WRITEBACK_CONTEXTS and
                       (n in path.RELATIVE_MASK_CONTEXTS or n in path.BANK_ANCHOR_CONTEXTS))
        self.refine=recent_layer(self.layer,n)
        assert not op.pairing(self.layer,n)
        # Same lazy builder as compact_full. The returned function is never
        # executed on the speculative side of the check.
        self.plan=op.prepare_cohort(q,k,v,qs,ks,subgroup=True,with_positions=True,sample_only=True,
                                    compact_plan=True,relative_positions=self.relative,
                                    refine_peak=self.refine,layer=self.layer,pair_plan=None)
        ISSUED+=1

    def take(self,q,k,v,qs,ks,split,relative,refine,layer,pair):
        global USED
        assert self.plan is not None and split and not pair
        assert all(a is b for a,b in zip(self.operands,(q,k,v,qs,ks)))
        assert (relative,refine,layer)==(self.relative,self.refine,self.layer)
        plan,self.plan=self.plan,None
        self.operands=None
        USED+=1
        return plan


def wait_guard(mask,lead,torch):
    if lead is None or lead.mode==1:
        return int(mask.item())
    if lead.mode==2:
        lead.issue()
        return int(mask.item())
    assert lead.mode==3
    ready=torch.cuda.Event(enable_timing=False)
    host=torch.empty_like(mask,device="cpu",pin_memory=True)
    host.copy_(mask,non_blocking=True)
    ready.record()
    lead.issue()
    ready.synchronize()
    return int(host.item())


def transform(runtime,guard,live,full):
    """Apply only in the new, single-use diagnostic directory."""
    from stage_lengths import replace
    runtime=replace(runtime,"    if _PREFILL_GROUPED_RANGE:\n        verify_v_gain",
        "    lead=None\n    if _PREFILL_GROUPED_RANGE:\n        verify_v_gain")
    runtime=replace(runtime,"            decisions = try_scale_guard(qsteps, ksteps, vsteps, verify_v_gain,values=values,prefix=prefix)",
        '''            if keys in (8192,16384) and keys in _PREFILL_COMPACT_CONTEXTS:
                import lead_guard
                if lead_guard.MODE:
                    lead=lead_guard.Lead(q,k,values,qsteps,ksteps,layer_name)
            decisions = try_scale_guard(qsteps,ksteps,vsteps,verify_v_gain,values=values,prefix=prefix,lead=lead)
            if decisions is None:
                lead=None''')
    runtime=replace(runtime,"refine_peak=refine_peak,layer=layer_name,prefix=prefix)",
                    "refine_peak=refine_peak,layer=layer_name,prefix=prefix,lead=lead)")
    guard=replace(guard,"certify_v_gain, *, values=None, prefix=None):",
                  "certify_v_gain, *, values=None, prefix=None, lead=None):")
    guard=replace(guard,"    mask_device = scale_guard_device(q, k, v, values=values, prefix=prefix)",
                   '''    if lead is not None and lead.mode==1:
        lead.issue()
    mask_device = scale_guard_device(q, k, v, values=values, prefix=prefix)''')
    guard=replace(guard,"    mask = int(mask_device.item())",
                   '''    if lead is None:
        mask = int(mask_device.item())
    else:
        from lead_guard import wait_guard
        mask = wait_guard(mask_device,lead,torch)''')
    live=replace(live,"refine_peak=None, layer=None, prefix=None):",
                 "refine_peak=None, layer=None, prefix=None, lead=None):")
    live=replace(live,"layer=layer, prefix=prefix)","layer=layer, prefix=prefix, lead=lead)")
    full=replace(full,"prefix=None,allow_pairing=True):","prefix=None,allow_pairing=True,lead=None):")
    orig='''    prepare,_,_=prepare_cohort(q,k,v,qs,ks,subgroup=True,with_positions=True,sample_only=True,
                              compact_plan=split_mass,relative_positions=relative_positions,refine_peak=refine_peak,layer=layer,pair_plan=pair_plan)'''
    full=replace(full,orig,"    if lead is None:\n    "+orig+'''
    else:
        prepare,_,_=lead.take(q,k,v,qs,ks,split_mass,relative_positions,refine_peak,layer,pair_plan)''')
    return runtime,guard,live,full


def order(rounds):
    # Williams square. Every treatment occurs once at each position in
    # four rounds, and every ordered within-round adjacency occurs once.
    for r in range(rounds):
        for n in (CONTEXTS if r%2==0 else CONTEXTS[::-1]):
            for idx in (0,1,3,2):
                yield r,n,(idx+r)%4


def compare(engine,ask,rpc,report,args,prompt):
    from length_driver import STEM,numbers,ROOT
    from p800_portable_progress import token_hash,publish
    path=Path(__file__).parent
    s=json.loads((path/"lead_build.json").read_bytes())
    assert sha256(report["device_uuid"].encode()).hexdigest()[:12]==s["board"]
    assert report["effective_graph_mode"]=="FULL_DECODE_ONLY"
    assert args.arm=="portable" and args.repeats in (1,4,8) and len(prompt)==32768
    assert report["live_decode_capture"]==s["decode"]
    assert sha256((ROOT/"long_variant"/(STEM+".xpubin")).read_bytes()).hexdigest()==s["k640"]
    for label,digest in s["files"].items():
        assert sha256((path/label).read_bytes()).hexdigest()==digest
    doc=dict(build=s,rounds=args.repeats,warmups=[],rows=[],done=False)
    checked={}
    repairs={}
    def run(i,n,m,slot=None):
        check=i<0
        if check:
            assert rpc(engine,"begin_route_layout_audit","record",0,n//8192)==[0]
        rpc(engine,"switch_lead",m)
        row=ask(prompt[:n],max(0,i),"candidate")
        (calls,)=rpc(engine,"switch_lead",0)
        expected=48*min(n//8192,2) if m else 0
        assert calls==dict(mode=m,issued=expected,used=expected),calls
        v=numbers(row,n,"candidate",s["k640"])
        v.update(calls=calls,index=i)
        if check:
            (chk,)=rpc(engine,"finish_route_layout_audit")
            assert rpc(engine,"set_p800_logit_audit","disabled")==[0]
            assert chk["pages"]==n//128+1 and chk["logits"]["rows"]==128
            proof=dict(prompt=token_hash(prompt[:n]),order=chk["page_order_sha256"],
                       logits=chk["logits"]["full_logits_sha256"],repairs=v["repairs"])
            assert WITNESS[slot]==n
            prior=checked.setdefault(slot,proof)
            diff=[k for k in prior if proof[k]!=prior[k]]
            assert not diff,(n,m,slot,diff)
            v["witness"]=slot
            v["proof"]=proof
        assert v["repairs"]==repairs.setdefault(n,v["repairs"])
        print("PX_LEAD",i,n,m,expected,round(v["prefill_s"],6),round(v["wall_s"],6),flush=True)
        return v
    for m in range(4):
        for slot,n in enumerate(WITNESS):
            doc["warmups"].append(run(-1,n,m,slot))
    for t in order(args.repeats):
        doc["rows"].append(run(*t))
        publish(args.output,doc)
    doc["done"]=True
    publish(args.output,doc)


def stage(work,label):
    import shutil
    from stage_lengths import replace
    from prefix_logits import worker_code
    d=work/label
    f=json.loads((work.parent/"fixed.json").read_bytes())["formal"]
    assert f["n"]==9 and f["prefix_io"]==[0,96,192]
    assert json.loads((work.parent/"case.json").read_bytes())["case"]=="prefix-live-local"
    assert all(not (d/n).exists() for n in ("lead_guard.py","lead_build.json","compact_full.py","compact_live.py"))
    shared=d/"shared/backends/kunlun_p800"
    runtime=shared/"portable_runtime.py"
    guard=shared/"prefill_scale_guard.py"
    names=(runtime,guard,work/"compact_live.py",work/"compact_full.py")
    changed=list(transform(*(p.read_text() for p in names)))
    # The staged copy must continue resolving only the original binary.
    changed[3]=replace(changed[3],'Path(__file__).resolve().parent / (symbol + ".xpubin")',
                       'Path(__file__).resolve().parent.parent / (symbol + ".xpubin")')
    worker=d/"p800_chunk_profile_worker.py"
    timeline=d/"model_timeline.py"
    patches=[*zip((runtime,guard,d/"compact_live.py",d/"compact_full.py"),changed),
             (d/"portable_timeline_worker.py",worker_code((work/"portable_timeline_worker.py").read_text())),
             (worker,replace(worker.read_text(),"class PackedDecodeWorker(PortableWorker):",
                 '''class PackedDecodeWorker(PortableWorker):
    def switch_lead(self,mode):
        import lead_guard
        return lead_guard.switch(mode)
''')),
             (timeline,replace(timeline.read_text(),"        lengths.measure(ask,report,args,prompt)",
                               "        import lead_guard\n        lead_guard.compare(engine,ask,rpc,report,args,prompt)"))]
    files={}
    for path,code in patches:
        compile(code,str(path),"exec")
        path.write_text(code)
        files[path.relative_to(d).as_posix()]=sha256(path.read_bytes()).hexdigest()
    shutil.copyfile(Path(__file__),d/"lead_guard.py")
    files["lead_guard.py"]=sha256((d/"lead_guard.py").read_bytes()).hexdigest()
    setup=dict(files=files,board=f["board"],k640=f["k640"],short=f["early_sha"],
               decode=f["live_decode"],sampler=f["sampler_sha"])
    (d/"lead_build.json").write_text(json.dumps(setup))


if __name__=="__main__":
    assert __debug__ and len(sys.argv)==3 and sys.argv[2].isidentifier() and sys.argv[2].startswith("length_")
    stage(Path(sys.argv[1]),sys.argv[2])
