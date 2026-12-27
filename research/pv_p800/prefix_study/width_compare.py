"""One-engine, three-factor diagnostic. Never substitutes for sealed directory timings.

On 8K and 32K, use the audited two-page Decode engine in every request.
Only the three named Prefill launch sites are switched via a worker RPC.
No switch during generation and no switch from a stock expert route.
"""
from hashlib import sha256
from pathlib import Path
import argparse
import importlib
import json
import shutil

# Each bit enables one independent caller and matching TLE kernel.
CHOICES=(("cohort_buckets","bucket_cohorts","cohort_bucket_payload","cohort_vector.xpu"),
         ("vector_guard_raw","run_vector_guard","vector_guard_payload","prefill_vector_guard.xpu"),
         ("q_pack_vector","pack_prefill_query_vector","q_pack_vector_payload","quantize_query_vector_raw.xpu"))
VARIANTS=("sort","risk","pack")
MOVES=("scale","regroup","encode")


def io_calls(ctx,mask):
    assert ctx in (8192,32768) and 0<=mask<=7
    return {key:48*(ctx//8192 if i==2 else min(2,ctx//8192)) if mask&(1<<i) else 0
            for i,key in enumerate(MOVES)}
OLD={}
NEW={}
STAFF={}
COUNTS={}
ACTIVE=None


def install():
    if OLD:
        return
    for i,(module,attr,*_) in enumerate(CHOICES):
        mod=importlib.import_module(module)
        OLD[i]=getattr(mod,attr)
        NEW[i]=getattr(importlib.import_module("bank_"+module),attr)
        STAFF[i]=(mod,attr)


def counted(i,handle):
    def run(*args,**kwargs):
        COUNTS[VARIANTS[i]]+=1
        return handle(*args,**kwargs)
    return run


def toggle(mask):
    """Install the selected implementation only between complete requests."""
    global ACTIVE
    assert isinstance(mask,int) and -1<=mask<=7
    if getattr(toggle,"mode",None) is None:
        mode=json.loads((Path(__file__).parent/"width.json").read_bytes()).get("trial","width")
        toggle.mode=mode
    if toggle.mode=="moves":
        import pv_features
        previous=dict(mask=ACTIVE)
        assert pv_features.PREFIX_IO==(7 if ACTIVE in (-1,None) else ACTIVE)
        pv_features.PREFIX_IO=mask if mask>=0 else 7
        ACTIVE=mask
        return previous
    install()
    previous=dict(mask=ACTIVE,calls=dict(COUNTS))
    for i,(module,attr) in STAFF.items():
        fn=NEW[i] if mask>=0 and (mask>>i)&1 else OLD[i]
        setattr(module,attr,counted(i,fn) if mask>=0 else fn)
        COUNTS[VARIANTS[i]]=0
    ACTIVE=mask
    return previous


def schedule(rounds):
    # Each of the eight choices appears at each rank once after eight rounds.
    # Adjacent pairs invert all three bits and reverse lead/lag between rounds.
    base=(0,7,1,6,3,4,2,5)
    for r in range(rounds):
        for ctx in ((8192,32768) if r%2==0 else (32768,8192)):
            for m in base:
                yield r,ctx,m^(r%8)


def compare(ask,report,args,prompt,engine,rpc):
    import length_driver as lengths
    from p800_portable_progress import publish
    assert args.arm=="portable" and 1<=args.repeats<=8 and len(prompt)==32768
    root=Path(__file__).parent
    comp=json.loads((root/"width.json").read_bytes())
    assert report["effective_graph_mode"]=="FULL_DECODE_ONLY"
    assert sha256(report["device_uuid"].encode()).hexdigest()[:12]==comp["board"]
    assert report["live_decode_capture"]==comp["decode"]
    assert sha256((root.parent/"long_variant"/(lengths.STEM+".xpubin")).read_bytes()).hexdigest()==comp["k640"]
    doc=dict(tag="diagnostic-3-factor",contracts=comp,done=False,
             mode=report["effective_graph_mode"],rounds=args.repeats,rows=[])
    expected={}
    def one(i,ctx,mask):
        rpc(engine,"set_width_trial",mask)
        result=ask(prompt[:ctx],max(0,i),"candidate")
        (counts,)=rpc(engine,"set_width_trial",-1)
        row=lengths.numbers(result,ctx,"candidate",comp["k640"])
        assert counts["mask"]==mask
        layers=48*(ctx//8192)
        if comp.get("trial")=="moves":
            h=io_calls(ctx,mask)
            assert row.get("input_moves",[0]*3)==list(h.values()),(ctx,mask,row)
        else:
            h=counts["calls"]
            assert h["pack"]==layers and all(0<v<=layers for v in h.values()),(ctx,mask,h)
            assert h==expected.setdefault(ctx,h)
        row.update(mask=mask,calls_in_process=h,index=i)
        print("PX_CROSS",ctx,i,mask,h,round(row["prefill_s"],5),round(row["wall_s"],5),flush=True)
        return row
    # Warm both implementations of all three functions for both spans.
    doc["warmups"]=[one(-1,n,m) for n in (8192,32768) for m in (0,7)]
    for r,n,m in schedule(args.repeats):
        doc["rows"].append(one(r,n,m))
        publish(args.output,doc)
    doc["done"]=True
    publish(args.output,doc)


def stage(work,peer,label,moves=False):
    """Use isolated Python names; verify both staged source sets before importing."""
    from stage_lengths import replace
    p=work/label
    assert p.is_dir() and not (p/"width.json").exists()
    assert peer.resolve()!=work.parent.resolve()
    def meta(root,case):
        note=json.loads((root/"case.json").read_bytes())
        r=json.loads((root/"fixed.json").read_bytes())["formal"]
        assert note["case"]==case and note["board"]==r["board"] and r["n"]==9
        assert r["live_decode"]["mode"]==3 and r["live_decode"]["pairs"]==96
        assert len(r["prefill_inputs_sha256"])==6
        for name,value in r["prefill_inputs_sha256"].items():
            assert Path(name).name==name
            assert sha256((root/"run"/name).read_bytes()).hexdigest()==value
        return r
    if moves:
        plain=meta(peer,"prefix-live-wide")
        wide=meta(work.parent,"prefix-live-io")
        assert len(wide["prefix_io_sha256"])==9 and wide["prefix_io"]==[96,96,192]
        for k,v in wide["prefix_io_sha256"].items():
            assert sha256((work/k).read_bytes()).hexdigest()==v
            if k.startswith("shared/"):
                assert sha256((p/k).read_bytes()).hexdigest()==v
        for k,v in plain["prefill_inputs_sha256"].items():
            if k!="cohort_buckets.py":
                assert wide["prefill_inputs_sha256"][k]==v
    else:
        plain=meta(work.parent,"prefix-live-pair")
        wide=meta(peer,"prefix-live-wide")
    for field in ("board","mode","early_sha","sampler_sha","k640","live_decode","request"):
        assert plain[field]==wide[field],field
    for mod,_,payload,kernel in (() if moves else CHOICES):
        assert (work/(payload+".py")).read_bytes()==(peer/"run"/(payload+".py")).read_bytes()
        name=mod+".py"
        paired=(peer/"run"/name).read_text()
        assert payload in paired and not (p/("bank_"+name)).exists()
        data=paired.replace(payload,"bank_"+payload)
        compile(data,name,"exec")
        (p/("bank_"+name)).write_text(data)
        shutil.copyfile(work/(payload+".py"),p/("bank_"+payload+".py"))
        shutil.copyfile(peer/"run"/kernel,p/kernel)
    # Some dialect versions require every unrelated raw payload to be present.
    if not moves:
        shutil.copyfile(work/"cohort_bucket.xpu",p/"cohort_bucket.xpu")
    shutil.copyfile(Path(__file__),p/"width_compare.py")
    worker=p/"p800_chunk_profile_worker.py"
    s=replace(worker.read_text(),"class PackedDecodeWorker(PortableWorker):",
        """class PackedDecodeWorker(PortableWorker):
    def set_width_trial(self,mask):
        from width_compare import toggle
        return toggle(mask)
""")
    compile(s,str(worker),"exec")
    worker.write_text(s)
    main=p/"model_timeline.py"
    t=replace(main.read_text(),"    lengths.measure(ask,report,args,prompt)",
              "    import width_compare\n    width_compare.compare(ask,report,args,prompt,engine,rpc)")
    compile(t,str(main),"exec")
    main.write_text(t)
    info=dict(board=plain["board"],decode=plain["live_decode"],k640=plain["k640"],
              short=plain["early_sha"],sampler=plain["sampler_sha"],
              original=plain["prefill_inputs_sha256"],wide=wide["prefill_inputs_sha256"])
    if moves:
        info.update(trial="moves",prefix_io_sha256=wide["prefix_io_sha256"])
    (p/"width.json").write_text(json.dumps(info))


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("run",type=Path)
    a.add_argument("other",type=Path)
    a.add_argument("label")
    a.add_argument("--moves",action="store_true")
    opt=a.parse_args()
    assert opt.label.startswith("length_") and opt.label.isidentifier() and __debug__
    stage(opt.run,opt.other,opt.label,opt.moves)
