"""M151. Intra-CTA reuse vs LDS lane conflicts, holding the math fixed.

Compile-only interventions on the actual emitted HCU dialect. Never used
to load or rewrite the production compiler or to advertise model speed.
"""
from pathlib import Path
from types import SimpleNamespace
from hashlib import sha256
import json
import os
import re
import subprocess
import sys
import tempfile
sys.path.insert(0,str(Path(__file__).resolve().parent))
from ffn_compiler_ab import code_hash

MODES=("original","more_a","more_b","a_phase1","b_phase1")
STUDIES=("stripes","number","window","uniform","short","signed","exchange","reader","blend","hints")


def intervention(name):
    # Explicit allowlist for studies with the same code and grid audit.
    if name=="stripes":
        import ffn_hcu_stripes as study
    elif name=="hints":
        import ffn_hcu_hints as study
    elif name=="blend":
        import ffn_hcu_blend as study
    elif name=="reader":
        import ffn_hcu_reader as study
    elif name=="exchange":
        import ffn_hcu_exchange as study
    elif name=="signed":
        import ffn_hcu_signed as study
    elif name=="window":
        import ffn_hcu_window as study
    elif name=="short":
        import ffn_hcu_short as study
    elif name=="uniform":
        import ffn_hcu_uniform as study
    elif name=="number":
        import ffn_hcu_number as study
    else:
        raise ValueError(name)
    return study


def edit(text,kind):
    assert kind in MODES
    if kind=="original": return text
    lines=text.splitlines(keepends=True)
    if kind.startswith("more_"):
        alias="#mma = #ttg.amd_mfma"
        needle="warpsPerCTA = [2, 4]"
        replacement="warpsPerCTA = "+("[1, 8]" if kind=="more_a" else "[4, 2]")
    else:
        alias=("#shared" if kind=="a_phase1" else "#shared1")+" = #ttg.swizzled_shared"
        needle="vec = 8, perPhase = 2, maxPhase = 8"
        replacement="vec = 8, perPhase = 1, maxPhase = 8"
    index,=[i for i,s in enumerate(lines) if s.startswith(alias)]
    assert lines[index].count(needle)==1
    lines[index]=lines[index].replace(needle,replacement)
    return "".join(lines)


def proxy(m,n,k,wr,wc):
    """Operand delivery from shared storage in an ideal rectangular CTA."""
    assert wr*wc==8 and m%(16*wr)==0 and n%(16*wc)==0
    a,b=m*k*wc,n*k*wr
    return dict(a=a,b=b,payload=a+b,accumulators=m*n//512)


def early(path,key,backend,opt):
    """Run the installed passes inside this child. Stop just after MFMA selection."""
    from triton._C.libtriton import ir
    from triton.compiler.compiler import IRSource
    import textwrap,inspect
    orig=type(backend).make_ttgir
    spec=textwrap.dedent(inspect.getsource(orig))
    if sha256(spec.encode()).hexdigest()!="c23b9b2fa6a48c9b3fc696a0662a4a5dee56d14009958d8c65323b8cc97bb862":
        raise RuntimeError("diagnostic tied to the reviewed HCU pass pipeline")
    def rewrite(mod,pm):
        pm.run(mod,"selected_mma")
        text=str(mod)
        transform=edit(text,key)
        file=path.with_name(path.stem+"_"+key+"_early.ttgir")
        file.write_text(transform)
        obj=IRSource(str(file),mod.context,backend)
        obj.module.context=mod.context
        return obj.module
    stop="options.mmac_layout_force)"
    assert spec.count(stop)>=1
    spec=spec.replace(stop,stop+"\n    mod = rewrite(mod,pm)\n    pm = ir.pass_manager(mod.context)\n    pm.enable_debug()",1)
    scope=dict(orig.__globals__,rewrite=rewrite)
    exec(spec,scope)
    ctx=ir.context()
    obj=IRSource(str(path),ctx,backend)
    obj.module.context=ctx
    return str(scope["make_ttgir"](obj.module,{},opt))


def generate(tmp,lead=False,stretch=False,issue=False,bank=False,publish=False,carry=False,depth=False,slice_ir=False,pages_ir=False,rotor_ir=False,prescale_ir=False,flat_ir=False,lds_study=None):
    import triton
    from triton._C.libtriton import ir
    from triton.backends.compiler import GPUTarget
    from triton.compiler.compiler import make_backend,IRSource
    target=GPUTarget("hip","gfx936",64)
    triton.runtime.driver.set_active(SimpleNamespace(get_current_target=lambda:target))
    backend=make_backend(target)
    assert type(backend).__module__.endswith("hcu.compiler_hcu")
    specs=json.loads((tmp/"inputs.json").read_bytes())
    assert sum((lead,stretch,issue,bank))<=1
    if lds_study:
        assert bank and not any((publish,carry,depth,slice_ir,pages_ir,rotor_ir,prescale_ir,flat_ir))
        task=intervention(lds_study)
        keys=tuple(task.CASES)
        schedule=task.edit
    elif flat_ir:
        from ffn_hcu_banks import FLAT,edit as schedule
        assert bank and not (publish or carry or depth or slice_ir or pages_ir or rotor_ir or prescale_ir)
        keys=tuple(FLAT)
    elif prescale_ir:
        from ffn_hcu_prescale import CASES, edit as schedule
        assert bank and not (publish or carry or depth or slice_ir or pages_ir or rotor_ir)
        keys=tuple(CASES)
    elif rotor_ir:
        from ffn_hcu_rotor import CASES, edit as schedule
        assert bank and not (publish or carry or depth or slice_ir or pages_ir)
        keys=tuple(CASES)
    elif pages_ir:
        from ffn_hcu_banks import PAGES,edit as schedule
        assert bank and not (publish or carry or depth or slice_ir)
        keys=tuple(PAGES)
    elif slice_ir:
        from ffn_hcu_banks import SLICE,edit as schedule
        assert bank and not (publish or carry or depth)
        keys=tuple(SLICE)
    elif depth:
        from ffn_hcu_banks import DEPTH,edit as schedule
        assert bank and not (publish or carry)
        keys=tuple(DEPTH)
    elif carry:
        from ffn_hcu_carry import CASES,edit as schedule
        assert bank and not publish
        keys=tuple(CASES)
    elif bank:
        from ffn_hcu_banks import BANKS,PUBLISH,edit as schedule
        keys=tuple(PUBLISH if publish else BANKS)
    elif issue:
        from ffn_hcu_issue import ISSUE,edit as rotate
        keys=tuple(ISSUE)
    elif stretch:
        from ffn_hcu_stretch import MODE,edit as advance
        keys=tuple(MODE)
    elif lead:
        from ffn_hcu_lead import LEADS,edit as advance
        keys=tuple(LEADS)
    else:
        keys=MODES
    details={}
    for label,options in specs.items():
        opt=backend.parse_options(options)
        text=(tmp/(label+".ttgir")).read_text()
        out=details[label]={}
        for key in keys:
            folder=tmp/(label+"_"+key)
            # The Down epilogue has split/join linear encodings derived from
            # the matrix layout. Change only the main MFMA grid, before the
            # layouts are propagated. Leave the small tail tile alone.
            if issue or bank:
                source=text
            elif lead or stretch:
                source=advance(text,key)
            elif key in ("original","more_a","more_b"):
                source=early(tmp/(label+".ttir"),key,backend,opt)
            else:
                source=edit(text,key)
            path=folder.with_suffix(".ttgir")
            path.write_text(source)
            ctx=ir.context()
            obj=IRSource(str(path),ctx,backend)
            obj.module.context=ctx
            meta={}
            ll=backend.make_llir(obj.module,meta,opt)
            asm=backend.make_amdgcn(ll,meta,opt)
            if issue:
                asm,issue_log=rotate(asm,label,key)
            if bank:
                asm,bank_log=schedule(asm,label,key)
            raw=backend.make_hsaco(asm,meta,opt)
            folder.with_suffix(".hsaco").write_bytes(raw)
            folder.with_suffix(".s").write_text(asm)
            stats={i:int(j) for i,j in re.findall(r"; (\w+): (\d+)",asm)
                   if i in ("NumVgprs","NumSgprs","Occupancy","ScratchSize")}
            out[key]=dict(ttgir=sha256(source.encode()).hexdigest(),name=meta["name"],
                binary=sha256(raw).hexdigest(),code=code_hash(raw),shared=meta["shared"],
                stats=stats,ops={k:asm.count(k) for k in (
                    "v_mmac_i32_16x16x32_i8","ds_read","ds_write","s_waitcnt","s_barrier","v_xor")})
            if issue:
                out[key]["issue"]=issue_log
                control=out["original"]
                assert issue_log["base"]==control["issue"]["issue"]
                assert all(control[x]==out[key][x] for x in ("stats","ops","shared","ttgir"))
                assert (control["code"]==out[key]["code"])==(key=="original")
            if bank:
                out[key]["banks"]=bank_log
                control=out["original"]
                assert out[key]["ttgir"]==control["ttgir"] and out[key]["shared"]==control["shared"]
                assert stats["NumVgprs"]-control["stats"]["NumVgprs"]==bank_log["extra_registers"]
                assert (control["code"]==out[key]["code"])==(key=="original")
                if prescale_ir and key=="reserve24":
                    assert out[key]["code"]==out["publish8"]["code"]
                if "required_lds" in bank_log:
                    assert pages_ir and meta["shared"]==32768 and bank_log["required_lds"]==49152
                    out[key]["shared"]=bank_log["required_lds"]
                    if key=="pad48":
                        assert out[key]["code"]==out["publish8"]["code"]
            print(label,key,out[key]["code"][:10],stats["NumVgprs"],out[key]["shared"],stats["ScratchSize"],flush=True)
    (tmp/"mapped.json").write_text(json.dumps(details,allow_nan=False))


def reproduce(jit,cert,lead=False,stretch=False,issue=False,bank=False,publish=False,carry=False,depth=False,slice_ir=False,pages_ir=False,rotor_ir=False,prescale_ir=False,flat_ir=False,lds_study=None):
    from moe_next import binary_id
    from ffn_hcu_lead import LEADS
    from ffn_hcu_stretch import MODE
    from ffn_hcu_issue import ISSUE
    from ffn_hcu_banks import BANKS,PUBLISH,SINGLE
    assert not publish or bank
    if lds_study:
        assert bank and not any((publish,carry,depth,slice_ir,pages_ir,rotor_ir,prescale_ir,flat_ir))
        task=intervention(lds_study)
        BANKS=task.CASES
    if flat_ir:
        assert bank and not (publish or carry or depth or slice_ir or pages_ir or rotor_ir or prescale_ir)
        from ffn_hcu_banks import FLAT as BANKS,FOLD,SIGNATURE
    if prescale_ir:
        assert bank and not (publish or carry or depth or slice_ir or pages_ir or rotor_ir)
        from ffn_hcu_prescale import CASES as BANKS
    if rotor_ir:
        assert bank and not (publish or carry or depth or slice_ir or pages_ir)
        from ffn_hcu_rotor import CASES as BANKS
    if pages_ir:
        assert bank and not (publish or carry or depth or slice_ir)
        from ffn_hcu_banks import PAGES as BANKS
    if slice_ir:
        assert bank and not (publish or carry or depth)
        from ffn_hcu_banks import SLICE as BANKS
    if depth:
        assert bank and not (publish or carry)
        from ffn_hcu_banks import DEPTH as BANKS,unroll
    if publish: BANKS=PUBLISH
    if carry:
        assert bank and not publish
        from ffn_hcu_carry import CASES as BANKS
    assert sum((lead,stretch,issue,bank))<=1
    keys=tuple(BANKS) if bank else tuple(ISSUE) if issue else tuple(MODE) if stretch else tuple(LEADS) if lead else MODES
    result={"flag":jit,**{m:{} for m in keys[1:]}}
    with tempfile.TemporaryDirectory(dir="/dev/shm") as work:
        tmp=Path(work)
        options={}
        for label,h in jit.items():
            options[label]={k:getattr(h.metadata,k) for k in
                ("num_warps","num_stages","num_ctas","kpack","sched_latency","enable_fp_fusion")}
            (tmp/(label+".ttgir")).write_text(h.asm["ttgir"])
            (tmp/(label+".ttir")).write_text(h.asm["ttir"])
        (tmp/"inputs.json").write_text(json.dumps(options))
        flag=["bank"] if bank else ["issue"] if issue else ["stretch"] if stretch else ["lead"] if lead else []
        if publish: flag=["publish"]
        if carry: flag=["carry"]
        if depth: flag=["depth"]
        if slice_ir: flag=["slice"]
        if pages_ir: flag=["pages"]
        if rotor_ir: flag=["rotor"]
        if prescale_ir: flag=["prescale"]
        if flat_ir: flag=["flat"]
        if lds_study: flag=[lds_study]
        subprocess.run([sys.executable,"-B",str(Path(__file__).resolve()),work]+flag,check=True,
                    env=dict(os.environ,TRITON_CACHE_DIR=str(tmp/"cache"),TRITON_HOME=work),timeout=300)
        parsed=json.loads((tmp/"mapped.json").read_bytes())
        for k in keys:
            for name,h in jit.items():
                v=parsed[name][k]
                assert v["name"]==h.name and v["stats"]["ScratchSize"]==0
                # Peeling the last panel adds exactly 32 **static** MMACs.
                mmac=112*MODE[k] if stretch else 144 if lead and k!="original" else 112
                if lds_study: mmac=task.static_mmac(name,k)
                elif flat_ir and k in FOLD: mmac+=32*(SIGNATURE[name][-1]-2)
                elif flat_ir and k=="delay4": mmac+=192
                elif carry: mmac+=BANKS[k][1]
                elif rotor_ir and k not in ("original","publish8"): mmac+=192
                elif depth and k!="original": mmac+=64*(unroll(k)-1)
                elif bank and k!="original" and k not in SINGLE: mmac+=64
                assert v["ops"]["v_mmac_i32_16x16x32_i8"]==mmac
                assert 0<v["shared"]<=65536
                if pages_ir:
                    needed=32768 if k in ("original","publish8") else 49152
                    assert v["shared"]==needed==v["banks"].get("required_lds",32768)
                if k=="original":
                    assert v["code"]==code_hash(h.asm["hsaco"]) and v["shared"]==h.metadata.shared
                    continue
                p=tmp/(name+"_"+k)
                binary=p.with_suffix(".hsaco").read_bytes()
                assert sha256(binary).hexdigest()==v["binary"]
                result[k][name]=SimpleNamespace(name=h.name,asm=dict(hsaco=binary,
                    amdgcn=p.with_suffix(".s").read_text()),
                    metadata=SimpleNamespace(shared=v["shared"],num_warps=h.metadata.num_warps))
        cert.update(jit={k:binary_id(v) for k,v in jit.items()},objects=parsed,options=options,
            work={k:proxy(128,256,64,*w) for k,w in zip(MODES[:3],((2,4),(1,8),(4,2)))})
        if lead or stretch or issue or bank:
            cert["work"]={k:proxy(128,256,64,2,4) for k in keys}
            if bank: cert["bank_schedule"]=BANKS
            if issue: cert["issue_schedule"]=ISSUE
            if stretch: cert["dot_repeats"]=MODE
            if lead: cert["vgpr_lookahead"]=LEADS
    return result


def controls(record,d,report):
    from ffn_dw_live import pack_checked
    from ffn_pitch_live import prepare
    from ffn_candidate import mapped,project,restore
    import ffn_ops as ops
    arm="p_u1"
    a=prepare(d,arm,{})
    a["dw"]=pack_checked(d["dw"],60)
    packet=mapped(ops.maps(a["counts"]),arm)
    st={}
    gate=project(a,packet,arm,st)
    down=restore(d["mid"],d["scale"],a["dw"],a["dws"],packet,arm,st)
    cert={}
    schedule=report.get("map_schedule")
    assert schedule in (None,"depth","slice","pages","rotor","prescale","flat",*STUDIES)
    compiled=reproduce(st,cert,bank=bool(schedule),depth=schedule=="depth",slice_ir=schedule=="slice",
                       pages_ir=schedule=="pages",rotor_ir=schedule=="rotor",prescale_ir=schedule=="prescale",
                       flat_ir=schedule=="flat",lds_study=schedule if schedule in STUDIES else None)
    pitch=a["x"].as_strided((8192,2112),(2112,1))
    for k,v in compiled.items():
        for label,grid,params,want in (
                ("gate",639*6,[pitch,a["w"],a["xs"],a["ws"],d["order"],packet[2]],gate),
                ("down",639*8,[d["mid"],a["dw"],d["scale"],a["dws"],packet[2]],down)):
            name=label+"_"+k
            record(name,grid,v[label],params,want)
            if schedule=="depth" and k in ("flag","publish8","slots4","delay4"):
                record(name+"_36k",grid,v[label],params,want,reserve=36864)
    report["map_cert"]=cert


if __name__=="__main__":
    args=sys.argv[2:]
    banks=(["bank"],["publish"],["carry"],["depth"],["slice"],["pages"],["rotor"],["prescale"],["flat"],*([name] for name in STUDIES))
    assert args in ([],["lead"],["stretch"],["issue"],*banks)
    generate(Path(sys.argv[1]),args==["lead"],args==["stretch"],args==["issue"],
             args in banks,args==["publish"],args==["carry"],
             args==["depth"],args==["slice"],args==["pages"],args==["rotor"],args==["prescale"],args==["flat"],
             args[0] if args and args[0] in STUDIES else None)
