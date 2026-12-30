"""M125/M138. Replay identical projection TTIR with two HCU compiler installations.

Compile offline, then use the same HIP module API for original and alternate
objects. Do not import another compiler or alter vLLM in the serving process.
"""
import ctypes as ct
from hashlib import sha256
import inspect
from importlib.metadata import version, PackageNotFoundError
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace


def code_hash(raw):
    assert raw[:6]==b"\x7fELF\x02\x01"
    start=struct.unpack_from("<Q",raw,40)[0]
    size,count,strings=struct.unpack_from("<HHH",raw,58)
    def section(i):
        return struct.unpack_from("<IIQQQQ",raw,start+size*i)
    table=section(strings)[4]
    for i in range(count):
        name,_,_,_,off,n=section(i)
        if raw[table+name:table+name+6]==b".text\0":
            return sha256(raw[off:off+n]).hexdigest()
    raise RuntimeError("no code")


def compile_only(folder,key):
    import triton
    kind=key.split("_")[-1]
    from triton.backends.compiler import GPUTarget
    from triton.compiler.compiler import make_backend
    target=GPUTarget("hip","gfx936",64)
    triton.runtime.driver.set_active(SimpleNamespace(get_current_target=lambda:target))
    backend=type(make_backend(target))
    assert ".hcu." in backend.__module__
    try: distribution=version("flagtree")
    except PackageNotFoundError: distribution=None
    assert (distribution is not None)==(kind=="flag")
    reports=dict(package=version("triton"),flagtree=distribution,backend=backend.__module__,
        compiler=sha256(Path(inspect.getfile(backend)).read_bytes()).hexdigest(),kernels={})
    specs=json.loads((folder/"spec.json").read_bytes())
    for op,options in specs.items():
        opt=backend(target).parse_options(options)
        assert all(getattr(opt,k)==v for k,v in options.items())
        path=folder/(op+".ttir")
        t=time.perf_counter()
        if key==kind:
            k=triton.compile(str(path),target=target,options=options)
            (folder/(kind+op+".ttgir")).write_text(k.asm["ttgir"])
        else:
            early,late=key.split("_")
            assert late==kind and early!=late
            from triton.compiler.compiler import IRSource
            from triton._C.libtriton import ir
            text=(folder/(early+op+".ttgir")).read_text()
            old,new=("amdg.","hcug.") if early=="dtk" else ("hcug.","amdg.")
            assert set(re.findall(re.escape(old)+r"\w+",text))=={old+"buffer_load",old+"buffer_store"}
            translated=folder/(key+op+".ttgir")
            translated.write_text(text.replace(old,new))
            ctx=ir.context()
            source=IRSource(str(translated),ctx,b:=backend(target))
            source.module.context=ctx
            meta={}
            ll=b.make_llir(source.module,meta,opt)
            asm=b.make_amdgcn(ll,meta,opt)
            image=b.make_hsaco(asm,meta,opt)
            assert 0<meta["shared"]<=65536
            k=SimpleNamespace(asm=dict(hsaco=image,amdgcn=asm,llir=ll,ttgir=text),
                name=meta["name"],metadata=SimpleNamespace(shared=meta["shared"],num_warps=opt.num_warps))
        elapsed=time.perf_counter()-t
        assert not getattr(k.metadata,"global_scratch_size",0)
        data=k.asm["hsaco"]
        asm=k.asm["amdgcn"]
        stats={i:int(j) for i,j in re.findall(r"; (\w+): (\d+)",asm)
               if i in ("NumVgprs","NumSgprs","Occupancy","ScratchSize")}
        root=folder/(key+op)
        root.with_suffix(".hsaco").write_bytes(data)
        root.with_suffix(".s").write_text(asm)
        reports["kernels"][op]=dict(code=code_hash(data),binary=sha256(data).hexdigest(),
                        ttir=sha256(path.read_bytes()).hexdigest(),name=k.name,stats=stats,
                        ttgir=sha256(k.asm["ttgir"].encode()).hexdigest(),
                        llir=sha256(k.asm["llir"].encode()).hexdigest(),
                        shared=k.metadata.shared,seconds=elapsed,warps=k.metadata.num_warps,
                        ops={x:asm.count(x) for x in ("s_waitcnt","s_barrier","buffer_load_dwordx4",
                          "buffer_load_ubyte","v_mmac_i32_16x16x32_i8","ds_read_b128",
                          "v_pk_fma_f32","v_mul_f32","v_pk_mul_f32","v_fma_f32",
                          "v_mov_b32","v_perm_b32")})
    (folder/(key+".json")).write_text(json.dumps(reports))


def reproduce(jit,cert,exchange=False):
    from moe_next import binary_id
    with tempfile.TemporaryDirectory(dir="/dev/shm") as tmp:
        root=Path(tmp)
        actor=dict(flag=jit,dtk={})
        if exchange: actor.update(flag_dtk={},dtk_flag={})
        specs={}
        for tag,h in jit.items():
            (root/(tag+".ttir")).write_text(h.asm["ttir"])
            specs[tag]={k:getattr(h.metadata,k) for k in
                        ("num_warps","num_stages","num_ctas","kpack","sched_latency","enable_fp_fusion")}
        (root/"spec.json").write_text(json.dumps(specs))
        cert.update(options=specs,jit={k:binary_id(v) for k,v in jit.items()})
        for key in actor:
            env=dict(os.environ,TRITON_CACHE_DIR=str(root/("cache"+key)),TRITON_HOME=tmp)
            env.pop("TRITON_DUMP_DIR",None)
            tools=[sys.executable,"-B"]
            if key.split("_")[-1]=="dtk":
                env.pop("PYTHONPATH",None)
                tools.append("-I")
            subprocess.run([*tools,str(Path(__file__).resolve()),"--compile",tmp,key],
                           env=env,check=True,timeout=240)
            report=cert[key]=json.loads((root/(key+".json")).read_bytes())
            for label,h in jit.items():
                rec=report["kernels"][label]
                assert rec["warps"]==h.metadata.num_warps and rec["name"]==h.name
                assert rec["ttir"]==sha256(h.asm["ttir"].encode()).hexdigest()
                assert rec["stats"]["ScratchSize"]==0
                if "_" not in key: assert rec["shared"]==h.metadata.shared
                if "_" in key:
                    early,late=key.split("_")
                    assert report["compiler"]==cert[late]["compiler"]
                    assert rec["ttgir"]==cert[early]["kernels"][label]["ttgir"]
                if key=="flag":
                    assert rec["shared"]==h.metadata.shared
                    assert rec["code"]==code_hash(h.asm["hsaco"])
                    continue
                base=root/(key+label)
                raw=base.with_suffix(".hsaco").read_bytes()
                assert sha256(raw).hexdigest()==rec["binary"] and code_hash(raw)==rec["code"]
                actor[key][label]=SimpleNamespace(name=h.name,asm=dict(hsaco=raw,
                    amdgcn=base.with_suffix(".s").read_text()),
                    metadata=SimpleNamespace(shared=rec["shared"],num_warps=rec["warps"]))
    assert cert["flag"]["compiler"]!=cert["dtk"]["compiler"]
    return actor


def study(paths,r,args,load,oracle,check):
    import torch
    from bench_five import paired
    from ffn_residency import Program,P
    from ffn_dw_live import pack_checked
    from ffn_pitch_live import prepare
    from ffn_candidate import mapped,project,restore
    from ffn_native import bucket
    from moe_next import binary_id
    import ffn_ops as ops
    arm=args.compiler_arm
    r.update(diagnostic=True,compilers={},limits={},control="flag",compile_arm=arm)
    def save(): Path("ffn-compilers.json").write_text(json.dumps(r,allow_nan=False)+"\n")
    def bind(h,n,label,shape,reserve=0):
        mod=Program(h,n,(),())
        shared=max(h.metadata.shared,reserve)
        mod.launch(shared)
        assert r["limits"].setdefault(label,mod.limits)==mod.limits
        modules.append(mod)
        def invoke(*src):
            dst=src[0].new_empty((65536,shape),dtype=torch.bfloat16)
            inp=[P(x.data_ptr()) for x in (*src,dst)]+[P(),P()]
            ptr=(P*len(inp))(*(ct.addressof(p) for p in inp))
            mod.call("hipModuleLaunchKernel",mod.fn,n,1,1,mod.threads,1,1,shared,
                     P(torch.cuda.current_stream().cuda_stream),ptr,P())
            return dst
        return invoke
    for i,path in enumerate(paths):
        d=load(path)
        ref=oracle(d)
        a=prepare(d,arm,{})
        a["dw"]=pack_checked(d["dw"],60)
        meta=mapped(ops.maps(a["counts"]),arm)
        jit={}
        target=project(a,meta,arm,jit)
        wanted=restore(d["mid"],d["scale"],a["dw"],a["dws"],meta,arm,jit)
        assert torch.equal(target,ops.gate(d,ops.maps(d["counts"])))
        assert torch.equal(wanted,d["down"])
        if not i:
            if args.map_ir:
                from ffn_hcu_map import reproduce as variations
                actor=variations(jit,r["compilers"],lead=args.lead_ir,stretch=args.stretch_ir,
                                 issue=args.issue_ir,bank=args.bank_ir,publish=args.publish_ir,carry=args.carry_ir,
                                 depth=args.depth_ir,slice_ir=args.slice_ir,pages_ir=args.pages_ir,
                                 rotor_ir=args.rotor_ir,prescale_ir=args.prescale_ir,flat_ir=args.flat_ir,
                                 lds_study=args.lds_study)
            else:
                actor=reproduce(jit,r["compilers"],args.exchange_ir)
            modules=[]
            gates={k:bind(t["gate"],639*6,k+"_gate",768) for k,t in actor.items()}
            downs={k:bind(t["down"],639*8,k+"_down",2048) for k,t in actor.items()}
            if args.depth_ir:
                # Exact same code and grid. The additional 4 KiB is not
                # addressed. On this device it excludes a second 32 KiB CTA.
                for k in ("flag","publish8","slots4","delay4"):
                    t=actor[k]
                    assert t["gate"].metadata.shared==t["down"].metadata.shared==32768
                    gates[k+"_36k"]=bind(t["gate"],639*6,k+"_36k_gate",768,36864)
                    downs[k+"_36k"]=bind(t["down"],639*8,k+"_36k_down",2048,36864)
            if args.exchange_ir or (args.map_ir and not (args.lead_ir or args.stretch_ir or args.issue_ir or args.bank_ir)):
                for k,t in actor.items():
                    if t["down"].metadata.shared<65536:
                        downs[k+"_64k"]=bind(t["down"],639*8,k+"_64k_down",2048,65536)
                    if args.map_ir and t["gate"].metadata.shared<65536:
                        gates[k+"_64k"]=bind(t["gate"],639*6,k+"_64k_gate",768,65536)
            save()
        assert r["compilers"]["jit"]=={k:binary_id(h) for k,h in jit.items()}
        if args.stretch_ir:
            from ffn_hcu_stretch import distinct_scales
            gs=distinct_scales(a["ws"],gates)
            ds=distinct_scales(a["dws"],downs)
        else:
            gs=dict.fromkeys(gates,a["ws"])
            ds=dict.fromkeys(downs,a["dws"])
        def gate(k,order=a["order"],p=meta[2]):
            return gates[k](a["x"],a["w"],a["xs"],gs[k],order,p)
        def down(k,c=d["mid"],s=d["scale"],p=meta[2]):
            return downs[k](c,a["dw"],s,ds[k],p)
        def chain(g,z):
            order,_,inv,_,_,packet=bucket(d["ids"],2)
            c,s=ops.encode(gate(g,order,packet))
            y=down(z,c,s,packet)
            return c,s,y,ops.merge(y,d["weights"],inv,d["factor"])
        modes=dict(flag=("flag","flag"),gate_only=("dtk","flag"),
                   down_only=("flag","dtk"),dtk=("dtk","dtk"))
        if args.exchange_ir:
            # Change Down only in the full-chain comparison.
            modes=dict(flag=("flag","flag"),down_only=("flag","dtk"),
                       flag_dtk=("flag","flag_dtk"),dtk_flag=("flag","dtk_flag"))
        if args.map_ir:
            # Reserve-only interventions apply to individual projections.
            # In the real chain only change one producer at natural LDS.
            modes={"flag":("flag","flag")}
            for k in actor:
                if k!="flag":
                    modes["gate_"+k]=(k,"flag")
                    modes["down_"+k]=("flag",k)
        row=dict(site=d["call"],checks={})
        for name,v in modes.items():
            got=chain(*v)
            val=row["checks"][name]=check(d,ref,got)
            assert val["exact"] and val["ok"],(d["call"],name,val)
        for name,fn,out in (("gate",gate,target),("down",down,wanted),("from_topk",None,None)):
            choices={k:lambda t=k:fn(t) for k in (downs if name=="down" else gates)} if fn else {
                           k:lambda t=v:chain(*t) for k,v in modes.items()}
            times,res=paired(choices,rounds=r["rounds"],burst=args.burst)
            for k,z in res.items():
                if fn: assert torch.equal(z.view(torch.uint8),out.view(torch.uint8))
                else: assert check(d,ref,z)==row["checks"][k]
            row[name]=times
            print("M125",d["call"],name,times["median_us"],flush=True)
            del res,z
        r["tests"].append(row)
        save()
    for handle in modules: handle.close()
    r["verified"]=True
    save()


if __name__=="__main__":
    assert sys.argv[1]=="--compile"
    compile_only(Path(sys.argv[2]),sys.argv[3])
