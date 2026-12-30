"""DTK counter replay of the four resident Decode HIP libraries. No model input exports."""
import csv
import ctypes as ct
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import expert_pmc as pmc

P=ct.c_void_p


def dump(tmp,rows,libs,packed=None,extra=None):
    import torch
    def store(x):
        v=x.contiguous().view(torch.uint8).cpu().numpy().tobytes()
        key=pmc.digest(v)
        path=tmp/key
        if not path.exists(): path.write_bytes(v)
        return key
    src=[]
    for layer in (0,12,24,47):
        d=rows[layer,126]
        ids=d["ids"].reshape(-1).tolist()
        assert len(set(ids))==8 and min(ids)>=0 and max(ids)<128
        # Preserve expert numbering, physical pitch and aligned base addresses.
        # Copy only actually selected weight blocks to private temporary storage.
        x=dict(layer=layer,factor=d["factor"],x=store(d["x"][:1]),xs=store(d["xs"][:1]))
        for name in ("logits","ws","dws","ids","prob","gates","output"):
            x[name]=store(d[name])
        if extra==164:
            x["product"]=store(packed[len(src)]["product"])
        for name in (("w","dw","pw") if packed else ("w","dw")):
            a=packed[len(src)]["dw"] if name=="pw" else d[name]
            assert a.shape[0]==128 and a.dtype==torch.int8 and a.is_contiguous()
            x[name]=dict(pitch=a[0].numel(),blocks={k:store(a[k]) for k in ids})
        src.append(x)
    ops=[]
    kernels=[
         ("wave_mv","decode_rank_gate",7,"gate","rank_wave_mv"),
         ("down_tail","tail",31,"tail","tail_wave_mv"),
         ("ffn_rank","ffn_rank",10,"newgate","selected_mv"),
         ("ffn_tail","ffn_tail",18,"newtail","tail16")]
    if packed:
        assert len(packed)==4 and (60<=extra<80 or extra==164)
        kernels.append(("ffn_tail","ffn_tail",64 if extra==164 else extra,"packedtail","tail16"))
        if extra==164:
            kernels.extend([("ffn_product","ffn_product",13,"productgate","selected_mv"),
                            ("ffn_tail","ffn_tail",164,"producttail","tail16")])
    for lib,fn,mode,entry,symbol in kernels:
        for j,row in enumerate(src):
            gate=entry.endswith("gate")
            ops.append(dict(name=entry+str(j),part=entry,layer=row["layer"],row=j,
                    lib=lib,fn=fn,mode=mode,symbol=symbol,
                    grid=96*8 if gate else 128,threads=128 if gate else 512))
    (tmp/"ops.json").write_text(json.dumps(dict(libs=libs,params=src,ops=ops)))
    return ops


def replay(folder):
    hip=ct.CDLL("/opt/dtk/lib/libamdhip64.so",mode=ct.RTLD_GLOBAL)
    def invoke(name,*args):
        rc=getattr(hip,name)(*args)
        if rc: raise RuntimeError((name,rc))
    def alloc(n):
        p=P()
        invoke("hipMalloc",ct.byref(p),ct.c_size_t(n))
        return p
    def read(key):
        data=(folder/key).read_bytes()
        assert pmc.digest(data)==key
        return data
    def load(key):
        if isinstance(key,str):
            v=read(key)
            p=alloc(len(v))
            invoke("hipMemcpy",p,ct.c_char_p(v),ct.c_size_t(len(v)),1)
        else:
            stride=key["pitch"]
            p=alloc(128*stride)
            for j,block in key["blocks"].items():
                v=read(block)
                assert len(v)==stride and 0<=int(j)<128
                invoke("hipMemcpy",P(p.value+int(j)*stride),ct.c_char_p(v),ct.c_size_t(stride),1)
        return p
    n=ct.c_int()
    invoke("hipGetDeviceCount",ct.byref(n))
    assert n.value==1
    invoke("hipSetDevice",0)
    stream=P()
    invoke("hipStreamCreateWithFlags",ct.byref(stream),1)
    args=json.loads((folder/"ops.json").read_bytes())
    lib={}
    for file,expected in args["libs"].items():
        path=Path(__file__).resolve().with_name(file+".so")
        assert pmc.digest(path.read_bytes())==expected
        lib[file]=ct.CDLL(str(path))
    inp=[{k:load(row[k]) for k in ("x","xs","w","ws","logits","dw","dws","ids","prob","gates")}
         for row in args["params"]]
    for item,row in zip(inp,args["params"],strict=True):
        if "pw" in row: item["pw"]=load(row["pw"])
        if "product" in row: item["product"]=load(row["product"])
    jobs=[]
    for arg in args["ops"]:
        row=args["params"][arg["row"]]
        d=inp[arg["row"]]
        func=getattr(lib[arg["lib"]],arg["fn"])
        func.restype=ct.c_int
        if arg["part"].endswith("gate"):
            func.argtypes=[P]*8+[ct.c_int]*3+[P]
            product=arg["part"]=="productgate"
            keys=("ids","prob","product" if product else "gates")
            dst=[alloc(len(read(row[k]))) for k in keys]
            if product:
                # Retain sentinel -1.0 in the unused half, poison the live half.
                v=b"".join([bytes(768*2)+b"\x80\xbf"*768]*8)
                invoke("hipMemcpy",dst[-1],ct.c_char_p(v),ct.c_size_t(len(v)),1)
            params=(d["x"],d["w"],d["xs"],d["ws"],d["logits"],*dst,1,0,arg["mode"],stream)
        else:
            func.argtypes=[P]*10+[ct.c_float,ct.c_int,ct.c_int,P]
            keys=("output",)
            dst=[alloc(len(read(row["output"])))]
            w=d["pw"] if arg["part"] in ("packedtail","producttail") else d["dw"]
            x=d["product"] if arg["part"]=="producttail" else d["gates"]
            params=(x,None,None,w,d["dws"],d["ids"],d["prob"],dst[0],
                    None,None,row["factor"],arg["mode"],2,stream)
        jobs.append((func,params,[(p,read(row[k])) for p,k in zip(dst,keys,strict=True)]))
    for repeat in range(pmc.N):
        for call,params,want in jobs[::-1] if repeat%2 else jobs:
            rc=call(*params)
            if rc: raise RuntimeError(("hip launch",rc))
        invoke("hipStreamSynchronize",stream)
        for _,_,want in jobs:
            for buf,ref in want:
                data=ct.create_string_buffer(len(ref))
                invoke("hipMemcpy",data,buf,ct.c_size_t(len(ref)),2)
                assert data.raw==ref
    print("BW_DECODE_REPLAY_VALID",flush=True)


def study(cases,paths,plan,r,args):
    from ffn_native import library,sha
    from ffn_decode import decode_rows,candidate,prepare,load_tail,gate
    from ffn_epilogue import dispatch
    from bench_five import paired
    import torch
    libs={k:plan["decode"][k] for k in ("wave_mv","down_tail")}
    for name,h in libs.items(): assert sha(Path(name+".so"))==h
    f=prepare()
    a,_=load_tail()
    g,libs["ffn_rank"]=candidate()
    b,libs["ffn_tail"]=library("ffn_tail")
    b=b.ffn_tail
    b.restype,b.argtypes=a.restype,a.argtypes
    rows=decode_rows(cases,paths)
    sub=[rows[i,126] for i in (0,12,24,47)]
    choices=["gate","tail","newgate","newtail"]
    extra=args.tail_pmc
    packed=None
    if extra:
        from ffn_dw_live import pack_checked
        layout=60+(extra-60)%4
        packed=[dict(d,dw=pack_checked(d["dw"],layout)) for d in sub]
        choices.append("packedtail")
    if extra==164:
        from ffn_handoff import grid
        writer,libs["ffn_product"]=library("ffn_product")
        writer=writer.ffn_product
        writer.restype,writer.argtypes=g.restype,g.argtypes
        oracle=library("ffn_tail")[0].tail_grid
        oracle.argtypes=[P]*3+[ct.c_int]*2+[P]
        oracle.restype=ct.c_int
        assert layout==60
        for d in packed:
            v=torch.full_like(d["gates"],-1.)
            v[:,:768].copy_(grid(oracle,d["gates"]))
            d["product"]=v
            # Counting and timing use the same 1536 stride. Vary the poison to
            # test independence of unused cells without reading uninitialized data.
            for pad in (float("nan"),1.,-1.):
                v[:,768:].fill_(pad)
                y=dispatch(a,b,d,164,triple=(v,d["ids"],d["prob"]))
                assert torch.equal(y.view(torch.int16),d["output"].view(torch.int16))
        choices+=["productgate","producttail"]
    def run(key):
        if key=="packedtail":
            return tuple(dispatch(a,b,d,64 if extra==164 else extra) for d in packed)
        if key=="producttail":
            return tuple(dispatch(a,b,d,164,triple=(d["product"],d["ids"],d["prob"])) for d in packed)
        if key=="productgate":
            return tuple(gate(d,13,writer,(d["x"][:1],d["xs"][:1],d["logits"]))[0][:,:768] for d in packed)
        if key.endswith("gate"):
            mode=0 if key=="gate" else 10
            return tuple(gate(d,mode,g if mode else f,(d["x"][:1],d["xs"][:1],d["logits"]))[0] for d in sub)
        return tuple(dispatch(a,b,d,31 if key=="tail" else 18) for d in sub)
    timing,out=paired({k:lambda k=k:run(k) for k in choices},
                      rounds=r["rounds"],burst=args.burst)
    for name,vv in out.items():
        ref="gates" if name.endswith("gate") else "output"
        for i,(v,d) in enumerate(zip(vv,sub,strict=True)):
            expected=packed[i]["product"][:,:768] if name=="productgate" else d[ref]
            assert torch.equal(v.view(torch.int16),expected.view(torch.int16))
    timing.update(us_per_layer={k:v/len(sub) for k,v in timing["median_us"].items()})
    print("Decode step 126",timing["us_per_layer"],flush=True)
    dt=Path("/opt/dtk/rocprofiler/bin/rocprof")
    result=dict(study=r["study"],index=r["index"],bus=r["bus"],complete=False,step=126,
                binaries=libs,timing=timing,metrics={})
    if packed: result.update(packed_mode=extra,layout=layout)
    if extra==164:
        result.update(packed_mode=64,product_mode=164,product_gate=13,poison_checks=12)
        from ffn_elf_capacity import linked
        torch.cuda.synchronize()
        result["ceilings"]=linked(libs)
    def save(): Path("ffn-dec-pmc.json").write_text(json.dumps(result,allow_nan=False)+"\n")
    with tempfile.TemporaryDirectory(dir="/dev/shm") as tmp:
        folder=Path(tmp)
        ops=dump(folder,rows,libs,packed,extra)
        result["kernels"]=ops
        save()
        torch.cuda.synchronize()
        for label,counters in pmc.METRICS.items():
            config=folder/(label+".txt")
            table=folder/(label+".csv")
            config.write_text("pmc : "+counters+"\n")
            cmd=[str(dt),"-i",str(config),"-o",str(table),"-d",tmp,sys.executable,
                 "-B",str(Path(__file__).resolve()),"--replay",tmp]
            t=subprocess.run(cmd,cwd=tmp,text=True,stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT,timeout=240)
            assert t.returncode==0 and "BW_DECODE_REPLAY_VALID" in t.stdout,t.stdout[-600:]
            with table.open() as file:
                data=pmc.collect(list(csv.DictReader(file)),counters,ops)
            result["metrics"][label]=data
            save()
            print("counter",label,len(data),flush=True)
    result.update(complete=True,repeats=pmc.N)
    save()


if __name__=="__main__":
    assert sys.argv[1]=="--replay"
    replay(Path(sys.argv[2]))
