"""M123. Measure the full four-node stable bucket on hot and streamed buffers.

No probe in the served graph. Launch the exact HIP binary and feed it
captured expert ids. The alternating condition here changes addresses,
not the ids or arithmetic. Do not reverse a dependent four-kernel chain.
"""
import csv
import ctypes as ct
import hashlib
import json
from pathlib import Path
import statistics as st
import subprocess
import sys
import tempfile


N=16
GEOMETRY=(("histogram",128,512),("scan",128,128),("starts",1,128),("scatter",256,256))
PAYLOAD=(4*65536,4*81920,512,512,512,639*4,8*65536,4*65536)
P=ct.c_void_p


def digest(b):
    return hashlib.sha256(b).hexdigest()


def replay(folder):
    hip=ct.CDLL("/opt/dtk/lib/libamdhip64.so",mode=ct.RTLD_GLOBAL)
    def invoke(name,*args):
        rc=getattr(hip,name)(*args)
        if rc: raise RuntimeError((name,rc))
    so=Path(__file__).resolve().with_name("ffn_route.so")
    info=json.loads((folder/"replay.json").read_bytes())
    assert digest(so.read_bytes())==info["binary"]
    n=ct.c_int()
    invoke("hipGetDeviceCount",ct.byref(n))
    assert n.value==1
    invoke("hipSetDevice",0)
    stream=P()
    invoke("hipStreamCreateWithFlags",ct.byref(stream),1)
    fn=ct.CDLL(str(so)).ffn_bucket
    fn.argtypes=[P]*9+[ct.c_int]
    fn.restype=ct.c_int
    data=(folder/"ids").read_bytes()
    assert len(data)==PAYLOAD[0] and digest(data)==info["ids"]
    ptr=[]
    pool=[]
    for u in range(N+1):
        items=[]
        for length in PAYLOAD:
            p=P()
            invoke("hipMalloc",ct.byref(p),ct.c_size_t(length))
            items.append(p)
        invoke("hipMemcpy",items[0],ct.c_char_p(data),ct.c_size_t(len(data)),1)
        ptr.append(items)
        g,e=P(),P()
        invoke("hipStreamBeginCapture",stream,0)
        rc=fn(stream,*items,2)
        if rc: raise RuntimeError(rc)
        invoke("hipStreamEndCapture",stream,ct.byref(g))
        invoke("hipGraphInstantiate",ct.byref(e),g,P(),P(),ct.c_size_t(0))
        pool.append(e)
    for idx in [0]*N+list(range(1,N+1)):
        invoke("hipGraphLaunch",pool[idx],stream)
        invoke("hipStreamSynchronize",stream)
    for items in ptr:
        for i,want in enumerate(info["results"],start=2):
            dest=ct.create_string_buffer(PAYLOAD[i])
            invoke("hipMemcpy",dest,items[i],ct.c_size_t(PAYLOAD[i]),2)
            assert digest(dest.raw)==want
    print("BUCKET_OUTPUT_VERIFIED",flush=True)


def parse(rows,names,resources):
    rows=sorted(rows,key=lambda a:int(a["Index"]))
    assert [int(r["Index"]) for r in rows]==list(range(2*N*4)),len(rows)
    out={k:{s[0]:[] for s in GEOMETRY} for k in ("hot","streamed")}
    for i,row in enumerate(rows):
        j,index=divmod(i,4)
        tag,grid,threads=GEOMETRY[index]
        assert tag in row["KernelName"] and int(row["grd"])==grid*threads
        assert int(row["wgr"])==threads and int(row["wave_size"])==64
        res={k:int(v) for k,v in row.items() if k in ("sgpr","vgpr","arch_vgpr","accum_vgpr","scr","lds")}
        assert {"sgpr","scr","lds"}<=set(res) and resources.setdefault(tag,res)==res
        out["hot" if j<N else "streamed"][tag].append({k:float(row[k]) for k in names.split()})
    return out


def study(paths,r,args,load):
    import torch
    from bench_five import paired
    from ffn_native import bucket,bucket_call
    import ffn_ops as ops
    from ffn_candidate import mapped
    import expert_pmc as pmc
    def data(x):
        return x.contiguous().view(-1).view(torch.uint8).cpu().numpy().tobytes()
    d=load(paths[2])
    assert d["call"]==120
    x=d["ids"].int().contiguous()
    _,code=bucket_call()
    def plain():
        order,counts=ops.sorting(x)
        return order,counts,ops.invert(order),*ops.maps(counts)
    def fast():
        return bucket(x,2)
    timed,values=paired(dict(reference=plain,stable=fast),rounds=r["rounds"],burst=args.burst)
    ref=values["reference"]
    comparable=(*ref[:3],*mapped(ref[3:],"tier61"))
    assert all(torch.equal(a,b) for a,b in zip(comparable,values["stable"],strict=True))
    parts=fast()
    assert torch.equal(parts[0],d["order"]) and torch.equal(parts[2],d["inverse"])
    payload=[*parts[1:2],*parts[3:],parts[0],parts[2]]
    assert [len(data(z)) for z in payload]==list(PAYLOAD[2:])
    result=dict(study=r["study"],bus=r["bus"],index=r["index"],binary=code,payload=list(PAYLOAD),
                site=d["call"],verified=True,complete=False,timing=timed,metrics={},resources={},ring=N)
    def write():
        Path("ffn-bucket-pmc.json").write_text(json.dumps(result,allow_nan=False)+"\n")
    write()
    print("bucket reference and new",timed["median_us"],flush=True)
    with tempfile.TemporaryDirectory(dir="/dev/shm") as loc:
        temp=Path(loc)
        (temp/"ids").write_bytes(data(x))
        info=dict(binary=code,ids=digest(data(x)),results=[digest(data(p)) for p in payload])
        (temp/"replay.json").write_text(json.dumps(info))
        for tag in ("read","write","cache","waves","lds"):
            group=pmc.METRICS[tag]
            config=temp/(tag+".txt")
            table=temp/(tag+".csv")
            config.write_text("pmc : "+group+"\n")
            proc=subprocess.run(["/opt/dtk/rocprofiler/bin/rocprof","-i",str(config),"-o",str(table),"-d",loc,
                     sys.executable,"-B",str(Path(__file__).resolve()),"--replay",loc],cwd=loc,text=True,
                     stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=210)
            assert proc.returncode==0 and "BUCKET_OUTPUT_VERIFIED" in proc.stdout,proc.stdout[-400:]
            with table.open() as f:
                result["metrics"][tag]=parse(list(csv.DictReader(f)),group,result["resources"])
            write()
            if tag in ("read","write"):
                print(tag,{kind:sum(st.median(v[group] for v in values) for values in kernels.values())
                      for kind,kernels in result["metrics"][tag].items()},flush=True)
    result["complete"]=True
    write()


if __name__=="__main__":
    assert sys.argv[1]=="--replay"
    replay(Path(sys.argv[2]))
