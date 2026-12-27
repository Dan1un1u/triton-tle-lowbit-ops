"""C185. Profile the exact two operand views, separate from pipeline timing.

Only 8 (Down) or 9 (Gate) device pointers are dynamic arguments. Capture the
real loadable HSACO from the same JIT as moe_replay. Re-run under DTK without
a framework inside the counter scope. Intermediate buffers never leave the
private container tmpfs. Reject an ABI, output or replay-order mismatch.
"""
import argparse
from collections import defaultdict
import csv
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile

from pmc import METRICS

N = 6


def digest(data):
    return hashlib.sha256(data).hexdigest()


def dump(folder, which, *, gate_stage2=False):
    import torch
    from backends.hygon_bw1000.prefill_moe import expert_row_tiles, _tile_experts
    from moe_next import binary_id
    from down_stream import _ordered_down
    import gate_panel as gp

    torch.set_num_threads(4)
    assert torch.cuda.device_count()==1
    cases=sorted(Path("/cases").glob("block*-layer*.pt"))
    assert len(cases)==4
    raw=torch.load(cases[which],weights_only=True,map_location="cpu")
    d={k:v.cuda() for k,v in raw.items() if isinstance(v,torch.Tensor)}
    order=d["order"]
    ends,te=expert_row_tiles(d["counts"],block_m=128)
    tiles=65536//128+127
    owner=torch.empty(tiles,device="cuda",dtype=torch.int32)
    _tile_experts[((tiles+15)//16,)](te,owner,tiles,128,num_warps=4)
    out=torch.empty_like(d["down"])
    assert out.is_contiguous()
    hidden=out.new_empty((65536,768))
    packed=gp.weight(d["w"],(16,64))
    assert torch.equal(gp.original(packed,(16,64)),d["w"])

    def put(value):
        key=digest(value)
        name=folder/key
        if not name.exists():
            name.write_bytes(value)
        return key

    def bytes_of(t):
        assert t.is_contiguous()
        return t.view(-1).view(torch.uint8).cpu().numpy().tobytes()

    data=[]
    expected={}
    for family in ("down","gate"):
        if family=="down":
            rows=tiles*16
            par=[d["mid"],d["dw"],d["scale"],d["dws"],ends,te,owner]
            y=out
            expected[family]=digest(bytes_of(d["down"]))
        else:
            rows=tiles*12
            par=[d["x"],packed,d["xs"],d["ws"],ends,te,owner,order]
            y=hidden
        inputs=[put(bytes_of(t)) for t in par]
        levels=(1,2) if family=='gate' and gate_stage2 else (1,)
        for stages,direct in ((s,q) for s in levels for q in (False,True)):
            y.fill_(float("nan"))
            if family=="down":
                k=_ordered_down[(rows,)](*par,y,128,128,128,1,direct,False,False,
                                       num_warps=8,num_stages=2,enable_fp_fusion=False)
                name="form"+str(int(direct))
            else:
                k=gp._square_panels[(rows,)](*par,y,tiles,0,True,16,64,1,direct,
                                             num_warps=4,num_stages=stages,enable_fp_fusion=False)
                name=(('p16n','pack_kn') if stages==1 else ('pack4_nk','pack4_kn'))[int(direct)]
            assert torch.isfinite(y).all()
            code=binary_id(k)
            assert code["sha256"]==put(k.asm["hsaco"])
            result=digest(bytes_of(y))
            assert result==expected.setdefault(family,result)
            meta=k.metadata
            assert not getattr(meta,"global_scratch_size",0)
            data.append(dict(name=name,code=code,symbol=k.name,grid=rows,
                             threads=meta.num_warps*64,lds=meta.shared,
                             inputs=inputs,nbytes=y.numel()*y.element_size(),result=result))
            print("record",name,k.name,code,meta.shared,flush=True)
    (folder/"record.json").write_text(json.dumps(data))
    return data


def replay(folder):
    hip=ct.CDLL("/opt/dtk/lib/libamdhip64.so",mode=ct.RTLD_GLOBAL)
    P=ct.c_void_p
    def call(key,*a):
        rc=getattr(hip,key)(*a)
        if rc:
            raise RuntimeError((key,rc))
    def alloc(n):
        p=P()
        call("hipMalloc",ct.byref(p),ct.c_size_t(n))
        return p
    def read(key):
        data=(folder/key).read_bytes()
        assert digest(data)==key
        return data
    buffers={}
    def device(key):
        if key not in buffers:
            data=read(key)
            p=alloc(len(data))
            call("hipMemcpy",p,ct.c_char_p(data),ct.c_size_t(len(data)),1)
            buffers[key]=p
        return buffers[key]

    card=ct.c_int()
    call("hipGetDeviceCount",ct.byref(card))
    assert card.value==1
    call("hipSetDevice",0)
    stream=P()
    call("hipStreamCreateWithFlags",ct.byref(stream),1)
    jobs=[]
    for row in json.loads((folder/"record.json").read_bytes()):
        code=row["code"]["sha256"]
        read(code)
        mod,fun=P(),P()
        call("hipModuleLoad",ct.byref(mod),ct.c_char_p(os.fsencode(folder/code)))
        call("hipModuleGetFunction",ct.byref(fun),mod,ct.c_char_p(row["symbol"].encode()))
        n=row["nbytes"]
        dst=alloc(n)
        call("hipMemset",dst,255,ct.c_size_t(n))
        # Extra scratch pointers are null for these fixed, non-spilling kernels.
        params=[device(k) for k in row["inputs"]]+[dst,P(),P()]
        ptr=(P*len(params))(*(ct.addressof(v) for v in params))
        graph,exe=P(),P()
        call("hipStreamBeginCapture",stream,0)
        call("hipModuleLaunchKernel",fun,row["grid"],1,1,row["threads"],1,1,
             row["lds"],stream,ptr,P())
        call("hipStreamEndCapture",stream,ct.byref(graph))
        call("hipGraphInstantiate",ct.byref(exe),graph,P(),P(),ct.c_size_t(0))
        jobs.append((exe,dst,row,params,ptr))
    for k in range(N):
        for exe,dst,row,_,_ptr in (jobs if k%2==0 else reversed(jobs)):
            call("hipGraphLaunch",exe,stream)
            call("hipStreamSynchronize",stream)
    for _,dst,row,_,_ptr in jobs:
        n=row["nbytes"]
        buf=ct.create_string_buffer(n)
        call("hipMemcpy",buf,dst,ct.c_size_t(n),2)
        assert digest(buf.raw)==row["result"],row["name"]
    print("EXPERT_OUTPUT_OK",flush=True)


def collect(rows,group,ops):
    rows=sorted(rows,key=lambda r:int(r["Index"]))
    assert [int(r["Index"]) for r in rows]==list(range(N*len(ops))),len(rows)
    by_name=defaultdict(list)
    for i,row in enumerate(rows):
        r,j=divmod(i,len(ops))
        rec=ops[j if r%2==0 else -j-1]
        assert rec["symbol"] in row["KernelName"],(row["KernelName"],rec["symbol"])
        assert int(row["grd"])==rec["grid"]*rec["threads"] and int(row["wgr"])==rec["threads"]
        assert int(row["wave_size"])==64
        # Some DTK exports distinguish arch_vgpr from accum_vgpr,
        # others only give SGPR and LDS fields. Keep the JIT count plus
        # every available resource field without substituting one for another.
        resources={k:int(v) for k,v in row.items() if
                   k in ("sgpr","vgpr","arch_vgpr","accum_vgpr","scr","lds")}
        assert {"sgpr","lds","scr"}.issubset(resources)
        assert rec.setdefault("reported",resources)==resources
        vals={k:float(row[k]) for k in group.split()}
        by_name[rec["name"]].append(vals)
    return dict(by_name)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case",type=int,choices=range(4),default=0)
    p.add_argument("--passes",nargs="+",choices=METRICS,default=list(METRICS))
    p.add_argument('--gate-stage2',action='store_true',help='Cross direct loading with pipeline depth at fixed warp count')
    args=p.parse_args()
    assert __debug__
    profiler=Path("/opt/dtk/rocprofiler/bin/rocprof")
    with tempfile.TemporaryDirectory(dir="/dev/shm") as name:
        base=Path(name)
        ops=dump(base,args.case,gate_stage2=args.gate_stage2)
        info=dict(bus=int(os.environ["BW1000_EXPECTED_PCI_BUS"]),case=args.case,
                  kernels=[{k:v for k,v in op.items() if k!="inputs"} for op in ops],
                  metrics={},complete=False)
        launch=[sys.executable,"-B",str(Path(__file__).resolve()),"--replay",name]
        subprocess.run(launch,check=True,timeout=120)
        for label in args.passes:
            table=base/(label+".csv")
            group=METRICS[label]
            cfg=base/(label+".txt")
            cfg.write_text("pmc : "+group+"\n")
            proc=subprocess.run([str(profiler),"-i",str(cfg),"-o",str(table),"-d",name,*launch],
                                cwd=base,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=180)
            assert proc.returncode==0 and "EXPERT_OUTPUT_OK" in proc.stdout,proc.stdout[-450:]
            with table.open() as f:
                rows=list(csv.DictReader(f))
            item=collect(rows,group,ops)
            print(label,{k:[statistics.median(t[i] for t in v) for i in group.split()]
                         for k,v in item.items()},flush=True)
            info["metrics"][label]=item
        info["kernels"]=[{k:v for k,v in op.items() if k!="inputs"} for op in ops]
        info["complete"]=True
        Path("expert-counters.json").write_text(json.dumps(info,allow_nan=False)+"\n")


if __name__=="__main__":
    if len(sys.argv)==3 and sys.argv[1]=="--replay":
        replay(Path(sys.argv[2]))
    else:
        main()
