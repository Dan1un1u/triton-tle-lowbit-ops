"""Hardware counters via the same DTK graph loader as C185 on a real tail tile set."""
from pathlib import Path
import csv
import json
import os
import statistics as st
import subprocess
import sys
import tempfile

import torch
import triton
import triton.language as tl
import ffn_ops as ops
from moe_next import binary_id
import expert_pmc as pmc


@triton.jit
def _copy_128(X,Y):
    p=tl.program_id(0)*4096+tl.arange(0,4096)
    tl.store(Y+p,tl.load(X+p))


def prepare(root,d,report,custom=None):
    def put(raw):
        key=pmc.digest(raw)
        path=root/key
        if not path.exists(): path.write_bytes(raw)
        return key
    def data(tensor):
        assert tensor.is_contiguous()
        return tensor.view(-1).view(torch.uint8).cpu().numpy().tobytes()
    def keep(t):
        if t.data_ptr() not in refs:
            refs[t.data_ptr()]=(t,put(data(t)))
        return refs[t.data_ptr()][1]
    refs={}
    opset=[]
    def record(key,n,k,par,out,reserve=None):
        code=binary_id(k)
        allocation=k.metadata.shared
        if reserve is not None:
            assert allocation==32768 and reserve==36864 and key.endswith("_36k")
            allocation=reserve
        if "p_duet" in report["arms"] and key in ("gate","encode","down","gate_p_duet","encode_p_duet","down_p_duet"):
            from ffn_elf_capacity import bound
            info=bound(k,n,allocation)
            assert info["program"]==code["sha256"]
            report.setdefault("ceilings",{})[key]=info
        assert put(k.asm["hsaco"])==code["sha256"]
        assert not getattr(k.metadata,"global_scratch_size",0)
        if key in report["reference"]:
            assert report["reference"][key]==code
        opset.append(dict(name=key,code=code,symbol=k.name,grid=n,threads=k.metadata.num_warps*64,
                          lds=allocation,inputs=[keep(x) for x in par],
                          nbytes=out.numel()*out.element_size(),result=pmc.digest(data(out))))

    if custom is not None:
        custom(record, d, report)
        same={}
        for item in opset:
            role=item["name"].split("_")[0]
            assert len(set(item["inputs"]))==len(item["inputs"]),role
            signatures={k:item[k] for k in ("code","symbol","grid","threads","inputs","nbytes","result")}
            assert same.setdefault(role,signatures)==signatures,role
        report["paired_lds"]["same_parameters"]=True
        (root/"record.json").write_text(json.dumps(opset))
        return opset
    if report.get("message_pmc"):
        from ffn_return_pmc import prepare as messages
        messages(record,d,report)
        (root/"record.json").write_text(json.dumps(opset))
        return opset
    stamp={}
    meta=ops.maps(d["counts"])
    h=ops.gate(d,meta,stamp)
    c,s=ops.encode(h,stamp)
    y=ops.down(c,s,d["dw"],d["dws"],meta,stamp)
    z=ops.merge(y,d["weights"],d["inverse"],d["factor"],stamp)
    assert all(torch.equal(x,d[k]) for x,k in zip([c,s,y,z],["mid","scale","down","out"]))
    record("gate",ops.TILES*12,stamp["gate"],[d["x"],d["w"],d["xs"],d["ws"],*meta,d["order"]],h)
    # DTK loader verifies the last output, which is scale here. Do not alias the
    # codes with the read-only Down snapshot. The complete graph checks both.
    record("encode",4096,stamp["encode"],[h,torch.zeros_like(c)],s)
    record("down",ops.TILES*16,stamp["down"],[c,d["dw"],s,d["dws"],*meta],y)
    record("mix",65536,stamp["mix"],[y,d["weights"],d["inverse"]],z)
    tmp=torch.randint(-2**30,2**30,(2**25,),device="cuda",dtype=torch.int32)
    out=torch.empty_like(tmp)
    k=_copy_128[(8192,)](tmp,out,num_warps=4,num_stages=1)
    assert torch.equal(tmp,out)
    record("copy128",8192,k,[tmp],out)
    if report.get("edge_pmc"):
        from ffn_edge_pmc import prepare as edges
        edges(record,d,report)
    if report.get("map_ir"):
        from ffn_hcu_map import controls
        controls(record,d,report)
    elif len(report["arms"])>1:
        from ffn_candidate import counters
        counters(record,d,meta,h,c,s,y,z,report["arms"][1:])
    (root/"record.json").write_text(json.dumps(opset))
    return opset


def profile(d,report,*,custom=None):
    dt=Path("/opt/dtk/rocprofiler/bin/rocprof")
    output=Path("ffn-pmc.json")
    record=dict(study=report["study"],index=report["index"],bus=report["bus"],
                device=report["device"],complete=False,metrics={},case=d["call"])
    with tempfile.TemporaryDirectory(dir="/dev/shm") as name:
        folder=Path(name)
        kernels=prepare(folder,d,report,custom)
        if custom is not None:
            record["paired_lds"]=report["paired_lds"]
        if "map_cert" in report: record["map_cert"]=report["map_cert"]
        if "edge_timing" in report: record["edge_timing"]=report["edge_timing"]
        if "transport_validation" in report:record["transport_validation"]=report["transport_validation"]
        record["kernels"]=[{k:v for k,v in item.items() if k not in ("inputs","result")} for item in kernels]
        if report.get("ceilings"):record["ceilings"]=report["ceilings"]
        launch=[sys.executable,"-B",str(Path(pmc.__file__).resolve()),"--replay",name]
        subprocess.run(launch,check=True,timeout=90)
        for label,counters in pmc.METRICS.items():
            table=folder/(label+".csv")
            config=folder/(label+".txt")
            config.write_text("pmc : "+counters+"\n")
            result=subprocess.run([str(dt),"-i",str(config),"-o",str(table),"-d",name,*launch],
                                  cwd=name,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=210)
            assert result.returncode==0 and "EXPERT_OUTPUT_OK" in result.stdout,result.stdout[-460:]
            with table.open() as f:
                group=pmc.collect(list(csv.DictReader(f)),counters,kernels)
            record["metrics"][label]=group
            print(label,{k:[st.median(row[metric] for row in rows) for metric in counters.split()]
                         for k,rows in group.items()},flush=True)
            output.write_text(json.dumps(record,allow_nan=False)+"\n")
        for item,k in zip(record["kernels"],kernels): item["reported"]=k["reported"]
        record["complete"]=True
        output.write_text(json.dumps(record,allow_nan=False)+"\n")
