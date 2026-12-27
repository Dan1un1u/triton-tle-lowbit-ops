"""8K-only paired XProfiler timeline. Compare non-overlapping device events.

The official model emits a V slice after RoPE, counted inside Attention.
O quantization is in Attention for both Decode paths only, because the
research path fuses it with reduction; Prefill presents a BF16 tensor.
"""
import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import phase_attribution as pa


def official(w,decode):
    e=w["events"]
    assert 0<=e[0][0] and e[-1][0]+e[-1][1]<=w["period_us"]+.01
    assert all(x[0]+x[1]<=y[0]+.001 for x,y in zip(e,e[1:]))
    names=[v[2] for v in e]
    rope=[i for i,n in enumerate(names) if "infer_rotary" in n]
    assert len(rope)==48
    used=set()
    t=Counter()
    def enter(label,a,b):
        assert a<b and 0<=a and b<=len(e)
        assert used.isdisjoint(range(a,b)),label
        used.update(range(a,b))
        t[label]+=sum(e[j][1] for j in range(a,b))*.001
    for i in rope:
        q=i-3 if decode else i-5
        assert "fc_bf16" in names[q] and "infer_quant2d" in names[q-1]
        assert "rms_layer_norm" in names[q-2]
        enter("norm",q-2,q-1)
        enter("qkv",q-1,q+1)
        enter("qk_rope",q+1,i+1)
        flash=next(j for j in range(i+1,i+6) if "flash_attention" in names[j])
        assert "infer_reshape_and_cache" in names[i+1+(not decode)]
        end=flash+1+int(decode)
        if decode:
            assert "reduce_decoder" in names[flash+1]
        assert "infer_quant2d" in names[end]
        enter("attention",i+1,end+int(decode))
        o=end+1
        assert "fc_bf16" in names[o] and "rms_layer_norm" in names[o+1]
        enter("out",end+int(decode),o+1)
        enter("norm",o+1,o+2)
        post=next(j for j in range(o+2,len(e)) if "infer_moe_ffn_post" in names[j])
        moe=[j for j in range(o+2,post) if "moe_bf16" in names[j]]
        g,d=moe
        assert "moe_pre_process" in names[g-1] and "moe_pre_process" in names[d-1]
        assert "infer_silu_and_mul" in names[g+2] and "constant" in names[g+1]
        enter("route",o+2,g-1)
        enter("gate",g-1,g+1)
        enter("activation",g+1,g+3)
        enter("down",g+3,post)
        enter("combine",post,post+1)
    enter_last=[i for i,k in enumerate(names) if "fc_bf16" in k and i not in used]
    assert len(enter_last)<=1
    if enter_last:
        enter("last_fc",enter_last[0],enter_last[0]+1)
    t["other"]+=sum(x[1] for i,x in enumerate(e) if i not in used)*.001
    return t


def research(k,window):
    tags=pa.phase(k,window)["ms"]
    for f in ("o_encode","o_proj"):
        tags["out"]=tags.get("out",0)+tags.pop(f)
    tags["attention"]=sum(tags.pop(j) for j in (pa.DEC if k[0]=="D" else pa.P_ATTN))
    return tags


def analyze(path,custom):
    raw=path.read_bytes()
    w=json.loads(raw)["windows"]
    assert len(w)==128 and list(sorted(k for k in w if k.startswith("P")))==["P1"]
    report=dict(file_sha256=sha256(raw).hexdigest(),ms={})
    for stage in ("P","D"):
        c=Counter()
        detail=Counter()
        elapsed=0
        n=0
        for k,x in w.items():
            if not k.startswith(stage):
                continue
            p=research(k,x) if custom else official(x,stage=="D")
            if custom:
                detail.update(pa.phase(k,x)["ms"])
            assert abs(sum(p.values())*1000-sum(y[1] for y in x["events"]))<.01
            c.update(p)
            elapsed+=x["period_us"]*.001
            n+=1
        assert n==(1 if stage=="P" else 127)
        total=sum(c.values())
        assert 0<total<=elapsed+.001
        report["ms"][stage]=dict(events=c,detailed=detail,covered=total,uncovered=elapsed-total,wall=elapsed,n=n)
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("files",nargs="+")
    args=parser.parse_args()
    report={}
    for s in args.files:
        name,source=s.split("=",1)
        report[name]=analyze(Path(source),name!="w8a8")
        for k,x in report[name]["ms"].items():
            print(name,k,round(x["wall"],2),round(x["uncovered"],2),{f:round(t,2) for f,t in x["events"].items()})
    args.output.write_bytes((json.dumps(report,indent=2,allow_nan=False)+"\n").encode())
