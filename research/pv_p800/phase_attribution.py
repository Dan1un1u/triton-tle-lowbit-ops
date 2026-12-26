"""Identify Qwen3 attention on both phases of two P800 XProfiler runs.

Use ordered operation ranges only where each layer has the same unambiguous
anchors. Unnamed early SDNN calls stay inside the preparation category. The
calculation deliberately rejects overlapping device spans and unmapped
changes to layer launch structure. Never add any overlapping CPU ranges.
"""
import argparse
from collections import Counter
from pathlib import Path
import json
import math


P_MAIN="p800_history_640_depth3"
S_MAIN="p800_critical_early_kv"
D_ATTN=("qk_reuse_query_staged","bridge","page_weights_shared","pv_one_launch","merge_encode_o")
P_ATTN=("pack","page","guard","prepare","short","long","flags","normalize","repair")
DEC=("pack_decode_native",*D_ATTN)
OTHER=("norm","qkv","qk_rope","o_encode","o_proj","route","gate","activation","down","combine","last_fc","other")


def locate(seq,decode):
    labels=["other"]*len(seq)
    def slots(token,n=48):
        ids=[i for i,k in enumerate(seq) if k==token]
        assert len(ids)==n,(token,len(ids))
        return ids
    def name(tag,begin,end):
        assert 0<=begin<=end<=len(seq) and all(k=="other" for k in labels[begin:end])
        labels[begin:end]=[tag]*(end-begin)

    if decode:
        gemms=slots("_rectangular_gemm",192)
        assert slots("_rmsnorm_decode_split",96)
        for i in range(48):
            q,o,g,d=gemms[i*4:(i+1)*4]
            assert seq[q-1]=="_rmsnorm_decode_split" and seq[q+1]=="_decode_qk_norm_rope"
            assert seq[q+2]=="pack_decode_native" and seq[o+1]=="_rmsnorm_decode_split"
            assert tuple(seq[o-5:o])==D_ATTN and q+2<o-5
            assert seq[g+1]=="_swiglu_int8" and d==g+2 and seq[d+1]=="combine_decode_routes"
            name("norm",q-1,q)
            name("qkv",q,q+1)
            name("qk_rope",q+1,q+2)
            name("pack_decode_native",q+2,q+3)
            # Page-table setup sometimes runs once at the beginning of the graph.
            for j,k in enumerate(D_ATTN):
                name(k,o-5+j,o-4+j)
            name("o_proj",o,o+1)
            name("norm",o+1,o+2)
            name("route",o+2,g)
            name("gate",g,g+1)
            name("activation",g+1,d)
            name("down",d,d+1)
            name("combine",d+1,d+2)
    else:
        groups=[slots(k) for k in ("dense_qkv_exact_scale","quantize_vector","read_kv_pages",
                 "_scale_guard_mask","check","merge","normalize_scatter","encode_prefill_o_vector",
                 "_p800_prefill_proj","expert_gate_pair_swiglu","_encode_bounded",
                 "expert_down_route_prefix","combine_routes")]
        for i,(q,z,r,h,a,b,n,m,o,g,s,d,c) in enumerate(zip(*groups)):
            assert q<z<r<h<a<b<n<m<o<g<s<d<c
            assert seq[q+1:q+3]==["prefill_head_pipeline"]*2 and seq[z:r].count("pack_prefill_kv")==2
            assert seq[o+1]=="sram_code_scheduled_norm"
            assert seq[q-1]==("sram_code_scheduled_norm" if i else "_quantize_packed_norm")
            assert seq[o+2:g].count("_route_extents_sorted")==1
            start=next(l for l in range(h+1,a) if seq[l] in (S_MAIN,P_MAIN))
            long=seq[start]==P_MAIN
            assert seq[start:start+1+long]==[seq[start]]*(1+long)
            name("norm",q-1,q)
            name("qkv",q,q+1)
            name("qk_rope",q+1,z)
            name("pack",z,r)
            name("page",r,r+1)
            name("guard",r+1,h+1)
            name("prepare",h+1,start)
            name("long" if long else "short",start,start+1+long)
            name("flags",start+1+long,n)
            name("normalize",n,n+1)
            name("repair",n+1,m)
            name("o_encode",m,o)
            name("o_proj",o,o+1)
            name("norm",o+1,o+2)
            name("route",o+2,g)
            name("gate",g,s)
            name("activation",s,d)
            name("down",d,d+1)
            name("combine",d+1,c+1)
    # Separate the last post-normalization dense dispatch. We know
    # its position, but do not infer a GEMM shape from its name.
    end=slots("_rmsnorm" if decode else "prefill_boundary_norm",1)[0]
    name("norm",end,end+1)
    logits=[i for i in range(end+1,len(seq)) if seq[i].startswith("_ZN10xblas_xpu3") and "fc_" in seq[i]]
    assert len(logits)==1
    name("last_fc",logits[0],logits[0]+1)
    if not decode:
        first=slots("_rmsnorm",1)[0]
        name("norm",first,first+1)
    return labels


def phase(key,window):
    events=window["events"]
    decode=key[0]=="D"
    assert 0<=events[0][0] and events[-1][0]+events[-1][1]<=window["period_us"]+.01
    assert all(i[0]+i[1]<=j[0]+.001 for i,j in zip(events,events[1:]))
    tags=locate([v[2] for v in events],decode)
    total=Counter()
    for (t,d,n,cat),label in zip(events,tags):
        assert cat in ("sdnn","cluster","async_dma")
        # Keep instrumentation markers separate from the cost of repair.
        if n.startswith("get_cluster_clock("):
            label="other"
        total[label]+=d
    return dict(key=key,wall=window["period_us"]*.001,events=len(events),
                ms={k:total[k]*.001 for k in (*(DEC if decode else P_ATTN),*OTHER)})


def aggregate(group,guide):
    assert [r["key"] for r in group]==[*("P"+str(i) for i in range(1,5)),*(f"D{i:03d}" for i in range(1,128))]
    out={}
    for key in ("P1","P2","P3","P4","P","D"):
        chunk=[r for r in group if r["key"].startswith(key)]
        duration=sum(r["wall"] for r in chunk)
        fields=DEC if key=="D" else P_ATTN
        assert all(set(r["ms"])==set((*fields,*OTHER)) and min(r["ms"].values())>=0. for r in chunk)
        work={k:sum(r["ms"][k] for r in chunk) for k in (*fields,*OTHER)}
        busy=sum(work.values())
        attn=sum(work[k] for k in fields)
        if key!="P":
            ref=guide["phases"][key]
            assert sum(r["events"] for r in chunk)==ref["launched"]
            assert abs(ref["marked_ms"]-duration)<.001 and abs(ref["busy_ms"]-busy)<.001,(key,ref["marked_ms"],duration,ref["busy_ms"],busy)
            if key=="D":
                measurement=sum(work[k] for k in D_ATTN if k!="bridge")
                assert abs(measurement-ref["decode_attention"]["ms"])<.001
            else:
                assert abs(work["short"]+work["long"]-ref["main"]["ms"])<.001
                assert abs(work["page"]-ref["read_pages"]["ms"])<.001
                assert work["repair"]>=ref["repair"]["ms"]-.001
        assert duration>=busy
        out[key]=dict(parts_ms=work,active_ms=busy,marked_ms=duration,
                      attention_ms=attn,gap_ms=duration-busy,attention_share=attn/duration)
    return out


def verify(data,ref):
    assert set(data)==set(ref)=={"drain","early-flags"}
    for k,v in data.items():
        assert v["source"]==ref[k]["report_sha"]["profile-phases.json"]
        assert aggregate(v["rows"],ref[k])==v["report"]


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("base",type=Path)
    p.add_argument("candidate",type=Path)
    p.add_argument("profile",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    assert __debug__
    guide=json.loads(args.profile.read_bytes())
    result={}
    for k,path in (("drain",args.base),("early-flags",args.candidate)):
        trace=json.loads(path.read_bytes())
        rows=[phase(q,w) for q,w in trace["windows"].items()]
        summary=aggregate(rows,guide[k])
        result[k]=dict(source=trace["profile"],rows=rows,report=summary)
        for label,s in summary.items():
            print(k,label,"marked",round(s["marked_ms"],2),"ATTN",round(s["attention_ms"],2),"share",round(100*s["attention_share"],2))
    verify(result,guide)
    args.output.write_bytes((json.dumps(result,separators=(",",":"),allow_nan=False)+"\n").encode())
