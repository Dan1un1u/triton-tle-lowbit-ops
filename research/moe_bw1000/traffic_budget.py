"""One pass over each distinct payload in each kernel of a full TP1 request.

Count neither transactions nor achieved HBM bandwidth here. Weights count once
per nonempty expert per site, independent of cache hits. Padding and repeated
CTA reads are separate. Timing is from actual kernels, not a sum of counters.
"""
from flow import R,D,H,E,M
from milestone import timings


def prefill(load,t,combined,terminal):
    n=load["sites"]
    assert n==combined+terminal
    x=M*D
    hist=128*E
    hot=load["nonempty"]
    count=load["rows"]
    assert count==R*n and 0<hot<=n*E
    full,split=(load["variants"][k] for k in ("full","tier"))
    blocks=full["tiles"]["128"]
    assert blocks==sum(split["tiles"].values()) and blocks*128==full["rows"]
    assert sum(int(k)*v for k,v in split["tiles"].items())==split["rows"]
    work={}
    def node(k,rd,wr,ops=0):
        ms=t[k]
        assert ms>0
        work[k]=dict(ms=ms,read=rd,write=wr,logical_GBs=(rd+wr)*1.e-6/ms)
        if ops:
            work[k].update(useful_ops=ops,useful_TOPs=ops*1.e-9/ms)

    node("post_norm",n*(4*x+2*D),n*(5*x+4*M))
    node("router",n*(2*x+D*E*2),n*(M*E*2),n*2*M*D*E)
    node("topk",n*M*E*2,n*4*(R+R+R+hist))
    # scan, starts, scatter. Count the end table once as a full logical
    # tensor, incl. the unused last element. Packet init touches 639
    # descriptors, then rewrites only the entries of the active tiles.
    node("dispatch",n*4*(hist+E+R+hist+R+E),
         4*(n*(hist+E+2*E+639+3*R)+blocks))
    # Gate reads X through order, without an allocated [R,D] activation.
    node("gate_swiglu",n*(x+4*M+8*R+4*639)+hot*2*H*(D+4),
         count*2*H,count*4*H*D)
    node("encode",count*2*H,count*(H+4))
    node("down",count*(H+4)+hot*D*(H+4)+n*4*639,count*2*D,count*2*H*D)
    node("weighted_merge_and_next_norm",count*(2*D+8)+combined*(2*x+D*2),
         combined*(3*x+4*M)+terminal*2*x)
    assert abs(sum(v["ms"] for v in work.values())-t["whole_union"]) < .005*n
    return dict(sites=n,rows=count,active_experts=hot,tiles=split["tiles"],
                padded_rows=split["rows"]-count,nonempty_ctas=blocks*(6+8),
                descriptor_slots=n*639*(6+8),stage=work,
                issued_by_row_tier_ops_est=split["rows"]*6*H*D,
                dense_tile_ops_est=full["rows"]*6*H*D,span_ms=t["whole_span"],
                useful_ops=count*6*H*D)


def record(pair,trace):
    time=timings(pair,trace)
    route=pair["projection_audit"]
    arm=route["arm"]
    assert arm=="p_duet+cross" and route["calls"]==192 and route["maps"]=="once"
    assert route["pitch"]==dict(calls=192,stride=2112)
    assert route["selection"]["variant"]==8 and route["selection"]["checked"]==192
    assert route["down_panel"]["mode"]==60 and route["descriptor"]=="16/7/8"
    seen=route["verified"]
    assert seen["bit_differences"]==0 and seen["launches"]==192
    assert seen["route_elements"]==192*R and seen["gate_elements"]==192*R*H
    assert seen["down_elements"]==192*R*D
    assert pair["comparisons"][arm]["identical_sequences"]==pair["n"]
    tr=trace["arms"][arm]
    assert tr["prefill"]["counts"]==dict(select8_with_histogram=192,joint=188,separate=4)
    profile=time["arms"][arm]
    all_load=route["load"]
    pf=prefill(all_load["overall"],profile["prefill_ms"],188,4)
    chunks=[prefill(a,b,47,1) for a,b in zip(all_load["by_chunk"],tr["prefill"]["chunk_ms"],strict=True)]
    for name,stage in pf["stage"].items():
        for k in ("read","write"):
            assert stage[k]==sum(item["stage"][name][k]for item in chunks)
        assert abs(stage["ms"]-sum(item["stage"][name]["ms"] for item in chunks))<1.e-4
    sites=127*48
    handoff=tr["decode"]["handoff"]
    assert handoff==dict(gate="selected_mv<2,0,5,4>",tail="tail16<60,4,5,272>",sites_each=sites)
    de={}
    for key,multiplicity in (("gate",2),("tail",1)):
        weights=sites*8*D*H*multiplicity
        ms=profile["decode_ms"][key]
        de[key]=dict(ms=ms,weight_bytes=weights,weight_GBs=weights*1.e-6/ms,
                     useful_TOPs=weights*2.e-9/ms)
    return dict(study=time["study"],proof=pair["source"],identity=route["binaries"],
                prefill=pf,chunk=chunks,decode=de,
                share={k:v for k,v in profile.items() if "share" in k},
                boundaries_bytes=dict(product_bf16_roundtrip=192*R*H*4,
                    codes_and_scale_roundtrip=192*R*(H+4)*2,down_bf16_roundtrip=192*R*D*4,
                    pitch_padding_capacity_per_layer=M*64,
                    removed_merge_buffer_roundtrip=188*4*M*D,
                    decode_product_written=sites*8*H*2,
                    decode_product_cta_demand=sites*128*8*H*2))


def ceiling_view(cap,cus):
    """Concurrent wave upper bounds, not achieved occupancy."""
    assert cus>0
    assert cap["waves_per_cu"]==cap["threads"]//64*cap["blocks_per_cu"]>0
    assert cap["grid_waves"]==cap["groups"]*(cap["threads"]//64)>0
    launch=cap["grid_waves"]/cus
    return dict(device_cus=cus,driver_per_cu=cap["waves_per_cu"],
                grid_avg_limit=launch,combined_avg_limit=min(launch,cap["waves_per_cu"]))


def audited(directory,prefix):
    from pathlib import Path
    import json
    import re
    assert re.fullmatch(r"[A-Za-z0-9_-]{1,48}",prefix)
    def read(end):
        return json.loads((Path(directory)/(prefix+end+".json")).read_bytes())
    fixed,trace,op=read("ab"),read("ab-timing"),read("op-op")
    check=fixed["projection_audit"]["verified"]
    assert op["study"]==fixed["commit"] and op["bus"]==fixed["bus"]
    assert fixed["projection_audit"]["binaries"]==op["binaries"]["p_duet"]
    if op.get("encoding"):
        assert check["encode_elements"]==R*192*H and check["scale_elements"]==R*192
        assert op["encoding"]["program"]==fixed["projection_audit"]["binaries"]["encode"]
    return record(fixed,trace)


if __name__=="__main__":
    import argparse
    import json
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix")
    parser.add_argument("--dir",default="evidence")
    a=parser.parse_args()
    if not __debug__:raise RuntimeError("run without -O")
    print(json.dumps(audited(a.dir,a.prefix),allow_nan=False,indent=1))
