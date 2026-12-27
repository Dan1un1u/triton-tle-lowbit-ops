"""Paired one- to four-chunk XProfiler timeline. Compare non-overlapping device events.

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


def official(w,decode,layers=None):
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
        duration=sum(e[j][1] for j in range(a,b))
        t[label]+=duration*.001
        if label=="attention" and layers is not None:
            layers.append(duration)
    for i in rope:
        q=i-3 if decode else i-5
        assert "fc_bf16" in names[q] and "infer_quant2d" in names[q-1]
        assert "rms_layer_norm" in names[q-2]
        enter("norm",q-2,q-1)
        enter("qkv",q-1,q+1)
        enter("qk_rope",q+1,i+1)
        cache=i+1+int(not decode)
        assert "infer_reshape_and_cache" in names[cache]
        if not decode:
            assert "strided_slice_copy2d" in names[i+1]
        # The first layer has two tensor_calc operations. Later chunks can
        # include an explicit host2device event before the fused kernel. Charge all
        # these events to Attention; do not search into the next layer.
        flash=cache+1
        if not decode and "tensor_calc_1_k" in names[flash]:
            assert i==rope[0] and "tensor_calc_1_k" in names[flash+1]
            flash+=2
        if not decode and "host2device_async_sdnn" in names[flash]:
            flash+=1
        symbol="flash_attention_infer_decoder" if decode else "flash_attention_context_two_loop_q_sdnn"
        assert symbol in names[flash] and "xbfloat16" in names[flash],names[flash]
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


ACTIVE_ROLES={"qk_pages":"qk_reuse_query_staged","live_bridge":"bridge","pv_live":"pv_one_launch"}


def measured_roles(window,live,native):
    """Retain exact device kernel names. Match by semantic role only at attribution."""
    aliases=dict(ACTIVE_ROLES)
    if live and live["plan"][0] in ("dense","dense2"):
        aliases.pop("qk_pages")
    elif live and live["plan"][0].startswith("static"):
        aliases["qk_static"]=aliases.pop("qk_pages")
    tracked=("active_groups","active_words","encode_groups","qk_static",*ACTIVE_ROLES.keys(),*ACTIVE_ROLES.values(),
             "page_weights_shared","merge_encode_o","_count_native")
    stats=Counter()
    calls=Counter()
    events=[]
    for start,duration,name,kind in window["events"]:
        if name in tracked:
            calls[name]+=1
            stats[name]+=duration*.001
        events.append([start,duration,aliases.get(name,name),kind])
    assert calls["page_weights_shared"]==calls["merge_encode_o"]==48
    assert calls["_count_native"]==int(native)
    order=[x[2] for x in events]
    slots=order[order.index("pack_decode_native")+1:order.index("qk_reuse_query_staged")]
    if native:
        assert len(slots)==1+int(bool(live)) and slots[0]=="_count_native",slots
    else:
        assert len(slots)==24 and sum("index_add<int, long>" in n for n in slots)==2
        start=order.index("pack_decode_native")+1
        for _,duration,name,_ in events[start:start+len(slots)]:
            key="visits_index_add" if "index_add<int, long>" in name else "visits_other"
            stats[key]+=duration*.001
            calls[key]+=1
    assert calls["active_groups"]+calls["active_words"]+calls["encode_groups"]==int(bool(live))
    assert calls["qk_pages"]+calls["qk_static"]+calls["qk_reuse_query_staged"]==48
    for new,old in aliases.items():
        assert calls[new]==48*int(bool(live)) and calls[old]==48*int(not live),(new,calls)
    return dict(window,events=events),calls,stats


def research(k,window):
    tags=pa.phase(k,window)["ms"]
    for f in ("o_encode","o_proj"):
        tags["out"]=tags.get("out",0)+tags.pop(f)
    tags["attention"]=sum(tags.pop(j) for j in (pa.DEC if k[0]=="D" else pa.P_ATTN))
    return tags


# Keep event subsets separate from the mutually exclusive phase totals.
# A row can be in both Q pack and the broader attention range.
def inspect_prefill(window,times,attention):
    names=("quantize_vector","order_peaks_vector","check","merge",
           "normalize_scatter","read_kv_pages","encode_prefill_o_vector")
    measured={name:[v[1] for v in window["events"] if v[2]==name] for name in names}
    assert all(len(a)==48 for k,a in measured.items() if k!="order_peaks_vector")
    assert len(measured["order_peaks_vector"])<=48
    e=window["events"]
    labels=pa.locate([a[2] for a in e],False)
    spans=[]
    repairs=[]
    indexes=[]
    for (_,duration,name,_),label in zip(e,labels):
        if name=="quantize_vector":
            spans.append(0.)
            repairs.append(0.)
            indexes.append([0.,0.,0.,0.])
            stage="start"
        if label in pa.P_ATTN and not name.startswith("get_cluster_clock("):
            spans[-1]+=duration
            if label=="repair":
                repairs[-1]+=duration
        if label=="prepare":
            if name=="order_peaks_vector":
                stage="map"
            if "index_select" in name:
                # Before or after the order, metadata or signed-byte data.
                bucket=2*int(stage=="map")+int("tn<signed char" in name)
                indexes[-1][bucket]+=duration
    assert len(spans)==48 and abs(sum(spans)*.001-attention)<1.e-5
    return dict(wall_ms=window["period_us"]*.001,ms=times,attention_ms=attention,
                per_layer_attention_us=spans,per_layer_select_us=indexes,per_layer_repair_us=repairs,
                per_layer_device_us=measured)


def input_aliases(window,ordinal):
    # Preserve the measured durations. Only the labels used to locate
    # the common O projection boundary are shared across the two variants.
    cached="encode_cached_prefill_o_vector"
    expected=[cached,"_regroup"] if ordinal<=2 else [cached]
    samples={key:[t for _,t,s,_ in window["events"] if s==key] for key in expected}
    assert all(len(r)==48 for r in samples.values())
    assert all(s!="encode_prefill_o_vector" and (ordinal<=2 or s!="_regroup")
               for _,_,s,_ in window["events"])
    return dict(window,events=[[start,t,"encode_prefill_o_vector" if s==cached else s,end]
                               for start,t,s,end in window["events"]]),samples


def analyze(path,custom,moves=False):
    raw=path.read_bytes()
    doc=json.loads(raw)
    w=doc["windows"]
    captured=doc["metadata"].get("live_decode")
    ns=Counter()
    sums=Counter()
    ctx=doc["metadata"]["rows"][-1]["ctx"]
    assert ctx in (8192,16384,24576,32768)
    chunks=ctx//8192
    assert set(w)=={f"P{k+1}" for k in range(chunks)}|{f"D{k:03d}" for k in range(1,128)}
    report=dict(file_sha256=sha256(raw).hexdigest(),ms={},ctx=ctx,board=doc["metadata"]["board"])
    if custom:
        report.update({k:doc["metadata"][k] for k in ("k640","short","decode_native_counts","live_decode") if k in doc["metadata"]})
    for stage in ("P","D"):
        c=Counter()
        detail=Counter()
        elapsed=0
        n=0
        for k,x in w.items():
            if not k.startswith(stage):
                continue
            if custom and stage=="D":
                x,counts,busy=measured_roles(x,captured,bool(doc["metadata"].get("decode_native_counts")))
                ns.update(counts)
                sums.update(busy)
            if moves and stage=="P":
                from score_lengths import move_counts
                kind="prefix-live-io" if moves is True else moves
                assert custom and doc["metadata"]["rows"][-1]["input_moves"]==move_counts(kind,chunks)
                x,samples=input_aliases(x,int(k[1:]))
                report.setdefault("moves_us",{})[k]=samples
            layer_times=[]
            p=research(k,x) if custom else official(x,stage=="D",layer_times)
            if not custom:
                assert len(layer_times)==48 and abs(sum(layer_times)*.001-p["attention"])<1.e-5
            if custom:
                breakdown=pa.phase(k,x)["ms"]
                detail.update(breakdown)
                if stage=="P":
                    report.setdefault("by_block",{})[k]=inspect_prefill(x,breakdown,p["attention"])
            else:
                detail.update(p)
                if stage=="P":
                    report.setdefault("by_block",{})[k]=dict(wall_ms=x["period_us"]*.001,
                        ms=p,attention_ms=p["attention"],per_layer_attention_us=layer_times)
            assert abs(sum(p.values())*1000-sum(y[1] for y in x["events"]))<.01
            c.update(p)
            elapsed+=x["period_us"]*.001
            n+=1
        assert n==(chunks if stage=="P" else 127)
        total=sum(c.values())
        assert 0<total<=elapsed+.001
        report["ms"][stage]=dict(events=c,detailed=detail,covered=total,uncovered=elapsed-total,wall=elapsed,n=n)
    if custom:
        report["decode_device"]=dict(calls=ns,ms=sums,live=captured)
        for key in ("_count_native","encode_groups","active_words","active_groups","visits_index_add","visits_other"):
            if key in ns:
                # phase_attribution keeps once-per-request graph operations in Other.
                x=report["ms"]["D"]
                for table in ("events","detailed"):
                    series=x[table]
                    series["other"]-=sums[key]
                    out="attention" if table=="events" else key
                    series[out]=series.get(out,0.)+sums[key]
                    assert series["other"]>=0
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("files",nargs="+")
    args=parser.parse_args()
    report={}
    for s in args.files:
        name,source=s.split("=",1)
        report[name]=analyze(Path(source),name!="w8a8",name if name in ("prefix-live-io","prefix-live-local") else False)
        for k,x in report[name]["ms"].items():
            print(name,k,round(x["wall"],2),round(x["uncovered"],2),{f:round(t,2) for f,t in x["events"].items()})
    args.output.write_bytes((json.dumps(report,indent=2,allow_nan=False)+"\n").encode())
