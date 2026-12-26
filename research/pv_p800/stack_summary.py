"""Audit all four chunks. Count payload from instructions separately from bus traffic.

Limited to the untransposed 224-pair, V-expanded-to-160 layout with one
admission interval per KV head (no P local arbitration). Zero controls and
per-quarter-head transposed schedules cannot silently inherit this estimate.
"""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path


def tasks(ctx):
    # From mixed_stripe_grid._task_order(...,224,512). Only the membership
    # matters here. The first 14 windows each have 16 pairs.
    assert ctx in (24576,32768)
    rank=sorted(range(256),key=lambda p:((ctx-8192+p//16*512+(p%4)*128)//512+1,p//16,p%4))
    paired=set(rank[:224])
    assert paired==set(range(224))
    for p in range(256):
        w=p//16
        history=ctx-8192+w*512
        head=(p//4)%4
        for i in range(1 if p in paired else 2):
            count=2 if p in paired else 1
            yield history,head,512*count,64*(2*(p%4)+i+count)


def traffic(ctx,record,controls,policy):
    """Bytes requested before suppression by caches; excludes repair traffic."""
    assert not record.get("head_layout") and not record.get("admission")
    assert len(controls)==4 and all(int(v)==v and 0<=v<2**24 for v in controls)
    n_mixed=n_float=row_i=rows=covered=0
    for history,h,q,tail in tasks(ctx):
        start=1
        cap=int(controls[h])
        if policy>=16:
            word=(cap>>(12 if ctx==32768 else 0))&4095
            start+=word//64
            cap=word%64
        assert cap==record["per_q_head"][8*h]
        assert all(x==cap for x in record["per_q_head"][8*h:8*h+8])
        assert (start+cap)*640<=history
        n_mixed+=cap*640*q
        n_float+=(history+tail-cap*640)*q
        row_i+=cap*640
        rows+=history+tail
        covered+=q
    assert covered==32*8192 and n_mixed==record["scheduled"]
    assert abs(n_mixed/record["total"]-record["fraction_before_repairs"])<1.e-12
    assert abs(record["surviving"]/record["total"]-record["fraction_after_repairs"])<1.e-12
    return dict(visible_pairs=record["total"],issued_p_elements=n_float+n_mixed,
                integer_pairs=n_mixed,surviving_pairs=record["surviving"],
                gm_v_read_bytes=rows*320,gm_v_read_change=0,
                v_s8_input_rows=row_i,v_staging_write_bytes_saved=row_i*160,
                p_dmao_read_bytes=n_mixed*2,p_dmao_write_bytes=n_mixed,
                p_ds_payload_bytes_saved=n_mixed,
                extra_int32_partial_gm_bytes=0)


def check(source,verified):
    ref=json.loads(verified.read_bytes())
    assert ref["formal"]["k640"]==ref["binary"]
    d=json.loads(source.read_bytes())
    assert (d["first"],d["last"])==(0,192) and set(map(int,d["rows"]))==set(range(192))
    assert d["k640"]==ref["binary"] and d["early"]==ref["formal"]["early_sha"]
    route=ref["formal"]["pv_dispatch"]
    assert route["policy"] in (9,13,15,16,18,20,21,25,26,27,28,29,30,31,32)
    measured={}
    for s,r in d["rows"].items():
        idx=int(s)
        assert r["checked_values"]==33554432
        assert 0.<=r["l2"]<.01 and 0.<=r["max_head_l2"]<.01
        assert 0<=r["surviving"]<=r["scheduled"]<=r["total"]
        if idx<96:
            assert not r["scheduled"]
        else:
            assert len(r["algorithm_head_l2"])==32
            assert math.isfinite(r["algorithm_l2"])
            assert all(math.isfinite(v) for v in r["algorithm_head_l2"])
        # Store no tensors. Individual per-head values are absolute relative
        # errors against the corresponding head, with no cross-head scaling.
        measured[idx]={k:r[k] for k in ("source","repairs","l2","max_head_l2","total","scheduled","surviving")}
        if idx>=96:
            measured[idx].update(algorithm_l2=r["algorithm_l2"],
                worst_head_algorithm_l2=max(r["algorithm_head_l2"]))
    payload={}
    for ctx in (24576,32768):
        rows=[d["rows"][str((ctx//8192-1)*48+i)] for i in range(48)]
        if not all("per_q_head" in r for r in rows):
            continue
        summaries=[traffic(ctx,r,route["per_layer"][l],route["policy"]) for l,r in enumerate(rows)]
        payload[ctx]={k:sum(s[k] for s in summaries) for k in summaries[0]}
    out=dict(board=ref["board"],policy=route["policy"],early=d["early"],k640=d["k640"],
        source=sha256(source.read_bytes()).hexdigest(),plan=d["plan"],totals=d["blocks"],calls=measured,
        requested_payload=payload,values_checked=sum(r["checked_values"] for r in d["rows"].values()),
        above1=[k for k,r in measured.items() if r.get("algorithm_l2",0)>=.01],
        maximum_head_pv=max(r.get("worst_head_algorithm_l2",0) for r in measured.values()))
    print("Stack",out["policy"],out["values_checked"],out["above1"],out["maximum_head_pv"])
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("names",nargs="+")
    a=p.parse_args()
    summary={name:check(a.root/name/"stack.json",a.root/name/"verified.json") for name in a.names}
    a.out.write_bytes((json.dumps(summary,separators=(",",":"),allow_nan=False)+"\n").encode())
