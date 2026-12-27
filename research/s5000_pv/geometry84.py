"""Count useful causal PV work, not padded instructions or hardware transactions.

R44, 32K TP=1 only. Check every complete candidate dispatch against the
recorded operator identity and enumerate the page map independently.  This
is a logical audit, not a simulator of barriers or physical memory addresses.
"""
from pathlib import Path
import argparse
import hashlib
import json

from audit import read

HERE=Path(__file__).resolve().parent
DATA=HERE/"evidence"
CHUNK=8192
PAGE=64
SPAN=480
LAYERS=48
QHEADS=32
KVHEADS=4
DIM=128
PROTECTED=(4,14,45)


def locked_plan(data):
    # The plan is identical per prompt. Keep a single request's counts.
    load=lambda key: json.loads((data/(key+".json")).read_bytes())
    proof=load("proof-stage44")
    m=load("stage44-summary")["metadata"]["candidate"]
    path=data/m["file"]
    assert hashlib.sha256(path.read_bytes()).hexdigest()==proof["logs"][path.name]==m["sha256"]
    header,rows=read(path)
    assert header["protected"]==list(PROTECTED)
    assert len(rows)==m["count"]==384
    assert (m["active_fp8"],m["active_fp16"])==(135,57)
    name=m["variant"]
    flags=name.split("-")
    assert {"e4","k3","v3","twin","epi","g1x0"}<=set(flags)
    assert not {"h160","h320","hm"}&set(flags)
    assert name==proof["identity"]["variant"] and m["guard"]==proof["identity"]["guard"]
    assert load("ir44")[name]["pv"]=="e4m3"
    assert load("ir44")[name]["sha256"]==proof["identity"]["fp8"][0]
    plan={}
    for r in rows:
        p=r["worker"]["pv"]
        assert r["mode"]=="candidate" and p["variant"]==name and not p["matched"]
        assert p["calibrations"]==45 and p["hashes"]==proof["identity"]["fp8"]
        for ctx in range(CHUNK,4*CHUNK+1,CHUNK):
            mixed=tuple(p["used"].get(str(ctx),()))
            protected=tuple(p["fp_used"][str(ctx)])
            assert protected==(PROTECTED if ctx>CHUNK else tuple(range(LAYERS)))
            assert sorted(mixed+protected)==list(range(LAYERS))
            assert mixed==plan.setdefault(ctx,mixed)
    return plan,dict(evidence=path.name,sha256=m["sha256"],prompts=len(rows),variant=name)


def page_groups(ctx):
    """History consumes 5 x 32 queries per tile, tail 3 x 32. Join every 480."""
    assert ctx in (16384,24576,32768)
    assert SPAN%(5*32)==SPAN%(3*32)==CHUNK%PAGE==0
    start=ctx-CHUNK
    n=ctx//PAGE
    low_pages=set(range(1,n))
    high_pages={0}|set(range(start//PAGE,n))
    used_low=set()
    used_high=set()
    mixed=0
    fields=0
    dummies=0
    for base in range(0,CHUNK,SPAN):
        stop=min(base+SPAN,CHUNK)
        end=(start+base)//PAGE
        # Prefix page 0 is omitted from the history loop. In the tail, a
        # virtual slot immediately before 'end' retrieves that prefix instead.
        low=list(range(1,end))
        assert low and set(low)<=low_pages
        used_low.update(low)
        # K(1),V(1) .. K(end-1),V(end-2) .. K(end-1),V(end-1).
        # First V and final K are the redundant TME transactions.
        pairs=[(min(end-1,i),max(1,i-1)) for i in range(1,end+1)]
        assert [k for k,v in pairs[:-1]]==[v for k,v in pairs[1:]]==low
        assert all(k in low_pages and v in low_pages for k,v in pairs)
        dummies+=2*((stop-base+159)//160)
        # Check coverage for every single query, including the partial group.
        for q in range(base,stop):
            visible=start+q+1
            limit=(visible+PAGE-1)//PAGE
            high=[0 if slot==end-1 else slot for slot in range(end-1,limit)]
            assert set(high)<=high_pages
            assert [high[0]]+low+high[1:]==list(range(limit))
            assert PAGE*len(low)+sum(min(PAGE,visible-v*PAGE) for v in high)==visible
            used_high.update(high)
            fields+=visible
            mixed+=PAGE*len(low)
    assert used_low==set(range(1,n-1))
    assert used_high==high_pages
    return dict(visible=fields,mixed=mixed,prepared_low=len(low_pages),
                used_low=len(used_low),prepared_high=len(high_pages),
                dual_prepared=len(low_pages&high_pages),dummy_pair_members_per_qhead=dummies)


def analyze(data=DATA):
    plan,source=locked_plan(data)
    chunks=[]
    stored=set()
    for ctx,active in sorted(plan.items()):
        visible=CHUNK*(ctx-CHUNK)+CHUNK*(CHUNK+1)//2
        item=page_groups(ctx) if active else None
        assert not active or visible==item["visible"]
        pairs0=visible*LAYERS*QHEADS
        pairs8=item["mixed"]*len(active)*QHEADS if active else 0
        pages={(layer,i) for layer in active for i in range(1,ctx//PAGE)}
        assert not active or len(pages)==len(active)*item["prepared_low"]
        repeated=len(stored&pages)
        stored.update(pages)
        chunks.append(dict(context=ctx,active=len(active),valid_pairs=pairs0,fp8_pairs=pairs8,
                           valid_pv_mac=pairs0*DIM,fp8_mac=pairs8*DIM,
                           fp8_fraction=pairs8/pairs0,mixed_layer=item,v8_pages=len(pages),
                           repeated_v8_pages=repeated))
    assert sum(c["valid_pairs"] for c in chunks)==LAYERS*QHEADS*(4*CHUNK)*(4*CHUNK+1)//2
    totals={k:sum(c[k] for c in chunks) for k in
            ("valid_pairs","fp8_pairs","valid_pv_mac","fp8_mac","v8_pages","repeated_v8_pages")}
    assert totals["v8_pages"]-totals["repeated_v8_pages"]==len(stored)
    totals["fp8_fraction"]=totals["fp8_pairs"]/totals["valid_pairs"]
    pagesize=PAGE*KVHEADS*DIM
    dual_pages,={c["mixed_layer"]["dual_prepared"] for c in chunks if c["active"]}
    totals.update(repeated_v8_payload_bytes=totals["repeated_v8_pages"]*pagesize,
                  retain_after_24k_bytes=chunks[2]["v8_pages"]*pagesize,
                  dual_rows_per_mixed_block=dual_pages*PAGE)
    return dict(kind="logical coverage only",source=source,chunks=chunks,totals=totals)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Python assertions required")
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    a=parser.parse_args()
    path=DATA/"geometry84.json"
    z=analyze()
    if a.check:
        assert z==json.loads(path.read_bytes())
    else:
        path.write_bytes((json.dumps(z,indent=2)+"\n").encode())
    print(z["totals"])
