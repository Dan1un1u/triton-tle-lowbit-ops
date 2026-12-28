"""A294. Hold P and V bytes constant and change how the product is evaluated.

Each diagnostic is locked out of model dispatch.  The half-precision arm
converts the *same integer codes* inside each wave.  It is not the FP16-PV
reference for measuring the quality or speed of a floating-point model.
"""
from pathlib import Path
import json
import re
from pressure_bound import paired
from risk import SAME_CODES

BASE=1246
ARMS={0:BASE,512:1320,1024:1321,1536:1322}


def inspect(linked):
    rows={}
    for name,meta in linked["kernels"].items():
        params=list(map(int,re.findall("Li([0-9]+)E",name)))
        if len(params)!=10 or params[7:9]!=[0,24535201] or params[9] not in ARMS:
            continue
        arm=ARMS[params[9]]
        assert arm not in rows and params[:7]==[4,2,128,734306255,0,675430994,1185854464]
        h=meta["inner"]["histogram"]
        i=h.get("v_mmac_i32_16x16x32_i8",0)
        f=h.get("v_mmac_f32_16x16x16_f16",0)
        assert i=={1246:128,1320:192,1321:64,1322:128}[arm]
        assert f==(128 if arm==1321 else 0)
        rows[arm]=dict(int8=i,half=f,registers=meta["vgpr_count"],
            private_bytes=meta["private_segment_fixed_size"],inner=meta["inner"]["instructions"],
            pack_add=h.get("v_pk_add_f16",0),barriers=h["s_barrier"],
            wide_loads=h.get("global_load_dwordx4",0),
            buffer_io=sum(v for k,v in h.items() if k.startswith(("buffer_load","buffer_store"))))
    assert set(rows)=={BASE,*SAME_CODES}
    return rows


def study(op,code,repeat):
    assert op["verified"] and op["binary"]==code["binary"]==repeat["binary"]
    table=inspect(code)
    repeats={t["dtype"]:t for t in repeat["tests"]}
    assert set(repeats)=={"bf16","fp16"} and len(repeat["tests"])==2
    assert set(op["args"]["variants"])=={1119,BASE,*SAME_CODES}
    rows={}
    for t in op["tests"]:
        label=t["dtype"]
        assert label not in rows and t["keys"]==32768 and t["layer"]==47
        chk=repeats[label]
        assert all(chk[k]==t[k] for k in ("keys","layer","tail"))
        timing=t["time"]
        assert timing["graph_replay_verified"]
        arms=timing["variants"]
        assert arms[str(BASE)]["full_matches_ready"]
        for v in table:
            runs=chk["repeat"][str(v)]
            assert len(runs)==7 and all(r["unequal"]==r["nonfinite"]==0 for r in runs)
            if v!=BASE:
                assert arms[str(v)]["different_bits_from_1246"]==0
                assert arms[str(v)]["flags"]==arms[str(BASE)]["flags"]
            a=t["accuracy"][str(v)]
            assert a["full_matches_ready"] and 0<=a["same_l2"]<.01
        samples=timing["samples_us"]
        rows[label]=dict(median={v:[round(timing["median_us"][f"pv{v}_{phase}"],2)
                             for phase in ("main","ready","full")] for v in sorted(table)},
                       extra={v:paired(samples,(v,BASE)) for v in sorted(SAME_CODES)},
                       half_vs_extra=paired(samples,(1321,1322)))
    assert set(rows)==set(repeats)
    return table,rows


if __name__=="__main__":
    import sys
    path=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent/"next_evidence"/"a294"
    print(json.dumps(study(*(json.loads((path/f"{k}.json").read_bytes())
                             for k in ("both","linked","same_code_repeat"))),indent=2))
