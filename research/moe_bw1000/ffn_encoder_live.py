"""M235. Admit the guarded full-row M222 encoding on qualified hardware only.

A source match is insufficient. Require the input ABI, the exact machine
program and the exhaustively tested code and scale grid. No unguarded path
is admitted. This module and the offline checks can load without torch.
"""
from functools import lru_cache
import json
from pathlib import Path

BASE=dict(sha256="d3a3085a3223763e96481a51238c3d28ae90d39d12d50d4cdef20f4d86f087c7",
          size=11112,vgprs=131,spills=0)
NEW=dict(sha256="5ce50da8f9e41f69ad2d8b7eb710a1297c4d136a9e69adb5401bb9374f3634ba",
         size=12360,vgprs=145,spills=0)
TEXT="b72778b47cbdae4c7a64a0190b6934b6a83addaaf3de1e558363232145d1108b"
_lab=False
_second=False


def valid(old,new):
    assert old==BASE and new==NEW


def require_audit(actual,ref):
    keys=["gate","down"]
    extra={}
    if actual["binaries"]["encode"]!=ref["encode"]:
        assert actual["arm"]=="p_duet+cross"
        valid(ref["encode"],actual["binaries"]["encode"])
        keys.append("encode")
        extra=dict(encode_elements=192*65536*768,scale_elements=192*65536)
    assert actual["verified"]==dict(launches=192,untimed=True,
        route_elements=192*65536,gate_elements=192*65536*768,down_elements=192*65536*2048,
        bit_differences=0,reference={k:ref[k] for k in keys},**extra)


def validate(r):
    from ffn_step_proof import prove
    q=r["encoding"]
    a=q["arithmetic"]
    assert q["name"]=="guarded" and q["text"]==TEXT and q["program"]==NEW
    assert all(a[k]==v for k,v in prove().items())
    assert a["signed_pairs"]==72611328 and a["zero_rows"]==5120
    assert not a["differences"] and a["guard_fallback_ctas"]==2048
    valid(r["binaries"]["p_issue"]["encode"],r["binaries"]["p_duet"]["encode"])


def lab(report):
    global _lab
    from ffn_step_device import grid
    from ffn_compiler_ab import code_hash
    from moe_next import binary_id
    assert not _lab and report["arms"][-1]=="p_duet"
    tmp,ptr={},{}
    grid(tmp,ptr)
    obj=ptr["guarded"]
    assert code_hash(obj.asm["hsaco"])==TEXT
    valid(binary_id(ptr["encode"]),binary_id(obj))
    report["encoding"]=dict(name="guarded",text=TEXT,program=NEW,arithmetic=tmp["arithmetic"])
    _lab=True


@lru_cache(maxsize=2)
def _flag(second):
    if _lab:
        assert not second
        return True
    plan=json.loads(Path("ffn-plan.json").read_bytes())
    if plan["task"]=="lab":
        assert not second
        return False
    p=plan["comparison"] if second else plan["proof"]
    record=p["binaries"]["p_duet+cross"]["encode"]
    assert record in (BASE,NEW)
    return record==NEW


def enabled(arm):
    return arm=="p_duet" and _flag(_second)


def encode(h,arm,store=None):
    if not enabled(arm):
        from ffn_ops import encode as original
        return original(h,store)
    from ffn_step_device import coded
    ptr={} if store is not None else None
    y=coded(h,"guarded",ptr)
    if store is not None: store["encode"]=ptr["guarded"]
    return y
