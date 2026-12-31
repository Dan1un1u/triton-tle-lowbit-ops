"""M182. Bind the Decode product producer AND consumer to their actual proof.

A product is defined in the first 768 BF16 cells at pitch 1536. The other
768 are uninitialized and must not be read. Selecting just one endpoint or
using a compact-panel proof for the original 10/64 pair is forbidden.
"""
from hashlib import sha256
import json

MODES={160:"forward",164:"forward_p",168:"forward_w"}
FIELDS=["projected","ids","prob","out","codes","scale","full_chain","unlogged"]
GRAPH_ORDER=("product","prior","prior","product")


def capture_slots(prior_first):
    """Physical capture order. Replay still uses semantic slots 1/4 vs 2/3."""
    return [0,2,1,4,3] if prior_first else [0,1,2,3,4]


def digest(f):
    return sha256(f.read_bytes()).hexdigest()


def bind_product(q,r,mode,layout,identity):
    assert mode in MODES and layout==60 and q["verified"] and q["sites"]==508
    key=MODES[mode]
    assert q["comparison"]==FIELDS
    assert q["study"]==r["study"]==identity
    assert all(q[k]==r[k] for k in ("ref","contracts","index","bus"))
    assert set(q["libraries"])=={"ffn_rank","ffn_tail","ffn_product"}
    assert {k:q["libraries"][k] for k in ("ffn_rank","ffn_tail")}==r["libraries"]
    assert q["producer_modes"][key]==[13,mode] and q["producer_modes"]["control"]==[10,64]
    assert all(q["checks"][c]==[0]*len(FIELDS) for c in (key,"control"))
    assert q["route_width"]==8 and q["consumers"]==128
    assert q["product_layout"]==dict(pitch=1536,width=768,down_panel=60,dtype="BF16")
    assert all(q["reference"][i][1]<.01 for i in ("out","encoded"))
    return dict(mode=mode,layers_steps=q["sites"],checks=[q["checks"][key][i] for i in (3,4,5,7)],
                chain_mismatch=q["checks"][key][6],gate=13,layout=q["product_layout"],
                all_checks=q["checks"][key],reference=q["reference"],library=q["libraries"]["ffn_product"])


def attach(plan,td,r,mirror):
    mode=plan["packed_decode"]
    path=td/"ffn-handoff.json"
    q=json.loads(path.read_bytes())
    assert plan["decode_pair"]=="rgt"
    proof_source=plan["study"]["source"]
    if plan.get("dev_crossover"):
        # The host-side diagnostic driver has a new commit. Validate the two
        # proofs against the already verified locked checkout that produced
        # BOTH objects. Keep the real driver commit in the run receipt.
        assert not (plan.get("issue_serving") or plan.get("panel") or mirror)
        assert plan["audit_dev"] and mode==164 and plan["arms"]==["s296","p_duet+cross"]
        proof_source=plan["dev_crossover"]["commit"]
        assert plan["overlay"]==r["contracts"]
    c=bind_product(q,r,mode,60,proof_source)
    c["sha256"]=digest(path)
    plan["decode_checked"]["compact"]=c
    plan["proof"]["libraries"]["ffn_product"]=c["library"]
    if mirror:
        old=q["prior_compact"]
        assert (old["gate"],old["tail"])==(10,64) and old["bus"]==q["bus"]
        assert old["commit"]=="1a2ac052273b7897558ca06e9ef1e9d99ebf0506"
        assert set(old["libraries"])=={"ffn_rank","ffn_tail"}
        assert q["producer_modes"]["prior"]==[-1,64] and q["checks"]["prior"]==[0]*len(FIELDS)
        for name,h in old["libraries"].items():
            assert digest(td/("prior_"+name+".so"))==h
        plan["mirror_product"]=old


def gate_record(compact):
    assert compact["mode"] in MODES and compact["gate"]==13 and compact["all_checks"]==[0]*len(FIELDS)
    assert compact["layout"]==dict(pitch=1536,width=768,down_panel=60,dtype="BF16")
    return dict(symbol="selected_mv",layout=87,kernel_mode=13,library=compact["library"],
                writes="BF16 product",width=768,pitch=1536)


def load_candidate(compact,signature):
    from ffn_native import library
    lib,sig=library("ffn_product")
    assert sig==compact["library"]
    fn=lib.ffn_product
    fn.argtypes,fn.restype=signature.argtypes,signature.restype
    return fn


def load_prior(registration,name,signature):
    import ctypes
    from pathlib import Path
    f=Path("prior_"+name+".so")
    assert digest(f)==registration["libraries"][name]
    fn=getattr(ctypes.CDLL(str(f.resolve())),name)
    fn.argtypes,fn.restype=signature.argtypes,signature.restype
    return fn
