"""Development only. Cross two validated Prefill schedules on one Decode graph.

The original case table, graph slots, weight bank and encoder remain fixed.
The two low bits denote which projection comes from the second proof.
"""
from hashlib import sha256
import json
from pathlib import Path

ARM="p_duet+cross"
FIELDS=("gate","down","encode")


def masks(fields):
    assert fields in (["gate"],["down"],["gate","down"],["encode"])
    if len(fields)==1: return (0,1<<FIELDS.index(fields[0]))
    return (0,1,2,3)


def sequence(i,policies):
    """Williams square and its mirror. Two visits per prompt per setting."""
    assert 0<=i<16 and len(policies) in (2,4)
    seed=(0,1) if len(policies)==2 else (0,1,3,2)
    first=[policies[(k+i)%len(seed)] for k in seed]
    return first+first[::-1]


def control(a,b,digest):
    from ffn_recipe import validate_grid,own_proof
    assert len(digest)==64
    for field in ("ref","study","contracts","bus","device","index","arms","reference",
                  "libraries","norm","selection_edge","inverse","rounding"):
        assert a[field]==b[field],field
    assert a.get("wave_budget")==b.get("wave_budget")
    for lab in (a,b):
        if "wave_budget" in lab:
            from ffn_budget import prove
            prove(lab["wave_budget"],lab["binaries"]["p_duet"],lab["norm"])
            assert set(lab["wave_budget_calls"])=={"post","joint","encode"}
            assert all(x>0 for x in lab["wave_budget_calls"].values())
        assert lab["verified"] and lab["arms"][-1]=="p_duet"
        assert [t["site"] for t in lab["tests"]]==[0,60,120,191]
        bins=lab["binaries"]
        assert bins["s296"]==lab["reference"] and bins["p_u1"]==bins["p_top8"]
        assert bins["p_top8"]==a["binaries"]["p_top8"]
        validate_grid("p_duet",lab)
        own_proof("p_duet",{"kernels":{"pack4_kn":bins["s296"]["gate"]}},
                  bins["s296"],bins["p_duet"])
        for t in lab["tests"]:
            assert t["timed_output_exact"] and (t["site"]==191 or t["norm_boundary"]["exact"])
            for key in ("p_top8","p_issue","p_duet"):
                check=t["checks"][key]
                assert check["ok"] and check["exact"] and check["gate_bits"]==65536*768
    x,y=[v["binaries"]["p_duet"] for v in (a,b)]
    changed=[k for k in FIELDS if x[k]!=y[k]]
    assert x.keys()==y.keys() and set(changed)=={k for k in x if x[k]!=y[k]}
    for k in ("gate","down"):
        assert (k in changed)==(a[k+"_issue"]["code"]!=b[k+"_issue"]["code"])
    if "encode" in changed:
        from ffn_encoder_live import valid
        valid(x["encode"],y["encode"])
    masks(changed)
    return dict(sha256=digest,gate_issue=b["gate_issue"],down_issue=b["down_issue"],
                changed=changed,binaries={k+"+cross":b["binaries"][k] for k in ("p_top8","p_issue","p_duet")})


def allowed(plan):
    assert plan["task"]=="natural" and plan["audit_dev"] and plan["arms"]==["s296",ARM]
    assert plan["decode_pair"]=="rgt" and plan["packed_decode"]==164 and plan["pool_pairs"]==1
    assert not any(plan.get(k) for k in ("standalone","panel","issue_serving","candidate_first",
                  "value_audit","factorial_product","device_crossover","replica_checkout","selection_lock"))
    return masks(plan["comparison"]["changed"])


def recipe(plan,mask):
    """Retain both proof references for mixed corners. Never mutate the live plan."""
    assert mask in allowed(plan)
    c=plan["comparison"]
    p=plan["proof"]
    sources=[(c if mask>>i&1 else p) for i in range(3)]
    linked={k:t["binaries"][ARM][k] for k,t in zip(FIELDS,sources)}
    images=dict(p["binaries"][ARM],**linked)
    sha=sha256(("/".join(t["sha256"] for t in sources)).encode("ascii")).hexdigest()
    return dict(plan,proof=dict(p,sha256=sha,binaries={**p["binaries"],ARM:images}))


def target(plan,second):
    if not second: return plan,Path(".")
    allowed(plan)
    c=plan["comparison"]
    return dict(plan,gate_issue=c["gate_issue"],down_issue=c["down_issue"]),Path("comparison")


def choose(mask):
    # Worker process, outside of the timed request. The worker only sees a
    # choice of previously staged programs, never a file name from the RPC.
    import ffn_issue_live,ffn_duet_live,ffn_encoder_live,ffn_live
    assert ffn_live._ACTIVE is None and type(mask) is int
    plan=json.loads(Path("ffn-plan.json").read_bytes())
    assert mask in allowed(plan)
    ffn_issue_live._second=bool(mask&1)
    ffn_duet_live._second=bool(mask&2)
    ffn_encoder_live._second=bool(mask&4)
    return [ffn_issue_live._second,ffn_duet_live._second,ffn_encoder_live._second]
