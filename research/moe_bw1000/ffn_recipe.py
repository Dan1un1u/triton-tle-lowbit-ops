"""Exact live recipes. This module also runs on a CPU-only verification host."""

# Each variant retains packed p16n weights, 128 row ownership and the S296
# row-scale contract. The gate keys are launch modes in ffn_round.gate.
# No microbenchmark sinks or naive reciprocal choices are allowed here.
# Gate and Down independently select their minimum live M. Two-stage
# thresholds use 96 (32 then 64) as a tag, never as a tensor extent.
WRAP={
    "gw55":(True,False),
    "dw55":(False,True),
    "ww55":(True,True),
    "tr55":(True,True),
    "wg55":(True,False),
    "wd55":(False,True),
}

# Columns doubled at fixed four 16-channel expert panel pairs. Test one
# change from the M51 winner at a time. All retain the M49 Down kernel.
# M103. One logical [M,2048] input for all combinations. Change the
# projection's accumulator ownership independently of the physical pitch.
SIBLING={"dual103":1,"pad_dual103":1}
# M109. The panel identifier is the physical storage contract. It need
# not be the Decode launch mode, which can use a different lane mapping.
DW={prefix+str(width):60+j for prefix in ("d","pd")
    for j,width in enumerate((16,32,128,2048))}
# Keep the P16 K64 view fixed when changing scale loads or vector issue.
GROUPED={"p_joint":1,"p_slice":2}
GATE_PAIR={"p_g"+str(i):i for i in range(5)}
DOWN_PAIR={"p_u"+str(i):i for i in range(5)}
DOWN_PAIR["p_top8"]=DOWN_PAIR["p_u1"]
DOWN_PAIR["p_issue"]=DOWN_PAIR["p_u1"]
DOWN_PAIR["p_duet"]=DOWN_PAIR["p_u1"]
OWNER_GATE={"p_ga":0,"p_gb":1,"p_gc":2,"p_gd":3}
DOWN_PAIR.update(dict.fromkeys(OWNER_GATE,DOWN_PAIR["p_u1"]))
COL_GATE={"p_col"+str(i)+suffix:(i,direct) for i in range(4)
          for suffix,direct in (("b",False),("d",True))}
DOWN_PAIR.update(dict.fromkeys(COL_GATE,DOWN_PAIR["p_u1"]))
COL_DOWN={"p_dcol"+str(i)+suffix:(i,direct) for i in (1,2,3)
          for suffix,direct in (("b",False),("d",True))}
DW.update(dict.fromkeys(COL_DOWN,60))
OWNER_BF={"p_m128":(128,0),"p_r64":(64,1),"p_r128":(128,1),
          "p_v64":(64,2),"p_v128":(128,2)}
DW.update(dict.fromkeys((*GROUPED,*GATE_PAIR,*DOWN_PAIR,*OWNER_BF),60))
PITCH={"pitch99":2112,"pad_dual103":2112,
       **{k:2112 for k in DW if k.startswith("p")}}
WIDE={
    "wide61":(8,False,False),
    "pipe61":(8,True,False),
    "tier61":(8,False,True),
    **{k:(8,False,True) for k in SIBLING},
    **{k:(8,False,True) for k in PITCH},
    **{k:(8,False,True) for k in DW},
}


def decode_layout(kind):
    """Return the stored panel layout, including the product-forward tails."""
    if kind in (160,164,168):
        return 60
    if not 60<=kind<80:
        raise ValueError(f"unknown packed tail {kind}")
    return 60+(kind-60)%4


def physical(arms,decode=None):
    """For each engine choose at most one additional representation."""
    keys=[k.removesuffix("+cross") for k in arms if k!="s296"]
    choices={DW[k] for k in keys if k in DW}
    if len(choices)>1:
        raise ValueError("only one Down panel width per engine")
    if decode is not None:
        if len(keys)!=1 or not choices or decode_layout(decode) not in choices:
            raise ValueError("one candidate with matching Prefill and Decode Down storage required")
    return next(iter(choices),None)

SCALES={
    "seed45":(0,0),
    "seed45p":(0,0),
    "joint49":(0,0),
    **{name:(0,0) for name in WRAP},
    **{name:(0,0) for name in WIDE},
    "x45":(1,1),
    "w45":(2,2),
    "all45":(3,3),
}

SHORT={
    "g40":(64,0),
    "d40":(0,32),
    "gd40":(64,32),
    "tree40":(96,96),
    "gg40":(96,32),
    "dd40":(64,96),
    "u40":(64,16),
    "g41":(64,32),
    "d41":(64,32),
    "gd41":(64,32),
    "tt41":(96,96),
    "dt41":(64,96),
    "joint48":(64,96),
    "tier48":(96,96),
    **{arm:(64,32) for arm in SCALES},
    "joint49":(64,96),
    **{name:(64,96) for name in WIDE},
    **{name:(64,96) for name in ("tr55","wg55","wd55")},
}


def load_priority(arm,gate):
    if arm in SCALES: return arm in ("seed45p","joint49") or arm in WRAP or not gate
    if gate: return arm in ("g41","gd41","joint48","tier48")
    return arm in ("d41","gd41","tt41","dt41","joint48","tier48")


EXACT={
    "dn23":(-1,"schedule"),
    "rn23":(1,"schedule"),
    "gate26":(9,"s296"),
    "seed26":(9,"schedule"),
    "max26":(10,"schedule"),
    "p27":(9,"schedule"),
    "px27":(10,"schedule"),
    "pr27":(1,"schedule"),
    "du35":(9,"schedule"),
    "dx35":(10,"schedule"),
    **{name:(9 if name in SCALES else 10,"schedule") for name in SHORT},
}


def dual(arm):
    return arm in ("du35","dx35")


def packet(arm):
    return arm in ("p27","px27","pr27") or dual(arm) or arm in SHORT


def layout(arm,shared):
    return 3 if dual(arm) else 2 if packet(arm) else int(shared)


def descriptor(arm):
    return "owner+16/7/8" if dual(arm) else "16/7/8"


def routing(name):
    if name in EXACT: return "bucket_maps"
    return name


def validate_grid(name,grid):
    if name not in EXACT: return
    mode,_=EXACT[name]
    if mode<0: return
    if name in ("p_top8","p_issue","p_duet") and grid.get("verified"):
        if name in ("p_issue","p_duet"):
            from ffn_issue_live import validate,validate_rounding
            validate(grid["gate_issue"],grid["binaries"])
            validate_rounding(grid)
            assert all("p_issue" in t["from_logits"]["median_us"] for t in grid["tests"])
        if name=="p_duet":
            from ffn_duet_live import validate as validate_down
            validate_down(grid["down_issue"],grid["binaries"])
            if "encoding" in grid or grid["binaries"]["p_duet"]["encode"]!=grid["reference"]["encode"]:
                from ffn_encoder_live import validate as checked_encoder
                checked_encoder(grid)
            if "wave_budget" in grid:
                from ffn_budget import prove
                prove(grid["wave_budget"],grid["binaries"]["p_duet"],grid["norm"])
                assert set(grid["wave_budget_calls"])=={"post","joint","encode"}
                assert min(grid["wave_budget_calls"].values())>=3
            assert all(name in t["from_logits"]["median_us"] for t in grid["tests"])
        assert len(grid["libraries"]["ffn_top8"])==64
        assert all(t["selection_bits"]==[0]*8 and "from_logits" in t for t in grid["tests"])
        cases=grid["selection_edge"]
        assert set(cases)=={"concentrated","rotating","ties","balanced","wide"}
        assert cases["concentrated"]["maximum"]==8192
        assert cases["balanced"]["minimum"]==cases["balanced"]["maximum"]==512
        assert all(case["diff"]==[0]*8 for case in cases.values())
    assert grid["rounding"]==dict(compared=65280*5,mismatch=0)
    inv=grid["inverse"]
    n=max(0,mode-1)
    obj=inv.get(n,inv.get(str(n)))
    assert obj is not None and obj["tested"]==65280 and obj["mismatch"]==0,(name,obj)


def own_proof(arm,control,reference,verified,digest=None):
    """Bind the expert proof to a verified kernel, keeping the archive intact."""
    assert control["kernels"]["pack4_kn"]==reference["gate"]
    assert verified["mix"]==reference["mix"]
    if verified["encode"]!=reference["encode"]:
        assert arm.removesuffix("+cross")=="p_duet"
        from ffn_encoder_live import valid
        valid(reference["encode"],verified["encode"])
    assert ("rms" in verified)==(arm.removesuffix("+cross") in PITCH)
    gate,down=EXACT.get(arm.removesuffix("+cross"),(-1,"s296"))
    assert (verified["gate"]==reference["gate"])==(gate<0)
    assert (verified["down"]==reference["down"])==(down=="s296")
    if gate<0: return control
    return dict(control,sha256=digest,archived_proof=control.get("sha256"),
                kernels=dict(control["kernels"],pack4_kn=verified["gate"]))


def arm_proof(arm,control,plan):
    checked=plan["proof"]
    launch=checked["binaries"]
    return own_proof(arm,control,launch["s296"],launch[arm],checked["sha256"])
