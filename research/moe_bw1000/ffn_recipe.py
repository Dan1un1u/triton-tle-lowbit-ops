"""Exact live recipes. This module also runs on a CPU-only verification host."""

# Each variant retains packed p16n weights, 128 row ownership and the S296
# row-scale contract. The gate keys are launch modes in ffn_round.gate.
# No microbenchmark sinks or naive reciprocal choices are allowed here.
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
}


def dual(arm):
    return arm in ("du35","dx35")


def packet(arm):
    return arm in ("p27","px27","pr27") or dual(arm)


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
    assert grid["rounding"]==dict(compared=65280*5,mismatch=0)
    inv=grid["inverse"]
    n=max(0,mode-1)
    obj=inv.get(n,inv.get(str(n)))
    assert obj is not None and obj["tested"]==65280 and obj["mismatch"]==0,(name,obj)


def own_proof(arm,control,reference,verified,digest=None):
    """Bind the expert proof to a verified kernel, keeping the archive intact."""
    assert control["kernels"]["pack4_kn"]==reference["gate"]
    assert verified["mix"]==reference["mix"]
    assert verified["encode"]==reference["encode"]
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
