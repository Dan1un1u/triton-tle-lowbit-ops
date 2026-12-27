"""Shared integer Gate layout across Prefill and Decode. Pure Python."""
LAYOUTS = {"pweight":(1536,64), "palign":(1536,64), "p128n":(128,64),
           "p16n":(16,64), "p128k":(128,128), "p256k":(128,256)}
# The two direct-[K,N] lowering variants share the byte-for-byte
# p16n resident storage. Dispatch and ISA identities remain distinct.
ALIASES = {"pack_kn":"p16n","pack4_kn":"p16n"}
LAYOUTS.update({k:LAYOUTS[v] for k,v in ALIASES.items()})


def storage(name):
    return ALIASES.get(name,name)


MV_MODE = {41:"pweight",42:"p128n",43:"p16n",44:"p128k",45:"p256k"}
MV_MODE.update({k+delta:v for k,v in list(MV_MODE.items()) for delta in (10,20,30)
                if delta!=30 or LAYOUTS[v][1]<=128})


def validate(mode, dataflow):
    names=(dataflow or "").split("/")[2:]
    panels=[n for n in names if n in LAYOUTS]
    if mode is not None and mode>=40:
        if (mode not in MV_MODE or len(names)!=1 or names[0] not in LAYOUTS or
                storage(names[0])!=MV_MODE[mode]):
            raise ValueError("Gate storage must match the captured Decode kernel")
        return names[0]
    if panels:
        raise ValueError("A panel Prefill cannot use the row-major Decode path")
    return None


def verify_live(view, calls, expected):
    if not view or view["arm"]!=storage(expected):
        raise ValueError("Incorrect Gate/Up weight layout")
    if tuple(view["panel"])!=LAYOUTS[expected] or view["inverse_exact"]!=48:
        raise ValueError("Some packed layers were not audited")
    if view["resident_bytes"]!=48*128*1536*2048 or view["captures"]!=48:
        raise ValueError("Missing a physical Gate/Up layer")
    if calls!={expected:192}:
        raise ValueError("Incomplete Prefill panel coverage")
