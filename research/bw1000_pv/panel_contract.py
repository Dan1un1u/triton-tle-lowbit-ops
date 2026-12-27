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


# The joint entry ranks 128 BF16 logits and emits the same eight expert
# products in one graph node. 53 is the non-captured warmup and control.
RANK_MODES={81:1,85:5,86:6,87:7}
MV_MODE.update(dict.fromkeys(RANK_MODES,"p16n"))


def verify_rank(route, mv, control):
    """Do not attribute an elided rank node to a Triton binary."""
    assert route["captured"]==48
    mode=mv.get("modes",{}).get("gate")
    if mode in RANK_MODES:
        assert route["mode"]=="panel-rank" and route["reference"]==control
        assert route["binary"]==dict(sha256=mv["library"],mode=mode,symbol="rank_wave_mv")
        assert not mv["shadow"] and mv["captured"]["gate"]==48
    else:
        assert route["mode"]=="key" and route["binary"]==control


# Only these short-K paths consume the existing row-major resident Down
# weights. Panel-weight diagnostics must never run in the loaded model.
ROW_DOWN = ("cd_base",)


def panel_chain(names):
    if not names or names[0] not in LAYOUTS:
        return False
    if len(names) == 1:
        return True
    return len(names) == 2 and names[0] == "pack4_kn" and names[1] in ROW_DOWN


def validate(mode, dataflow):
    names=(dataflow or "").split("/")[2:]
    panels=[n for n in names if n in LAYOUTS]
    if mode is not None and mode>=40:
        if (mode not in MV_MODE or not panel_chain(names) or
                storage(names[0])!=MV_MODE[mode]):
            raise ValueError("Gate storage must match the captured Decode kernel")
        return names[0]
    if panels or any(n in ROW_DOWN for n in names):
        raise ValueError("A panel Prefill cannot use the row-major Decode path")
    return None


def verify_live(view, calls, expected, *, names=None):
    if not view or view["arm"]!=storage(expected):
        raise ValueError("Incorrect Gate/Up weight layout")
    if tuple(view["panel"])!=LAYOUTS[expected] or view["inverse_exact"]!=48:
        raise ValueError("Some packed layers were not audited")
    if view["resident_bytes"]!=48*128*1536*2048 or view["captures"]!=48:
        raise ValueError("Missing a physical Gate/Up layer")
    if names is None:
        names = [expected]
    if not panel_chain(names) or names[0]!=expected or calls!=dict.fromkeys(names,192):
        raise ValueError("Incomplete Prefill panel coverage")
