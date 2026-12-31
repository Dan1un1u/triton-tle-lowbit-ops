"""Scheduling only. One physical plane is the original 512-column TP view."""


def parse(text):
    phase,sep,shape=text.partition(":")
    try:
        pieces=[int(x) for x in shape.split(",")] if sep else [1]*4
    except ValueError as error:
        raise ValueError("use late or ahead, e.g. ahead:2,1,1") from error
    if phase not in ("late","ahead") or sum(pieces)!=4 or any(x not in (1,2) for x in pieces):
        raise ValueError("cover four original planes in groups of one or two")
    return dict(ahead=phase=="ahead",planes=pieces)


def select(plan,arm):
    if arm==plan["candidate"]:
        return plan.get("mixed_down",{}).get("policy")
    if arm=="parent" and plan.get("comparison")=="policy_only":
        return plan["down_control"]["policy"]
    return None


def describe(spec):
    """Each requested column width must be bound to the right binary and the same restore."""
    pieces=spec["policy"]["planes"]
    settings=spec["settings"]
    if (spec["parts"]!=4 or type(spec["policy"]["ahead"]) is not bool or
            sum(pieces)!=4 or any(type(v) is not int or v not in (1,2) for v in pieces) or
            settings.get("weight_layout")!="nz-bulk" or settings.get("paired")!="reuse"):
        raise ValueError("invalid NZ policy")
    widths=[512*v for v in pieces]
    expected=[]
    for width in dict.fromkeys(widths):
        if width not in settings["widths"]:
            raise ValueError("missing width")
        current=spec["width_binaries"][str(width)]
        obj=dict(width=width,down=current,restore=spec["restore"],weight_layout="nz-bulk")
        if width!=512:
            if settings.get("output_planes")!=512:
                raise ValueError("1024 columns require the two-plane output")
            obj["output_planes"]=512
        expected.append(obj)
    if (expected[0]["down"]!=spec["binary"] or
            len(set(x["down"] for x in expected))!=len(expected)):
        raise ValueError("active recipe identity")
    return expected


PLANES=("fill","front8","front16","back8","back16")


def plane_spec(mode,objects):
    if mode not in PLANES:
        raise ValueError("unknown way to recycle the integer plane")
    spec=dict(mode=mode,bytes=32768*512*4,reuse_after=3)
    if mode!="fill":
        binary=objects.get("moe_reclaim.o")
        if not binary:
            raise ValueError("compile with MOE_BUILD_PLANE=1")
        spec.update(symbol="moe_reclaim_"+mode,binary=binary)
    return spec


def validate_plane(spec,record,n):
    actual=record.get("scratch")
    choice=spec.get("plane")
    if choice is None:
        if actual is not None:
            raise ValueError("unplanned scratch reuse")
        return
    if (spec["policy"]!=parse("late") or spec["settings"].get("widths")!=[512]
            or choice!=plane_spec(choice["mode"],{"moe_reclaim.o":choice.get("binary")})):
        raise ValueError("one-plane timing or identity changed")
    audit=record["fold"]["exact"]
    if audit not in (0,n):
        raise ValueError("incomplete plane audit")
    if actual!=dict(choice,allocations_checked=audit,views_checked=4*audit,
                    zero_checks=3*audit if choice["mode"]!="fill" else 0):
        raise ValueError("incorrect INT32 lifetime or unverified BF16 handoff")


def validate(spec,record,n):
    validate_plane(spec,record,n)
    parts=[]
    begin=0
    settings=spec["policy"]
    for count in settings["planes"]:
        parts.append([begin,count*512])
        begin+=count*512
    if (n<=0 or record["layers"]!=n or record["mode"]!="overlap" or not record["packed"] or
            record["additional_weights"] or [list(x) for x in record["parts"]]!=parts or
            record["objects"]!=describe(spec) or record["complete"]!=record["collectives"] or
            record["complete"]!=n*len(parts) or record["early_layers"]!=n*int(settings["ahead"]) or
            record["per_width"]!={str(w):n*sum(p[1]==w for p in parts) for w in {p[1] for p in parts}}):
        raise ValueError("incorrect Down scheduling, clock or coverage")
    return True

def producer_swap(left,right,*,blocked=False):
    """Validate a single changed compiled stage under the same direct policy.

    Row-major activation loads may change independently. To change the ABI
    the caller must explicitly stage a paired Vector. Do not infer compatibility
    from an equal tensor size or a matching group count.
    """
    if (left["manifest"]==right["manifest"] or left["binary"]==right["binary"] or
            left["policy"]!=right["policy"] or left["parts"]!=right["parts"] or
            left["restore"]!=right["restore"]):
        raise ValueError("expected distinct objects under identical schedules")
    a,b=(s["settings"].copy() for s in (left,right))
    for spec,settings in zip((left,right),(a,b)):
        describe(spec)
        if settings.get("load_mode","").startswith("tiles")!=(blocked and spec is right):
            raise ValueError("blocked activations require a matched producer")
    keys=[k for k in ("load_mode","issue_mode") if a.get(k)!=b.get(k)]
    if len(keys)!=1:
        raise ValueError("vary exactly one load or store family")
    key=keys[0]
    for cfg in (a,b):
        cfg.pop(key,None)
    if a!=b or a["widths"]!=[512] or not a["piped_store"] or left["policy"]["planes"]!=[1]*4:
        raise ValueError("keep the same width, timing policy, weights and ABI")
    if blocked:
        if key!="load_mode" or "load_mode" in left["settings"] or "issue_mode" in a:
            raise ValueError("need the original NZ consumer and only its tiled alternative")
        return "routed_layout"
    return key


def activation_spec(plan,arm):
    """Only the selected candidate consumes the blocked byte representation."""
    if arm==plan["candidate"] and plan.get("layout"):
        return plan["layout"]
    return plan["activation"]


def sample_view(state,layer,q,s):
    """Decode a physical layout solely for the archived logical-row CPU audit."""
    if state is None or "blocked_hits" not in state:
        return q
    if state.get("blocked_input")!=(layer,q.data_ptr(),s.data_ptr()):
        raise ValueError("sampler left the current producer's buffer")
    return unpack_for_audit(q)


def unpack_for_audit(q):
    """Restore row order only for the untimed reference in the audit."""
    if tuple(q.shape)!=(262144,384) or not q.is_contiguous() or q.element_size()!=1:
        raise ValueError("unexpected activation representation")
    return q.view(8,12,32768,32).transpose(1,2).contiguous().view(262144,384)
