"""Per-mode contract for the optional, strictly two-rank MoE reduction."""

BASIC = {"q8g8": (9, 8), "q8g4": (9, 4), "exp512": (12, 512)}
BITPLANE = {
    "q8g8s8": (8, 8, 8),
    "q8g4s8": (8, 4, 8),
    "q9g16s8": (9, 16, 8),
    "q9g8s8": (9, 8, 8),
    "q9g16": (9, 16, 16),
    "q9g32": (9, 32, 16),
    "q10g32": (10, 32, 16),
    "q10g64": (10, 64, 16),
}
FLOAT = {
    "e1g8": (1, 8),
    "e2g16": (2, 16),
    "e2g32": (2, 32),
    "e2g64": (2, 64),
    "e3g32": (3, 32),
    "e3g512": (3, 512),
}
STRIPED = "e2g32s256"
NINE = "e2m6g32"
SEQUENCE = {f"seq{i}": i for i in (1, 4, 8, 16, 24, 32, 36, 40, 42, 44, 46, 48)}
PARTIAL = {f"seq48mix{n}": n for n in (16, 32, 48, 64, 80, 96, 112)}
CALIBRATED = {f"seq48cal{n}": n for n in (32, 48, 64, 80, 96, 112)}
WIDE_CAL = {f"seq48widecal{n}": n for n in (64, 80)}
TEXT_CAL = {f"seq48text{n}": n for n in (48, 64, 80, 96)}
WIDE_CAL.update(TEXT_CAL)
CALIBRATED.update(WIDE_CAL)
PARTIAL.update(CALIBRATED)
STAGING = {"seq48early": (5, 0), "seq48half": (6, -80), "seq48earlyhalf": (7, -80)}
WIDE_HALF = {"seq48widehalf": (6, -80), "seq48wideearly": (7, -80)}
STAGING.update(WIDE_HALF)
WIDE = {"seq48wide"} | set(WIDE_HALF) | set(WIDE_CAL)
PROTECTED = {name for name, (mode, _) in STAGING.items() if mode >= 6}
LINE = {"seq48line"} | set(STAGING) | WIDE
LINE_KERNELS = ("_strip_tx", "_strip_tail", "_strip_load")
OWNER = {"seq48tail"} | set(PARTIAL) | LINE
OWNER_KERNELS = ("_metadata", "_sizes", "_descriptors", "_own", "_extra", "_owner_gate")
WAVE = {"seq48wave"} | OWNER
WIRE = {"seq48wire"}
PIPE = {"seq48pipe"} | WAVE | WIRE
PUSH = {"seq48push", "seq48direct"} | PIPE
ROUTE = {"seq48route", "seq48direct"} | PIPE
DEFERRED = {"seq48late", "seq48latebf"} | PUSH | ROUTE
PLAIN = {"seq48bf", "seq48latebf"} | WIRE
PARENTS = {"seq48late": "seq48", "seq48bf": "seq48", "seq48latebf": "seq48late"}
PARENTS.update({name: "seq48late" for name in PUSH | ROUTE})
PARENTS["seq48direct"] = "seq48route"
PARENTS["seq48pipe"] = "seq48direct"
PARENTS["seq48wave"] = "seq48pipe"
PARENTS.update({key: "seq48wave" for key in PARTIAL})
PARENTS["seq48tail"] = "seq48wave"
PARENTS["seq48wire"] = "seq48wave"
PARENTS["seq48line"] = "seq48tail"
PARENTS.update({name: "seq48line" for name in STAGING})
PARENTS.update({name: "seq48wide" for name in WIDE})
PARENTS["seq48wide"] = "seq48line"
SEQUENCE.update({name: 48 for name in PARENTS})


def gate_policy(mode):
    if mode in WIDE:
        return 8 if mode in PARTIAL else 4
    return 3 if mode in PARTIAL else 1


# Each option keeps channel ownership, routing order and stripe boundaries.
# 8 means direct BF16 without a group header. Negative widths preserve all
# exponent bits via a sparse spill plane, one byte for each exceptional value.
COLUMN_EXP = {
    "cols3": 2,
    "cols3e3": 3,
    "cols3e4": 4,
    "cols3bf": 8,
    "cols3x4": -4,
    "cols3x3": -3,
}
COLUMNS = {name: (768, 512, 256, 64) for name in COLUMN_EXP}


def column_words(bits):
    assert bits in (2, 3, 4, 8, -3, -4)
    if bits < 0:
        return column_words(-bits) + 8192 * 2048 // 2
    if bits == 8:
        return 8192 * 2048
    return (8192 * 2048 * (8 + bits) // 8 + 8192 * 64) // 2


COLUMN_KERNELS = ("_tp_first", "_tp_step", "_tp_end", "_tp_finish")
OPTIONS = ("none", *BASIC, *BITPLANE, *FLOAT, STRIPED, NINE, *SEQUENCE, *COLUMNS)


def weight_budget(codec, full=False):
    ne = 128 if full else PARTIAL.get(codec, 128)
    return 48 * (ne * 768 * (2048 + 4) + 128 * 2048 * (384 + 4))


def expected(codec, keys):
    return {
        k: 192
        * (
            2
            if (codec in OWNER and k == "_finish_packed")
            or (codec in COLUMNS and k == "_tp_step")
            else 3
            if codec in WIRE and k == "_overlap"
            else 1
        )
        for k in keys
    }


def control(codec):
    if codec in PARENTS:
        return PARENTS[codec]
    # Keep the reference on the locked E2M7/32 path when it is the parent.
    return (
        "e2g32"
        if codec in (STRIPED, NINE) or codec in COLUMNS or codec in SEQUENCE
        else "none"
    )
