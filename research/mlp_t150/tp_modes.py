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
OPTIONS = ("none", *BASIC, *BITPLANE, *FLOAT, STRIPED, NINE)


def control(codec):
    # Two late variants isolate a single change relative to the locked E2M7/32.
    return "e2g32" if codec in (STRIPED, NINE) else "none"
