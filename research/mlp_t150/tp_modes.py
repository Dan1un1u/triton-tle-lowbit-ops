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
OPTIONS = ("none", *BASIC, *BITPLANE, *FLOAT, STRIPED, NINE, *SEQUENCE)


def control(codec):
    # Keep the reference on the locked E2M7/32 path when it is the parent.
    return "e2g32" if codec in (STRIPED, NINE) or codec in SEQUENCE else "none"
