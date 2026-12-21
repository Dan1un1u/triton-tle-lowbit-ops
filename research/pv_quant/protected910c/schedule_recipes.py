"""Fixed combinations of measured one-factor probes for the selected kernel."""

CASES = {
    "mix_even": ("balance_heads3", "mergecols"),
    "mix_plus": ("balance_heads3", "mergecols", "co64_bc128"),
    "mix_solo": ("mergecols", "co64_bc128"),
    "mix_exp": ("balance_heads3", "mergecols", "co64_bc128", "exp64"),
    "mix_band": ("balance_heads3", "mergecols", "stripe"),
    "mix_tide": ("balance_heads3", "mergecols", "co64_bc128", "stripe"),
    "mix_drip": ("balance_heads3", "mergecols", "co64_bc128", "burst4"),
    "mix_skew": ("co64_bc128",),
    "mix_asym": ("co128", "bc32"),
    "mix_short": ("co64", "bc32"),
    "mix_far": ("co128", "bc384"),
    "mix_local": ("ubstripe",),
    "mix_qk": ("qstripe",),
    "mix_pv": ("pstripe",),
    "mix_both": ("stripe",),
    "mix_four": ("burst4",),
}

# Row count, column-first issue, optional overlay selected in CASES.
BATCHES = {
    "batch_plus2": (2, False, "mix_plus"),
    "batch_plus6": (6, False, "mix_plus"),
    "batch_even2": (2, False, "mix_even"),
    "batch_even6": (6, False, "mix_even"),
    "batch_tide2": (2, False, "mix_tide"),
    "batch_tide6": (6, False, "mix_tide"),
    "batch_band2": (2, False, "mix_band"),
    "batch_band6": (6, False, "mix_band"),
    "batch_drip2": (2, False, "mix_drip"),
    "batch_drip6": (6, False, "mix_drip"),
    "batch3": (3, False, None),
    "batch5": (5, False, None),
    "batch7": (7, False, None),
    "batch8": (8, False, None),
    "batch16": (16, False, None),
    "batch_even4": (4, False, "mix_even"),
    "batch_even8": (8, False, "mix_even"),
    "batch_plus4": (4, False, "mix_plus"),
    "batch_plus8": (8, False, "mix_plus"),
    "batch_solo8": (8, False, "mix_solo"),
    "batch_exp8": (8, False, "mix_exp"),
    "batch_band8": (8, False, "mix_band"),
    "batch_tide4": (4, False, "mix_tide"),
    "batch_tide8": (8, False, "mix_tide"),
    "batch_drip8": (8, False, "mix_drip"),
    "batch_skew8": (8, False, "mix_skew"),
    "batch_skew4": (4, False, "mix_skew"),
    "batch_skew6": (6, False, "mix_skew"),
    "batch_asym8": (8, False, "mix_asym"),
    "batch_short8": (8, False, "mix_short"),
    "batch_far8": (8, False, "mix_far"),
    "batch1": (1, False, None),
    "batch2": (2, False, None),
    "batch4": (4, False, None),
    "batch6": (6, False, None),
    "batch10": (10, False, None),
    "batch12": (12, False, None),
    "batch4c": (4, True, None),
    "batch8c": (8, True, None),
}


# Derive four 128-lane issues from evenly interleaved 16-value blocks.
STRIDES = {
    f"stride{step}_{suffix.lstrip('_')}": (f"batch{suffix}", step)
    for step in (2, 4)
    for suffix in ("4", "8", "16", "_skew8", "_plus8")
} | {
    "stride4_even2": ("batch_even2", 4),
    "stride4_even4": ("batch_even4", 4),
    "stride4_even6": ("batch_even6", 4),
    "stride4_even8": ("batch_even8", 4),
    "stride2_even2": ("batch_even2", 2),
    "stride2_even4": ("batch_even4", 2),
    "stride2_even6": ("batch_even6", 2),
    "stride2_plus2": ("batch_plus2", 2),
    "stride2_plus4": ("batch_plus4", 2),
    "stride2_plus6": ("batch_plus6", 2),
    "stride4_plus2": ("batch_plus2", 4),
    "stride4_plus4": ("batch_plus4", 4),
    "stride4_plus6": ("batch_plus6", 4),
}


# Parent, bytes reserved before the running scale ring, before the numerator.
# Each displacement is measured back from the end of the original layout.
# The 256-byte row sums move into the query staging hole for this screen.
PLACEMENT_OFFSETS = {
    "ref": (0, 0),
    "p32": (32, 0),
    "p64": (64, 0),
    "p96": (96, 0),
    "p128": (128, 0),
    "p160": (160, 0),
    "p192": (192, 0),
    "p224": (224, 0),
    "p256": (256, 0),
    "a64": (64, 64),
    "a128": (128, 128),
    "a192": (192, 192),
    "a256": (256, 256),
    "d64": (128, 64),
    "d128": (256, 128),
}

PLACEMENTS = {
    f"place_{stream}_{setting}": (parent, step, num)
    for stream, parent in (("n", "batch_plus8"), ("w", "batch_tide8"))
    for setting, (step, num) in PLACEMENT_OFFSETS.items()
}

# Move the cast forward, restore the factor of two at output, interleave
# the second threshold addition with the independent FP16 half-scaling.
MASS_STUDY = {
    f"denom_{tag}_{variation}": (base, early, defer, split)
    for tag, base in (("n", "batch_plus8"), ("w", "mix_tide"), ("e", "batch_even6"))
    for variation, early, defer, split in (
        ("first", True, False, False),
        ("half", False, True, False),
        ("both", True, True, False),
        ("mix", False, False, True),
        ("all", True, True, True),
    )
    if not (tag == "w" and split)
}
