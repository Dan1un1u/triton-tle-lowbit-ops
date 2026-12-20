"""Fixed combinations of measured one-factor probes for the selected kernel."""

CASES = {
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
