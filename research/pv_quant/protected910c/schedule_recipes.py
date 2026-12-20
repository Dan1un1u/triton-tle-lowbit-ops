"""Fixed combinations of measured one-factor probes for the selected kernel."""

CASES = {
    "mix_local": ("ubstripe",),
    "mix_qk": ("qstripe",),
    "mix_pv": ("pstripe",),
    "mix_both": ("stripe",),
    "mix_four": ("burst4",),
}

# Row count, column-first issue, optional overlay selected in CASES.
BATCHES = {
    "batch1": (1, False, None),
    "batch2": (2, False, None),
    "batch4": (4, False, None),
    "batch6": (6, False, None),
    "batch10": (10, False, None),
    "batch12": (12, False, None),
    "batch4c": (4, True, None),
    "batch8c": (8, True, None),
}
