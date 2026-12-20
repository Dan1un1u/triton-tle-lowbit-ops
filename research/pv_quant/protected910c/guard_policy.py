"""Predetermined layer schedules. Run before reading a request, with no answer-dependent choices."""

FOUR = (0, 1, 42, 43)
OUTER_EIGHT = (0, 1, 42, 43, 44, 45, 46, 47)


def select(extended):
    if type(extended) is not bool:
        raise ValueError("extended must be a boolean")
    return OUTER_EIGHT if extended else FOUR


def checked(cfg):
    layers = list(select(cfg.get("outer_eight", False)))
    if layers != cfg["float_layers"]:
        raise ValueError("layer selection and guard policy disagree")
    return layers


GRID = ("frozen", "guard4", "guard", "keep2")


def grid_arm(mode, layer):
    """Return the actual implementation for each of the 144 calls per rank."""
    if mode == "frozen" or (mode == "keep2" and layer == 2):
        return "frozen"
    if mode == "shadow":
        # This is the original C8 vs mixed shadow probe, before measurement.
        return "int8"
    if mode not in GRID:
        raise ValueError(f"unexpected grid mode {mode}")
    return "inner16" if layer in (FOUR if mode == "guard4" else OUTER_EIGHT) else "int8"


def grid_hash(cfg, mode, layer, context):
    if not cfg["guard_grid"] or context not in (16384, 24576, 32768):
        raise ValueError("unexpected dispatch grid")
    arm = grid_arm(mode, layer)
    mid = context == 16384
    if arm == "frozen":
        return cfg["frozen_mid_sha" if mid else "baseline"]
    prefix = "inner_" if arm == "inner16" else ""
    return cfg[prefix + ("mid_sha" if mid else "sha")]
