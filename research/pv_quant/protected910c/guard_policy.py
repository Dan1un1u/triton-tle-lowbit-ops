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
