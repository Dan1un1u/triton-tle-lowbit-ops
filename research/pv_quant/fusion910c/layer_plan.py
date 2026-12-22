"""Pure dispatch shared by the worker, call audit, and the off-device reference."""
LENGTHS = (16384, 24576, 32768)


def select(cfg, mode, layer, context):
    if not (context in LENGTHS and 0 <= layer < 48):
        raise ValueError((layer,context))
    suffix = "16" if context==16384 else ""
    if mode in ("guard", "shadow"):
        plan = cfg["fusion_policy"]
        if plan.get("fp16_scores"):
            suffix = "16"
        if layer in cfg["float_layers"] or layer in plan["extra_fp"] or (
                context == 16384 and cfg["float_mid"]):
            return "control" + suffix
        if layer in plan["keep_orbit"]:
            return "pv" + suffix
        if str(context) in plan["series"]:
            return plan["series"][str(context)]["binary"]
        return "pv" + suffix
    if mode=="orbit8":
        return ("control" if layer in cfg["float_layers"] else "pv") + suffix
    if mode=="inner16":
        return "control" + suffix
    if mode=="int8":
        return "pv" + suffix
    if mode=="frozen":
        return "f16" if suffix else "s8"
    raise ValueError(mode)


def proof(cfg, mode, layer, context):
    chosen = select(cfg, mode, layer, context)
    if chosen.startswith("mix"):
        return cfg["fusion_policy"]["series"][str(context)]["sha"]
    return cfg[dict(pv16="mid_sha",pv="sha",control16="inner_mid_sha",control="inner_sha")[chosen]]


def preparation(cfg, name, layer, context, mode):
    """Initialize one V encoding at its first consumer in this layer."""
    def kind(key):
        if not key.startswith("mix"):
            return "stock"
        return cfg["fusion_policy"]["buffers"][key]
    current = kind(name)
    for c in LENGTHS:
        if c == context:
            return current,True
        if kind(select(cfg,mode,layer,c))==current:
            return current,False
    raise ValueError(context)
