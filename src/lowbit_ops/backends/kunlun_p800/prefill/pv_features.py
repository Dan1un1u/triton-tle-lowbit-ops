"""Opt-in K640 experiment parameters. The default preserves handoff dispatch."""
from pathlib import Path
import re

_path = Path(__file__).with_name("p800_pv_config.hpp")
_settings = dict(re.findall(r"^#define (PV_\w+|V_GAIN) (\S+)$", _path.read_text(), re.M)) if _path.exists() else {}
LONG_VECTOR = int(_settings.get("PV_GUARD", "0")) == 1
GROUP_REPAIRS = int(_settings.get("PV_REPAIRS", "0"))
HALF_LUT = int(_settings.get("PV_TYPE", "2")) == 1
MODE = int(_settings.get("PV_MODE", "0"))
SHORT_LUT = int(_settings.get("PV_SHORT", "0")) == 1
ADAPT_V = int(_settings.get("PV_HEAD", "0")) == 1
DYNAMIC = int(_settings.get("PV_DYNAMIC","0")) == 1
FIRST, COUNT, SUFFIX = (int(_settings.get("PV_"+k,d)) for k,d in (("FIRST","1"),("COUNT","0"),("SUFFIX","0")))
P_GAIN = float(_settings.get("PV_GAIN", "1024").rstrip("f"))
V_GAIN = float(_settings.get("V_GAIN", "32").rstrip("f"))
ADAPTIVE = int(_settings.get("PV_ADAPTIVE","0")) == 1
FUSED_GAIN = int(_settings.get("PV_FUSED_GAIN","0")) == 1
PEAK_MASS = float(_settings.get("PV_PEAK_MASS", "4.").rstrip("f"))
RECENT = int(_settings.get("PV_RECENT","0"))
RECENT_BIAS = float(_settings.get("PV_RECENT_BIAS","8.").rstrip("f"))
RECENT_MASK = int(_settings.get("PV_RECENT_MASK","0"))


def recent_layer(name,ctx):
    if not RECENT or ctx == 8192:
        return False
    if not RECENT_MASK:
        return True
    # In a stand-alone replay, the caller supplies an explicit model layer.
    if isinstance(name,int):
        idx=name
    else:
        match=re.search(r"(?:^|\.)layers\.(\d+)(?:\.|$)",name or "")
        if not match:
            raise ValueError(f"Missing model layer for peak calibration: {name!r}")
        idx=int(match[1])
    assert 0<=idx<48
    return bool((RECENT_MASK>>idx)&1)
