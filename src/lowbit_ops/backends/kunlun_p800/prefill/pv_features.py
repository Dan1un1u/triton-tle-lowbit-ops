"""Read the staged K640 configuration shared by the launch code and XPU kernels."""
from functools import lru_cache
from pathlib import Path
import re

_path = Path(__file__).with_name("p800_pv_config.hpp")
if not _path.exists():
    _path = Path(__file__).resolve().parent.parent / "native/p800_pv_config.hpp"
_settings = dict(re.findall(r"^#define (PV_\w+|V_GAIN) (\S+)$", _path.read_text(), re.M)) if _path.exists() else {}
INGRESS = int(_settings.get('PV_INGRESS', '0'))
MERGE = int(_settings.get('PV_MERGE', '0'))
TARGET_POLICIES = (24, 29, 32)
TARGETED = int(_settings.get('PV_TARGETED','0'))
BIND_ROWS = int(_settings.get('PV_BIND_ROWS','0'))
GUARD_OVERLAP = int(_settings.get('PV_GUARD_OVERLAP','0'))
PREFIX_SAMPLE = int(_settings.get("PV_PREFIX_SAMPLE","0"))
# Prefill-only bits: 1 Q scale layout, 2 region-local remap, 4 O input encoding.
# The optional within-process diagnostic changes this value between requests.
PREFIX_IO = int(_settings.get("PV_PREFIX_IO","0"))
DECODE_LIVE = int(_settings.get("PV_DECODE_LIVE","0"))
DECODE_COUNTS = int(_settings.get("PV_DECODE_COUNTS","0"))
JOIN_SHORT = bool(INGRESS & 1)
TOKEN_LONG = bool(INGRESS & 2)
SHORT_SCATTER = int(_settings.get("PV_SHORT_SCATTER","0")) == 1
LONG_VECTOR = int(_settings.get("PV_GUARD", "0")) == 1
GROUP_REPAIRS = int(_settings.get("PV_REPAIRS", "0"))
HALF_LUT = int(_settings.get("PV_TYPE", "2")) == 1
MODE = int(_settings.get("PV_MODE", "0"))
SHORT_LUT = int(_settings.get("PV_SHORT", "0")) == 1
ADAPT_V = int(_settings.get("PV_HEAD", "0")) == 1
DYNAMIC = int(_settings.get("PV_DYNAMIC","0")) == 1
FIRST, COUNT, SUFFIX = (int(_settings.get("PV_"+k,d)) for k,d in (("FIRST","1"),("COUNT","0"),("SUFFIX","0")))
P_TARGET = float(_settings.get("PV_P_TARGET","127.").rstrip("f"))
P_GAIN = float(_settings.get("PV_GAIN", "1024").rstrip("f"))
V_GAIN = float(_settings.get("V_GAIN", "32").rstrip("f"))
ADAPTIVE = int(_settings.get("PV_ADAPTIVE","0")) == 1
FUSED_GAIN = int(_settings.get("PV_FUSED_GAIN","0")) == 1
PEAK_MASS = float(_settings.get("PV_PEAK_MASS", "4.").rstrip("f"))
RECENT = int(_settings.get("PV_RECENT","0"))
RECENT_BIAS = float(_settings.get("PV_RECENT_BIAS","8.").rstrip("f"))
RECENT_MASK = int(_settings.get("PV_RECENT_MASK","0"))


PAGE_GAIN = int(_settings.get("PV_PAGE_GAIN","0")) == 1
ORDER_MASK = int(_settings.get("PV_ORDER_MASK","0"))
HEAD_ROWS = int(_settings.get('PV_HEAD_ROWS','0')) == 1
POLICY = int(_settings.get('PV_POLICY','0'))
LOCAL = int(_settings.get("PV_LOCAL","0"))
LOCAL_MAX = float(_settings.get("PV_LOCAL_MAX","0.00006103515625").rstrip("f"))
LOCAL_MIN = float(_settings.get("PV_LOCAL_MIN","0.0").rstrip("f"))


def layer_number(name):
    # In a stand-alone replay, the caller supplies an explicit model layer.
    if isinstance(name,int):
        idx=name
    else:
        match=re.search(r"(?:^|\.)layers\.(\d+)(?:\.|$)",name or "")
        if not match:
            raise ValueError(f"Missing model layer for peak calibration: {name!r}")
        idx=int(match[1])
    assert 0<=idx<48
    return idx


def direct_heads(name,enabled=HEAD_ROWS):
    return enabled and (not ORDER_MASK or not ((ORDER_MASK>>layer_number(name)) & 1))


def recent_layer(name,ctx):
    if not RECENT or ctx == 8192:
        return False
    return not RECENT_MASK or bool((RECENT_MASK>>layer_number(name))&1)


@lru_cache(maxsize=32)
def budget_matrix(index):
    if index in (29, 30, 31):
        # No request or layer IDs. A single two-panel window yields only
        # ~25 us on this board and has little margin against input shifts.
        from pv_robust import ADDITIONAL
        def filter_words(row):
            out=[0]*4
            for shift in (0,12):
                group=[(v>>shift)&4095 for v in row]
                threshold={29:2,30:0,31:4}[index]
                if sum(v&63 for v in group)<=threshold:
                    continue
                for h,word in enumerate(group):
                    if index!=30 or (word&63)>2:
                        out[h]|=word<<shift
            return tuple(out)
        return tuple(filter_words(row) for row in ADDITIONAL[26])
    if index>=25:
        from pv_robust import ADDITIONAL
        return ADDITIONAL[index]
    if index==24:
        return ((0,0,0,0),)*48
    if index>=16:
        from pv_windows import WINDOWS
        return WINDOWS[index]
    from pv_caps import BY_PLAN
    assert index>0
    return BY_PLAN[index-1]


def layer_budget(name):
    if not POLICY:
        return ()
    return budget_matrix(POLICY)[layer_number(name)]

GROUPED = bool(int(_settings.get("PV_GROUPED","0")))


def pairing(name,ctx):
    if not GROUPED or POLICY not in (11,12,14) or ctx not in (24576,32768):
        return None
    from pv_caps import HEAD_PAIRS
    plan=HEAD_PAIRS[POLICY].get(layer_number(name))
    if plan:
        assert direct_heads(name) and not recent_layer(name,ctx)
    return plan


def intervals(name,ctx):
    """(first panel, count), one per KV group, always inside the history."""
    assert POLICY>=16 and ctx in (24576,32768) and FIRST==1 and not SUFFIX and not GROUPED
    records=[]
    for word in layer_budget(name):
        assert 0<=word<2**24 and int(word)==word
        piece=(int(word)>>(12 if ctx==32768 else 0))%4096
        start=FIRST+piece//64
        n=piece%64
        assert start+n<=(ctx-8192)//640
        records.append((start,min(COUNT,n) if COUNT else n))
    return tuple(records)


def decoded_budgets(name,ctx=None):
    """Panel count in model head order, not a packed word."""
    if POLICY>=16:
        return tuple(n for first,n in intervals(name,ctx) for _ in range(8))
    caps=layer_budget(name)
    spec=pairing(name,32768)
    if spec:
        order,limits=spec
        row=[0]*32
        for j,q in enumerate(order):
            n=(caps[q//8]>>(5*(j//2%4)))&31
            assert n==limits[j//2]
            row[q]=n
        return tuple(row)
    return tuple(min(n,COUNT) if COUNT else n for n in caps for _ in range(8))

def target_audit(job):
    """Only requested by untimed PyTorch checks, never a timed device-to-host copy."""
    ids=getattr(job,"target_rows",None)
    if ids is None:
        return {}
    return dict(target_rows=ids, guard_mass=job.mass_buffer.cpu(),
                guard_peak=job.upper.cpu(), guard_shift=job.p_shift)
