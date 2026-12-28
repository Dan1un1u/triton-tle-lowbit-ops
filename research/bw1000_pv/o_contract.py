"""Validation shared by the launch, natural panel and offline recheck."""
import re

DIRECT=[16,256,True]


def check_shadow(x):
    assert x["direct_mode"]==DIRECT and x["shadow"] and x["checked"]
    assert x["direct_rows"]==48*127 and x["direct_changes"]==[0]*4


def matched(main,alternative):
    """Only the single-token O producer may differ between paired Decode arms."""
    from copy import deepcopy
    a,b=deepcopy(main),deepcopy(alternative)
    assert "direct_mode" not in a.get("out_rows",{})
    if "direct_mode" in b.get("out_rows",{}):
        assert b["out_rows"].pop("direct_mode")==DIRECT
        before=a["out_rows"]["binary"].pop("1")
        after=b["out_rows"]["binary"].pop("1")
        assert before["sha256"]!=after["sha256"]
    assert a==b


def validate(control,shadow,sample=None):
    assert control["checked"] and not control["shadow"]
    assert shadow["checked"] and shadow["shadow"]
    assert shadow["rows"]==48*127 and shadow["code_differences"]==shadow["scale_differences"]==0
    assert set(control["binary"])=={"1","8192"}
    for h in control["binary"].values():
        assert re.fullmatch("[0-9a-f]{64}",h["sha256"]) and h["size"]>0
    if "direct_mode" in control:
        check_shadow(shadow)
    for h in (control,shadow,sample):
        if h is not None:
            assert h.get("direct_mode")==control.get("direct_mode")
            assert h["captured"]==48 and h["calls"]==192 and h["binary"]==control["binary"]
    if sample is not None:
        assert not sample["checked"] and not sample["shadow"]
