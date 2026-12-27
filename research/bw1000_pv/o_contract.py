"""Validation shared by the launch, natural panel and offline recheck."""
import re


def validate(control,shadow,sample=None):
    assert control["checked"] and not control["shadow"]
    assert shadow["checked"] and shadow["shadow"]
    assert shadow["rows"]==48*127 and shadow["code_differences"]==shadow["scale_differences"]==0
    assert set(control["binary"])=={"1","8192"}
    for h in control["binary"].values():
        assert re.fullmatch("[0-9a-f]{64}",h["sha256"]) and h["size"]>0
    for h in (control,shadow,sample):
        if h is not None:
            assert h["captured"]==48 and h["calls"]==192 and h["binary"]==control["binary"]
    if sample is not None:
        assert not sample["checked"] and not sample["shadow"]
