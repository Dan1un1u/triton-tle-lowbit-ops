"""Resolve a published label only from the locked experiment it represents."""
import re

LEGACY={"m140":"p_u1+cross","m183":"p_top8+cross","m183r":"p_top8+cross"}


def prefix_arg(value):
    if not isinstance(value,str) or not re.fullmatch(r"m[1-9][0-9]{2}[a-z]?[0-9]?",value):
        raise ValueError("use the name of a locked measurement, e.g. m183r")
    return value


def label(prefix):
    return prefix_arg(prefix).removesuffix("r").upper()


def verify(folder,prefix,through):
    prefix_arg(prefix)
    if prefix in LEGACY:
        return LEGACY[prefix]
    from research_check import check
    result=check(folder,through=through,prefix=prefix)
    assert result["through"]==through and result["candidate"] in ("p_issue+cross","p_duet+cross")
    return result["candidate"]
