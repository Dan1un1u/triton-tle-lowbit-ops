"""Shared symbol resolution for Prefill graph, operator and model experiments."""
from hashlib import sha256
from pathlib import Path
import re


def resolve(name, path, expect):
    if not re.fullmatch("[a-z][a-z0-9_]*", name):
        raise ValueError("invalid activation symbol suffix")
    if name=="recprobe":
        raise ValueError("reciprocal probe changes arithmetic, restricted to --activation")
    if name=="deq0":
        raise ValueError("failed the signed-code replay, restricted to --activation microbenchmarks")
    symbol="moe_swiglu_"+name
    code=Path(path).read_bytes()
    if sha256(code).hexdigest()!=expect:
        raise ValueError(f"Object and manifest differ for {symbol}")
    if symbol.encode("ascii")+b"\0" not in code:
        raise ValueError(f"Recompile moe_activation with the entry {symbol}")
    return symbol


def for_replay(name,old):
    from c8_fixpipe_runtime import NativeKernel
    if not name:
        return old
    path=Path("/columns/moe_activation.o")
    pins={s:h for h,s in (r.split() for r in (path.parent/"objects.sha256").read_text().splitlines())}
    symbol=resolve(name,path,pins[path.name])
    vector=NativeKernel(symbol,path,"aiv",48)
    assert sha256(vector.binary).hexdigest()==pins[path.name]
    return vector
