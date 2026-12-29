"""M158. Stretch the real INT8 dependency chain with identical operands.

Each K-slice is accumulated 2 or 4 times. Divide the static FP32 channel
scale by the same factor before timing. Scalar work, tensor sizes and
integer contraction terms are preserved, except for repetition of MMAC.
Reduction order is exact over the entire signed INT8 input range. The
floating-point preconditions must still be checked for the real weights.
"""
import re

MODE={"original":1,"dot2":2,"dot4":4}
NAME=r"%[A-Za-z_0-9]+(?:#\d+)?"
DOT=re.compile(r"(\s*)("+NAME+r") = tt.dot ("+NAME+r", "+NAME+r", )("+NAME+r")( : .*)")


def edit(text,key,count=6):
    n=MODE[key]
    if n==1: return text
    if n*2048*128*128 >= 2**31 or "%m158_" in text:
        raise ValueError("range or name collision")
    output=[]
    seen=0
    for line in text.splitlines(keepends=True):
        if "tt.dot " not in line:
            output.append(line)
            continue
        m=DOT.fullmatch(line.rstrip("\n"))
        if not m or "xi8," not in line or "xi32," not in line:
            raise ValueError("unexpected integer dot")
        space,final,xy,acc,signature=m.groups()
        seen+=1
        for j in range(n):
            dest=final if j==n-1 else "%m158_"+str(seen)+"_"+str(j)
            output.append(space+dest+" = tt.dot "+xy+acc+signature+"\n")
            acc=dest
    if seen!=count: raise ValueError("not the measured HCU graph")
    return "".join(output)


def distinct_scales(weights,keys):
    """Keep control pointer unchanged, allocate no arrays during capture."""
    import torch
    if weights.dtype!=torch.float32 or not torch.isfinite(weights).all():
        raise ValueError("expected finite FP32 channel scales")
    z={}
    for key in keys:
        depth=MODE[key] if key in MODE else 1
        cur=weights if depth==1 else weights*(1./depth)
        if not torch.equal(cur*depth,weights):
            raise ValueError("inexact scale compensation")
        z[key]=cur
    return z
