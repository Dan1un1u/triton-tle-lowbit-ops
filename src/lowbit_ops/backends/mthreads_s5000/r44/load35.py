"""Shift MP31 K-scale loads in units of natural float2 transactions.

Producer and consumer fences stay at the same points. Tests compare all
physical BF16 outputs against the reference split before any deployment.
"""
import re
from generate import replace


def move(s,flag):
    match=re.fullmatch(r"lead([02468])([hcr]?)",flag)
    count=int(match.group(1))
    order=match.group(2)
    assert "int jj=0; jj<4; jj+=2" in s and count%2==0
    ahead=list(range(4))
    if order=='h':
        ahead=ahead[2:]+ahead[:2]
    elif order=='c':
        ahead=[0,2,1,3]
    elif order=='r':
        ahead=ahead[::-1]
    take=ahead[:count//2]
    # Use the same logical numbers as QK permuted ownership.
    body="      using KPiece=float __attribute__((ext_vector_type(2)));\n"
    body+="      KPiece pre[4];\n      static_assert(size<1>(coords_mn)==8);\n"
    for j in take:
        body+=f"      pre[{j}]=*reinterpret_cast<const volatile KPiece*>(column_scales+{2*j});\n"
    for z in range(2):
        a=s.index("      float pre[4];")
        b=s.index('      asm volatile("" ::: "memory");',a)
        s=s[:a]+body+s[b:]
    s=replace(s,"int, const float* pre) {","int, auto const& pre) {")
    a=s.index("        if(j==0){")
    b=s.index("        MUTLASS_PRAGMA_UNROLL\n        for (int i=0;",a)
    load="        using Piece=float __attribute__((ext_vector_type(2)));\n"
    for j in range(4):
        expr=f"pre[{j}]" if j in take else f"*reinterpret_cast<const volatile Piece*>(scales+{2*j})"
        load+=f"        if (j=={4*(j//2)}) {{ Piece v={expr}; sc[{2*(j%2)}]=v[0]; sc[{2*(j%2)+1}]=v[1]; }}\n"
    return s[:a]+load+s[b:]
