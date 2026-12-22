"""Non-functional cost probes for *isolated* replays only.

All preserve the real Cube scheduler, all global transfers except no-read,
and the per-tile completion events. They deliberately do NOT produce Attention
results. dispatch.py rejects any such binary independently of its output.
"""
import re

PROBES = ("no-mass", "no-merge", "no-restore", "no-read", "no-phase", "no-exp", "no-max")


def cut(x, key):
    if key == "no-mass":
        left = x.index("        vadd(a, x, x + 128,")
        right = x.index("        tick(8);",left)
        x=x[:left]+"""        set_vector_mask(0, Mask);
        vector_dup(rs, static_cast<__fp16>(127.0f), 1, 1, 1, 8, 0);
        set_vector_mask(Mask, Mask);
"""+x[right:]
        first=x.index("#if !PV_PAIR_DEN",left)
        x=x[:first]+x[x.index("#endif",first)+len("#endif"):]
    elif key in ("no-merge","no-restore","no-read"):
        x,n=re.subn(r" *vmla\(acc[^;\n]*;\n","",x)
        assert n==4
        if key!="no-merge":
            x,n=re.subn(r" *vconv_f162f32\(part32[^;\n]*;\n","",x)
            assert n==2
        if key=="no-read":
            x,n=re.subn(r" *copy_gm_to_ubuf\((scratch<__fp16>\(Partial\)|part16),[^\n]+;\n","",x)
            assert n==2
    elif key=="no-phase":
        x,n=re.subn(r" *vadd\(x[^;\n]*order[^;\n]*;\n","",x)
        assert n==4
    elif key=="no-exp":
        # Apply only with no-mass. Write nonnegative ones to the matrix.
        assert "static_cast<__fp16>(127.0f)" in x
        x,n=re.subn(r"vexp\((x(?: \+ 16384)?), x[^;]+;",
                    r"vector_dup(\1, static_cast<__fp16>(1.f), 128, 1, 1, 8, 0);",x)
        assert n==2
    elif key=="no-max":
        # Keep the wait for P to have left the original scratch buffer.
        assert "static_cast<__fp16>(127.0f)" in x
        left=x.index('        vmax(a, x, x + 128,')
        right=x.index('        vcmax(mx, a, 64, 1, 1, 8, Order_t::ONLY_VALUE);',left)
        x=x[:left]+"""        set_vector_mask(0, Mask);
        vector_dup(mx, static_cast<__fp16>(0.f), 1, 1, 1, 8, 0);
"""+x[x.index("\n",right):]
    else:
        raise ValueError(key)
    return x
