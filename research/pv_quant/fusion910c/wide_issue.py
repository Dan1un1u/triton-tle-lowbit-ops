"""Change instruction order and event placement, preserving the FP16 score and R7 code.

All schedules keep four 128-column stripes per 64-row half-tile. No row
selection, arithmetic or fallback changes. Test raw equality on both die inputs.
"""
import re

from variants import change


def tile(rows):
    assert 1 <= rows <= 64
    for r in range(0, 64, rows):
        for stripe in range(4):
            yield (stripe * 8192 + r * 128, r * 16, min(64 - r, rows))


def batch(x, rows):
    def make(n):
        return "".join(
            f"        vmadd(x + {i}, coeff + {b}, bc + {b}, {k}, 1, 0, 0, 8, 1, 1);\n"
            for i, b, k in tile(n))
    pat = r"(?m)^ +vmadd\(x \+ [^\n]+\n"
    calls = re.findall(pat, x)
    assert len(calls) == 32
    assert "".join(calls).split() == make(8).split()
    return change(x, "".join(calls), make(rows))


def tidy(x):
    # No work exists between these barriers after removing Orbit phase and
    # denominator halving. Preserve one barrier per true data dependence.
    a = x.index("        vadd(a, x, x + 8192,")
    b = x.index("    tick(10);", a)
    part = x[a:b]
    assert "vmuls(a, a," not in part
    p = part.index("        tick(8);")
    q = part.index("        vcadd(rs, a, 64, 1, 1, 8, 0);", part.index("        tick(9);"))
    assert not any(k in part[p:q] for k in ("vadd(", "vconv_", "vexp("))
    # The next V access requires the sum of stripes. Keep a barrier.
    part = part[:p] + """        tick(8);
        pipe_barrier(PIPE_V);
        tick(9);
#if !PV_PAIR_DEN
    """ + part[q:].lstrip()
    x = x[:a] + part + x[b:]
    a = x.index("    vconv_f162f32(m32, rs,")
    b = x.index("    tick(12);", a)
    assert x[a:b].count("vadd(") == 1
    # Drop only the empty #else barrier. Keep the final barrier before vmla.
    part = re.sub(r"#else\s+pipe_barrier\(PIPE_V\);\s+#endif", "#endif", x[a:b])
    assert part != x[a:b]
    return x[:a] + part + x[b:]


def early_p(x):
    a = x.index("    tick(7);")
    b = x.index("    tick(11);", a)
    assert x[a:b].count("vconv_f162s8r(") == 2
    assert "destination + sub * 8192, codes, 0, 4, 256, 0, 256" in x[a:b]
    c = x.index("    if (edge)\n        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID6);", b)
    x = x[:c] + x[x.index("    pipe_barrier(PIPE_V);", c):]
    # Codes live in PvHalf. The original exponent buffer is now private to
    # the denominator. On protected pages MTE3 must finish reading FP16 first.
    body = """    tick(7);
    if (!edge) {
        codes = scratch<int8_t>(PvHalf);
        vconv_f162s8r(codes, x, 128, 1, 1, 4, 8);
        vconv_f162s8r(codes + 16384, x + 16384, 128, 1, 1, 4, 8);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm(destination + sub * 8192, codes, 0, 4, 256, 0, 256);
        pipe_barrier(PIPE_V);
    } else {
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID6);
    }
    tick(8);
    vadd(x, x, x+8192, 64, 1, 1, 1, 8, 8, 8);
    vadd(x+16384, x+16384, x+24576, 64, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    tick(9);
    vadd(x, x, x+16384, 64, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vcadd(rs, x, 64, 1, 1, 8, 0);
    pipe_barrier(PIPE_V);
    tick(10);
"""
    return x[:a] + body + x[b:]


def update(x, key):
    assert "vadd(a, x, x + 8192," in x and "vconv_f162s8r(codes" in x
    if key.startswith("rows"):
        return batch(x, int(key[4:]))
    x = tidy(x)
    return early_p(x) if key == "writefirst" else x
