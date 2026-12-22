"""Compile private PV alternatives after the route B schedule generator.

Only the temporary sources inside the new replay tree are edited. The pinned
C8 and route B controls are always provided as independent graph replays.
"""
import math
from pathlib import Path
import re

VEC = "c8_paged_int8_pv_vector.cce"
CUBE = "c8_paged_int8_pv_cube.cce"
HEAD = "c8_paged_int8_pv_layout.h"


def change(text, old, new, count=1):
    if text.count(old) != count:
        raise ValueError(f"Unexpected code generation at {old!r} ({text.count(old)} copies)")
    return text.replace(old, new)


def update_phase(x, expr):
    """Use a scalar offset instead of an extra UB load or skip for unsigned-positive P."""
    for target in ("x", "x + 16384"):
        old = f"vadd({target}, {target}, order, 128, 1, 1, 1 - PV_BROADCAST, 8, 8, 0);"
        new = "" if expr is None else f"vadds({target}, {target}, static_cast<__fp16>({expr}), 128, 1, 1, 8, 8);"
        x = change(x, old, new, 2)
    return x


def direct_narrow(x, cube):
    # Shift to exp(4.84375) = 126.94..., then round directly to the
    # nonnegative range of signed INT8. V is unchanged. No affine zero point.
    x = update_phase(x, None)
    x = change(x, "5.53125f", "4.84375f", 2)
    x = change(x, "252.45929f", f"{math.exp(4.84375):.8f}f", 2)
    x = change(x, "vconv_f162s8f(", "vconv_f162s8r(", 2)
    cube, n = re.subn(r" *auto \*bt = reinterpret_cast<__cbuf__ int8_t \*>\(245760\);\n"
                      r"\s*if \(i == 0\)\s+copy_gm_to_cbuf\(bt,[^\n]+;\n", "", cube)
    assert n == 1
    cube, n = re.subn(r" +if \(i == 0\)\s+copy_cbuf_to_bt\([^\n]+;\n", "", cube)
    assert n == 1
    cube = change(cube, "mad(acc, p0, v0, uint64_t{0}, 128, 128, 128, 0, false, true, false);",
                  "mad(acc, p0, v0, 128, 128, 128, 0, false, false, true);")
    return x, cube


def apply(source: Path, recipe: str):
    vector, cube, header = [source / file for file in (VEC, CUBE, HEAD)]
    x, c, h = [p.read_text() for p in (vector, cube, header)]
    for key in recipe.split("+"):
        if key == "orbit":
            continue
        elif key.startswith("no-"):
            import floors
            x = floors.cut(x,key)
        elif key == "center":
            assert {"two","scalar","stagger","r7"} & set(recipe.split("+"))
            x = centered(x)
        elif key == "r7":
            x, c = direct_narrow(x, c)
            # The final interior products drain outside the fused QK+PV loop.
            drain = source / "c8_band_pv_cube.cce"
            t = drain.read_text()
            t = t[:t.index("    auto *bt = ")] + t[t.index("    auto *src = values + "):]
            t = t[:t.index("    if (first)\n        copy_cbuf_to_bt")] + t[t.index("    load_cbuf_to_ca(a, pl1,"):]
            t = change(t, "mad(target, a, b, uint64_t{0}, 128, 128, 128, 0, false, true, false);",
                       "mad(target, a, b, 128, 128, 128, 0, false, false, true);")
            t = change(t, "// Add the 128*sum(centered V) correction once, on the first 128-key stripe.",
                       "// Raw positive P codes have no zero point, including on the drain path.")
            assert "copy_cbuf_to_bt(" not in t and "copy_cbuf_to_bt(" not in c
            drain.write_text(t)
        elif key in ("den", "four", "pool", "lanes", "cp", "group", "slow", "shrink"):
            if key in ("den", "four", "pool", "cp", "shrink"):
                assert "r7" in recipe.split("+")
            if key == "shrink":
                x = change(x, "4.84375f", "4.78125f", 2)
                x = change(x, f"{math.exp(4.84375):.8f}f", f"{math.exp(4.78125):.8f}f", 2)
            else:
                x, h = reductions(x, h, key)
        elif key == "scalar":
            x = update_phase(x, "-127.5f")
        elif key == "two":
            x = update_phase(x, "(band&1) ? -127.4375f : -127.5f")
        elif key == "stagger":
            x = update_phase(x, "-128.f + (float)((band*5)&15) * 0.0625f")
        elif key == "dual":
            x = change(x, "static_assert(PV_BROADCAST == 0 && PV_PAIR_DEN == 0);",
                       "static_assert(PV_BROADCAST == 0 && PV_PAIR_DEN == 1);")
            # The branch in the generator uses QueryStage+1280 as a
            # temporary. Orbit reserves this space. Offset +1664 is free.
            x = change(x, "scratch<__fp16>(QueryStage + 1280), b, 64",
                       "scratch<__fp16>(QueryStage + 1664), b, 64")
            x = change(x, "right_sum, scratch<__fp16>(QueryStage + 1280)",
                       "right_sum, scratch<__fp16>(QueryStage + 1664)")
            h = "#define PV_PAIR_DEN 1\n" + h
        else:
            raise ValueError(key)
    for p, text in ((vector, x), (cube, c), (header, h)):
        p.write_text(text)


def reductions(x, h, key):
    """Issue four independent 128-element reductions or a contiguous pair tree."""
    if key == "group":
        return x, "#define PV_BLOCK_MAX 1\n"+h
    if key == "slow":
        return x, "#define PV_BLOCK_SUM 1\n"+h
    if key == "lanes":
        start = x.index("        vmax(a, x, x + 128,")
        stop = x.index("        vcmax(mx, a, 64, 1, 1, 8, Order_t::ONLY_VALUE);", start)
        stop = x.index("\n", stop)
        return x[:start] + """
        vcmax(a,       x,       64, 1, 1, 32, Order_t::ONLY_VALUE);
        vcmax(a + 64,  x + 128, 64, 1, 1, 32, Order_t::ONLY_VALUE);
        vcmax(a + 128, x + 256, 64, 1, 1, 32, Order_t::ONLY_VALUE);
        vcmax(a + 192, x + 384, 64, 1, 1, 32, Order_t::ONLY_VALUE);
        pipe_barrier(PIPE_V);
        vmax(a, a, a + 128, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        set_vector_mask(0, Mask);
        vmax(mx, a, a + 64, 1, 1, 1, 1, 8, 8, 8);""" + x[stop:], h
    # A gain near 127 removes the justification for halving 512 terms
    # before the final FP16 reduction. Verify finite sums and audit guard hits.
    x = change(x, "vadd(m32, m32, m32, 1, 1, 1, 1, 8, 8, 8);", "")
    if key == "den":
        return change(x, "vmuls(a, a, static_cast<__fp16>(.5f), 64, 1, 1, 8, 8);", ""), h
    if key == "pool":
        x = change(x, "vmuls(a, a, static_cast<__fp16>(.5f), 16, 1, 1, 8, 8);","")
        return x, "#define PV_BLOCK_SUM 1\n" + h
    start = x.index("        vadd(a, x, x + 128,")
    stop = x.index("    tick(10);", start)
    if key == "cp":
        body = """
        vcadd(a, x, 128, 1, 1, 8, 0);
        vcadd(a + 128, x + 16384, 128, 1, 1, 8, 0);
        pipe_barrier(PIPE_V);
        vcpadd(b, a, 2, 4, 1, 8);
        pipe_barrier(PIPE_V);
        vcpadd(rs, b, 1, 4, 1, 8);
"""
    else:
        assert key == "four"
        body = """
        vcadd(a,       x,       64, 1, 1, 32, 0);
        vcadd(a + 64,  x + 128, 64, 1, 1, 32, 0);
        vcadd(a + 128, x + 256, 64, 1, 1, 32, 0);
        vcadd(a + 192, x + 384, 64, 1, 1, 32, 0);
        pipe_barrier(PIPE_V);
        vadd(a, a, a + 128, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        set_vector_mask(0, Mask);
        vadd(rs, a, a + 64, 1, 1, 1, 1, 8, 8, 8);
        set_vector_mask(Mask, Mask);
"""
    x = x[:start] + body + """        pipe_barrier(PIPE_V);
    }
#endif
""" + x[stop:]
    return x, h


def centered(x):
    """Reuse the two disused threshold tables to transport c*sv, [2,128] FP32."""
    a = x.index('               copy_gm_to_ubuf(scratch<__fp16>(QueryStage + 768),')
    b = x.index('#ifdef PV_NO_PHASE', a)
    x = x[:a] + """
               // The Q scale above is dead after MTE2 waits for V.
               copy_gm_to_ubuf(scratch<float>(QueryStage),
                               reinterpret_cast<__gm__ float *>(bf16 + head_pair / 4 * Dim * 3 + Dim),
                               0, 1, 16, 0, 0);
""" + x[b:]
    x = change(x, "constexpr int ClockOffset = QueryStage;", "constexpr int ClockOffset = QueryStage + 512;")
    x = change(x, "    vconv_f322bf16r(bf16, acc, Channels / FloatLanes, 1, 1, 4, 8);",
               """    auto *restore = scratch<float>(QueryStage);
    vadd(acc, acc, restore, VectorRows, 1, 1, 1, DimBlocks, DimBlocks, 0);
    vadd(acc + FloatLanes, acc + FloatLanes, restore + FloatLanes, VectorRows, 1, 1, 1, DimBlocks, DimBlocks, 0);
    pipe_barrier(PIPE_V);
    vconv_f322bf16r(bf16, acc, Channels / FloatLanes, 1, 1, 4, 8);""")
    return x
