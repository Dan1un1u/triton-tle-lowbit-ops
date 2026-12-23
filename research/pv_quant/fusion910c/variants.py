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
            import cube_study
            if key in cube_study.COUNTERS:
                old=c
                c=cube_study.diagnostic(c,key)
                assert c!=old
            else:
                x = floors.cut(x,key)
        elif key in {"gain2","gain2q","fastsum","threadsum"}:
            x = small_sum(x,key)
        elif key in ("vpack","vfast"):
            import cube_study
            assert not {"r7","center"}.intersection(recipe.split("+"))
            c = cube_study.staged(source,c,key=="vfast")
        elif key in ("scale512", "shared512", "early64", "earlyset", "early512"):
            import shared_fix
            assert recipe in shared_fix.NAMES[1:]
            assert "#define PV8_OVERLAP 1" in h and "#define PV8_WIDE_QK 1" in h
            c,x = shared_fix.patch(source,key,c,x)
        elif key=="limit68":
            import upper_mass
            assert recipe in (upper_mass.BASE+"+limit68","wide+"+upper_mass.BASE+"+limit68")
            assert "#define PV8_OVERLAP 1" in h and "#define PV8_WIDE_QK 1" in h
            x=upper_mass.patch(x)
        elif key.startswith("pad"):
            import stripe_gap
            assert key in stripe_gap.NAMES and recipe==stripe_gap.BASE+"+"+key
            assert "#define PV8_OVERLAP 1" in h and "#define PV8_WIDE_QK 1" in h
            x=stripe_gap.build(x,int(key[3:]))
        elif key in ("premerge","postmerge","presum","postsum"):
            import release_p
            assert recipe == "wide+r7+den+center+native+prefix+"+key
            assert "#define PV8_OVERLAP 1" in h
            x=release_p.patch(source,x,key)
        elif key in ("gate","early"):
            import early_signal
            x,c = early_signal.patch(source,x,c,key)
        elif key in ("qpack","qfour","qpair"):
            import score_layout
            x,c = score_layout.rewrite(x,c,key)
        elif key in ("pstripe","pblock","pnz16"):
            import p_layout
            x,c=p_layout.rewrite(source,x,c,key)
        elif key in ("merge64","merge32","merge8","flip","flip8","tight","inverse","fold","cross","push","push2"):
            import issue
            assert {"r7","den"} <= set(recipe.split("+"))
            x=issue.apply(x,key)
        elif key in ("rows2","rows4","rows6","rows16","rows32","rows64","compact","writefirst"):
            import wide_issue
            assert {"den", "r7", "prefix"} <= set(recipe.split("+"))
            x=wide_issue.update(x,key)
        elif key=="tile8":
            assert "wide" not in recipe.split("+")
            h=change(h,"#define PV8_WIDE_QK 1","")
            h=change(h,"#define PV8_OVERLAP 1","")
            assert "vadd(a, x, x + 8192," in x and "i * Stripe, z, 0, 128, 128, 128," in c
        elif key=="split":
            x=change(x,"copy_gm_to_ubuf(scratch<int8_t>(InputU8), storage + sub * 8192, 0, 4, 256, 256, 0);",
                     """#pragma unroll
    for (int j = 0; j < 4; ++j)
        copy_gm_to_ubuf(scratch<int8_t>(InputU8) + j*8192, storage + j*16384 + sub*8192, 0, 1, 256, 0, 0);""")
        elif key=="splitp":
            x=change(x, "copy_ubuf_to_gm(destination + sub * 8192, codes, 0, 4, 256, 0, 256);",
                     """#pragma unroll
        for (int j=0; j<4; ++j)
            copy_ubuf_to_gm(destination+j*16384+sub*8192,codes+j*8192,0,1,256,0,0);""")
        elif key == "wide":
            assert "#define PV8_WIDE_QK 1" in h
        elif key == "aligned":
            # Both FP16 handoffs then share 1/512. Moving a binary exponent
            # between the score and the coefficient is exact on normal values.
            assert "#define PV8_WIDE_QK 1" in h
            c = change(c, "0x3c800000ULL; // FP32 1/64", "0x3b000000ULL; // FP32 1/512")
            x = change(x, "0.7071067811865475f", "5.65685424949238f")
            start=c.index("fused_stripe(score,")
            part=c[start:]
            part=change(part,"set_quant_pre(0x3b000000ULL);","")
            part=change(part,"set_quant_pre(ScoreScale);","")
            c=c[:start]+part
        elif key in ("fast16","fast32","fast64","fast128","native"):
            assert {"center","r7"} <= set(recipe.split("+"))
        elif key == "prefix":
            assert "native" in recipe.split("+")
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


def small_sum(x, key):
    """Lower unnormalized interior gain so all 512 entries fit in an FP16 sum.

    vmadd doubles that gain just before the INT8 conversion. The existing
    post-reduction doubling restores the floating denominator. Edges are kept
    on their exact original path, including the pre-reduction half multiply.
    """
    half = "vmuls(a, a, static_cast<__fp16>(.5f), 64, 1, 1, 8, 8);"
    if key=="fastsum":
        x=change(x,half,"")
        return change(x,"vadd(m32, m32, m32, 1, 1, 1, 1, 8, 8, 8);","")
    if key=="threadsum":
        x=change(x,"vadd(a, a, b, 64, 1, 1, 1, 8, 8, 8);",
                   "vadd(a, a, b, 64, 1, 1, 1, 8, 8, 8);\n        pipe_barrier(PIPE_V);\n        "+half)
        return change(x,"#if !PV_PAIR_DEN\n        "+half,"#if !PV_PAIR_DEN")
    # QueryStage was 2048 bytes. All data below byte 768 are dead after Q selection.
    start="vector_dup(scratch<__fp16>(QueryStage + 1536), static_cast<__fp16>(5.53125f), 1, 1, 1, 8, 0);"
    x=change(x,start,start+"""
               vector_dup(scratch<__fp16>(QueryStage + 256), static_cast<__fp16>(4.83984375f), 1, 1, 1, 8, 0);
               vector_dup(scratch<__fp16>(QueryStage + 512), static_cast<__fp16>(2.f), 1, 1, 1, 8, 0);""")
    x=change(x,"vsub(offset, scratch<__fp16>(QueryStage + 1536), mx,",
               "vsub(offset, scratch<__fp16>(QueryStage + (edge ? 1536 : 256)), mx,")
    x=change(x,half,"if (edge) "+half)
    for v in ["x","x + 16384"]:
        x=change(x,f"vadd({v}, {v}, order, 128, 1, 1, 1 - PV_BROADCAST, 8, 8, 0);",
                 f"vmadd({v}, scratch<__fp16>(QueryStage + 512), order, 128, 1, 0, 1, 8, 0, 0);",2)
    if key=="gain2q":
        x=change(x,"4.83984375f","4.8359375f")
    return x
