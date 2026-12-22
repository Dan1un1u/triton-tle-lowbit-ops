"""Isolate steady-state C8 bottlenecks. No diagnostic may enter live dispatch."""
import re

COUNTERS = {"no-k","no-v","no-p","no-qkw","no-pvw","no-nd","no-pvm","no-qkm"}


def inside(c, f):
    start = c.index("    [aicore] __attribute__((always_inline)) void fused_stripe(")
    stop = c.index("} // namespace",start)
    return c[:start]+f(c[start:stop])+c[stop:]


def guarded(c,pat):
    # Keep a real first load into every L1 slot. Later iterations reuse
    # that tile. All cross-pipe flags, parity and the output sizes are intact.
    def change(s):
        t,n=re.subn(pat,lambda m:"if (first)\n            "+m[0],s)
        assert n==1, pat
        return t
    return inside(c,change)


def diagnostic(c,key):
    """Counterfactuals only. Kept out of the model by two independent checks."""
    if key in ("no-k","no-p","no-v"):
        return guarded(c,{"no-k":r"copy_gm_to_cbuf\(kt,[^;]+;",
                          "no-p":r"copy_gm_to_cbuf_multi_nd2nz_b8\(pt,[^;]+;",
                          "no-v":r"copy_gm_to_cbuf\(vt,[^;]+;"}[key])
    if key=="no-nd":
        return inside(c,lambda s:re.sub(r"copy_gm_to_cbuf_multi_nd2nz_b8\(pt,[^;]+;",
                      "copy_gm_to_cbuf(pt,reinterpret_cast<__gm__ uint64_t *>(p+i*128),0,128,4,12,0,(pad_t)0);",s))
    if key=="no-qkw":
        # The first 3 plain QK iterations already filled all three GM slots.
        return guarded(c,r"copy_matrix_cc_to_gm\(score \+ i[^;]+;")
    if key=="no-pvw":
        # During warmup write PV pages 0..2 into all three result slots.
        tag="        copy_matrix_cc_to_gm(result, reinterpret_cast<__cc__ int32_t *>(65536), 0, 128"
        assert c.count(tag)==1
        return c.replace(tag,"    if (prev < 3)\n    "+tag)
    if key=="no-qkm":
        return guarded(c,r"mad\(z, q0,[^;]+;")
    if key=="no-pvm":
        return inside(c,lambda s:s.replace("else\n            mad(acc, p0, v0,",
                                            "else if (first)\n            mad(acc, p0, v0,"))
    raise ValueError(key)


def staged(src,c,swap):
    """Make one 16 KiB DMA per V stripe; optionally avoid all 4 transposes."""
    drain=src/"c8_band_pv_cube.cce"
    t=drain.read_text()
    i=t.index("    auto *src = values +")
    j=t.index("    set_flag(PIPE_MTE2, PIPE_MTE1",i)
    t=t[:i]+"""    auto *src = values + ((pair/4*kHeads+head)*kCachePage*kWidth + pair%4*kKeys*kWidth);
    copy_gm_to_cbuf(vl1, reinterpret_cast<__gm__ uint64_t *>(src), 0, 1, 512, 0, 0, (pad_t)0);
"""+t[j:]
    if swap:
        i=t.index("    for (int stripe",t.index("    load_cbuf_to_ca(a, pl1,"))
        j=t.index("    set_flag(PIPE_MTE1, PIPE_M,",i)
        t=t[:i]+"""    load_cbuf_to_cb(b, vl1, 0, 32, 1, 0, 0, 0, inc);
"""+t[j:]
    drain.write_text(t)

    def convert(x):
        i=x.index("        copy_gm_to_cbuf(vt,")
        j=x.index("        set_flag(PIPE_MTE2, PIPE_MTE1,",i)
        x=x[:i]+"""        copy_gm_to_cbuf(vt, reinterpret_cast<__gm__ uint64_t *>(v+i*Stripe),
                        0, 1, 512, 0, 0, (pad_t)0);
"""+x[j:]
        if swap:
            i=x.index("#pragma unroll",x.index("        load_cbuf_to_ca(p0,"))
            j=x.index("        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);",i)
            x=x[:i]+"""        load_cbuf_to_cb(v0, vt, 0, 32, 1, 0, 0, 0, inc);
"""+x[j:]
        return x
    return inside(c,convert)
